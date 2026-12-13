//! xfuse coordinator (docs/design/xfuse.md section 3): `fuse:<name>` models that run member engines of any
//! family one at a time, then one speaker engine whose tokens reach the client. Members and presets are TOML
//! files; engines start lazily, one `Text` per member; one global lock serialises every engine request (D2).

use std::collections::{BTreeMap, HashMap};
use std::convert::Infallible;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::body::Bytes;
use axum::extract::{Path as AxPath, State};
use axum::http::StatusCode;
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use tokio::sync::{mpsc, Mutex, RwLock};
use tokio_stream::StreamExt;

use crate::engine::{Engine, Event, Limits};
use crate::protocol::{Request, SampleParams};
use crate::text::{ChatMessage, Detok, Text};
use crate::{Acc, ApiError, Shared, ThinkSplit};

/// The 16K floor (repo CLAUDE.md): an engine whose ready line reports less is refused, a member may not be asked for less.
const FLOOR_TMAX: u32 = 16384;
const FLOOR_TOKENS: u32 = 16000;
/// IMG_CAP of `serve/registry.mojo`: soft rows one request may carry.
const IMG_CAP: u32 = 4096;
const MIB: u64 = 1024 * 1024;
const NOTES_HEADER: &str = "You have notes from other models about the user's request. Use them as evidence, check them, and write the final answer yourself.";
const FAMILIES: [&str; 8] = ["qwen35", "qwen35moe", "llama", "qwen2", "qwen3", "granite", "spark2_5", "gemma4"];

// ---- errors -------------------------------------------------------------------------------------------------

/// Everything a fuse route can answer instead of its body: the repo's `{"error":{"message","type","code"}}` shape
/// with the fuse word in `type` and the fields the spec names beside it.
pub enum FErr {
    Api(ApiError),
    Typed { status: StatusCode, kind: &'static str, msg: String, extra: Option<Value> },
    /// The client dropped the stream: nothing to answer.
    Gone,
}

impl IntoResponse for FErr {
    fn into_response(self) -> Response {
        match self {
            FErr::Api(e) => e.into_response(),
            FErr::Gone => StatusCode::BAD_REQUEST.into_response(),
            FErr::Typed { status, kind, msg, extra } => {
                let mut e = json!({"message": msg, "type": kind, "code": status.as_u16()});
                if let Some(Value::Object(m)) = extra {
                    for (k, v) in m {
                        e[k] = v;
                    }
                }
                (status, Json(json!({"error": e}))).into_response()
            }
        }
    }
}

fn terr(status: u16, kind: &'static str, msg: impl Into<String>) -> FErr {
    FErr::Typed { status: StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR), kind, msg: msg.into(), extra: None }
}

fn terr_x(status: u16, kind: &'static str, msg: impl Into<String>, extra: Value) -> FErr {
    FErr::Typed { status: StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR), kind, msg: msg.into(), extra: Some(extra) }
}

fn invalid(key: &str, why: impl std::fmt::Display) -> FErr {
    terr_x(400, "fuse_invalid", format!("{key}: {why}"), json!({"key": key}))
}

// ---- member and preset files (section 2) --------------------------------------------------------------------

pub fn valid_name(s: &str) -> bool {
    let b = s.as_bytes();
    !b.is_empty() && b.len() <= 32 && (b[0].is_ascii_lowercase() || b[0].is_ascii_digit()) && b.iter().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || *c == b'-')
}

/// A leading `~/` is the home directory.
pub fn expand(p: &str) -> PathBuf {
    match p.strip_prefix("~/") {
        Some(rest) => PathBuf::from(std::env::var("HOME").unwrap_or_default()).join(rest),
        None => PathBuf::from(p),
    }
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct MemberInfo {
    pub id: String,
    pub name: String,
    pub family: String,
    pub engine_kind: String,
    pub engine: String,
    pub pack: String,
    #[serde(default)]
    pub tokenizer: String,
    #[serde(default)]
    pub chat_template_file: String,
    #[serde(default)]
    pub source: String,
    pub hidden: u32,
    pub layers: u32,
    pub vocab: u32,
    pub think: String,
    pub soft_pad_id: i64,
    pub vram_gb: f64,
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct MemberFile {
    member: MemberInfo,
    #[serde(default)]
    env: BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MemberDef {
    pub info: MemberInfo,
    pub env: BTreeMap<String, String>,
}

impl MemberDef {
    fn engine_path(&self) -> PathBuf {
        expand(&self.info.engine)
    }
    fn pack_path(&self) -> PathBuf {
        expand(&self.info.pack)
    }
    fn available(&self) -> bool {
        self.engine_path().is_file() && self.pack_path().is_dir()
    }
}

/// Parse one member file; the stem must equal the id.
pub fn parse_member(stem: &str, text: &str) -> Result<MemberDef, String> {
    let f: MemberFile = toml::from_str(text).map_err(|e| e.to_string())?;
    let m = &f.member;
    if !valid_name(&m.id) {
        return Err(format!("member.id {:?} does not match [a-z0-9][a-z0-9-]{{0,31}}", m.id));
    }
    if m.id != stem {
        return Err(format!("member.id {:?} differs from the file stem {stem:?}", m.id));
    }
    if !FAMILIES.contains(&m.family.as_str()) {
        return Err(format!("member.family {:?} is not one of {FAMILIES:?}", m.family));
    }
    if !["engine", "spark", "gemma4"].contains(&m.engine_kind.as_str()) {
        return Err(format!("member.engine_kind {:?} is not engine, spark or gemma4", m.engine_kind));
    }
    if !["tags", "none"].contains(&m.think.as_str()) {
        return Err(format!("member.think {:?} is not tags or none", m.think));
    }
    if m.hidden == 0 || m.layers == 0 || m.vocab == 0 {
        return Err("member.hidden, layers and vocab must be positive".into());
    }
    if m.soft_pad_id < -1 || m.soft_pad_id >= m.vocab as i64 {
        return Err(format!("member.soft_pad_id {} is outside -1 .. vocab", m.soft_pad_id));
    }
    if !(m.vram_gb.is_finite() && m.vram_gb > 0.0) {
        return Err("member.vram_gb must be positive".into());
    }
    if f.env.keys().any(|k| k.is_empty() || k.contains('=')) {
        return Err("[env] keys must be non-empty and hold no '='".into());
    }
    Ok(MemberDef { info: f.member, env: f.env })
}

fn d_share() -> String {
    "all".into()
}
fn d_tokens() -> u32 {
    FLOOR_TOKENS
}
fn d_rows() -> u32 {
    2048
}
fn d_wrap() -> String {
    "bare".into()
}
fn d_weight() -> f64 {
    1.0
}
fn d_true() -> bool {
    true
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PresetHead {
    pub name: String,
    #[serde(default)]
    pub description: String,
    pub speaker: String,
    pub channel: String,
    #[serde(default = "d_share")]
    pub share: String,
    #[serde(default = "d_tokens")]
    pub max_member_tokens: u32,
    #[serde(default = "d_rows")]
    pub max_soft_rows: u32,
    #[serde(default = "d_wrap")]
    pub prefix_wrap: String,
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PresetMember {
    pub id: String,
    #[serde(default = "d_weight")]
    pub weight: f64,
    #[serde(default = "d_true")]
    pub resident: bool,
    #[serde(default)]
    pub system: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hidden_layer: Option<u32>,
    #[serde(default)]
    pub bridge: String,
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Measured {
    pub arm_sha: String,
    pub date: String,
    pub commit: String,
    pub receipt: String,
    pub n: u32,
    pub verdict: String,
    #[serde(default)]
    pub correct: BTreeMap<String, u32>,
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PresetFile {
    pub fuse: PresetHead,
    #[serde(default)]
    pub member: Vec<PresetMember>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measured: Option<Measured>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Source {
    Shipped,
    User,
}

impl Source {
    fn word(self) -> &'static str {
        match self {
            Source::Shipped => "shipped",
            Source::User => "user",
        }
    }
}

#[derive(Debug, Clone)]
pub struct Preset {
    pub file: PresetFile,
    pub source: Source,
}

pub fn parse_preset(text: &str) -> Result<PresetFile, String> {
    toml::from_str(text).map_err(|e| e.to_string())
}

/// The first failing key and why (a 400 names the key).
pub fn validate_preset(p: &PresetFile, members: &BTreeMap<String, MemberDef>) -> Result<(), (String, String)> {
    let f = &p.fuse;
    let bad = |k: &str, w: String| Err((k.to_string(), w));
    if !valid_name(&f.name) {
        return bad("name", format!("{:?} does not match [a-z0-9][a-z0-9-]{{0,31}}", f.name));
    }
    let Some(speaker) = members.get(&f.speaker) else {
        return bad("speaker", format!("{:?} is not a known member", f.speaker));
    };
    if !["text", "latent", "both"].contains(&f.channel.as_str()) {
        return bad("channel", format!("{:?} is not text, latent or both", f.channel));
    }
    if !["all", "answer"].contains(&f.share.as_str()) {
        return bad("share", format!("{:?} is not all or answer", f.share));
    }
    if f.max_member_tokens < FLOOR_TOKENS {
        return bad("max_member_tokens", format!("{} is under the 16K floor ({FLOOR_TOKENS})", f.max_member_tokens));
    }
    if f.max_soft_rows == 0 || f.max_soft_rows > IMG_CAP {
        return bad("max_soft_rows", format!("{} is outside 1 .. {IMG_CAP}", f.max_soft_rows));
    }
    if f.prefix_wrap != "bare" {
        return bad("prefix_wrap", format!("{:?}: v1 knows only \"bare\"", f.prefix_wrap));
    }
    if p.member.is_empty() || p.member.len() > 3 {
        return bad("member", format!("{} members listed; 1 to 3 are allowed", p.member.len()));
    }
    let mut seen = std::collections::HashSet::new();
    for (i, m) in p.member.iter().enumerate() {
        let key = format!("member[{i}].id");
        let Some(def) = members.get(&m.id) else {
            return bad(&key, format!("{:?} is not a known member", m.id));
        };
        if m.id == f.speaker {
            return bad(&key, "the speaker is not listed under [[member]]".into());
        }
        if !seen.insert(m.id.clone()) {
            return bad(&key, format!("{:?} is listed twice", m.id));
        }
        if !(m.weight.is_finite() && m.weight >= 0.0) {
            return bad(&format!("member[{i}].weight"), "must be a finite number >= 0".into());
        }
        if let Some(l) = m.hidden_layer {
            if l >= def.info.layers {
                return bad(&format!("member[{i}].hidden_layer"), format!("{l} is not under the member's {} layers", def.info.layers));
            }
        }
    }
    if f.channel != "text" && speaker.info.soft_pad_id < 0 {
        return bad("speaker", format!("{:?} has soft_pad_id -1 and cannot read a soft prefix", f.speaker));
    }
    Ok(())
}

// ---- hashing ------------------------------------------------------------------------------------------------

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

pub fn sha256_hex(b: &[u8]) -> String {
    hex(&Sha256::digest(b))
}

type ShaCache = StdMutex<HashMap<PathBuf, (u64, SystemTime, String)>>;

/// sha256 of a whole file, cached by (size, mtime): a bridge is about 117 MB and listing presets asks for it.
pub fn file_sha256(path: &Path) -> Option<String> {
    static CACHE: OnceLock<ShaCache> = OnceLock::new();
    let cache = CACHE.get_or_init(Default::default);
    let md = std::fs::metadata(path).ok()?;
    let key = (md.len(), md.modified().ok()?);
    if let Some((s, m, h)) = cache.lock().ok()?.get(path) {
        if (*s, *m) == key {
            return Some(h.clone());
        }
    }
    let mut f = std::fs::File::open(path).ok()?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf).ok()?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    let out = hex(&h.finalize());
    cache.lock().ok()?.insert(path.to_path_buf(), (key.0, key.1, out.clone()));
    Some(out)
}

fn pack_sha(def: &MemberDef) -> Option<String> {
    let text = std::fs::read_to_string(def.pack_path().join("identity.json")).ok()?;
    serde_json::from_str::<Value>(&text).ok()?.get("pack_sha256")?.as_str().map(str::to_string)
}

fn canonical(v: &Value) -> Value {
    match v {
        Value::Object(m) => {
            let mut keys: Vec<&String> = m.keys().collect();
            keys.sort();
            Value::Object(keys.into_iter().map(|k| (k.clone(), canonical(&m[k]))).collect())
        }
        Value::Array(a) => Value::Array(a.iter().map(canonical).collect()),
        o => o.clone(),
    }
}

/// The resolved layer of a preset member: its own, else layers - 2.
fn layer_of(m: &PresetMember, def: &MemberDef) -> u32 {
    m.hidden_layer.unwrap_or(def.info.layers.saturating_sub(2))
}

/// Section 3.6: sha256 of the canonical JSON of the arm-defining fields plus each used member's pack
/// `identity.json` `pack_sha256` when the file exists. The speaker's and the members' packs are part of the arm.
pub fn arm_sha(p: &PresetFile, members: &BTreeMap<String, MemberDef>) -> String {
    let mut packs = Map::new();
    let mut ms = Vec::new();
    for m in &p.member {
        let Some(def) = members.get(&m.id) else { continue };
        let bridge_sha = if m.bridge.is_empty() { String::new() } else { file_sha256(&expand(&m.bridge)).unwrap_or_default() };
        ms.push(json!({"id": m.id, "weight": m.weight, "system": m.system, "hidden_layer": layer_of(m, def), "bridge_sha": bridge_sha}));
        if m.weight > 0.0 {
            if let Some(s) = pack_sha(def) {
                packs.insert(m.id.clone(), json!(s));
            }
        }
    }
    if let Some(s) = members.get(&p.fuse.speaker).and_then(pack_sha) {
        packs.insert(p.fuse.speaker.clone(), json!(s));
    }
    let f = &p.fuse;
    let v = json!({"speaker": f.speaker, "channel": f.channel, "share": f.share, "max_member_tokens": f.max_member_tokens,
                   "max_soft_rows": f.max_soft_rows, "prefix_wrap": f.prefix_wrap, "members": ms, "packs": packs});
    sha256_hex(canonical(&v).to_string().as_bytes())
}

/// `measured` only counts for a shipped file whose recorded arm_sha equals the recomputed one: a user preset cannot
/// inherit it, and the HTTP save never writes it.
pub fn badge(p: &Preset, members: &BTreeMap<String, MemberDef>) -> &'static str {
    match (&p.source, &p.file.measured) {
        (Source::Shipped, Some(m)) if m.arm_sha == arm_sha(&p.file, members) => "measured",
        _ => "unmeasured",
    }
}

fn preset_json(p: &Preset, members: &BTreeMap<String, MemberDef>) -> Value {
    let f = &p.file.fuse;
    let measured = if p.source == Source::Shipped { p.file.measured.as_ref().and_then(|m| serde_json::to_value(m).ok()) } else { None };
    json!({"name": f.name, "description": f.description, "speaker": f.speaker, "channel": f.channel, "share": f.share,
           "max_member_tokens": f.max_member_tokens, "max_soft_rows": f.max_soft_rows, "prefix_wrap": f.prefix_wrap,
           "members": p.file.member.iter().map(|m| json!({"id": m.id, "weight": m.weight, "resident": m.resident, "system": m.system,
                                                         "hidden_layer": m.hidden_layer, "bridge": m.bridge})).collect::<Vec<_>>(),
           "source": p.source.word(), "badge": badge(p, members), "measured": measured, "arm_sha": arm_sha(&p.file, members)})
}

// ---- VRAM read-back (section 3.2) ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub struct Card {
    pub total_mb: u64,
    pub used_mb: u64,
    pub gtt_used_mb: u64,
    /// PCI address (`0000:03:00.0`) as `drm-pdev` of an fdinfo entry spells it.
    pub pdev: String,
}

fn read_u64(p: &Path) -> Option<u64> {
    std::fs::read_to_string(p).ok()?.trim().parse().ok()
}

/// The card with the largest `mem_info_vram_total` under `drm` (`/sys/class/drm`).
pub fn read_card(drm: &Path) -> Option<Card> {
    let mut best: Option<Card> = None;
    for e in std::fs::read_dir(drm).ok()?.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        if !name.starts_with("card") || !name[4..].chars().all(|c| c.is_ascii_digit()) {
            continue;
        }
        let dev = e.path().join("device");
        let Some(total) = read_u64(&dev.join("mem_info_vram_total")) else { continue };
        if best.as_ref().is_some_and(|b| b.total_mb >= total / MIB) {
            continue;
        }
        let pdev = std::fs::canonicalize(&dev).ok().and_then(|p| p.file_name().map(|s| s.to_string_lossy().into_owned())).unwrap_or_default();
        best = Some(Card {
            total_mb: total / MIB,
            used_mb: read_u64(&dev.join("mem_info_vram_used")).unwrap_or(0) / MIB,
            gtt_used_mb: read_u64(&dev.join("mem_info_gtt_used")).unwrap_or(0) / MIB,
            pdev,
        });
    }
    best
}

/// One fdinfo file: (drm-client-id, drm-pdev, drm-memory-vram in KiB).
fn parse_fdinfo(text: &str) -> Option<(u64, String, u64)> {
    let (mut client, mut pdev, mut vram) = (None, None, None);
    for line in text.lines() {
        let Some((k, v)) = line.split_once(':') else { continue };
        let v = v.trim();
        match k.trim() {
            "drm-client-id" => client = v.parse().ok(),
            "drm-pdev" => pdev = Some(v.to_string()),
            "drm-memory-vram" => {
                let mut it = v.split_whitespace();
                let n: u64 = it.next()?.parse().ok()?;
                vram = Some(match it.next() {
                    Some("MiB") => n * 1024,
                    Some("GiB") => n * 1024 * 1024,
                    _ => n,
                });
            }
            _ => {}
        }
    }
    Some((client?, pdev?, vram?))
}

/// VRAM one process holds on `pdev`, in MiB: the sum of `drm-memory-vram` over the distinct `drm-client-id` entries
/// of `<proc>/<pid>/fdinfo/*` (several fds of one client repeat the same numbers).
pub fn proc_vram_mb(proc_root: &Path, pid: u32, pdev: &str) -> u64 {
    let mut clients: HashMap<u64, u64> = HashMap::new();
    let Ok(rd) = std::fs::read_dir(proc_root.join(pid.to_string()).join("fdinfo")) else { return 0 };
    for e in rd.flatten() {
        let Ok(t) = std::fs::read_to_string(e.path()) else { continue };
        if let Some((c, p, kib)) = parse_fdinfo(&t) {
            if p == pdev {
                clients.insert(c, kib);
            }
        }
    }
    clients.values().sum::<u64>() / 1024
}

/// Admission (3.2): start only if `need + 1024 <= free`; the error carries the need in MiB.
pub fn admit(free_mb: u64, vram_gb: f64, measured_gb: Option<f64>) -> Result<(), u64> {
    let need = (vram_gb.max(measured_gb.unwrap_or(0.0)) * 1024.0).ceil() as u64;
    if need + 1024 <= free_mb {
        Ok(())
    } else {
        Err(need)
    }
}

// ---- file formats (4.3, 5, 6.4) -----------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub struct Bhid {
    pub rows: u32,
    pub n_embd: u32,
    pub layer: u32,
    pub pos0: u32,
    pub n_prompt: u32,
    pub flags: u32,
    pub toks: Vec<i32>,
}

fn le32(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]])
}

/// Header and token ids of a `.bhid`; the file must be exactly `32 + 4n + 4nH` bytes.
pub fn read_bhid(path: &Path) -> Result<Bhid, String> {
    let mut f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let len = f.metadata().map_err(|e| e.to_string())?.len();
    let mut h = [0u8; 32];
    f.read_exact(&mut h).map_err(|e| format!("{}: header: {e}", path.display()))?;
    if &h[0..4] != b"BHID" || le32(&h, 4) != 1 {
        return Err(format!("{}: not a version 1 .bhid", path.display()));
    }
    let (rows, n_embd) = (le32(&h, 8), le32(&h, 12));
    let want = 32 + 4 * rows as u64 + 4 * rows as u64 * n_embd as u64;
    if len != want {
        return Err(format!("{}: size {len}, a {rows} x {n_embd} .bhid is {want}", path.display()));
    }
    let mut tb = vec![0u8; 4 * rows as usize];
    f.read_exact(&mut tb).map_err(|e| format!("{}: tokens: {e}", path.display()))?;
    let toks = tb.as_chunks::<4>().0.iter().map(|c| i32::from_le_bytes(*c)).collect();
    Ok(Bhid { rows, n_embd, layer: le32(&h, 16), pos0: le32(&h, 20), n_prompt: le32(&h, 24), flags: le32(&h, 28), toks })
}

/// Header of a `.bemb`: (n_tok, n_embd, n_pos); the file must be exactly `20 + 12n + 4nH` bytes.
pub fn read_bemb_header(path: &Path) -> Result<(u32, u32, u32), String> {
    let mut f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let len = f.metadata().map_err(|e| e.to_string())?.len();
    let mut h = [0u8; 20];
    f.read_exact(&mut h).map_err(|e| format!("{}: header: {e}", path.display()))?;
    if &h[0..4] != b"BEMB" || le32(&h, 4) != 1 {
        return Err(format!("{}: not a version 1 .bemb", path.display()));
    }
    let (n, hd, pos) = (le32(&h, 8), le32(&h, 12), le32(&h, 16));
    let want = 20 + 12 * n as u64 + 4 * n as u64 * hd as u64;
    if len != want {
        return Err(format!("{}: size {len}, a {n} x {hd} .bemb is {want}", path.display()));
    }
    Ok((n, hd, pos))
}

/// Text of `ids` through an incremental detokenizer and the cumulative end byte offset of each id in it (6.4):
/// offsets are consistent with the text by construction. A negative id (a soft row) adds nothing.
pub fn decode_offsets(text: &Text, ids: &[i64]) -> (String, Vec<usize>) {
    let mut d = Detok::new();
    let mut out = String::new();
    let mut offs = Vec::with_capacity(ids.len());
    for &i in ids {
        if i >= 0 {
            out.push_str(&d.push(text, i as u32));
        }
        offs.push(out.len());
    }
    (out, offs)
}

/// The spans file of 6.4: two text lines.
pub fn spans_text(m: &[usize], s: &[usize]) -> String {
    let join = |v: &[usize]| v.iter().map(usize::to_string).collect::<Vec<_>>().join(" ");
    format!("m {}\ns {}\n", join(m), join(s))
}

// ---- the speaker prompt (3.4 step 4) ------------------------------------------------------------------------

/// The user text with the notes block and the latent lines in front of it.
pub fn speaker_user_text(user: &str, notes: &[(String, String)], latent: &[(String, usize)], pad: &str) -> String {
    let mut out = String::new();
    if !notes.is_empty() {
        out.push_str(NOTES_HEADER);
        out.push_str("\n\n");
        for (name, text) in notes {
            out.push_str(&format!("<notes model=\"{name}\">\n{text}\n</notes>\n\n"));
        }
    }
    if !latent.is_empty() {
        for (name, n) in latent {
            out.push_str(&format!("<latent model=\"{name}\">{}</latent>\n", pad.repeat(*n)));
        }
        out.push('\n');
    }
    out.push_str(user);
    out
}

// ---- state --------------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq)]
enum Role {
    Speaker,
    Member,
}

impl Role {
    fn word(self) -> &'static str {
        match self {
            Role::Speaker => "speaker",
            Role::Member => "member",
        }
    }
}

/// One running engine with its tokenizer and what its ready line and the system said about it.
struct Live {
    def: MemberDef,
    role: Role,
    engine: Engine,
    text: Arc<Text>,
    hid: bool,
}

impl Live {
    fn alive(&self) -> bool {
        self.engine.alive()
    }
}

#[derive(Default)]
struct FState {
    loaded: Option<String>,
    hid: bool,
    engines: Vec<Arc<Live>>,
}

pub struct Fuse {
    shipped: PathBuf,
    user: PathBuf,
    run: PathBuf,
    xbridge: Option<PathBuf>,
    drm: PathBuf,
    procfs: PathBuf,
    /// The decode lock (D2): load, unload and a whole chat request hold it.
    lock: Arc<Mutex<()>>,
    state: RwLock<FState>,
    ids: AtomicU64,
    seq: AtomicU64,
    started: u64,
    measured_gb: StdMutex<HashMap<String, f64>>,
}

/// The KV dtype word of an engine: its ready line's, or "unreported" when the line has none (spark engines print no
/// `kv`; the "f32" the parser defaults to would be a guess, not a read-back).
fn kv_word(l: &Limits) -> String {
    if l.kv_reported { l.kv.clone() } else { "unreported".into() }
}

fn unix_s() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

impl Fuse {
    /// `dir` is the shipped directory (`profiles/fuse`); a broken member file is a startup error, not a silent skip.
    pub fn new(dir: &Path) -> Result<Fuse, String> {
        if !dir.is_dir() {
            return Err(format!("--fuse-dir {}: not a directory", dir.display()));
        }
        let env = |k: &str| std::env::var(k).ok().filter(|s| !s.is_empty());
        let f = Fuse {
            shipped: dir.to_path_buf(),
            user: expand(&env("BARO_FUSE_USER_DIR").unwrap_or_else(|| "~/.config/baro/fuse".into())),
            run: expand(&env("BARO_FUSE_RUN_DIR").unwrap_or_else(|| ".work/xfuse/run".into())),
            xbridge: env("BARO_XBRIDGE").map(PathBuf::from),
            drm: PathBuf::from("/sys/class/drm"),
            procfs: PathBuf::from("/proc"),
            lock: Arc::new(Mutex::new(())),
            state: RwLock::new(FState::default()),
            ids: AtomicU64::new(1),
            seq: AtomicU64::new(1),
            started: unix_s(),
            measured_gb: Default::default(),
        };
        let members = f.scan_members()?;
        let presets = f.scan_presets(&members).0;
        eprintln!("fuse: {} members, {} presets (shipped {}, user {}, run {})", members.len(), presets.len(), f.shipped.display(), f.user.display(), f.run.display());
        Ok(f)
    }

    pub fn scan_members(&self) -> Result<BTreeMap<String, MemberDef>, String> {
        let dir = self.shipped.join("members");
        let mut out = BTreeMap::new();
        let mut files: Vec<PathBuf> = match std::fs::read_dir(&dir) {
            Ok(rd) => rd.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "toml")).collect(),
            Err(e) => return Err(format!("{}: {e}", dir.display())),
        };
        files.sort();
        for p in files {
            let stem = p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
            let text = std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?;
            let def = parse_member(&stem, &text).map_err(|e| format!("{}: {e}", p.display()))?;
            out.insert(def.info.id.clone(), def);
        }
        Ok(out)
    }

    /// Valid presets, shipped first, and one line per file that was refused. Re-read from disk on every call.
    pub fn scan_presets(&self, members: &BTreeMap<String, MemberDef>) -> (Vec<Preset>, Vec<String>) {
        let mut out: Vec<Preset> = Vec::new();
        let mut refused = Vec::new();
        for (dir, source) in [(&self.shipped, Source::Shipped), (&self.user, Source::User)] {
            let Ok(rd) = std::fs::read_dir(dir) else { continue };
            let mut files: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| p.is_file() && p.extension().is_some_and(|x| x == "toml")).collect();
            files.sort();
            for p in files {
                let stem = p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
                let parsed = std::fs::read_to_string(&p).map_err(|e| e.to_string()).and_then(|t| parse_preset(&t));
                let file = match parsed {
                    Ok(f) => f,
                    Err(e) => {
                        refused.push(format!("{}: {e}", p.display()));
                        continue;
                    }
                };
                if file.fuse.name != stem {
                    refused.push(format!("{}: fuse.name {:?} differs from the file stem", p.display(), file.fuse.name));
                    continue;
                }
                if let Err((k, w)) = validate_preset(&file, members) {
                    refused.push(format!("{}: {k}: {w}", p.display()));
                    continue;
                }
                if out.iter().any(|q| q.file.fuse.name == file.fuse.name) {
                    refused.push(format!("{}: shadows the shipped preset {:?}; ignored", p.display(), file.fuse.name));
                    continue;
                }
                out.push(Preset { file, source });
            }
        }
        for r in &refused {
            eprintln!("fuse: preset refused: {r}");
        }
        (out, refused)
    }

    /// `/v1/models` entries: one per valid preset.
    pub fn model_entries(&self) -> Vec<Value> {
        let Ok(members) = self.scan_members() else { return vec![] };
        self.scan_presets(&members).0.iter().map(|p| json!({"id": format!("fuse:{}", p.file.fuse.name), "object": "model", "created": 0, "owned_by": "mojo-baro-fuse"})).collect()
    }

    fn card(&self) -> Option<Card> {
        read_card(&self.drm)
    }

    fn vram_of(&self, pid: Option<u32>, card: Option<&Card>) -> u64 {
        match (pid, card) {
            (Some(p), Some(c)) => proc_vram_mb(&self.procfs, p, &c.pdev),
            _ => 0,
        }
    }

    fn next_id(&self) -> u64 {
        self.ids.fetch_add(1, Ordering::SeqCst)
    }

    /// Stop every fuse engine and wait for the exit.
    pub async fn shutdown(&self) {
        let _g = self.lock.lock().await;
        self.stop_all().await;
    }

    async fn stop_all(&self) {
        let engines = {
            let mut st = self.state.write().await;
            st.loaded = None;
            st.hid = false;
            std::mem::take(&mut st.engines)
        };
        for e in engines {
            e.engine.shutdown().await;
        }
    }

    /// Start one engine: admission against free VRAM, the ready line, then the read-back refusals of 3.2.
    async fn start_engine(&self, def: &MemberDef, role: Role, hid: bool) -> Result<Arc<Live>, FErr> {
        if !def.available() {
            return Err(terr_x(409, "fuse_member_unavailable", format!("member {}: engine {} or pack {} is missing", def.info.id, def.info.engine, def.info.pack), json!({"member": def.info.id})));
        }
        let tok = if def.info.tokenizer.is_empty() { def.pack_path().join("tokenizer.json") } else { expand(&def.info.tokenizer) };
        let tmpl = (!def.info.chat_template_file.is_empty()).then(|| expand(&def.info.chat_template_file));
        let text = Text::load(&tok, tmpl.as_deref()).map_err(|e| terr(500, "fuse_tokenizer", format!("member {}: {e}", def.info.id)))?;
        let card0 = self.card();
        if let Some(c) = &card0 {
            let free = c.total_mb.saturating_sub(c.used_mb);
            let last = self.measured_gb.lock().ok().and_then(|m| m.get(&def.info.id).copied());
            if let Err(need) = admit(free, def.info.vram_gb, last) {
                return Err(terr_x(503, "fuse_vram_insufficient", format!("member {} needs {need} MiB plus 1024 free; {free} MiB are free", def.info.id), json!({"need_mb": need, "free_mb": free, "member": def.info.id})));
            }
        }
        let mut env: Vec<(String, String)> = def.env.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
        if hid {
            env.retain(|(k, _)| k != "BARO_HID");
            env.push(("BARO_HID".into(), "1".into()));
        }
        let engine = Engine::spawn(&def.engine_path(), &def.pack_path(), &env).await.map_err(|e| terr(502, "fuse_engine_start", format!("member {}: {e}", def.info.id)))?;
        if engine.limits.tmax < FLOOR_TMAX {
            let tmax = engine.limits.tmax;
            engine.shutdown().await;
            return Err(terr_x(409, "fuse_window_under_floor", format!("member {}: the engine's ready line reports tmax {tmax}, under {FLOOR_TMAX}", def.info.id), json!({"tmax": tmax, "member": def.info.id})));
        }
        let card1 = self.card();
        if let (Some(a), Some(b)) = (&card0, &card1) {
            if b.gtt_used_mb > a.gtt_used_mb + 256 {
                let grew = b.gtt_used_mb - a.gtt_used_mb;
                engine.shutdown().await;
                return Err(terr_x(503, "fuse_vram_gtt_spill", format!("member {}: GTT use grew by {grew} MiB during the load; a pack in GTT decodes about 10 times slower", def.info.id), json!({"gtt_grew_mb": grew, "member": def.info.id})));
            }
        }
        let vram = self.vram_of(engine.pid, card1.as_ref());
        if vram > 0 {
            if let Ok(mut m) = self.measured_gb.lock() {
                m.insert(def.info.id.clone(), vram as f64 / 1024.0);
            }
        }
        eprintln!("fuse: {} {} ready: tmax {} kv {} pid {:?} vram {vram} MiB", role.word(), def.info.id, engine.limits.tmax, kv_word(&engine.limits), engine.pid);
        Ok(Arc::new(Live { def: def.clone(), role, engine, text: Arc::new(text), hid }))
    }

    /// Load a preset (caller holds the decode lock): stop what the preset does not use, start the speaker, then
    /// each resident member.
    async fn load_locked(&self, name: &str) -> Result<Preset, FErr> {
        let members = self.scan_members().map_err(|e| terr(500, "fuse_config", e))?;
        let (presets, _) = self.scan_presets(&members);
        let preset = presets.into_iter().find(|p| p.file.fuse.name == name).ok_or_else(|| terr(404, "fuse_preset_not_found", format!("no valid preset {name:?}")))?;
        let f = &preset.file;
        let hid = f.fuse.channel != "text";
        if hid {
            for m in f.member.iter().filter(|m| m.weight > 0.0) {
                if m.bridge.is_empty() || !expand(&m.bridge).is_file() {
                    return Err(terr_x(409, "fuse_bridge_missing", format!("preset {name}: member {} has no readable bridge ({:?}) and channel is {}", m.id, m.bridge, f.fuse.channel), json!({"member": m.id})));
                }
            }
        }
        let mut plan: Vec<(String, Role)> = vec![(f.fuse.speaker.clone(), Role::Speaker)];
        for m in f.member.iter().filter(|m| m.weight > 0.0 && m.resident) {
            plan.push((m.id.clone(), Role::Member));
        }
        let (keep, drop): (Vec<Arc<Live>>, Vec<Arc<Live>>) = {
            let mut st = self.state.write().await;
            st.loaded = None;
            let all = std::mem::take(&mut st.engines);
            all.into_iter().partition(|l| l.alive() && (l.hid || !hid) && plan.iter().any(|(id, r)| *id == l.def.info.id && *r == l.role) && members.get(&l.def.info.id) == Some(&l.def))
        };
        for l in drop {
            l.engine.shutdown().await;
        }
        let mut live = keep;
        for (id, role) in &plan {
            if live.iter().any(|l| l.def.info.id == *id) {
                continue;
            }
            let Some(def) = members.get(id) else { continue };
            match self.start_engine(def, *role, hid).await {
                Ok(l) => live.push(l),
                Err(e) => {
                    let mut st = self.state.write().await;
                    st.engines = live;
                    return Err(e);
                }
            }
        }
        let mut st = self.state.write().await;
        st.engines = live;
        st.loaded = Some(name.to_string());
        st.hid = hid;
        Ok(preset)
    }

    async fn status(&self) -> Value {
        let st = self.state.read().await;
        let card = self.card();
        let engines: Vec<Value> = st
            .engines
            .iter()
            .map(|l| {
                let lim = &l.engine.limits;
                json!({"member": l.def.info.id, "role": l.role.word(), "state": l.engine.state().word(), "pid": l.engine.pid,
                       "tmax": lim.tmax, "kv": kv_word(lim), "vram_mb": self.vram_of(l.engine.pid, card.as_ref()),
                       "gtt_mb": card.as_ref().map(|c| c.gtt_used_mb)})
            })
            .collect();
        let vram = card.map(|c| json!({"total_mb": c.total_mb, "used_mb": c.used_mb, "gtt_used_mb": c.gtt_used_mb})).unwrap_or(Value::Null);
        json!({"loaded": st.loaded, "engines": engines, "vram": vram})
    }
}

// ---- HTTP routes --------------------------------------------------------------------------------------------

fn disabled() -> Response {
    terr(404, "fuse_disabled", "fusion is off: start baro-serve with --fuse-dir").into_response()
}

fn json_ok(v: Value) -> Response {
    (StatusCode::OK, Json(v)).into_response()
}

macro_rules! fuse_or_404 {
    ($app:expr) => {
        match $app.fuse.as_ref() {
            Some(f) => f,
            None => return disabled(),
        }
    };
}

pub async fn members(State(app): State<Shared>) -> Response {
    let f = fuse_or_404!(app);
    match f.scan_members() {
        Ok(m) => {
            let data: Vec<Value> = m
                .values()
                .map(|d| {
                    let mut v = serde_json::to_value(&d.info).unwrap_or(Value::Null);
                    v["available"] = json!(d.available());
                    v
                })
                .collect();
            json_ok(json!({"object": "list", "data": data}))
        }
        Err(e) => terr(500, "fuse_config", e).into_response(),
    }
}

pub async fn presets(State(app): State<Shared>) -> Response {
    let f = fuse_or_404!(app);
    let members = match f.scan_members() {
        Ok(m) => m,
        Err(e) => return terr(500, "fuse_config", e).into_response(),
    };
    let (list, _) = f.scan_presets(&members);
    let loaded = f.state.read().await.loaded.clone();
    json_ok(json!({"object": "list", "data": list.iter().map(|p| preset_json(p, &members)).collect::<Vec<_>>(), "loaded": loaded}))
}

const BODY_KEYS: [&str; 13] = ["name", "description", "speaker", "channel", "share", "max_member_tokens", "max_soft_rows", "prefix_wrap", "members", "measured", "source", "badge", "arm_sha"];

/// A preset body as the GUI sends it back: the output-only keys (`source`, `badge`, `arm_sha`, a null `measured`)
/// are accepted and ignored; a non-null `measured` is refused, any other unknown key is a 400.
fn preset_from_body(name: &str, body: &Value) -> Result<PresetFile, FErr> {
    let Some(o) = body.as_object() else { return Err(invalid("body", "must be a JSON object")) };
    if o.get("measured").is_some_and(|m| !m.is_null()) {
        return Err(terr_x(400, "fuse_measured_not_writable", "measured is written only by the X5 gate", json!({"key": "measured"})));
    }
    if let Some(k) = o.keys().find(|k| !BODY_KEYS.contains(&k.as_str())) {
        return Err(invalid(k, "unknown key"));
    }
    if let Some(n) = o.get("name") {
        if n.as_str() != Some(name) {
            return Err(invalid("name", format!("{n} differs from the URL name {name:?}")));
        }
    }
    let mut head = Map::new();
    head.insert("name".into(), json!(name));
    for k in ["description", "speaker", "channel", "share", "max_member_tokens", "max_soft_rows", "prefix_wrap"] {
        if let Some(v) = o.get(k) {
            head.insert(k.into(), v.clone());
        }
    }
    let fuse: PresetHead = serde_json::from_value(Value::Object(head)).map_err(|e| invalid("fuse", e))?;
    let member: Vec<PresetMember> = match o.get("members") {
        Some(m) => serde_json::from_value(m.clone()).map_err(|e| invalid("members", e))?,
        None => Vec::new(),
    };
    Ok(PresetFile { fuse, member, measured: None })
}

pub async fn put_preset(State(app): State<Shared>, AxPath(name): AxPath<String>, body: Bytes) -> Response {
    let f = fuse_or_404!(app);
    match put_preset_inner(f, &name, &body) {
        Ok(v) => json_ok(v),
        Err(e) => e.into_response(),
    }
}

fn put_preset_inner(f: &Fuse, name: &str, body: &[u8]) -> Result<Value, FErr> {
    if !valid_name(name) {
        return Err(invalid("name", format!("{name:?} does not match [a-z0-9][a-z0-9-]{{0,31}}")));
    }
    let v: Value = serde_json::from_slice(body).map_err(|e| invalid("body", e))?;
    let pf = preset_from_body(name, &v)?;
    let members = f.scan_members().map_err(|e| terr(500, "fuse_config", e))?;
    validate_preset(&pf, &members).map_err(|(k, w)| invalid(&k, w))?;
    if f.shipped.join(format!("{name}.toml")).exists() {
        return Err(terr(409, "fuse_preset_readonly", format!("{name:?} is a shipped preset; save it under another name")));
    }
    let text = toml::to_string(&pf).map_err(|e| terr(500, "fuse_config", e.to_string()))?;
    std::fs::create_dir_all(&f.user).map_err(|e| terr(500, "fuse_config", format!("{}: {e}", f.user.display())))?;
    let tmp = f.user.join(format!("{name}.toml.tmp"));
    std::fs::write(&tmp, text).map_err(|e| terr(500, "fuse_config", format!("{}: {e}", tmp.display())))?;
    std::fs::rename(&tmp, f.user.join(format!("{name}.toml"))).map_err(|e| terr(500, "fuse_config", e.to_string()))?;
    Ok(preset_json(&Preset { file: pf, source: Source::User }, &members))
}

pub async fn delete_preset(State(app): State<Shared>, AxPath(name): AxPath<String>) -> Response {
    let f = fuse_or_404!(app);
    if !valid_name(&name) {
        return invalid("name", format!("{name:?} does not match [a-z0-9][a-z0-9-]{{0,31}}")).into_response();
    }
    if f.shipped.join(format!("{name}.toml")).exists() {
        return terr(409, "fuse_preset_readonly", format!("{name:?} is a shipped preset")).into_response();
    }
    match std::fs::remove_file(f.user.join(format!("{name}.toml"))) {
        Ok(()) => json_ok(json!({"deleted": true})),
        Err(_) => terr(404, "fuse_preset_not_found", format!("no user preset {name:?}")).into_response(),
    }
}

pub async fn load(State(app): State<Shared>, body: Bytes) -> Response {
    let f = fuse_or_404!(app);
    let v: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return invalid("body", e).into_response(),
    };
    if let Some(k) = v.as_object().and_then(|o| o.keys().find(|k| *k != "preset")) {
        return invalid(k, "unknown key").into_response();
    }
    let Some(name) = v.get("preset").and_then(Value::as_str) else { return invalid("preset", "needs a preset name").into_response() };
    let _g = f.lock.lock().await;
    match f.load_locked(name).await {
        Ok(_) => json_ok(f.status().await),
        Err(e) => e.into_response(),
    }
}

pub async fn unload(State(app): State<Shared>) -> Response {
    let f = fuse_or_404!(app);
    let _g = f.lock.lock().await;
    f.stop_all().await;
    json_ok(f.status().await)
}

pub async fn status(State(app): State<Shared>) -> Response {
    let f = fuse_or_404!(app);
    json_ok(f.status().await)
}

// ---- chat (3.4, 3.5) ----------------------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(untagged)]
enum StopIn {
    One(String),
    Many(Vec<String>),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MsgIn {
    role: String,
    #[serde(default)]
    content: Value,
}

#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct FuseExt {
    #[serde(default)]
    arm: Option<String>,
    #[serde(default)]
    embeds_override: BTreeMap<String, String>,
    #[serde(default)]
    keep: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ChatBody {
    model: String,
    messages: Vec<MsgIn>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    max_tokens: Option<u32>,
    #[serde(default)]
    max_completion_tokens: Option<u32>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<i32>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stop: Option<StopIn>,
    #[serde(default)]
    fuse: Option<FuseExt>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Arm {
    SpeakerAlone,
    Text,
    Latent,
    Both,
}

impl Arm {
    fn word(self) -> &'static str {
        match self {
            Arm::SpeakerAlone => "speaker_alone",
            Arm::Text => "text",
            Arm::Latent => "latent",
            Arm::Both => "both",
        }
    }
    fn text(self) -> bool {
        matches!(self, Arm::Text | Arm::Both)
    }
    fn latent(self) -> bool {
        matches!(self, Arm::Latent | Arm::Both)
    }
}

/// Where chat chunks go: an SSE channel, or nowhere (non-streaming).
struct Sink {
    tx: Option<mpsc::UnboundedSender<Value>>,
}

impl Sink {
    fn send(&self, v: Value) -> bool {
        match &self.tx {
            Some(t) => t.send(v).is_ok(),
            None => true,
        }
    }
    async fn closed(&self) {
        match &self.tx {
            Some(t) => t.closed().await,
            None => std::future::pending::<()>().await,
        }
    }
}

/// Run files of one request; deleted on drop unless `keep`.
struct RunFiles {
    paths: Vec<PathBuf>,
    keep: bool,
}

impl Drop for RunFiles {
    fn drop(&mut self) {
        if !self.keep {
            for p in &self.paths {
                let _ = std::fs::remove_file(p);
            }
        }
    }
}

#[derive(Default)]
struct MemberOut {
    id: String,
    name: String,
    prompt_tokens: usize,
    n: u32,
    tokens: usize,
    tok_s: f64,
    tmax: u32,
    kv: String,
    vram_mb: u64,
    text: String,
    think: String,
    answer: String,
    hid_rows: u32,
    soft_rows: u32,
    truncated: bool,
    layer: u32,
    bridge: String,
    bridge_sha: String,
    bhid: Option<PathBuf>,
    spans: Option<PathBuf>,
    bemb: Option<PathBuf>,
    /// The `.bemb` the speaker reads (the bridge output, or the override) and its row count.
    soft: Option<(PathBuf, u32)>,
}

struct Ctx<'a> {
    cid: String,
    model: String,
    created: u64,
    sink: &'a Sink,
}

impl Ctx<'_> {
    fn chunk(&self, extra: Value) -> Value {
        let mut v = json!({"id": self.cid, "object": "chat.completion.chunk", "created": self.created, "model": self.model, "choices": []});
        for (k, x) in extra.as_object().cloned().unwrap_or_default() {
            v[k] = x;
        }
        v
    }
    fn member_chunk(&self, member: &str, phase: &str, delta: Option<&str>) -> bool {
        let mut f = json!({"member": member, "phase": phase});
        if let Some(d) = delta {
            f["delta"] = json!(d);
        }
        self.sink.send(self.chunk(json!({"fuse": f})))
    }
}

fn plain_text(v: &Value) -> Result<String, FErr> {
    crate::content_text(v).map_err(FErr::Api)
}

fn stop_vecs(text: &Text, user: Option<StopIn>) -> Vec<Vec<u32>> {
    let mut stop: Vec<Vec<u32>> = text.stop_ids.iter().map(|&i| vec![i]).collect();
    let list = match user {
        Some(StopIn::One(s)) => vec![s],
        Some(StopIn::Many(v)) => v,
        None => vec![],
    };
    for s in list {
        if let Ok(ids) = text.encode(&s, false) {
            if !ids.is_empty() {
                stop.push(ids);
            }
        }
    }
    stop
}

pub async fn chat(app: Shared, body: Value) -> Response {
    let Some(f) = app.fuse.as_ref() else { return disabled() };
    match chat_inner(&app, f, body).await {
        Ok(r) => r,
        Err(e) => e.into_response(),
    }
}

async fn chat_inner(app: &Shared, f: &Fuse, body: Value) -> Result<Response, FErr> {
    let req: ChatBody = serde_json::from_value(body).map_err(|e| terr(400, "invalid_request_error", e.to_string()))?;
    let Some(name) = req.model.strip_prefix("fuse:").map(str::to_string) else { return Err(invalid("model", "must start with fuse:")) };
    if req.messages.is_empty() {
        return Err(invalid("messages", "is empty"));
    }
    let ext = req.fuse.as_ref();
    let arm_word = ext.and_then(|e| e.arm.as_deref()).unwrap_or("preset").to_string();
    if !["preset", "speaker_alone", "text", "latent", "both"].contains(&arm_word.as_str()) {
        return Err(invalid("fuse.arm", format!("{arm_word:?} is not preset, speaker_alone, text, latent or both")));
    }
    for (m, p) in ext.map(|e| &e.embeds_override).into_iter().flatten() {
        if !Path::new(p).is_absolute() || !Path::new(p).is_file() {
            return Err(invalid("fuse.embeds_override", format!("{m}: {p:?} is not an absolute path of a file")));
        }
    }
    let guard = f.lock.clone().lock_owned().await;
    let preset = {
        let loaded = f.state.read().await.loaded.clone();
        let healthy = loaded.as_deref() == Some(name.as_str()) && f.state.read().await.engines.iter().all(|l| l.alive());
        if healthy {
            let members = f.scan_members().map_err(|e| terr(500, "fuse_config", e))?;
            f.scan_presets(&members).0.into_iter().find(|p| p.file.fuse.name == name).ok_or_else(|| terr(404, "fuse_preset_not_found", format!("no valid preset {name:?}")))?
        } else {
            f.load_locked(&name).await?
        }
    };
    let arm = match arm_word.as_str() {
        "speaker_alone" => Arm::SpeakerAlone,
        "text" => Arm::Text,
        "latent" => Arm::Latent,
        "both" => Arm::Both,
        _ => match preset.file.fuse.channel.as_str() {
            "latent" => Arm::Latent,
            "both" => Arm::Both,
            _ => Arm::Text,
        },
    };
    if arm.latent() {
        let st = f.state.read().await;
        if !st.hid {
            return Err(terr(409, "fuse_hid_not_loaded", "arm latent or both needs a preset loaded with channel latent or both (engines started with BARO_HID=1)"));
        }
    }
    let ctx_model = req.model.clone();
    let stream = req.stream;
    let created = unix_s();
    let cid = format!("chatcmpl-{}", f.seq.fetch_add(1, Ordering::SeqCst));
    if stream {
        let (tx, rx) = mpsc::unbounded_channel::<Value>();
        let app = app.clone();
        tokio::spawn(async move {
            let _guard = guard;
            let Some(f) = app.fuse.as_ref() else { return };
            let sink = Sink { tx: Some(tx.clone()) };
            let ctx = Ctx { cid, model: ctx_model, created, sink: &sink };
            match run_chat(f, &ctx, &preset, arm, req).await {
                Ok(final_chunk) => {
                    let _ = sink.send(final_chunk);
                }
                Err(FErr::Gone) => {}
                Err(e) => {
                    let body = axum::body::to_bytes(e.into_response().into_body(), 1 << 16).await.unwrap_or_default();
                    let v = serde_json::from_slice::<Value>(&body).unwrap_or_else(|_| json!({"error": {"message": "request refused", "type": "invalid_request_error"}}));
                    let _ = sink.send(v);
                }
            }
        });
        let events = tokio_stream::wrappers::UnboundedReceiverStream::new(rx)
            .map(|v| Ok::<_, Infallible>(SseEvent::default().data(v.to_string())))
            .chain(tokio_stream::once(Ok(SseEvent::default().data("[DONE]"))));
        return Ok(Sse::new(events).keep_alive(KeepAlive::default()).into_response());
    }
    let sink = Sink { tx: None };
    let ctx = Ctx { cid, model: ctx_model, created, sink: &sink };
    let out = run_chat(f, &ctx, &preset, arm, req).await;
    drop(guard);
    Ok(json_ok(out?))
}

fn prompt_messages(msgs: &[MsgIn], system: &str) -> Result<Vec<ChatMessage>, FErr> {
    let mut out = Vec::with_capacity(msgs.len() + 1);
    if !system.is_empty() {
        out.push(ChatMessage { role: "system".into(), content: system.to_string(), tool_calls: None });
    }
    for m in msgs {
        out.push(ChatMessage { role: m.role.clone(), content: plain_text(&m.content)?, tool_calls: None });
    }
    Ok(out)
}

/// The engine that serves `id`: the loaded one, or a started one for a non-resident member.
async fn live_of(f: &Fuse, id: &str) -> Option<Arc<Live>> {
    f.state.read().await.engines.iter().find(|l| l.def.info.id == id && l.alive()).cloned()
}

fn xbridge_path(f: &Fuse) -> Result<PathBuf, FErr> {
    match &f.xbridge {
        Some(p) if p.is_file() => Ok(p.clone()),
        _ => Err(terr(503, "fuse_xbridge_missing", "latent channels need BARO_XBRIDGE set to the xbridge binary")),
    }
}

async fn run_chat(f: &Fuse, ctx: &Ctx<'_>, preset: &Preset, arm: Arm, req: ChatBody) -> Result<Value, FErr> {
    let members_defs = f.scan_members().map_err(|e| terr(500, "fuse_config", e))?;
    let pf = &preset.file;
    let speaker = live_of(f, &pf.fuse.speaker).await.ok_or_else(|| terr(502, "fuse_engine_dead", format!("speaker {} is not running", pf.fuse.speaker)))?;
    let ext = req.fuse.unwrap_or_default();
    let overrides = ext.embeds_override;
    let mut order: Vec<&PresetMember> = pf.member.iter().filter(|m| m.weight > 0.0).collect();
    order.sort_by(|a, b| b.weight.partial_cmp(&a.weight).unwrap_or(std::cmp::Ordering::Equal));
    if arm == Arm::SpeakerAlone {
        order.clear();
    }
    for k in overrides.keys() {
        if !order.iter().any(|m| m.id == *k) {
            return Err(invalid("fuse.embeds_override", format!("{k:?} is not a member of this run")));
        }
    }
    if arm.latent() {
        for m in &order {
            if m.bridge.is_empty() && !overrides.contains_key(&m.id) {
                return Err(terr_x(409, "fuse_bridge_missing", format!("member {} has no bridge for arm {}", m.id, arm.word()), json!({"member": m.id})));
            }
        }
        if order.iter().any(|m| !overrides.contains_key(&m.id)) {
            xbridge_path(f)?;
        }
    }
    std::fs::create_dir_all(&f.run).map_err(|e| terr(500, "fuse_run_dir", format!("{}: {e}", f.run.display())))?;
    let run_stem = format!("{}-{}", f.started, ctx.cid.trim_start_matches("chatcmpl-"));
    let mut files = RunFiles { paths: Vec::new(), keep: ext.keep };
    let mut outs: Vec<MemberOut> = Vec::new();
    for m in &order {
        let def = members_defs.get(&m.id).ok_or_else(|| terr(500, "fuse_config", format!("member {} vanished", m.id)))?;
        let (live, started_here) = match live_of(f, &m.id).await {
            Some(l) => (l, false),
            None => (f.start_engine(def, Role::Member, arm.latent()).await?, true),
        };
        let r = run_member(f, ctx, &live, m, pf, arm, &req.messages, &run_stem, &mut files, &overrides, &speaker).await;
        if started_here {
            live.engine.shutdown().await;
        }
        outs.push(r?);
    }
    let out = run_speaker(f, ctx, &speaker, preset, arm, &req.messages, &outs, req.max_tokens, req.max_completion_tokens, req.temperature, req.top_p, req.top_k, req.min_p, req.seed, req.stop, req.stream, &members_defs).await;
    if files.keep {
        if let Ok(mut v) = out {
            let list = v["fuse"]["members"].as_array_mut();
            if let Some(list) = list {
                for (o, e) in outs.iter().zip(list.iter_mut()) {
                    let mut fm = Map::new();
                    for (k, p) in [("bhid", &o.bhid), ("spans", &o.spans), ("bemb", &o.bemb)] {
                        if let Some(p) = p {
                            fm.insert(k.into(), json!(p.display().to_string()));
                        }
                    }
                    e["files"] = Value::Object(fm);
                }
            }
            return Ok(v);
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
async fn run_member(
    f: &Fuse, ctx: &Ctx<'_>, live: &Arc<Live>, m: &PresetMember, pf: &PresetFile, arm: Arm, msgs: &[MsgIn], run_stem: &str,
    files: &mut RunFiles, overrides: &BTreeMap<String, String>, speaker: &Arc<Live>,
) -> Result<MemberOut, FErr> {
    let info = &live.def.info;
    let text = &live.text;
    let mut o = MemberOut { id: info.id.clone(), name: info.name.clone(), layer: layer_of(m, &live.def), ..Default::default() };
    let pm = prompt_messages(msgs, &m.system)?;
    let rendered = text.apply_chat_template(&pm, None, None).map_err(|e| terr(500, "fuse_template", format!("member {}: {e}", info.id)))?;
    let prompt = text.encode(&rendered, true).map_err(|e| invalid("messages", e))?;
    let tmax = live.engine.limits.tmax;
    if prompt.len() as u64 + 1 > tmax as u64 {
        return Err(FErr::Api(ApiError::exceed_context(prompt.len() as u64, tmax as u64)));
    }
    let n = pf.fuse.max_member_tokens.min(tmax - prompt.len() as u32);
    o.prompt_tokens = prompt.len();
    o.n = n;
    o.tmax = tmax;
    o.kv = kv_word(&live.engine.limits);
    ctx.member_chunk(&info.id, "start", None);
    let hid_file = arm.latent().then(|| f.run.join(format!("{run_stem}-{}.bhid", info.id)));
    let mut req = Request {
        id: f.next_id(),
        prompt: prompt.clone(),
        n,
        spec: false,
        stop: text.stop_ids.iter().map(|&i| vec![i]).collect(),
        ..Default::default()
    };
    if let Some(p) = &hid_file {
        files.paths.push(p.clone());
        req.hidden_layer = Some(o.layer);
        req.hidden_file = Some(p.display().to_string());
        req.hidden_from = Some(prompt.len() as u32);
    }
    let id = req.id;
    let mut rx = live.engine.submit_req(id, req).map_err(|e| terr(503, "fuse_engine_busy", format!("member {}: {e}", info.id)))?;
    let mut acc = Acc::new();
    let mut split = (info.think == "tags").then(|| ThinkSplit::new(rendered.trim_end().ends_with("<think>")));
    let mut hid: Option<(u32, u32, String)> = None;
    let stats = loop {
        let ev = tokio::select! {
            ev = rx.recv() => ev,
            _ = ctx.sink.closed() => {
                live.engine.cancel(id).await;
                return Err(FErr::Gone);
            }
        };
        match ev {
            Some(Event::Tok { tok, .. }) => {
                if let Some(d) = acc.take(Some(text), tok) {
                    let (r, c) = match split.as_mut() {
                        Some(s) => s.push(&d),
                        None => (String::new(), d),
                    };
                    emit_member(ctx, &mut o, &r, &c);
                }
            }
            Some(Event::Hid { rows, layer, file }) => hid = Some((rows, layer, file)),
            Some(Event::Done(s)) => break s,
            Some(Event::Error(e)) => return Err(terr(502, "fuse_member_failed", format!("member {}: engine: {e}", info.id))),
            Some(_) => {}
            None => return Err(terr(502, "fuse_member_failed", format!("member {}: engine stream ended without a terminal event", info.id))),
        }
    };
    if let Some(s) = split.as_mut() {
        let (r, c) = s.finish();
        emit_member(ctx, &mut o, &r, &c);
    }
    if let Some(fail) = stats.fail.filter(|&x| x > 0) {
        return Err(terr(502, "fuse_member_invalid_tokens", format!("member {}: the run produced invalid tokens (fail word {fail})", info.id)));
    }
    o.tokens = stats.n as usize;
    o.tok_s = stats.tok_s;
    let card = f.card();
    o.vram_mb = f.vram_of(live.engine.pid, card.as_ref());
    o.text = if o.think.is_empty() { o.answer.clone() } else { format!("{}\n\n{}", o.think.trim(), o.answer) };
    if !arm.latent() {
        ctx.member_chunk(&info.id, "done", None);
        return Ok(o);
    }
    let (rows, layer, file) = hid.ok_or_else(|| terr(502, "fuse_hid_missing", format!("member {}: the engine ended the request with no hid line (it ignored hidden_layer, or is an engine built before xfuse)", info.id)))?;
    let want = hid_file.clone().unwrap_or_default();
    if Path::new(&file) != want || layer != o.layer {
        return Err(terr(502, "fuse_hid_mismatch", format!("member {}: hid line names {file} layer {layer}, asked {} layer {}", info.id, want.display(), o.layer)));
    }
    let bhid = read_bhid(&want).map_err(|e| terr(502, "fuse_hid_missing", format!("member {}: {e}", info.id)))?;
    if bhid.rows != rows || bhid.rows == 0 || bhid.layer != o.layer || bhid.n_embd != info.hidden {
        return Err(terr(502, "fuse_hid_mismatch", format!("member {}: .bhid holds {} rows layer {} H {}; the hid line said {rows} rows, the member file says H {}", info.id, bhid.rows, bhid.layer, bhid.n_embd, info.hidden)));
    }
    o.hid_rows = bhid.rows;
    o.bhid = Some(want.clone());
    let spans = f.run.join(format!("{run_stem}-{}.spans", info.id));
    let bemb = f.run.join(format!("{run_stem}-{}.bemb", info.id));
    files.paths.push(spans.clone());
    files.paths.push(bemb.clone());
    ctx.member_chunk(&info.id, "bridge", None);
    let ids: Vec<i64> = bhid.toks.iter().map(|&t| t as i64).collect();
    let (t_rows, mo) = decode_offsets(text, &ids);
    let sids: Vec<i64> = speaker.text.encode(&t_rows, false).map_err(|e| terr(500, "fuse_align", e))?.into_iter().map(i64::from).collect();
    let (_, so) = decode_offsets(&speaker.text, &sids);
    if so.is_empty() {
        return Err(terr(502, "fuse_hid_missing", format!("member {}: the dumped rows decode to no text", info.id)));
    }
    std::fs::write(&spans, spans_text(&mo, &so)).map_err(|e| terr(500, "fuse_run_dir", format!("{}: {e}", spans.display())))?;
    o.spans = Some(spans.clone());
    let n_out = so.len() as u32;
    if let Some(over) = overrides.get(&info.id) {
        let (n_tok, hd, _) = read_bemb_header(Path::new(over)).map_err(|e| invalid("fuse.embeds_override", e))?;
        if hd != speaker.def.info.hidden {
            return Err(invalid("fuse.embeds_override", format!("{over}: n_embd {hd}, the speaker's H is {}", speaker.def.info.hidden)));
        }
        o.soft_rows = n_tok;
        o.soft = Some((PathBuf::from(over), n_tok));
        o.bemb = Some(PathBuf::from(over));
    } else {
        let xbr = expand(&m.bridge);
        let bridge_sha = file_sha256(&xbr).ok_or_else(|| terr_x(409, "fuse_bridge_missing", format!("member {}: cannot read bridge {}", info.id, xbr.display()), json!({"member": info.id})))?;
        let tool = xbridge_path(f)?;
        let out = tokio::process::Command::new(&tool)
            .arg("apply")
            .arg(&xbr)
            .arg(&want)
            .arg(&spans)
            .arg(&bemb)
            .arg(format!("max_rows={}", pf.fuse.max_soft_rows))
            .output()
            .await
            .map_err(|e| terr(503, "fuse_xbridge_missing", format!("{}: {e}", tool.display())))?;
        if !out.status.success() {
            let err = String::from_utf8_lossy(&out.stderr);
            let line = err.lines().rev().find(|l| !l.trim().is_empty()).unwrap_or("no output");
            return Err(terr(502, "fuse_bridge_failed", format!("member {}: xbridge apply failed ({}): {line}", info.id, out.status)));
        }
        let stdout = String::from_utf8_lossy(&out.stdout);
        let j: Value = stdout.lines().rev().find(|l| l.trim_start().starts_with('{')).and_then(|l| serde_json::from_str(l).ok()).ok_or_else(|| terr(502, "fuse_bridge_failed", format!("member {}: xbridge apply printed no JSON line", info.id)))?;
        let reported = j.get("bridge_sha").and_then(Value::as_str).unwrap_or("");
        if reported != bridge_sha {
            return Err(terr(502, "fuse_bridge_failed", format!("member {}: xbridge reports bridge_sha {reported:?}, the file hashes to {bridge_sha}", info.id)));
        }
        let (n_tok, hd, _) = read_bemb_header(&bemb).map_err(|e| terr(502, "fuse_bridge_failed", format!("member {}: {e}", info.id)))?;
        if hd != speaker.def.info.hidden || j.get("rows").and_then(Value::as_u64) != Some(n_tok as u64) {
            return Err(terr(502, "fuse_bridge_failed", format!("member {}: .bemb holds {n_tok} rows of {hd}; xbridge said {:?}, the speaker's H is {}", info.id, j.get("rows"), speaker.def.info.hidden)));
        }
        o.soft_rows = n_tok;
        o.soft = Some((bemb.clone(), n_tok));
        o.bemb = Some(bemb);
        o.bridge = xbr.display().to_string();
        o.bridge_sha = bridge_sha;
    }
    o.truncated = n_out > o.soft_rows;
    ctx.member_chunk(&info.id, "done", None);
    Ok(o)
}

fn emit_member(ctx: &Ctx<'_>, o: &mut MemberOut, think: &str, answer: &str) {
    if !think.is_empty() {
        o.think.push_str(think);
        ctx.member_chunk(&o.id, "think", Some(think));
    }
    if !answer.is_empty() {
        o.answer.push_str(answer);
        ctx.member_chunk(&o.id, "answer", Some(answer));
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_speaker(
    f: &Fuse, ctx: &Ctx<'_>, speaker: &Arc<Live>, preset: &Preset, arm: Arm, msgs: &[MsgIn], outs: &[MemberOut],
    max_tokens: Option<u32>, max_completion: Option<u32>, temperature: Option<f32>, top_p: Option<f32>, top_k: Option<i32>,
    min_p: Option<f32>, seed: Option<u64>, stop: Option<StopIn>, stream: bool, members: &BTreeMap<String, MemberDef>,
) -> Result<Value, FErr> {
    let pf = &preset.file;
    let text = &speaker.text;
    let info = &speaker.def.info;
    let mut pm = prompt_messages(msgs, "")?;
    let last_user = pm.iter().rposition(|m| m.role == "user").ok_or_else(|| invalid("messages", "needs a user message"))?;
    let notes: Vec<(String, String)> = if arm.text() {
        outs.iter().map(|o| (o.name.clone(), if pf.fuse.share == "answer" { o.answer.clone() } else { o.text.clone() })).collect()
    } else {
        vec![]
    };
    let soft: Vec<&MemberOut> = if arm.latent() { outs.iter().filter(|o| o.soft.is_some()).collect() } else { vec![] };
    let pad_id = info.soft_pad_id;
    let pad = if arm.latent() {
        if pad_id < 0 {
            return Err(terr(409, "fuse_bridge_missing", format!("speaker {} has soft_pad_id -1", info.id)));
        }
        text.decode(&[pad_id as u32]).map_err(|e| terr(500, "fuse_align", e))?
    } else {
        String::new()
    };
    let latent: Vec<(String, usize)> = soft.iter().map(|o| (o.name.clone(), o.soft.as_ref().map(|s| s.1 as usize).unwrap_or(0))).collect();
    pm[last_user].content = speaker_user_text(&pm[last_user].content, &notes, &latent, &pad);
    let rendered = text.apply_chat_template(&pm, None, None).map_err(|e| terr(500, "fuse_template", format!("speaker {}: {e}", info.id)))?;
    let prompt = text.encode(&rendered, true).map_err(|e| invalid("messages", e))?;
    let want_pad: usize = latent.iter().map(|l| l.1).sum();
    if arm.latent() {
        let got = prompt.iter().filter(|&&t| t as i64 == pad_id).count();
        if got != want_pad {
            return Err(terr(500, "fuse_soft_pad_mismatch", format!("the encoded speaker prompt holds {got} soft pad ids, the bridge rows total {want_pad}")));
        }
    }
    let tmax = speaker.engine.limits.tmax;
    let n_prompt = prompt.len();
    let room = (tmax as usize).saturating_sub(n_prompt) as u32;
    if room == 0 {
        return Err(FErr::Api(ApiError::exceed_context(n_prompt as u64, tmax as u64)));
    }
    let asked = max_completion.or(max_tokens);
    if asked == Some(0) {
        return Err(invalid("max_tokens", "must be >= 1"));
    }
    // The notes share the window with the answer: a cap that does not fit next to them is cut to the room left and
    // the fuse block says so (max_tokens_asked, max_tokens), never silently.
    let n = asked.map_or(room, |a| a.min(room));
    let embeds: Vec<String> = soft.iter().filter_map(|o| o.soft.as_ref().map(|s| s.0.display().to_string())).collect();
    let spec = embeds.is_empty() && speaker.engine.limits.spec_k > 0;
    let sample: SampleParams = crate::SamplerFields { temperature, top_p, top_k, min_p, seed, ..Default::default() }.to_sample_params(None);
    let mut req = Request { id: f.next_id(), prompt, n, spec, stop: stop_vecs(text, stop), sample, embeds, ..Default::default() };
    if !req.embeds.is_empty() && info.engine_kind != "engine" {
        req.embeds_pad = Some(pad_id as u32);
    }
    let id = req.id;
    let mut rx = speaker.engine.submit_req(id, req).map_err(|e| terr(503, "fuse_engine_busy", format!("speaker {}: {e}", info.id)))?;
    let mut acc = Acc::new();
    let mut think = ThinkSplit::new(rendered.trim_end().ends_with("<think>"));
    let (mut content, mut reasoning) = (String::new(), String::new());
    let mut first = true;
    let stats = loop {
        let ev = tokio::select! {
            ev = rx.recv() => ev,
            _ = ctx.sink.closed() => {
                speaker.engine.cancel(id).await;
                return Err(FErr::Gone);
            }
        };
        match ev {
            Some(Event::Tok { tok, .. }) => {
                if let Some(d) = acc.take(Some(text), tok) {
                    let (r, c) = think.push(&d);
                    reasoning.push_str(&r);
                    content.push_str(&c);
                    if stream {
                        let mut delta = json!({"content": c});
                        if !r.is_empty() {
                            delta["reasoning_content"] = json!(r);
                        }
                        if first {
                            delta["role"] = json!("assistant");
                            first = false;
                        }
                        ctx.sink.send(json!({"id": ctx.cid, "object": "chat.completion.chunk", "created": ctx.created, "model": ctx.model,
                                             "choices": [{"index": 0, "delta": delta, "tokens": [tok], "finish_reason": null, "logprobs": null}]}));
                    }
                } else if stream && first {
                    first = false;
                }
            }
            Some(Event::Done(s)) => break s,
            Some(Event::Error(e)) => return Err(terr(502, "fuse_speaker_failed", format!("speaker {}: engine: {e}", info.id))),
            Some(_) => {}
            None => return Err(terr(502, "fuse_speaker_failed", format!("speaker {}: engine stream ended without a terminal event", info.id))),
        }
    };
    if let Some(fail) = stats.fail.filter(|&x| x > 0) {
        return Err(terr(502, "fuse_speaker_failed", format!("speaker {}: the run produced invalid tokens (fail word {fail})", info.id)));
    }
    let (r, c) = think.finish();
    reasoning.push_str(&r);
    content.push_str(&c);
    let finish = acc.finish_reason(stats.finish.as_deref());
    let card = f.card();
    let timings = crate::stats_json(&stats);
    let usage = crate::usage_json(n_prompt, acc.tokens.len(), &timings);
    let mut mem_json = Vec::new();
    for o in outs {
        let mut m = json!({"id": o.id, "role": "member", "prompt_tokens": o.prompt_tokens, "max_tokens": o.n, "tokens": o.tokens, "tok_s": o.tok_s,
                           "tmax": o.tmax, "kv": o.kv, "vram_mb": o.vram_mb});
        if arm.latent() {
            m["hidden_layer"] = json!(o.layer);
            m["hid_rows"] = json!(o.hid_rows);
            m["soft_rows"] = json!(o.soft_rows);
            m["truncated"] = json!(o.truncated);
            m["bridge"] = json!(o.bridge);
            m["bridge_sha"] = json!(o.bridge_sha);
        }
        if !stream {
            m["text"] = json!(o.text);
            m["think"] = json!(o.think);
        }
        mem_json.push(m);
    }
    let fuse_block = json!({
        "preset": pf.fuse.name, "arm": arm.word(), "channel": if arm == Arm::SpeakerAlone { "none" } else { pf.fuse.channel.as_str() },
        "badge": badge(preset, members), "arm_sha": arm_sha(pf, members), "members": mem_json,
        "speaker": {"id": info.id, "tmax": tmax, "kv": kv_word(&speaker.engine.limits), "vram_mb": f.vram_of(speaker.engine.pid, card.as_ref()),
                    "prompt_tokens": n_prompt, "tokens": acc.tokens.len(), "tok_s": stats.tok_s, "max_tokens_asked": asked, "max_tokens": n},
        "vram": card.as_ref().map(|c| json!({"total_mb": c.total_mb, "used_mb": c.used_mb, "gtt_used_mb": c.gtt_used_mb})).unwrap_or(Value::Null),
    });
    if stream {
        let mut delta = json!({"content": ""});
        if first {
            delta["role"] = json!("assistant");
        }
        return Ok(json!({"id": ctx.cid, "object": "chat.completion.chunk", "created": ctx.created, "model": ctx.model,
                         "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                         "usage": usage, "timings": timings, "fuse": fuse_block}));
    }
    let mut message = json!({"role": "assistant", "content": content});
    let reasoning = reasoning.trim().to_string();
    if !reasoning.is_empty() {
        message["reasoning_content"] = json!(reasoning);
    }
    Ok(json!({"id": ctx.cid, "object": "chat.completion", "created": unix_s(), "model": ctx.model,
              "choices": [{"index": 0, "message": message, "tokens": acc.tokens, "finish_reason": finish, "logprobs": null}],
              "usage": usage, "timings": timings, "fuse": fuse_block}))
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::routing::{get, post};
    use axum::Router;

    fn root(tag: &str) -> PathBuf {
        let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../.work/xfuse/t1/rs-tests").join(tag);
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        std::fs::canonicalize(&p).unwrap()
    }

    fn bin(name: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("src/bin").join(name)
    }

    /// A WordLevel tokenizer with ids 0..62 = "w0".."w62", 63 = the special "<pad>", 64 = "[UNK]".
    fn write_tokenizer(dir: &Path) {
        std::fs::create_dir_all(dir).unwrap();
        let mut vocab: Vec<String> = (0..63).map(|i| format!("\"w{i}\":{i}")).collect();
        vocab.push("\"<pad>\":63".into());
        vocab.push("\"[UNK]\":64".into());
        let j = format!(
            "{{\"version\":\"1.0\",\"truncation\":null,\"padding\":null,\"added_tokens\":[{{\"id\":63,\"content\":\"<pad>\",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false,\"special\":true}}],\"normalizer\":null,\"pre_tokenizer\":{{\"type\":\"Whitespace\"}},\"post_processor\":null,\"decoder\":null,\"model\":{{\"type\":\"WordLevel\",\"vocab\":{{{}}},\"unk_token\":\"[UNK]\"}}}}",
            vocab.join(",")
        );
        std::fs::write(dir.join("tokenizer.json"), j).unwrap();
    }

    fn member_toml(id: &str, pack: &Path, soft_pad: i64, vram_gb: f64, env: &[(&str, String)]) -> String {
        let mut s = format!(
            "[member]\nid = \"{id}\"\nname = \"Stub {id}\"\nfamily = \"llama\"\nengine_kind = \"{}\"\nengine = \"{}\"\npack = \"{}\"\nhidden = 8\nlayers = 32\nvocab = 65\nthink = \"none\"\nsoft_pad_id = {soft_pad}\nvram_gb = {vram_gb}\n[env]\nSTUB_H = \"8\"\n",
            if id == "spk" { "engine" } else { "spark" },
            bin("stub_engine.sh").display(),
            pack.display()
        );
        for (k, v) in env {
            s.push_str(&format!("{k} = \"{v}\"\n"));
        }
        s
    }

    fn fake_drm(dir: &Path, total_mib: u64, used_mib: u64, gtt_mib: u64) -> PathBuf {
        let drm = dir.join("drm");
        let dev = drm.join("card1/device");
        std::fs::create_dir_all(&dev).unwrap();
        std::fs::create_dir_all(drm.join("card0")).unwrap();
        for (k, v) in [("mem_info_vram_total", total_mib), ("mem_info_vram_used", used_mib), ("mem_info_gtt_used", gtt_mib)] {
            std::fs::write(dev.join(k), (v * MIB).to_string()).unwrap();
        }
        drm
    }

    struct Fx {
        dir: PathBuf,
        run: PathBuf,
        user: PathBuf,
        fuse: Fuse,
    }

    /// Members `spk` (the speaker, soft_pad 63) and `m1`, `m2`, a bridge file, and one preset `p` written by `preset`.
    fn fixture(tag: &str, spk_env: &[(&str, String)], m_env: &[(&str, String)], m_vram: f64, preset: &str) -> Fx {
        let dir = root(tag);
        let pack = dir.join("pack");
        write_tokenizer(&pack);
        std::fs::create_dir_all(dir.join("shipped/members")).unwrap();
        for (id, pad, env, vram) in [("spk", 63, spk_env, 0.5), ("m1", -1, m_env, m_vram), ("m2", -1, m_env, m_vram)] {
            let mut e = env.to_vec();
            e.push(("STUB_LOG", dir.join(format!("{id}.log")).display().to_string()));
            std::fs::write(dir.join(format!("shipped/members/{id}.toml")), member_toml(id, &pack, pad, vram, &e)).unwrap();
        }
        std::fs::write(dir.join("b.xbr"), "baro-xbridge v1 step=1 hm=8 hs=8 layer=30 np=1\nbinary\n").unwrap();
        std::fs::write(dir.join("shipped/p.toml"), preset.replace("@BR@", &dir.join("b.xbr").display().to_string())).unwrap();
        let mut fuse = Fuse::new(&dir.join("shipped")).unwrap();
        fuse.user = dir.join("user");
        fuse.run = dir.join("run");
        fuse.drm = fake_drm(&dir, 25000, 1800, 500);
        fuse.xbridge = Some(bin("stub_xbridge.sh"));
        Fx { run: fuse.run.clone(), user: fuse.user.clone(), dir, fuse }
    }

    const TEXT_PRESET: &str = "[fuse]\nname = \"p\"\nspeaker = \"spk\"\nchannel = \"text\"\n[[member]]\nid = \"m1\"\nweight = 1.0\n";
    const BOTH_PRESET: &str = "[fuse]\nname = \"p\"\nspeaker = \"spk\"\nchannel = \"both\"\n[[member]]\nid = \"m1\"\nweight = 1.0\nhidden_layer = 30\nbridge = \"@BR@\"\n";

    fn app_with(fuse: Option<Fuse>) -> Shared {
        Arc::new(crate::App {
            engine: crate::EnginePool::empty(),
            text: None,
            model: "m".into(),
            ckpts: crate::checkpoints::Registry::new(std::env::temp_dir(), 1),
            identity: crate::checkpoints::Identity { pack: "t".into(), runtime: "t".into(), tokenizer_sha: None, weights_uuid: None, portable: false },
            audio: crate::audio::AudioSidecar::from_env(),
            embed: crate::embed::EmbedSidecar::from_env(),
            last_prompt: Default::default(),
            metrics: crate::turn::Metrics::default(),
            max_inflight: 1,
            fuse,
            cascade: None,
        })
    }

    async fn serve(app: Shared) -> String {
        let router = Router::new()
            .route("/v1/models", get(crate::models))
            .route("/v1/chat/completions", post(crate::chat_completions))
            .route("/v1/fuse/members", get(members))
            .route("/v1/fuse/presets", get(presets))
            .route("/v1/fuse/presets/{name}", axum::routing::put(put_preset).delete(delete_preset))
            .route("/v1/fuse/load", post(load))
            .route("/v1/fuse/unload", post(unload))
            .route("/v1/fuse/status", get(status))
            .with_state(app);
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(l, router).await.unwrap() });
        format!("http://{addr}")
    }

    async fn call(method: &str, url: &str, body: Option<Value>) -> (u16, Value) {
        let c = reqwest::Client::new();
        let rb = match method {
            "GET" => c.get(url),
            "PUT" => c.put(url),
            "DELETE" => c.delete(url),
            _ => c.post(url),
        };
        let rb = if let Some(b) = body { rb.json(&b) } else { rb };
        let r = rb.send().await.unwrap();
        let code = r.status().as_u16();
        (code, r.json::<Value>().await.unwrap_or(Value::Null))
    }

    fn chat_body(stream: bool, extra: Value) -> Value {
        let mut b = json!({"model": "fuse:p", "messages": [{"role": "user", "content": "w1 w2 w3"}], "stream": stream, "max_tokens": 16000});
        for (k, v) in extra.as_object().cloned().unwrap_or_default() {
            b[k] = v;
        }
        b
    }

    fn plen(log: &str) -> usize {
        let l = log.lines().rev().find(|l| l.starts_with("request ")).unwrap();
        l.split("plen=").nth(1).unwrap().split(' ').next().unwrap().parse().unwrap()
    }

    // ---- files -----------------------------------------------------------------------------------------------

    #[test]
    fn member_file_parses_and_an_unknown_key_is_an_error() {
        let pack = root("member-parse");
        let ok = member_toml("m1", &pack, -1, 7.0, &[]);
        let d = parse_member("m1", &ok).unwrap();
        assert_eq!((d.info.hidden, d.info.layers, d.info.soft_pad_id, d.env.get("STUB_H").map(String::as_str)), (8, 32, -1, Some("8")));
        let typo = ok.replace("vram_gb = 7", "vram_gbb = 7\nvram_gb = 7");
        assert!(parse_member("m1", &typo).unwrap_err().contains("unknown field `vram_gbb`"), "a typo must be an error");
        assert!(parse_member("other", &ok).unwrap_err().contains("file stem"));
        assert!(parse_member("m1", &ok.replace("family = \"llama\"", "family = \"gpt\"")).unwrap_err().contains("family"));
        assert!(parse_member("m1", &ok.replace("think = \"none\"", "think = \"yes\"")).unwrap_err().contains("think"));
        assert!(parse_member("m1", &ok.replace("soft_pad_id = -1", "soft_pad_id = 65")).unwrap_err().contains("soft_pad_id"));
        assert!(parse_member("m1", &ok.replace("[env]", "[envv]")).unwrap_err().contains("unknown field"));
        assert!(parse_member("M1", &ok.replace("id = \"m1\"", "id = \"M1\"")).unwrap_err().contains("does not match"));
    }

    fn defs() -> BTreeMap<String, MemberDef> {
        let pack = root("defs");
        ["spk", "m1", "m2", "m3"]
            .iter()
            .map(|id| (id.to_string(), parse_member(id, &member_toml(id, &pack, if *id == "spk" { 63 } else { -1 }, 1.0, &[])).unwrap()))
            .collect()
    }

    #[test]
    fn preset_validation_names_the_failing_key() {
        let m = defs();
        let base = "[fuse]\nname = \"p\"\nspeaker = \"spk\"\nchannel = \"text\"\n[[member]]\nid = \"m1\"\n";
        let key = |t: &str| validate_preset(&parse_preset(t).unwrap(), &m).unwrap_err().0;
        assert!(validate_preset(&parse_preset(base).unwrap(), &m).is_ok());
        assert_eq!(key(&base.replace("speaker = \"spk\"", "speaker = \"zzz\"")), "speaker");
        assert_eq!(key(&base.replace("id = \"m1\"", "id = \"spk\"")), "member[0].id");
        assert_eq!(key(&format!("{base}[[member]]\nid = \"m1\"\n")), "member[1].id");
        assert_eq!(key(&format!("{base}[[member]]\nid = \"m2\"\n[[member]]\nid = \"m3\"\n[[member]]\nid = \"spk\"\n")), "member");
        assert_eq!(key("[fuse]\nname = \"p\"\nspeaker = \"spk\"\nchannel = \"text\"\n"), "member");
        assert_eq!(key(&base.replace("channel = \"text\"", "channel = \"loud\"")), "channel");
        assert_eq!(key(&base.replace("name = \"p\"", "name = \"P!\"")), "name");
        assert_eq!(key(&base.replace("channel = \"text\"", "channel = \"text\"\nmax_member_tokens = 15999")), "max_member_tokens");
        assert_eq!(key(&base.replace("channel = \"text\"", "channel = \"text\"\nmax_soft_rows = 4097")), "max_soft_rows");
        assert_eq!(key(&base.replace("channel = \"text\"", "channel = \"text\"\nmax_soft_rows = 0")), "max_soft_rows");
        assert_eq!(key(&base.replace("channel = \"text\"", "channel = \"text\"\nprefix_wrap = \"vision\"")), "prefix_wrap");
        assert_eq!(key(&format!("{base}hidden_layer = 32\n")), "member[0].hidden_layer");
        assert_eq!(key(&format!("{base}weight = -1.0\n")), "member[0].weight");
        assert_eq!(key(&base.replace("speaker = \"spk\"", "speaker = \"m2\"").replace("channel = \"text\"", "channel = \"latent\"")), "speaker");
        assert!(parse_preset(&format!("{base}wieght = 2\n")).unwrap_err().contains("unknown field `wieght`"));
        assert!(parse_preset(&base.replace("[fuse]", "[fuse]\nfoo = 1")).unwrap_err().contains("unknown field `foo`"));
        let p = parse_preset(base).unwrap();
        assert_eq!((p.fuse.share.as_str(), p.fuse.max_member_tokens, p.fuse.max_soft_rows, p.fuse.prefix_wrap.as_str()), ("all", 16000, 2048, "bare"));
        assert!(p.member[0].resident && p.member[0].weight == 1.0);
    }

    #[test]
    fn the_shipped_profiles_parse_and_validate() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../profiles/fuse");
        let f = Fuse::new(&dir).unwrap();
        let m = f.scan_members().unwrap();
        assert_eq!(m.keys().map(String::as_str).collect::<Vec<_>>(), ["forge1-e2b", "llama31-8b", "llama32-1b", "ornith15-9b"]);
        assert_eq!((m["llama32-1b"].info.hidden, m["llama32-1b"].info.layers, m["llama32-1b"].info.vocab), (2048, 16, 128256));
        assert_eq!((m["ornith15-9b"].info.soft_pad_id, m["ornith15-9b"].info.layers, m["ornith15-9b"].info.vocab), (248056, 32, 248320));
        assert_eq!((m["llama31-8b"].info.hidden, m["llama31-8b"].info.layers, m["llama31-8b"].info.vocab, m["llama31-8b"].info.soft_pad_id), (4096, 32, 128256, -1));
        assert_eq!((m["forge1-e2b"].info.hidden, m["forge1-e2b"].info.layers, m["forge1-e2b"].info.vocab), (1536, 35, 262144));
        let (presets, refused) = f.scan_presets(&m);
        assert!(refused.is_empty(), "{refused:?}");
        assert_eq!(presets.iter().map(|p| p.file.fuse.name.as_str()).collect::<Vec<_>>(), ["qwen-llama", "qwen-llama1b"]);
        let p = &presets[0].file;
        assert_eq!((p.fuse.name.as_str(), p.fuse.speaker.as_str(), p.fuse.channel.as_str(), p.member[0].id.as_str()), ("qwen-llama", "ornith15-9b", "text", "llama31-8b"));
        assert_eq!(presets[1].file.member[0].id, "llama32-1b");
        assert!(p.fuse.max_member_tokens >= FLOOR_TOKENS);
    }

    #[test]
    fn admission_arithmetic() {
        assert_eq!(admit(10_000, 7.0, None), Ok(()));
        assert_eq!(admit(8000, 7.0, None), Err(7168));
        assert_eq!(admit(7168 + 1024, 7.0, None), Ok(()), "need + 1024 == free is admitted");
        assert_eq!(admit(7168 + 1023, 7.0, None), Err(7168));
        assert_eq!(admit(10_000, 7.0, Some(9.0)), Err(9216), "the larger of the estimate and the last measured value counts");
        assert_eq!(admit(10_000, 9.0, Some(7.0)), Err(9216));
    }

    #[test]
    fn card_and_fdinfo_read_back() {
        let dir = root("fdinfo");
        let drm = dir.join("drm");
        std::fs::create_dir_all(drm.join("card0/device")).unwrap();
        std::fs::create_dir_all(drm.join("card1-DP-1/device")).unwrap();
        std::fs::create_dir_all(dir.join("pci/0000:03:00.0")).unwrap();
        std::fs::create_dir_all(drm.join("card1")).unwrap();
        std::os::unix::fs::symlink(dir.join("pci/0000:03:00.0"), drm.join("card1/device")).unwrap();
        for (k, v) in [("mem_info_vram_total", 25 * 1024 * MIB), ("mem_info_vram_used", 2000 * MIB), ("mem_info_gtt_used", 300 * MIB)] {
            std::fs::write(drm.join("card1/device").join(k), v.to_string()).unwrap();
        }
        std::fs::write(drm.join("card0/device/mem_info_vram_total"), (512 * MIB).to_string()).unwrap();
        let c = read_card(&drm).unwrap();
        assert_eq!(c, Card { total_mb: 25 * 1024, used_mb: 2000, gtt_used_mb: 300, pdev: "0000:03:00.0".into() }, "the card with the largest total, by its PCI address");
        let fd = dir.join("proc/4242/fdinfo");
        std::fs::create_dir_all(&fd).unwrap();
        let info = |client: u32, pdev: &str, kib: u64| format!("pos:\t0\ndrm-driver:\tamdgpu\ndrm-client-id:\t{client}\ndrm-pdev:\t{pdev}\ndrm-total-vram:\t999 KiB\ndrm-memory-vram:\t{kib} KiB\ndrm-memory-gtt: \t5 KiB\n");
        std::fs::write(fd.join("3"), info(7, "0000:03:00.0", 1048576)).unwrap();
        std::fs::write(fd.join("4"), info(7, "0000:03:00.0", 1048576)).unwrap();
        std::fs::write(fd.join("5"), info(8, "0000:0a:00.0", 4194304)).unwrap();
        std::fs::write(fd.join("6"), info(9, "0000:03:00.0", 2097152)).unwrap();
        std::fs::write(fd.join("7"), "pos:\t0\nflags:\t02\n").unwrap();
        assert_eq!(proc_vram_mb(&dir.join("proc"), 4242, "0000:03:00.0"), 3072, "client 7 counted once, the other card ignored");
        assert_eq!(proc_vram_mb(&dir.join("proc"), 1, "0000:03:00.0"), 0);
        assert_eq!(parse_fdinfo("drm-client-id: 1\ndrm-pdev: x\ndrm-memory-vram: 3 MiB\n"), Some((1, "x".into(), 3072)));
        assert_eq!(parse_fdinfo("drm-client-id: 1\ndrm-pdev: x\n"), None);
    }

    #[test]
    fn arm_sha_is_stable_and_the_badge_cannot_be_inherited() {
        let dir = root("armsha");
        let pack = dir.join("pack");
        write_tokenizer(&pack);
        let m: BTreeMap<String, MemberDef> = ["spk", "m1"].iter().map(|id| (id.to_string(), parse_member(id, &member_toml(id, &pack, if *id == "spk" { 63 } else { -1 }, 1.0, &[])).unwrap())).collect();
        let t = "[fuse]\nname = \"p\"\nspeaker = \"spk\"\nchannel = \"text\"\n[[member]]\nid = \"m1\"\nweight = 1.0\n";
        let a = arm_sha(&parse_preset(t).unwrap(), &m);
        assert_eq!(a, arm_sha(&parse_preset(t).unwrap(), &m), "stable");
        assert_eq!(a.len(), 64);
        let diff = |t2: &str| arm_sha(&parse_preset(t2).unwrap(), &m) != a;
        assert!(diff(&t.replace("weight = 1.0", "weight = 2.0")));
        assert!(diff(&format!("{t}system = \"be brief\"\n")));
        assert!(diff(&t.replace("channel = \"text\"", "channel = \"text\"\nshare = \"answer\"")));
        assert!(diff(&t.replace("channel = \"text\"", "channel = \"text\"\nmax_soft_rows = 100")));
        assert!(!diff(&t.replace("name = \"p\"", "name = \"p\"\ndescription = \"words\"")), "the description is not an arm field");
        std::fs::write(pack.join("identity.json"), "{\"pack_sha256\":\"aa\"}").unwrap();
        let with_pack = arm_sha(&parse_preset(t).unwrap(), &m);
        assert_ne!(with_pack, a, "the pack identity is part of the arm");
        std::fs::write(pack.join("identity.json"), "{\"pack_sha256\":\"bb\"}").unwrap();
        assert_ne!(arm_sha(&parse_preset(t).unwrap(), &m), with_pack);
        std::fs::write(dir.join("b.xbr"), "one").unwrap();
        let tb = format!("{t}bridge = \"{}\"\n", dir.join("b.xbr").display());
        let b1 = arm_sha(&parse_preset(&tb).unwrap(), &m);
        std::fs::write(dir.join("b.xbr"), "two!").unwrap();
        assert_ne!(arm_sha(&parse_preset(&tb).unwrap(), &m), b1, "the bridge bytes are part of the arm");
        let sha = arm_sha(&parse_preset(t).unwrap(), &m);
        let measured = format!("{t}[measured]\narm_sha = \"{sha}\"\ndate = \"d\"\ncommit = \"c\"\nreceipt = \"r\"\nn = 3\nverdict = \"ties_text\"\n[measured.correct]\ntext = 1\n");
        let pf = parse_preset(&measured).unwrap();
        assert_eq!(badge(&Preset { file: pf.clone(), source: Source::Shipped }, &m), "measured");
        assert_eq!(badge(&Preset { file: pf.clone(), source: Source::User }, &m), "unmeasured", "a user preset cannot inherit measured");
        let mut stale = pf;
        stale.member[0].weight = 3.0;
        assert_eq!(badge(&Preset { file: stale, source: Source::Shipped }, &m), "unmeasured", "a changed arm drops the badge");
        assert_eq!(badge(&Preset { file: parse_preset(t).unwrap(), source: Source::Shipped }, &m), "unmeasured");
    }

    #[test]
    fn bhid_bemb_readers_and_spans() {
        let dir = root("formats");
        let le = |v: u32| v.to_le_bytes().to_vec();
        let mut b = b"BHID".to_vec();
        for v in [1u32, 2, 3, 30, 5, 5, 0] {
            b.extend(le(v));
        }
        for t in [7i32, 8] {
            b.extend(t.to_le_bytes());
        }
        b.extend(vec![0u8; 4 * 2 * 3]);
        std::fs::write(dir.join("a.bhid"), &b).unwrap();
        let h = read_bhid(&dir.join("a.bhid")).unwrap();
        assert_eq!((h.rows, h.n_embd, h.layer, h.pos0, h.n_prompt, h.flags, h.toks.clone()), (2, 3, 30, 5, 5, 0, vec![7, 8]));
        b.push(0);
        std::fs::write(dir.join("long.bhid"), &b).unwrap();
        assert!(read_bhid(&dir.join("long.bhid")).unwrap_err().contains("size"));
        b.truncate(40);
        std::fs::write(dir.join("short.bhid"), &b).unwrap();
        assert!(read_bhid(&dir.join("short.bhid")).is_err());
        std::fs::write(dir.join("x.bhid"), b"NOPE0000000000000000000000000000").unwrap();
        assert!(read_bhid(&dir.join("x.bhid")).unwrap_err().contains("not a version 1"));
        let mut e = b"BEMB".to_vec();
        for v in [1u32, 2, 3, 2] {
            e.extend(le(v));
        }
        for v in [0u32, 0, 0, 1, 1, 1] {
            e.extend(le(v));
        }
        e.extend(vec![0u8; 4 * 2 * 3]);
        std::fs::write(dir.join("a.bemb"), &e).unwrap();
        assert_eq!(read_bemb_header(&dir.join("a.bemb")).unwrap(), (2, 3, 2));
        e.pop();
        std::fs::write(dir.join("b.bemb"), &e).unwrap();
        assert!(read_bemb_header(&dir.join("b.bemb")).unwrap_err().contains("size"));
        assert_eq!(spans_text(&[1, 3, 4], &[2, 4]), "m 1 3 4\ns 2 4\n");
    }

    #[test]
    fn notes_block_and_the_pad_run() {
        let notes = vec![("Llama".to_string(), "think then answer".to_string())];
        let want = format!("{NOTES_HEADER}\n\n<notes model=\"Llama\">\nthink then answer\n</notes>\n\nw1 w2");
        assert_eq!(speaker_user_text("w1 w2", &notes, &[], ""), want);
        assert_eq!(speaker_user_text("w1 w2", &[], &[], "<pad>"), "w1 w2", "nothing to add, the text is untouched");
        let lat = vec![("Llama".to_string(), 3usize), ("Gemma".to_string(), 1usize)];
        let both = speaker_user_text("w1", &notes, &lat, "<pad>");
        assert!(both.starts_with(&want[..want.len() - "w1 w2".len()]));
        assert!(both.ends_with("<latent model=\"Llama\"><pad><pad><pad></latent>\n<latent model=\"Gemma\"><pad></latent>\n\nw1"), "{both}");
        let only = speaker_user_text("w1", &[], &lat[..1], "<pad>");
        assert_eq!(only, "<latent model=\"Llama\"><pad><pad><pad></latent>\n\nw1");
        let dir = root("pad-run");
        write_tokenizer(&dir);
        let t = Text::load(&dir.join("tokenizer.json"), None).unwrap();
        let ids = t.encode(&both, true).unwrap();
        assert_eq!(ids.iter().filter(|&&i| i == 63).count(), 4, "one soft pad id per row, 3 + 1");
        assert_eq!(t.decode(&[63]).unwrap(), "<pad>");
    }

    #[test]
    fn offsets_follow_the_decoded_text() {
        let dir = root("offsets");
        write_tokenizer(&dir);
        let t = Text::load(&dir.join("tokenizer.json"), None).unwrap();
        let (text, offs) = decode_offsets(&t, &[5, 6, -1, 7]);
        assert_eq!(text, "w5 w6 w7");
        assert_eq!(offs.len(), 4);
        assert_eq!(offs[3], text.len());
        assert!(offs.windows(2).all(|w| w[0] <= w[1]));
        assert_eq!(offs[1], offs[2], "a soft row adds no bytes");
    }

    // ---- HTTP: presets, refusals ----------------------------------------------------------------------------

    #[tokio::test(flavor = "current_thread")]
    async fn presets_over_http_measured_is_refused_and_shipped_is_read_only() {
        let fx = fixture("http-presets", &[], &[], 0.5, TEXT_PRESET);
        let base = serve(app_with(Some(fx.fuse))).await;
        let (c, v) = call("GET", &format!("{base}/v1/models"), None).await;
        assert_eq!(c, 200);
        let ids: Vec<&str> = v["data"].as_array().unwrap().iter().map(|e| e["id"].as_str().unwrap()).collect();
        assert_eq!(ids, ["m", crate::embed::MODEL, "fuse:p"]);
        assert_eq!(v["data"][2], json!({"id": "fuse:p", "object": "model", "created": 0, "owned_by": "mojo-baro-fuse"}));
        let (_, v) = call("GET", &format!("{base}/v1/fuse/members"), None).await;
        let names: Vec<&str> = v["data"].as_array().unwrap().iter().map(|e| e["id"].as_str().unwrap()).collect();
        assert_eq!(names, ["m1", "m2", "spk"]);
        assert_eq!(v["data"][0]["available"], json!(true));
        let (_, v) = call("GET", &format!("{base}/v1/fuse/presets"), None).await;
        assert_eq!((v["data"][0]["name"].as_str(), v["data"][0]["source"].as_str(), v["data"][0]["badge"].as_str(), v["loaded"].clone()), (Some("p"), Some("shipped"), Some("unmeasured"), Value::Null));
        let body = json!({"description": "mine", "speaker": "spk", "channel": "text", "members": [{"id": "m2", "weight": 0.5}]});
        let (c, v) = call("PUT", &format!("{base}/v1/fuse/presets/mine"), Some(body.clone())).await;
        assert_eq!(c, 200, "{v}");
        assert_eq!((v["source"].as_str(), v["badge"].as_str(), v["members"][0]["id"].as_str()), (Some("user"), Some("unmeasured"), Some("m2")));
        let saved = std::fs::read_to_string(fx.user.join("mine.toml")).unwrap();
        assert!(saved.contains("speaker = \"spk\"") && !saved.contains("measured"), "{saved}");
        assert!(!fx.user.join("mine.toml.tmp").exists());
        let (_, v) = call("GET", &format!("{base}/v1/models"), None).await;
        assert_eq!(v["data"].as_array().unwrap().len(), 4);
        let mut with_measured = body.clone();
        with_measured["measured"] = json!({"arm_sha": "x", "date": "d", "commit": "c", "receipt": "r", "n": 1, "verdict": "beats_text"});
        let (c, v) = call("PUT", &format!("{base}/v1/fuse/presets/other"), Some(with_measured)).await;
        assert_eq!((c, v["error"]["type"].as_str()), (400, Some("fuse_measured_not_writable")));
        assert!(!fx.user.join("other.toml").exists(), "a refused save writes nothing");
        let mut round_trip = body.clone();
        round_trip["measured"] = Value::Null;
        round_trip["badge"] = json!("measured");
        round_trip["source"] = json!("shipped");
        round_trip["arm_sha"] = json!("x");
        assert_eq!(call("PUT", &format!("{base}/v1/fuse/presets/rt"), Some(round_trip)).await.0, 200, "the output-only keys of a GET are accepted and ignored");
        assert_eq!(call("PUT", &format!("{base}/v1/fuse/presets/p"), Some(body.clone())).await.1["error"]["type"], json!("fuse_preset_readonly"));
        let (c, v) = call("PUT", &format!("{base}/v1/fuse/presets/bad"), Some(json!({"speaker": "nope", "channel": "text", "members": [{"id": "m1"}]}))).await;
        assert_eq!((c, v["error"]["key"].as_str()), (400, Some("speaker")));
        let (c, v) = call("PUT", &format!("{base}/v1/fuse/presets/bad"), Some(json!({"speaker": "spk", "channel": "text", "members": [{"id": "m1", "wieght": 2}]}))).await;
        assert_eq!(c, 400, "{v}");
        let (c, _) = call("PUT", &format!("{base}/v1/fuse/presets/bad"), Some(json!({"speaker": "spk", "channel": "text", "typo": 1, "members": [{"id": "m1"}]}))).await;
        assert_eq!(c, 400);
        assert_eq!(call("PUT", &format!("{base}/v1/fuse/presets/Bad_Name"), Some(body)).await.0, 400);
        assert_eq!(call("DELETE", &format!("{base}/v1/fuse/presets/p"), None).await.1["error"]["type"], json!("fuse_preset_readonly"));
        assert_eq!(call("DELETE", &format!("{base}/v1/fuse/presets/mine"), None).await, (200, json!({"deleted": true})));
        assert_eq!(call("DELETE", &format!("{base}/v1/fuse/presets/mine"), None).await.0, 404);
        assert_eq!(call("POST", &format!("{base}/v1/fuse/load"), Some(json!({"preset": "nope"}))).await.1["error"]["type"], json!("fuse_preset_not_found"));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn without_a_fuse_dir_every_fuse_route_is_404_and_models_is_unchanged() {
        let base = serve(app_with(None)).await;
        for (m, p) in [("GET", "/v1/fuse/members"), ("GET", "/v1/fuse/presets"), ("GET", "/v1/fuse/status"), ("POST", "/v1/fuse/unload"), ("DELETE", "/v1/fuse/presets/x")] {
            let (c, v) = call(m, &format!("{base}{p}"), None).await;
            assert_eq!((c, v["error"]["type"].as_str()), (404, Some("fuse_disabled")), "{m} {p}");
        }
        assert_eq!(call("POST", &format!("{base}/v1/fuse/load"), Some(json!({"preset": "p"}))).await.0, 404);
        assert_eq!(call("PUT", &format!("{base}/v1/fuse/presets/x"), Some(json!({}))).await.0, 404);
        let (c, v) = call("POST", &format!("{base}/v1/chat/completions"), Some(chat_body(false, json!({})))).await;
        assert_eq!((c, v["error"]["type"].as_str()), (404, Some("fuse_disabled")));
        let (_, v) = call("GET", &format!("{base}/v1/models"), None).await;
        assert_eq!(v.to_string(), json!({"object": "list", "data": [{"id": "m", "object": "model", "created": 0, "owned_by": "mojo-baro"}, {"id": crate::embed::MODEL, "object": "model", "created": 0, "owned_by": "mojo-baro"}]}).to_string());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_member_that_does_not_fit_is_refused_with_the_numbers() {
        let fx = fixture("refuse-vram-member", &[], &[], 99.0, TEXT_PRESET);
        let base = serve(app_with(Some(fx.fuse))).await;
        let (c, v) = call("POST", &format!("{base}/v1/fuse/load"), Some(json!({"preset": "p"}))).await;
        assert_eq!((c, v["error"]["type"].as_str(), v["error"]["member"].as_str()), (503, Some("fuse_vram_insufficient"), Some("m1")), "{v}");
        assert_eq!((v["error"]["need_mb"].as_u64(), v["error"]["free_mb"].as_u64()), (Some(99 * 1024), Some(25000 - 1800)));
        let (_, s) = call("GET", &format!("{base}/v1/fuse/status"), None).await;
        assert_eq!(s["loaded"], Value::Null);
        assert_eq!(s["engines"].as_array().unwrap().len(), 1, "the speaker started before the member was refused and stays");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_window_under_the_floor_and_a_gtt_spill_stop_the_engine() {
        let fx = fixture("refuse-window", &[], &[("STUB_TMAX", "4096".to_string())], 0.5, TEXT_PRESET);
        let base = serve(app_with(Some(fx.fuse))).await;
        let (c, v) = call("POST", &format!("{base}/v1/fuse/load"), Some(json!({"preset": "p"}))).await;
        assert_eq!((c, v["error"]["type"].as_str(), v["error"]["tmax"].as_u64()), (409, Some("fuse_window_under_floor"), Some(4096)), "{v}");
        let log = std::fs::read_to_string(fx.dir.join("m1.log")).unwrap();
        assert!(log.contains("stdin-eof"), "the refused engine was stopped: {log}");
        let spill = fixture("refuse-gtt", &[], &[("STUB_GTT_FILE", "@GTT@".into())], 0.5, TEXT_PRESET);
        let gtt = spill.dir.join("drm/card1/device/mem_info_gtt_used");
        let members = spill.dir.join("shipped/members/m1.toml");
        let t = std::fs::read_to_string(&members).unwrap().replace("@GTT@", &gtt.display().to_string()).replace("[env]", &format!("[env]\nSTUB_GTT_BYTES = \"{}\"", 900 * MIB));
        std::fs::write(&members, t).unwrap();
        let base = serve(app_with(Some(spill.fuse))).await;
        let (c, v) = call("POST", &format!("{base}/v1/fuse/load"), Some(json!({"preset": "p"}))).await;
        assert_eq!((c, v["error"]["type"].as_str()), (503, Some("fuse_vram_gtt_spill")), "{v}");
        assert_eq!(v["error"]["gtt_grew_mb"].as_u64(), Some(400));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn latent_channel_without_a_bridge_is_refused_at_load() {
        let fx = fixture("refuse-bridge", &[], &[], 0.5, &BOTH_PRESET.replace("bridge = \"@BR@\"\n", ""));
        let base = serve(app_with(Some(fx.fuse))).await;
        let (c, v) = call("POST", &format!("{base}/v1/fuse/load"), Some(json!({"preset": "p"}))).await;
        assert_eq!((c, v["error"]["type"].as_str(), v["error"]["member"].as_str()), (409, Some("fuse_bridge_missing"), Some("m1")), "{v}");
    }

    // ---- HTTP: chat end to end over stub engines --------------------------------------------------------------

    #[tokio::test(flavor = "current_thread")]
    async fn text_channel_end_to_end_stream_and_not() {
        let fx = fixture("chat-text", &[], &[], 0.5, TEXT_PRESET);
        let base = serve(app_with(Some(fx.fuse))).await;
        let (c, v) = call("POST", &format!("{base}/v1/chat/completions"), Some(chat_body(false, json!({})))).await;
        assert_eq!(c, 200, "{v}");
        assert_eq!(v["object"], json!("chat.completion"));
        assert!(!v["choices"][0]["message"]["content"].as_str().unwrap().is_empty());
        let f = &v["fuse"];
        assert_eq!((f["preset"].as_str(), f["arm"].as_str(), f["channel"].as_str(), f["badge"].as_str()), (Some("p"), Some("text"), Some("text"), Some("unmeasured")));
        assert_eq!(f["arm_sha"].as_str().unwrap().len(), 64);
        let m = &f["members"][0];
        assert_eq!((m["id"].as_str(), m["role"].as_str(), m["tmax"].as_u64(), m["kv"].as_str()), (Some("m1"), Some("member"), Some(16384), Some("int8")));
        assert!(m["text"].as_str().unwrap().contains("w5") && m["think"].as_str() == Some(""));
        assert!(m.get("hid_rows").is_none() && m.get("bridge").is_none(), "latent keys only on latent arms");
        assert_eq!((f["speaker"]["id"].as_str(), f["speaker"]["tmax"].as_u64()), (Some("spk"), Some(16384)));
        assert!(f["vram"]["total_mb"].as_u64().unwrap() > 0);
        let (m_log, s_log) = (std::fs::read_to_string(fx.dir.join("m1.log")).unwrap(), std::fs::read_to_string(fx.dir.join("spk.log")).unwrap());
        assert!(plen(&s_log) > plen(&m_log), "the speaker prompt carries the notes block");
        assert!(m_log.contains("hid=0") && !m_log.contains("hidden_layer=30"), "a text channel starts the engine without BARO_HID");
        assert!(m_log.contains("n=16000"), "member asked for max_member_tokens: {m_log}");
        let (_, st) = call("GET", &format!("{base}/v1/fuse/status"), None).await;
        assert_eq!(st["loaded"], json!("p"));
        assert_eq!(st["engines"].as_array().unwrap().iter().map(|e| e["member"].as_str().unwrap()).collect::<Vec<_>>(), ["spk", "m1"]);
        assert_eq!(st["engines"][0]["tmax"], json!(16384));
        let r = reqwest::Client::new().post(format!("{base}/v1/chat/completions")).json(&chat_body(true, json!({}))).send().await.unwrap();
        assert_eq!(r.status().as_u16(), 200);
        let body = r.text().await.unwrap();
        let events: Vec<Value> = body.lines().filter_map(|l| l.strip_prefix("data: ")).filter(|d| *d != "[DONE]").map(|d| serde_json::from_str(d).unwrap()).collect();
        assert!(body.trim_end().ends_with("data: [DONE]"));
        let first_speaker = events.iter().position(|e| e["choices"].as_array().is_some_and(|c| !c.is_empty())).unwrap();
        let member_events: Vec<&Value> = events[..first_speaker].iter().collect();
        assert!(member_events.iter().all(|e| e["choices"].as_array().unwrap().is_empty() && e["fuse"]["member"] == json!("m1")), "member activity arrives first, with empty choices");
        let phases: Vec<&str> = member_events.iter().map(|e| e["fuse"]["phase"].as_str().unwrap()).collect();
        assert_eq!(phases.first(), Some(&"start"));
        assert_eq!(phases.last(), Some(&"done"));
        assert!(phases.contains(&"answer"));
        let last = events.last().unwrap();
        assert_eq!(last["choices"][0]["finish_reason"], json!("length"));
        assert_eq!(last["fuse"]["members"][0]["id"], json!("m1"));
        assert!(last["fuse"]["members"][0].get("text").is_none(), "text and think only in the non-streaming response");
        assert!(events[first_speaker]["choices"][0]["delta"]["role"] == json!("assistant"));
        let content: String = events.iter().filter_map(|e| e["choices"][0]["delta"]["content"].as_str()).collect();
        assert!(content.contains("w5"));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn other_request_fields_and_bad_arms_are_refused() {
        let fx = fixture("chat-refuse", &[], &[], 0.5, TEXT_PRESET);
        let base = serve(app_with(Some(fx.fuse))).await;
        let url = format!("{base}/v1/chat/completions");
        let (c, v) = call("POST", &url, Some(chat_body(false, json!({"tools": []})))).await;
        assert_eq!(c, 400, "{v}");
        assert!(v["error"]["message"].as_str().unwrap().contains("unknown field `tools`"));
        assert_eq!(call("POST", &url, Some(chat_body(false, json!({"fuse": {"arm": "loud"}})))).await.0, 400);
        assert_eq!(call("POST", &url, Some(chat_body(false, json!({"fuse": {"typo": 1}})))).await.0, 400);
        assert_eq!(call("POST", &url, Some(chat_body(false, json!({"fuse": {"embeds_override": {"m1": "relative.bemb"}}})))).await.0, 400);
        assert_eq!(call("POST", &url, Some(json!({"model": "fuse:nope", "messages": [{"role": "user", "content": "x"}]}))).await.1["error"]["type"], json!("fuse_preset_not_found"));
        let (c, v) = call("POST", &url, Some(chat_body(false, json!({"fuse": {"arm": "latent"}})))).await;
        assert_eq!((c, v["error"]["type"].as_str()), (409, Some("fuse_hid_not_loaded")), "a text preset's engines run without BARO_HID: {v}");
        let (c, v) = call("POST", &url, Some(chat_body(false, json!({"fuse": {"arm": "speaker_alone"}})))).await;
        assert_eq!(c, 200, "{v}");
        assert_eq!((v["fuse"]["arm"].as_str(), v["fuse"]["members"].as_array().map(Vec::len)), (Some("speaker_alone"), Some(0)));
        assert!(!fx.dir.join("m1.log").exists() || !std::fs::read_to_string(fx.dir.join("m1.log")).unwrap().contains("request"), "speaker_alone never runs a member");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn latent_and_both_channels_through_the_stub_bridge() {
        let fx = fixture("chat-latent", &[], &[], 0.5, BOTH_PRESET);
        let base = serve(app_with(Some(fx.fuse))).await;
        let url = format!("{base}/v1/chat/completions");
        let (c, v) = call("POST", &url, Some(chat_body(false, json!({"fuse": {"keep": true}})))).await;
        assert_eq!(c, 200, "{v}");
        let m = &v["fuse"]["members"][0];
        assert_eq!((m["hidden_layer"].as_u64(), m["hid_rows"].as_u64(), m["truncated"].clone()), (Some(30), Some(7), json!(false)));
        let want_sha = file_sha256(&fx.dir.join("b.xbr")).unwrap();
        assert_eq!((m["bridge_sha"].as_str(), m["bridge"].as_str()), (Some(want_sha.as_str()), Some(fx.dir.join("b.xbr").to_str().unwrap())));
        let rows = m["soft_rows"].as_u64().unwrap();
        assert!(rows >= 1, "{m}");
        for k in ["bhid", "spans", "bemb"] {
            assert!(Path::new(m["files"][k].as_str().unwrap()).is_file(), "keep leaves {k}");
        }
        let bemb = Path::new(m["files"]["bemb"].as_str().unwrap());
        assert_eq!(read_bemb_header(bemb).unwrap(), (rows as u32, 8, rows as u32));
        let spans = std::fs::read_to_string(m["files"]["spans"].as_str().unwrap()).unwrap();
        assert!(spans.starts_with("m ") && spans.contains("\ns "), "{spans}");
        let m_log = std::fs::read_to_string(fx.dir.join("m1.log")).unwrap();
        assert!(m_log.contains("hid=1") && m_log.contains("hidden_layer=30"), "a latent channel starts the member with BARO_HID=1: {m_log}");
        let s_log = std::fs::read_to_string(fx.dir.join("spk.log")).unwrap();
        assert!(s_log.contains(&format!("embeds=[\"{}\"]", bemb.display())) && s_log.contains("embeds_pad=-") && s_log.contains("spec=false"), "{s_log}");
        let (c, v) = call("POST", &url, Some(chat_body(false, json!({"fuse": {"arm": "latent"}})))).await;
        assert_eq!(c, 200, "{v}");
        assert!(v["fuse"]["members"][0].get("text").is_some());
        let latent_plen = plen(&std::fs::read_to_string(fx.dir.join("spk.log")).unwrap());
        let (_, v) = call("POST", &url, Some(chat_body(false, json!({"fuse": {"arm": "both"}})))).await;
        assert!(plen(&std::fs::read_to_string(fx.dir.join("spk.log")).unwrap()) > latent_plen, "both adds the notes block to the pad run");
        assert!(v["fuse"]["members"][0]["files"].is_null(), "no files without keep");
        let leftovers: Vec<_> = std::fs::read_dir(&fx.run).unwrap().flatten().filter(|e| !e.file_name().to_string_lossy().contains("-1-")).collect();
        assert!(leftovers.is_empty(), "run files of requests without keep are deleted: {leftovers:?}");
        let override_bemb = fx.dir.join("ovr.bemb");
        std::fs::copy(bemb, &override_bemb).unwrap();
        let (c, v) = call("POST", &url, Some(chat_body(false, json!({"fuse": {"arm": "latent", "embeds_override": {"m1": override_bemb.display().to_string()}}})))).await;
        assert_eq!(c, 200, "{v}");
        assert!(std::fs::read_to_string(fx.dir.join("spk.log")).unwrap().contains(&format!("embeds=[\"{}\"]", override_bemb.display())), "the override replaces the bridge output; the member still ran");
        let n_member_requests = std::fs::read_to_string(fx.dir.join("m1.log")).unwrap().matches("\nrequest ").count();
        assert_eq!(n_member_requests, 4);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_cap_that_does_not_fit_next_to_the_notes_is_cut_and_said() {
        let fx = fixture("chat-clamp", &[], &[], 0.5, TEXT_PRESET);
        let base = serve(app_with(Some(fx.fuse))).await;
        let url = format!("{base}/v1/chat/completions");
        let (c, v) = call("POST", &url, Some(chat_body(false, json!({"max_tokens": 16384})))).await;
        assert_eq!(c, 200, "{v}");
        let sp = &v["fuse"]["speaker"];
        let room = 16384 - sp["prompt_tokens"].as_u64().unwrap();
        assert_eq!((sp["max_tokens_asked"].as_u64(), sp["max_tokens"].as_u64()), (Some(16384), Some(room)));
        assert!(plen(&std::fs::read_to_string(fx.dir.join("spk.log")).unwrap()) as u64 == sp["prompt_tokens"].as_u64().unwrap());
        assert!(std::fs::read_to_string(fx.dir.join("spk.log")).unwrap().contains(&format!("n={room} ")), "the engine was asked for the room, not the cap");
        assert_eq!(v["fuse"]["members"][0]["max_tokens"].as_u64(), Some(16000));
        let (_, v) = call("POST", &url, Some(chat_body(false, json!({"max_tokens": 100})))).await;
        assert_eq!((v["fuse"]["speaker"]["max_tokens_asked"].as_u64(), v["fuse"]["speaker"]["max_tokens"].as_u64()), (Some(100), Some(100)));
        let (c, v) = call("POST", &url, Some(chat_body(false, json!({"max_tokens": 0})))).await;
        assert_eq!((c, v["error"]["key"].as_str()), (400, Some("max_tokens")));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_ready_line_without_kv_is_reported_as_unreported() {
        let fx = fixture("chat-kv", &[], &[("STUB_KV", "none".to_string())], 0.5, TEXT_PRESET);
        let base = serve(app_with(Some(fx.fuse))).await;
        let (c, v) = call("POST", &format!("{base}/v1/chat/completions"), Some(chat_body(false, json!({})))).await;
        assert_eq!(c, 200, "{v}");
        assert_eq!((v["fuse"]["members"][0]["kv"].as_str(), v["fuse"]["speaker"]["kv"].as_str()), (Some("unreported"), Some("int8")));
        let (_, st) = call("GET", &format!("{base}/v1/fuse/status"), None).await;
        assert_eq!(st["engines"][1]["kv"], json!("unreported"));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_spark_speaker_is_told_the_pad_id() {
        let fx = fixture("chat-spark-speaker", &[], &[], 0.5, BOTH_PRESET);
        let spk = fx.dir.join("shipped/members/spk.toml");
        std::fs::write(&spk, std::fs::read_to_string(&spk).unwrap().replace("engine_kind = \"engine\"", "engine_kind = \"spark\"")).unwrap();
        let base = serve(app_with(Some(fx.fuse))).await;
        let (c, v) = call("POST", &format!("{base}/v1/chat/completions"), Some(chat_body(false, json!({"fuse": {"arm": "latent"}})))).await;
        assert_eq!(c, 200, "{v}");
        let s_log = std::fs::read_to_string(fx.dir.join("spk.log")).unwrap();
        assert!(s_log.contains("embeds_pad=63"), "{s_log}");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn an_engine_that_ignores_hidden_layer_fails_the_request() {
        let fx = fixture("chat-nohid", &[], &[("STUB_MODE", "nohid".to_string())], 0.5, BOTH_PRESET);
        let base = serve(app_with(Some(fx.fuse))).await;
        let (c, v) = call("POST", &format!("{base}/v1/chat/completions"), Some(chat_body(false, json!({})))).await;
        assert_eq!((c, v["error"]["type"].as_str()), (502, Some("fuse_hid_missing")), "{v}");
        let (c, v) = call("POST", &format!("{base}/v1/chat/completions"), Some(chat_body(false, json!({"fuse": {"arm": "text"}})))).await;
        assert_eq!(c, 200, "the text arm needs no hid line: {v}");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_text_preset_refuses_a_latent_arm_and_a_missing_bridge_tool() {
        let fx = fixture("chat-hidload", &[], &[], 0.5, TEXT_PRESET);
        let mut fuse = fx.fuse;
        fuse.xbridge = None;
        let base = serve(app_with(Some(fuse))).await;
        let url = format!("{base}/v1/chat/completions");
        let (c, v) = call("POST", &url, Some(chat_body(false, json!({"fuse": {"arm": "latent"}})))).await;
        assert_eq!(c, 409, "{v}");
        let fx2 = fixture("chat-noxbridge", &[], &[], 0.5, BOTH_PRESET);
        let mut fuse = fx2.fuse;
        fuse.xbridge = None;
        let base = serve(app_with(Some(fuse))).await;
        let (c, v) = call("POST", &format!("{base}/v1/chat/completions"), Some(chat_body(false, json!({})))).await;
        assert_eq!((c, v["error"]["type"].as_str()), (503, Some("fuse_xbridge_missing")), "{v}");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_non_resident_member_is_started_for_its_turn_and_stopped_after_it() {
        let preset = TEXT_PRESET.replace("weight = 1.0", "weight = 1.0\nresident = false");
        let fx = fixture("chat-transient", &[], &[], 0.5, &preset);
        let base = serve(app_with(Some(fx.fuse))).await;
        let (c, v) = call("POST", &format!("{base}/v1/fuse/load"), Some(json!({"preset": "p"}))).await;
        assert_eq!(c, 200, "{v}");
        assert_eq!(v["engines"].as_array().unwrap().len(), 1, "only the speaker is resident");
        assert!(!fx.dir.join("m1.log").exists());
        let (c, v) = call("POST", &format!("{base}/v1/chat/completions"), Some(chat_body(false, json!({})))).await;
        assert_eq!(c, 200, "{v}");
        assert_eq!(v["fuse"]["members"][0]["tmax"], json!(16384));
        let m_log = std::fs::read_to_string(fx.dir.join("m1.log")).unwrap();
        assert!(m_log.contains("ready") && m_log.contains("stdin-eof"), "started, used, stopped: {m_log}");
        let (_, st) = call("GET", &format!("{base}/v1/fuse/status"), None).await;
        assert_eq!(st["engines"].as_array().unwrap().len(), 1);
        let (_, st) = call("POST", &format!("{base}/v1/fuse/unload"), None).await;
        assert_eq!((st["loaded"].clone(), st["engines"].as_array().unwrap().len()), (Value::Null, 0));
        assert!(std::fs::read_to_string(fx.dir.join("spk.log")).unwrap().contains("stdin-eof"));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_dropped_stream_cancels_the_member_and_frees_the_lock() {
        let fx = fixture("chat-drop", &[], &[("STUB_SLEEP", "0.05".to_string()), ("STUB_IDS", "5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30".to_string())], 0.5, TEXT_PRESET);
        let base = serve(app_with(Some(fx.fuse))).await;
        let mut r = reqwest::Client::new().post(format!("{base}/v1/chat/completions")).json(&chat_body(true, json!({}))).send().await.unwrap();
        let first = r.chunk().await.unwrap().unwrap();
        assert!(String::from_utf8_lossy(&first).contains("\"phase\":\"start\""));
        drop(r);
        for _ in 0..100 {
            if std::fs::read_to_string(fx.dir.join("m1.log")).unwrap_or_default().contains("cancel ") {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        }
        assert!(std::fs::read_to_string(fx.dir.join("m1.log")).unwrap().contains("cancel "), "the member request was cancelled");
        let (c, _) = tokio::time::timeout(std::time::Duration::from_secs(10), call("GET", &format!("{base}/v1/fuse/status"), None)).await.unwrap();
        assert_eq!(c, 200);
        let (c, v) = tokio::time::timeout(std::time::Duration::from_secs(30), call("POST", &format!("{base}/v1/chat/completions"), Some(chat_body(false, json!({"fuse": {"arm": "speaker_alone"}}))))).await.unwrap();
        assert_eq!(c, 200, "the decode lock was released: {v}");
    }
}
