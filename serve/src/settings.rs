//! GET /v1/settings: the setting list's server side (docs/design/settings-lane.md section 5, docs/settings-api.md).
//! The list is `serve/web/settings-data.json`, embedded at compile time and parsed once; the page, this module and
//! `tools/baro-settings.sh` read that one file. GET is open like `/health`.
use std::collections::HashMap;
use std::io::Write;
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

use axum::body::Bytes;
use axum::extract::State;
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Map, Value};

use crate::Shared;

const DATA: &str = include_str!("../web/settings-data.json");

pub struct Setting {
    pub kind: String,
    pub ty: String,
    pub min: Option<f64>,
    pub max: Option<f64>,
    pub choices: Vec<String>,
    pub lock: String,
    /// A key, a token: GET and the POST answer show `MASK` in place of its value.
    pub secret: bool,
}

/// What a secret setting's value reads as in every answer of this route. The value itself stays in the saved file (mode 600)
/// and in the environment.
pub const MASK: &str = "(hidden)";

pub struct ServeArg {
    pub ty: String,
    pub min: Option<f64>,
    pub max: Option<f64>,
}

pub struct Data {
    pub settings: HashMap<String, Setting>,
    /// Keys of every non-request setting, in file order: the keys `GET` reports an `env` value for.
    pub env_keys: Vec<String>,
    pub args: HashMap<String, ServeArg>,
    pub hash: String,
}

pub struct Cfg {
    pub host: String,
    pub engine_env: Vec<(String, String)>,
    pub file: PathBuf,
    pub relaunch: Vec<String>,
    pub restart_reason: String,
    pub write_ok: bool,
    pub write_reason: String,
    /// `BARO_SETTINGS_WRITE=1`: the owner opened writes, so `Host` may also be an IP literal or this machine's name
    /// (Origin must still equal Host).
    pub write_forced: bool,
    /// This machine's host name (`/proc/sys/kernel/hostname`), empty when it cannot be read.
    pub hostname: String,
}

static DATA_CELL: OnceLock<Data> = OnceLock::new();
static CFG_CELL: OnceLock<Cfg> = OnceLock::new();

fn fnv1a(b: &[u8]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for &x in b {
        h ^= x as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

pub fn parse_data(text: &str) -> Result<Data, String> {
    let v: Value = serde_json::from_str(text).map_err(|e| format!("settings-data.json: {e}"))?;
    let mut settings = HashMap::new();
    let mut env_keys = Vec::new();
    for s in v["settings"].as_array().ok_or("settings-data.json: no settings array")? {
        let key = s["key"].as_str().ok_or("settings-data.json: a setting has no key")?.to_string();
        let st = Setting {
            kind: s["kind"].as_str().unwrap_or("").to_string(),
            ty: s["type"].as_str().unwrap_or("").to_string(),
            min: s["min"].as_f64(),
            max: s["max"].as_f64(),
            choices: s["choices"].as_array().map(|a| a.iter().filter_map(|c| c.as_str().map(String::from)).collect()).unwrap_or_default(),
            lock: s["lock"].as_str().unwrap_or("").to_string(),
            secret: s["secret"].as_bool().unwrap_or(false),
        };
        if st.kind != "request" {
            env_keys.push(key.clone());
        }
        settings.insert(key, st);
    }
    let mut args = HashMap::new();
    for a in v["serve_args"].as_array().map(Vec::as_slice).unwrap_or(&[]) {
        if let Some(f) = a["flag"].as_str() {
            args.insert(f.to_string(), ServeArg { ty: a["type"].as_str().unwrap_or("").to_string(), min: a["min"].as_f64(), max: a["max"].as_f64() });
        }
    }
    Ok(Data { settings, env_keys, args, hash: format!("{:016x}", fnv1a(text.as_bytes())) })
}

fn data() -> &'static Data {
    DATA_CELL.get_or_init(|| parse_data(DATA).unwrap_or_else(|e| panic!("embedded {e}")))
}

fn is_loopback(h: &str) -> bool {
    matches!(h, "127.0.0.1" | "::1" | "[::1]" | "localhost")
}

impl Cfg {
    pub fn build(host: &str, engine_env: &[(String, String)], no_engine: bool, getenv: &dyn Fn(&str) -> Option<String>) -> Cfg {
        let file = match getenv("BARO_SETTINGS_FILE").filter(|s| !s.is_empty()) {
            Some(f) => PathBuf::from(f),
            None => {
                let base = getenv("XDG_CONFIG_HOME").filter(|s| !s.is_empty()).map(PathBuf::from)
                    .or_else(|| getenv("HOME").map(|h| Path::new(&h).join(".config")))
                    .unwrap_or_else(|| PathBuf::from(".config"));
                base.join("baro").join("settings.json")
            }
        };
        let parsed: Option<Vec<String>> = getenv("BARO_RELAUNCH").and_then(|s| serde_json::from_str(&s).ok());
        let (relaunch, restart_reason) = match parsed {
            _ if no_engine => (vec![], "this server has no LLM engine (--audio-only or --embed-only)".to_string()),
            Some(c) if c.len() >= 2 => (c, String::new()),
            _ => (vec![], "started without tools/baro serve (no BARO_RELAUNCH)".to_string()),
        };
        let w = getenv("BARO_SETTINGS_WRITE").unwrap_or_default();
        let (write_ok, write_reason) = match w.as_str() {
            "0" => (false, "BARO_SETTINGS_WRITE=0".to_string()),
            "1" => (true, String::new()),
            _ if is_loopback(host) => (true, String::new()),
            _ => (false, format!("bound to {host}, not loopback; set BARO_SETTINGS_WRITE=1 to allow writes")),
        };
        let hostname = std::fs::read_to_string("/proc/sys/kernel/hostname").map(|s| s.trim().to_string()).unwrap_or_default();
        Cfg { host: host.to_string(), engine_env: engine_env.to_vec(), file, relaunch, restart_reason, write_ok, write_reason, write_forced: w == "1", hostname }
    }
}

fn cfg() -> &'static Cfg {
    CFG_CELL.get_or_init(|| Cfg::build("127.0.0.1", &[], false, &|k| std::env::var(k).ok()))
}

/// Called once from `main` after the options are parsed (engine_env includes what `--parallel` adds) and before the pool spawns.
pub fn init(opts: &crate::Opts) {
    let c = Cfg::build(&opts.host, &opts.engine_env, opts.audio_only || opts.embed_only, &|k| std::env::var(k).ok());
    let _ = CFG_CELL.set(c);
    let d = data();
    eprintln!("settings: {} settings, data {}, file {}, restart {}, write {}", d.settings.len(), d.hash,
        cfg().file.display(), if cfg().relaunch.is_empty() { "none" } else { "relaunch" }, if cfg().write_ok { "on" } else { "off" });
}

// ---- the saved file ---------------------------------------------------------

pub struct Saved {
    pub values: Map<String, Value>,
    pub args: Map<String, Value>,
    pub saved_at: Value,
}

fn side(file: &Path, ext: &str) -> PathBuf {
    let mut s = file.as_os_str().to_os_string();
    s.push(ext);
    PathBuf::from(s)
}

fn read_json(path: &Path) -> Option<Value> {
    serde_json::from_str(&std::fs::read_to_string(path).ok()?).ok()
}

pub fn read_saved(file: &Path) -> Saved {
    let v = read_json(file).unwrap_or(Value::Null);
    Saved {
        values: v["values"].as_object().cloned().unwrap_or_default(),
        args: v["args"].as_object().cloned().unwrap_or_default(),
        saved_at: v.get("saved_at").cloned().unwrap_or(Value::Null),
    }
}

fn is_secret(d: &Data, key: &str) -> bool {
    d.settings.get(key).is_some_and(|s| s.secret)
}

/// The values as an answer may show them: a secret setting reads `MASK`.
fn masked(d: &Data, values: &Map<String, Value>) -> Map<String, Value> {
    values.iter().map(|(k, v)| (k.clone(), if is_secret(d, k) { Value::String(MASK.into()) } else { v.clone() })).collect()
}

impl Saved {
    pub fn json(&self, d: &Data) -> Value {
        json!({"values": masked(d, &self.values), "args": self.args, "saved_at": self.saved_at})
    }
}

/// What the running server was started with: `FILE.applied`, written by the supervisor with its child's pid. A file whose pid is not
/// this process is from an earlier server, so it says nothing about this one.
fn applied(d: &Data, file: &Path) -> Value {
    match read_json(&side(file, ".applied")) {
        Some(v) if v["pid"].as_u64() == Some(std::process::id() as u64) => {
            json!({"values": v["values"].as_object().map(|m| masked(d, m)), "args": v["args"]})
        }
        _ => Value::Null,
    }
}

fn last_error(file: &Path) -> Value {
    match std::fs::read_to_string(side(file, ".error")) {
        Ok(s) if !s.trim().is_empty() => Value::String(s),
        _ => Value::Null,
    }
}

fn env_value(c: &Cfg, key: &str) -> Option<String> {
    match c.engine_env.iter().rev().find(|(k, _)| k == key) {
        Some((_, v)) if v.is_empty() => None,
        Some((_, v)) => Some(v.clone()),
        None => std::env::var(key).ok(),
    }
}

// ---- GET /v1/settings ---------------------------------------------------------

pub fn render(app: &crate::App, c: &Cfg, d: &Data) -> Value {
    let mut env = Map::new();
    for k in &d.env_keys {
        if let Some(v) = env_value(c, k) {
            env.insert(k.clone(), Value::String(if is_secret(d, k) { MASK.into() } else { v }));
        }
    }
    let l = &app.engine.limits;
    let no_engine = app.engine.pool_size() == 0;
    json!({
        "version": 1,
        "pid": std::process::id(),
        "data_hash": d.hash,
        "write": {"enabled": c.write_ok, "reason": c.write_reason},
        "restart": {"mode": if c.relaunch.is_empty() { "none" } else { "relaunch" }, "reason": c.restart_reason, "command": c.relaunch},
        "file": c.file.display().to_string(),
        "saved": read_saved(&c.file).json(d),
        "applied": applied(d, &c.file),
        "last_error": last_error(&c.file),
        "env": env,
        "engine": {
            "alive": app.engine.alive(),
            "state": app.engine.state_word(),
            "queue": app.engine.queue_depth(),
            "tmax": if no_engine { Value::Null } else { json!(l.tmax) },
            "kv": if no_engine { Value::Null } else { json!(l.kv) },
            "spec_k": if no_engine { Value::Null } else { json!(l.spec_k) },
            "seqs": l.seqs,
            "tier": l.tier,
            "pack": l.pack,
        },
    })
}

pub async fn get(State(app): State<Shared>) -> Json<Value> {
    Json(render(&app, cfg(), data()))
}

// ---- POST /v1/settings --------------------------------------------------------

/// The error body the other routes use: `{"error":{"message","type","code"}}`, plus `key` for a refused setting.
pub struct SErr {
    code: StatusCode,
    ty: &'static str,
    msg: String,
    key: Option<String>,
}

impl IntoResponse for SErr {
    fn into_response(self) -> Response {
        let mut e = json!({"message": self.msg, "type": self.ty, "code": self.code.as_u16()});
        if let Some(k) = self.key {
            e["key"] = Value::String(k);
        }
        (self.code, Json(json!({"error": e}))).into_response()
    }
}

fn err(code: StatusCode, ty: &'static str, msg: impl Into<String>) -> SErr {
    SErr { code, ty, msg: msg.into(), key: None }
}

fn bad_key(key: &str, msg: impl Into<String>) -> SErr {
    SErr { code: StatusCode::BAD_REQUEST, ty: "invalid_setting", msg: msg.into(), key: Some(key.to_string()) }
}

pub struct Req {
    pub values: Vec<(String, Option<String>)>,
    pub args: Vec<(String, Option<String>)>,
    pub restart: bool,
    pub force: bool,
}

/// Step 2: `Origin`, when present, is exactly `http://` + `Host`; `Host` names this machine (loopback or the bind host).
/// A page on another site sends its own Origin, and a DNS-rebinding page sends a foreign Host: both are refused.
pub fn check_origin(c: &Cfg, h: &HeaderMap) -> Result<(), SErr> {
    let no = |m: &str| err(StatusCode::FORBIDDEN, "bad_origin", m);
    let host = h.get(header::HOST).and_then(|v| v.to_str().ok()).ok_or_else(|| no("no Host header"))?;
    let name = if host.starts_with('[') { host.split_inclusive(']').next().unwrap_or(host) } else { host.split(':').next().unwrap_or(host) };
    // With writes opened on a network bind the browser reaches the box by an address the bind host does not name (0.0.0.0).
    // An IP literal and this machine's own name need no DNS answer a remote page controls, so a rebound name is still refused.
    let lan_name = || {
        let ip = name.trim_start_matches('[').trim_end_matches(']').parse::<std::net::IpAddr>().is_ok();
        let own = !c.hostname.is_empty() && (name.eq_ignore_ascii_case(&c.hostname) || name.eq_ignore_ascii_case(&format!("{}.local", c.hostname)));
        ip || own
    };
    if !is_loopback(name) && name != c.host && !(c.write_forced && lan_name()) {
        return Err(no(&format!("Host {host} is not this server's address")));
    }
    if let Some(o) = h.get(header::ORIGIN) {
        if o.to_str().ok() != Some(format!("http://{host}").as_str()) {
            return Err(no("Origin does not match Host"));
        }
    }
    Ok(())
}

fn in_range(n: f64, min: Option<f64>, max: Option<f64>) -> Result<(), String> {
    if min.is_some_and(|m| n < m) || max.is_some_and(|m| n > m) {
        let (lo, hi) = (min.map_or("-inf".into(), |m| m.to_string()), max.map_or("inf".into(), |m| m.to_string()));
        return Err(format!("{n} is outside {lo}..{hi}"));
    }
    Ok(())
}

/// Step 4: one value against its type; returns the text that is stored (bool as `1` or `0`).
/// A build setting goes into a compiler flag word that `tools/baro` splits on spaces, so it keeps to a plain character set.
pub fn check_value(ty: &str, min: Option<f64>, max: Option<f64>, choices: &[String], build: bool, s: &str) -> Result<String, String> {
    if s.len() > 4096 {
        return Err("longer than 4096 bytes".into());
    }
    if s.contains(['\0', '\n', '\r']) {
        return Err("holds a NUL or a newline".into());
    }
    if build && !s.chars().all(|c| c.is_ascii_alphanumeric() || "._/:+-".contains(c)) {
        return Err("a build value may hold only letters, digits and . _ / : + -".into());
    }
    match ty {
        "int" => {
            let n: i64 = s.parse().map_err(|_| format!("{s:?} is not an integer"))?;
            in_range(n as f64, min, max)?;
            Ok(n.to_string())
        }
        "float" => {
            let n: f64 = s.parse().map_err(|_| format!("{s:?} is not a number"))?;
            if !n.is_finite() {
                return Err(format!("{s:?} is not a finite number"));
            }
            in_range(n, min, max)?;
            Ok(s.to_string())
        }
        "bool" => match s {
            "1" | "true" => Ok("1".into()),
            "0" | "false" => Ok("0".into()),
            _ => Err(format!("{s:?} is not one of 1 0 true false")),
        },
        "enum" if !choices.iter().any(|c| c == s) => Err(format!("{s:?} is not one of {}", choices.join(" "))),
        _ => Ok(s.to_string()),
    }
}

fn pairs(body: &Value, field: &str) -> Result<Vec<(String, Option<String>)>, SErr> {
    let Some(v) = body.get(field) else { return Ok(vec![]) };
    let m = v.as_object().ok_or_else(|| err(StatusCode::BAD_REQUEST, "invalid_request_error", format!("{field} must be an object")))?;
    m.iter()
        .map(|(k, v)| match v {
            Value::Null => Ok((k.clone(), None)),
            Value::String(s) => Ok((k.clone(), Some(s.clone()))),
            _ => Err(bad_key(k, "the value must be text or null")),
        })
        .collect()
}

/// Steps 3 and 4: every key is a known, editable setting and every value fits its type. Nothing is written here.
pub fn validate(d: &Data, body: &Value) -> Result<Req, SErr> {
    let obj = body.as_object().ok_or_else(|| err(StatusCode::BAD_REQUEST, "invalid_request_error", "the body must be a JSON object"))?;
    if let Some(k) = obj.keys().find(|k| !["values", "args", "restart", "force"].contains(&k.as_str())) {
        return Err(err(StatusCode::BAD_REQUEST, "invalid_request_error", format!("unknown field {k:?}")));
    }
    let flag = |f: &str| match obj.get(f) {
        None => Ok(false),
        Some(Value::Bool(b)) => Ok(*b),
        Some(_) => Err(err(StatusCode::BAD_REQUEST, "invalid_request_error", format!("{f} must be true or false"))),
    };
    let (restart, force) = (flag("restart")?, flag("force")?);
    let mut values = vec![];
    for (k, v) in pairs(body, "values")? {
        let s = d.settings.get(&k).ok_or_else(|| bad_key(&k, "not a setting"))?;
        if s.kind == "request" {
            return Err(bad_key(&k, "request field: set it per chat, it is not saved on the server"));
        }
        if !s.lock.is_empty() {
            return Err(bad_key(&k, format!("locked ({}): the launcher sets it", s.lock)));
        }
        if s.secret && v.as_deref() == Some(MASK) {
            return Err(bad_key(&k, format!("{MASK} is what this route shows for a secret, not its value: send the value, or null to remove it")));
        }
        let v = v.map(|t| check_value(&s.ty, s.min, s.max, &s.choices, s.kind == "build", &t).map_err(|m| bad_key(&k, m))).transpose()?;
        values.push((k, v));
    }
    let mut args = vec![];
    for (k, v) in pairs(body, "args")? {
        let a = d.args.get(&k).ok_or_else(|| bad_key(&k, "not a serve argument"))?;
        let v = v.map(|t| check_value(&a.ty, a.min, a.max, &[], false, &t).map_err(|m| bad_key(&k, m))).transpose()?;
        args.push((k, v));
    }
    Ok(Req { values, args, restart, force })
}

fn is_busy(state: &str, queue: usize) -> bool {
    queue > 0 || !matches!(state, "idle" | "dead" | "none")
}

fn iso_now() -> String {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0) as i64;
    let (days, rem) = (secs.div_euclid(86400), secs.rem_euclid(86400));
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z.rem_euclid(146097);
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z", rem / 3600, rem % 3600 / 60, rem % 60)
}

/// Temp file in the same directory, mode 600, then rename: a reader sees the old file or the new one, never half of it.
fn write_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let tmp = side(path, &format!(".tmp{}", std::process::id()));
    let mut f = std::fs::OpenOptions::new().write(true).create(true).truncate(true).mode(0o600).open(&tmp)?;
    f.write_all(bytes)?;
    f.sync_all()?;
    std::fs::rename(&tmp, path)
}

fn file_text(values: &Map<String, Value>, args: &Map<String, Value>, saved_at: &Value, pid: Option<u32>) -> Result<String, String> {
    let mut v = json!({"version": 1, "saved_at": saved_at, "values": values, "args": args});
    if let Some(p) = pid {
        v["pid"] = json!(p);
    }
    let mut text = serde_json::to_string_pretty(&v).map_err(|e| e.to_string())?;
    text.push('\n');
    Ok(text)
}

fn make_parent(file: &Path) -> Result<(), String> {
    match file.parent().filter(|d| !d.as_os_str().is_empty()) {
        Some(dir) => std::fs::create_dir_all(dir).map_err(|e| format!("create {}: {e}", dir.display())),
        None => Ok(()),
    }
}

/// The rollback target of one apply, `FILE.prev`: what this server runs with now (`FILE.applied` when the supervisor started
/// it, else nothing saved), tagged with this pid. The supervisor is exec'ed under the same pid and rolls back only to a target
/// that names it, so a start from a terminal never falls back to an old file, and a value that was saved earlier without a
/// restart is never the target.
pub fn write_rollback_target(file: &Path) -> Result<(), String> {
    let me = std::process::id();
    let run = read_json(&side(file, ".applied")).filter(|v| v["pid"].as_u64() == Some(me as u64)).unwrap_or(Value::Null);
    let part = |k: &str| run[k].as_object().cloned().unwrap_or_default();
    let text = file_text(&part("values"), &part("args"), run.get("saved_at").unwrap_or(&Value::Null), Some(me))?;
    make_parent(file)?;
    write_atomic(&side(file, ".prev"), text.as_bytes()).map_err(|e| format!("write {}.prev: {e}", file.display()))
}

/// Step 7: write FILE. Returns the saved content, the names this request changed, and the names dropped from the old file
/// because this build's route would refuse them (gone from the list, locked since, a request field): the supervisor fails on
/// such a key, so a file this server wrote never holds one. A request that changes nothing writes nothing.
pub fn save(d: &Data, file: &Path, req: &Req) -> Result<(Saved, Vec<String>, Vec<String>), String> {
    static LOCK: Mutex<()> = Mutex::new(());
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let old = read_saved(file);
    let settable = |k: &str| d.settings.get(k).is_some_and(|s| s.kind != "request" && s.lock.is_empty());
    let (mut values, mut args, mut changed, mut dropped) = (Map::new(), Map::new(), vec![], vec![]);
    for (k, v) in &old.values {
        if settable(k) {
            values.insert(k.clone(), v.clone());
        } else {
            dropped.push(k.clone());
        }
    }
    for (k, v) in &old.args {
        if d.args.contains_key(k) {
            args.insert(k.clone(), v.clone());
        } else {
            dropped.push(k.clone());
        }
    }
    for (map, items) in [(&mut values, &req.values), (&mut args, &req.args)] {
        for (k, v) in items {
            let before = map.get(k).and_then(Value::as_str).map(String::from);
            if before != *v {
                changed.push(k.clone());
            }
            match v {
                Some(t) => map.insert(k.clone(), Value::String(t.clone())),
                None => map.remove(k),
            };
        }
    }
    if changed.is_empty() && dropped.is_empty() {
        return Ok((Saved { values, args, saved_at: old.saved_at }, changed, dropped));
    }
    make_parent(file)?;
    let saved = Saved { values, args, saved_at: Value::String(iso_now()) };
    let text = file_text(&saved.values, &saved.args, &saved.saved_at, None)?;
    write_atomic(file, text.as_bytes()).map_err(|e| format!("write {}: {e}", file.display()))?;
    Ok((saved, changed, dropped))
}

/// The seven steps of design 5.2, in order; the first failure answers and nothing is written. `Ok(true)` = start the relaunch.
pub fn handle_post(app: &crate::App, c: &Cfg, d: &Data, h: &HeaderMap, body: &[u8], pending: &AtomicBool) -> Result<(Value, bool), SErr> {
    if !c.write_ok {
        return Err(err(StatusCode::FORBIDDEN, "settings_write_disabled", format!("settings writes are off: {}", c.write_reason)));
    }
    check_origin(c, h)?;
    if !h.get(header::CONTENT_TYPE).and_then(|v| v.to_str().ok()).is_some_and(|t| t.starts_with("application/json")) {
        return Err(err(StatusCode::UNSUPPORTED_MEDIA_TYPE, "invalid_request_error", "Content-Type must be application/json"));
    }
    let body: Value = serde_json::from_slice(body).map_err(|e| err(StatusCode::BAD_REQUEST, "invalid_request_error", format!("body is not JSON: {e}")))?;
    let req = validate(d, &body)?;
    if req.restart {
        if c.relaunch.is_empty() {
            return Err(err(StatusCode::CONFLICT, "restart_unavailable", format!("no restart: {}; saved settings apply at the next start through tools/baro-settings.sh", c.restart_reason)));
        }
        if pending.load(Ordering::SeqCst) {
            return Err(err(StatusCode::CONFLICT, "restart_pending", "a restart is already under way"));
        }
        let (state, queue) = (app.engine.state_word(), app.engine.queue_depth());
        if !req.force && is_busy(state, queue) {
            return Err(err(StatusCode::CONFLICT, "engine_busy", format!("the engine is {state} with {queue} request(s) queued; send force to restart anyway")));
        }
    }
    let write_failed = |m: String| err(StatusCode::INTERNAL_SERVER_ERROR, "settings_write_failed", m);
    if req.restart {
        write_rollback_target(&c.file).map_err(write_failed)?;
    }
    let (saved, changed, dropped) = save(d, &c.file, &req).map_err(write_failed)?;
    let schedule = req.restart && !pending.swap(true, Ordering::SeqCst);
    eprintln!("settings: saved {} change(s) to {}{}", changed.len(), c.file.display(), if schedule { "; restart scheduled" } else { "" });
    Ok((json!({"saved": saved.json(d), "changed": changed, "dropped": dropped, "restart": if schedule { "scheduled" } else { "not_requested" }}), schedule))
}

pub async fn post(State(app): State<Shared>, headers: HeaderMap, body: Bytes) -> Response {
    static PENDING: AtomicBool = AtomicBool::new(false);
    let c = cfg();
    match handle_post(&app, c, data(), &headers, &body, &PENDING) {
        Err(e) => e.into_response(),
        Ok((answer, schedule)) => {
            if schedule {
                let cmd = c.relaunch.clone();
                tokio::spawn(async move {
                    // 300 ms for this answer to leave, then the engine and the sidecars go (their children must be gone and the
                    // port free before the new process binds), then this process becomes the supervisor.
                    tokio::time::sleep(std::time::Duration::from_millis(300)).await;
                    app.engine.shutdown().await;
                    app.audio.shutdown().await;
                    eprintln!("settings: relaunching {cmd:?}");
                    let e = std::process::Command::new(&cmd[0]).args(&cmd[1..]).exec();
                    eprintln!("FAIL relaunch: exec {}: {e}", cmd[0]);
                    std::process::exit(1);
                });
            }
            Json(answer).into_response()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MINI: &str = r#"{"settings":[
      {"key":"BARO_TMAX","kind":"env","type":"int","min":16384,"max":262144,"choices":[],"lock":""},
      {"key":"BARO_SPEC","kind":"env","type":"bool","min":null,"max":null,"choices":[],"lock":""},
      {"key":"BARO_KVQ","kind":"build","type":"enum","min":null,"max":null,"choices":["f32","int8"],"lock":""},
      {"key":"BARO_MODEL","kind":"build","type":"string","min":null,"max":null,"choices":[],"lock":""},
      {"key":"BARO_PROMPT","kind":"env","type":"path","min":null,"max":null,"choices":[],"lock":""},
      {"key":"BARO_TMAX_HEADROOM_GB","kind":"env","type":"float","min":0.0,"max":2.0,"choices":[],"lock":""},
      {"key":"BARO_RELAUNCH","kind":"server-env","type":"string","min":null,"max":null,"choices":[],"lock":"launcher"},
      {"key":"BARO_STATE_HMAC_KEY","kind":"server-env","type":"string","min":null,"max":null,"choices":[],"lock":"","secret":true},
      {"key":"sampling.temperature","kind":"request","type":"float","min":0.0,"max":2.0,"choices":[],"lock":""}],
      "serve_args":[{"flag":"--parallel","type":"int","min":1,"max":null},{"flag":"--warm","type":"bool"}]}"#;

    fn mini() -> Data {
        parse_data(MINI).expect("mini data")
    }

    fn refused(body: Value) -> (StatusCode, String, Option<String>) {
        match validate(&mini(), &body) {
            Err(e) => (e.code, e.ty.to_string(), e.key),
            Ok(_) => panic!("{body} must be refused"),
        }
    }

    #[test]
    fn the_validation_table() {
        let key = |k: &str| Some(k.to_string());
        let bad = |k: &str| (StatusCode::BAD_REQUEST, "invalid_setting".to_string(), key(k));
        // Joined at run time: a quoted name here would count as a setting the code reads (tools/settings-check.mojo scan).
        let nope = ["BARO", "NOPE"].join("_");
        assert_eq!(refused(json!({"values": {nope.as_str(): "1"}})), bad(&nope), "unknown key");
        assert_eq!(refused(json!({"values": {"sampling.temperature": "0.5"}})), bad("sampling.temperature"), "request-kind key");
        assert_eq!(refused(json!({"values": {"BARO_RELAUNCH": "[\"x\",\"y\"]"}})), bad("BARO_RELAUNCH"), "locked key");
        assert_eq!(refused(json!({"values": {"BARO_TMAX": "100"}})), bad("BARO_TMAX"), "int below min");
        assert_eq!(refused(json!({"values": {"BARO_TMAX": "999999"}})), bad("BARO_TMAX"), "int above max");
        assert_eq!(refused(json!({"values": {"BARO_TMAX": "16k"}})), bad("BARO_TMAX"), "int that is text");
        assert_eq!(refused(json!({"values": {"BARO_SPEC": "maybe"}})), bad("BARO_SPEC"), "bad bool");
        assert_eq!(refused(json!({"values": {"BARO_KVQ": "f16"}})), bad("BARO_KVQ"), "bad enum");
        assert_eq!(refused(json!({"values": {"BARO_PROMPT": "/a\nb"}})), bad("BARO_PROMPT"), "newline in a path");
        assert_eq!(refused(json!({"values": {"BARO_PROMPT": "a\u{0}b"}})), bad("BARO_PROMPT"), "NUL in a path");
        assert_eq!(refused(json!({"values": {"BARO_PROMPT": "x".repeat(4097)}})), bad("BARO_PROMPT"), "path over 4096 bytes");
        assert_eq!(refused(json!({"values": {"BARO_MODEL": "a b"}})), bad("BARO_MODEL"), "space in a build value");
        assert_eq!(refused(json!({"values": {"BARO_TMAX_HEADROOM_GB": "NaN"}})), bad("BARO_TMAX_HEADROOM_GB"), "float that is not finite");
        assert_eq!(refused(json!({"values": {"BARO_TMAX_HEADROOM_GB": "2.5"}})), bad("BARO_TMAX_HEADROOM_GB"), "float above max");
        assert_eq!(refused(json!({"values": {"BARO_TMAX": 32768}})), bad("BARO_TMAX"), "a number, not text");
        assert_eq!(refused(json!({"args": {"--engine": "x"}})), bad("--engine"), "a flag that is not a serve argument");
        assert_eq!(refused(json!({"args": {"--parallel": "0"}})), bad("--parallel"), "flag below min");
        assert_eq!(refused(json!({"restart": "yes"})).1, "invalid_request_error", "restart must be a bool");
        assert_eq!(refused(json!({"vals": {}})).1, "invalid_request_error", "a typo in a top-level field");
        assert_eq!(refused(json!([1])).1, "invalid_request_error", "not an object");
    }

    #[test]
    fn a_good_request_is_normalised() {
        let r = validate(&mini(), &json!({"values": {"BARO_TMAX": "32768", "BARO_SPEC": "true", "BARO_KVQ": "int8", "BARO_TMAX_HEADROOM_GB": "0.7", "BARO_PROMPT": null},
                                           "args": {"--warm": "false", "--parallel": "4"}, "restart": true})).ok().expect("valid");
        let v = |k: &str| r.values.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone());
        assert_eq!(v("BARO_SPEC"), Some(Some("1".into())), "bool is stored as 1");
        assert_eq!(v("BARO_TMAX"), Some(Some("32768".into())));
        assert_eq!(v("BARO_TMAX_HEADROOM_GB"), Some(Some("0.7".into())));
        assert_eq!(v("BARO_PROMPT"), Some(None), "null removes");
        assert_eq!(r.args.iter().find(|(n, _)| n == "--warm").map(|(_, v)| v.clone()), Some(Some("0".into())));
        assert!(r.restart && !r.force);
    }

    #[test]
    fn the_embedded_list_parses_and_its_range_is_enforced() {
        let d = parse_data(DATA).expect("embedded data");
        assert!(d.settings.len() >= 238 && d.args.contains_key("--parallel"), "{} settings", d.settings.len());
        assert_eq!(d.hash.len(), 16);
        let r = validate(&d, &json!({"values": {"BARO_TMAX": "100"}}));
        assert!(matches!(r, Err(ref e) if e.key.as_deref() == Some("BARO_TMAX")), "BARO_TMAX 100 is below the 16K floor");
        assert!(validate(&d, &json!({"values": {"BARO_TMAX": "32768"}})).is_ok());
        assert!(validate(&d, &json!({"values": {"sampling.temperature": "0.5"}})).is_err(), "a request field is refused");
    }

    #[test]
    fn a_secret_is_saved_and_never_shown() {
        let d = mini();
        let key = "BARO_STATE_HMAC_KEY";
        let dir = scratch("secret");
        let mut c = Cfg::build("127.0.0.1", &[(key.to_string(), "env-k3y".to_string())], false, &|_| None);
        c.file = dir.join("s.json");
        let app = crate::sse_tests::test_app();
        let mut h = headers("127.0.0.1:1", None);
        h.insert(header::CONTENT_TYPE, "application/json".parse().unwrap());
        let body = json!({"values": {key: "file-k3y", "BARO_TMAX": "32768"}}).to_string();
        let (answer, _) = handle_post(&app, &c, &d, &h, body.as_bytes(), &AtomicBool::new(false)).ok().expect("saved");
        assert_eq!((answer["saved"]["values"][key].as_str(), answer["saved"]["values"]["BARO_TMAX"].as_str()), (Some(MASK), Some("32768")));
        assert_eq!(read_saved(&c.file).values[key], "file-k3y", "the file holds the value");
        let shown = render(&app, &c, &d);
        assert_eq!((shown["saved"]["values"][key].as_str(), shown["env"][key].as_str()), (Some(MASK), Some(MASK)));
        let text = format!("{answer}{shown}");
        assert!(!text.contains("k3y"), "no answer holds a secret value");
        assert_eq!(refused(json!({"values": {key: MASK}})).2.as_deref(), Some(key), "the mask is not a value");
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn headers(host: &str, origin: Option<&str>) -> HeaderMap {
        let mut h = HeaderMap::new();
        h.insert(header::HOST, host.parse().unwrap());
        if let Some(o) = origin {
            h.insert(header::ORIGIN, o.parse().unwrap());
        }
        h
    }

    fn cfg_for(host: &str, write: Option<&str>) -> Cfg {
        let w = write.map(String::from);
        Cfg::build(host, &[], false, &move |k| if k == "BARO_SETTINGS_WRITE" { w.clone() } else { None })
    }

    #[test]
    fn origin_and_host() {
        let c = cfg_for("127.0.0.1", None);
        assert!(check_origin(&c, &headers("127.0.0.1:18481", None)).is_ok(), "no Origin (curl)");
        assert!(check_origin(&c, &headers("127.0.0.1:18481", Some("http://127.0.0.1:18481"))).is_ok(), "same origin");
        assert!(check_origin(&c, &headers("localhost:8080", Some("http://localhost:8080"))).is_ok());
        assert!(check_origin(&c, &headers("[::1]:8080", Some("http://[::1]:8080"))).is_ok());
        let e = check_origin(&c, &headers("127.0.0.1:18481", Some("http://evil.example"))).err().expect("foreign Origin");
        assert_eq!((e.code, e.ty), (StatusCode::FORBIDDEN, "bad_origin"));
        assert!(check_origin(&c, &headers("127.0.0.1:18481", Some("null"))).is_err(), "Origin null");
        assert!(check_origin(&c, &headers("evil.example:18481", None)).is_err(), "a rebound Host");
        assert!(check_origin(&c, &headers("evil.example", Some("http://evil.example"))).is_err(), "rebound Host with its own Origin");
        let mut lan = cfg_for("0.0.0.0", Some("1"));
        lan.hostname = "mybox".to_string();
        assert!(lan.write_ok && check_origin(&lan, &headers("192.168.1.5:8080", Some("http://192.168.1.5:8080"))).is_ok(), "owner opened writes: an IP literal");
        assert!(check_origin(&lan, &headers("[fe80::1]:8080", Some("http://[fe80::1]:8080"))).is_ok(), "an IPv6 literal");
        assert!(check_origin(&lan, &headers("MyBox.local:8080", Some("http://MyBox.local:8080"))).is_ok(), "this machine's own name");
        assert!(check_origin(&lan, &headers("192.168.1.5:8080", Some("http://other:8080"))).is_err(), "Origin still has to match");
        assert!(check_origin(&lan, &headers("evil.example:8080", Some("http://evil.example:8080"))).is_err(), "a rebound name is refused with writes opened too");
        let mut local = cfg_for("127.0.0.1", None);
        local.hostname = "mybox".to_string();
        assert!(check_origin(&local, &headers("192.168.1.5:8080", None)).is_err() && check_origin(&local, &headers("mybox:8080", None)).is_err(), "a loopback bind takes loopback names only");
    }

    #[test]
    fn writes_follow_the_bind_host_and_the_switch() {
        assert!(cfg_for("127.0.0.1", None).write_ok && cfg_for("::1", None).write_ok && cfg_for("localhost", None).write_ok);
        let lan = cfg_for("0.0.0.0", None);
        assert!(!lan.write_ok && lan.write_reason.contains("not loopback"), "a LAN bind refuses by default");
        assert!(cfg_for("0.0.0.0", Some("1")).write_ok);
        assert!(!cfg_for("127.0.0.1", Some("0")).write_ok, "BARO_SETTINGS_WRITE=0 wins");
    }

    #[test]
    fn restart_mode_comes_only_from_the_launcher_env() {
        let with = |v: Option<&str>, no_engine: bool| {
            let v = v.map(String::from);
            Cfg::build("127.0.0.1", &[], no_engine, &move |k| if k == "BARO_RELAUNCH" { v.clone() } else { None })
        };
        assert_eq!(with(Some(r#"["/r/tools/baro-settings.sh","serve-supervised"]"#), false).relaunch.len(), 2);
        assert!(with(None, false).relaunch.is_empty());
        assert!(with(Some("not json"), false).relaunch.is_empty());
        assert!(with(Some(r#"["only-one"]"#), false).relaunch.is_empty(), "one word is not a command with a verb");
        let c = with(Some(r#"["a","b"]"#), true);
        assert!(c.relaunch.is_empty() && c.restart_reason.contains("no LLM engine"), "an engine-less server never restarts");
    }

    #[test]
    fn busy_means_not_idle_or_queued() {
        assert!(!is_busy("idle", 0) && !is_busy("dead", 0) && !is_busy("none", 0));
        assert!(is_busy("busy", 1) && is_busy("idle", 2) && is_busy("stopping", 0) && is_busy("starting", 0));
    }

    fn scratch(name: &str) -> PathBuf {
        let d = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join(".work").join(format!("settings-test-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    #[test]
    fn save_writes_prev_then_file_in_mode_600() {
        use std::os::unix::fs::PermissionsExt;
        let dir = scratch("save");
        let file = dir.join("deep").join("settings.json");
        let req = |v: &[(&str, Option<&str>)]| Req { values: v.iter().map(|(k, x)| (k.to_string(), x.map(String::from))).collect(), args: vec![], restart: false, force: false };
        let d = mini();
        let (s1, ch1, _) = save(&d, &file, &req(&[("BARO_TMAX", Some("16384")), ("BARO_SPEC", Some("1"))])).expect("first save creates the parent");
        assert_eq!(ch1, vec!["BARO_TMAX", "BARO_SPEC"]);
        assert_eq!(s1.values["BARO_TMAX"], "16384");
        assert!(!side(&file, ".prev").exists(), "a save alone writes no rollback target");
        let (_, ch2, _) = save(&d, &file, &req(&[("BARO_TMAX", Some("32768")), ("BARO_SPEC", Some("1")), ("BARO_KVQ", None)])).expect("second save");
        assert_eq!(ch2, vec!["BARO_TMAX"], "an unchanged value and the removal of an absent key are not changes");
        let now = read_saved(&file);
        assert_eq!(now.values["BARO_TMAX"], "32768");
        let bytes = std::fs::read(&file).unwrap();
        let (s0, ch0, _) = save(&d, &file, &req(&[("BARO_TMAX", Some("32768"))])).expect("no change");
        assert!(ch0.is_empty() && s0.values["BARO_TMAX"] == "32768" && std::fs::read(&file).unwrap() == bytes, "a request that changes nothing writes nothing");
        let (s3, ch3, _) = save(&d, &file, &req(&[("BARO_SPEC", None)])).expect("remove");
        assert_eq!((ch3, s3.values.contains_key("BARO_SPEC")), (vec!["BARO_SPEC".to_string()], false), "null removes a saved key");
        // A file from another build: a key that is gone, a locked key and a request field leave at the next save.
        let gone = ["BARO", "GONE"].join("_");
        let stale = json!({"version": 1, "values": {gone.as_str(): "1", "BARO_RELAUNCH": "[]", "sampling.temperature": "1", "BARO_TMAX": "32768"}, "args": {"--old-flag": "1"}});
        std::fs::write(&file, stale.to_string()).unwrap();
        let (s4, ch4, mut dr4) = save(&d, &file, &req(&[])).expect("clean");
        dr4.sort();
        assert_eq!((ch4.len(), dr4), (0, vec!["--old-flag".to_string(), gone.clone(), "BARO_RELAUNCH".to_string(), "sampling.temperature".to_string()]));
        assert_eq!(s4.values.keys().collect::<Vec<_>>(), vec!["BARO_TMAX"], "only the key this build accepts stays");
        assert_eq!(read_saved(&file).values.len(), 1, "the cleaned file is written");
        // The rollback target is what this server runs with: nothing saved, or FILE.applied when it names this pid.
        write_rollback_target(&file).expect("prev");
        let prev1 = read_json(&side(&file, ".prev")).unwrap();
        assert!(prev1["values"].as_object().unwrap().is_empty() && prev1["pid"] == std::process::id(), "no applied file: the target is an empty file with this pid");
        std::fs::write(side(&file, ".applied"), json!({"values": {"BARO_TMAX": "24576"}, "args": {}, "pid": std::process::id()}).to_string()).unwrap();
        write_rollback_target(&file).expect("prev");
        assert_eq!(read_json(&side(&file, ".prev")).unwrap()["values"]["BARO_TMAX"], "24576", "the target is the applied file of this pid, not the saved file");
        std::fs::write(side(&file, ".applied"), json!({"values": {"BARO_TMAX": "65536"}, "args": {}, "pid": 1}).to_string()).unwrap();
        write_rollback_target(&file).expect("prev");
        assert!(read_json(&side(&file, ".prev")).unwrap()["values"].as_object().unwrap().is_empty(), "an applied file of another pid says nothing about this server");
        for p in [&file, &side(&file, ".prev")] {
            assert_eq!(std::fs::metadata(p).unwrap().permissions().mode() & 0o777, 0o600, "{}", p.display());
        }
        assert!(read_json(&file).unwrap()["saved_at"].as_str().unwrap().ends_with('Z'));
        assert!(std::fs::read_dir(file.parent().unwrap()).unwrap().all(|e| !e.unwrap().file_name().to_string_lossy().contains(".tmp")), "no temp file left");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_handler_refuses_in_order_and_writes_nothing() {
        let dir = scratch("post");
        let file = dir.join("s.json");
        let app = crate::sse_tests::test_app();
        let mut c = cfg_for("127.0.0.1", None);
        c.file = file.clone();
        let d = mini();
        let pending = AtomicBool::new(false);
        let mut h = headers("127.0.0.1:1", None);
        h.insert(header::CONTENT_TYPE, "application/json".parse().unwrap());
        let run = |c: &Cfg, h: &HeaderMap, body: &str| handle_post(&app, c, &d, h, body.as_bytes(), &pending).err().map(|e| (e.code.as_u16(), e.ty));
        assert_eq!(run(&c, &h, r#"{"values":{"BARO_TMAX":"12"}}"#), Some((400, "invalid_setting")));
        assert!(!file.exists(), "a refused request writes nothing");
        assert_eq!(run(&c, &h, "{").map(|e| e.0), Some(400), "not JSON");
        assert_eq!(run(&c, &h, r#"{"values":{"BARO_TMAX":"32768"},"restart":true}"#), Some((409, "restart_unavailable")), "no BARO_RELAUNCH");
        assert!(!file.exists(), "a refused restart writes nothing");
        let mut foreign = h.clone();
        foreign.insert(header::ORIGIN, "http://evil.example".parse().unwrap());
        assert_eq!(run(&c, &foreign, "{}"), Some((403, "bad_origin")));
        let mut plain = h.clone();
        plain.insert(header::CONTENT_TYPE, "text/plain".parse().unwrap());
        assert_eq!(run(&c, &plain, "{}"), Some((415, "invalid_request_error")), "a simple cross-site form post cannot reach the parser");
        let off = cfg_for("0.0.0.0", None);
        assert_eq!(run(&off, &h, "{}"), Some((403, "settings_write_disabled")), "step 1 comes before the Origin check");
        let ok = handle_post(&app, &c, &d, &h, br#"{"values":{"BARO_TMAX":"32768"}}"#, &pending).ok().expect("saved");
        assert_eq!((ok.0["restart"].as_str(), ok.1, ok.0["changed"][0].as_str()), (Some("not_requested"), false, Some("BARO_TMAX")));
        assert_eq!(read_saved(&file).values["BARO_TMAX"], "32768");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
