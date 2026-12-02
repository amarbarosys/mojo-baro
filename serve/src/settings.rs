//! GET /v1/settings: the setting list's server side (docs/design/settings-lane.md section 5, docs/settings-api.md).
//! The list is `serve/web/settings-data.json`, embedded at compile time and parsed once; the page, this module and
//! `tools/baro-settings.sh` read that one file. GET is open like `/health`.
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use axum::extract::State;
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
}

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
    pub no_engine: bool,
    pub file: PathBuf,
    pub relaunch: Vec<String>,
    pub restart_reason: String,
    pub write_ok: bool,
    pub write_reason: String,
    /// `BARO_SETTINGS_WRITE=1`: the owner opened writes, so the Host name check is skipped (Origin must still equal Host).
    pub write_forced: bool,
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
        Cfg { host: host.to_string(), engine_env: engine_env.to_vec(), no_engine, file, relaunch, restart_reason, write_ok, write_reason, write_forced: w == "1" }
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

impl Saved {
    pub fn json(&self) -> Value {
        json!({"values": self.values, "args": self.args, "saved_at": self.saved_at})
    }
}

/// What the running server was started with: `FILE.applied`, written by the supervisor with its child's pid. A file whose pid is not
/// this process is from an earlier server, so it says nothing about this one.
fn applied(file: &Path) -> Value {
    match read_json(&side(file, ".applied")) {
        Some(v) if v["pid"].as_u64() == Some(std::process::id() as u64) => json!({"values": v["values"], "args": v["args"]}),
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
            env.insert(k.clone(), Value::String(v));
        }
    }
    let l = &app.engine.limits;
    let no_engine = app.engine.pool_size() == 0;
    json!({
        "version": 1,
        "data_hash": d.hash,
        "write": {"enabled": c.write_ok, "reason": c.write_reason},
        "restart": {"mode": if c.relaunch.is_empty() { "none" } else { "relaunch" }, "reason": c.restart_reason, "command": c.relaunch},
        "file": c.file.display().to_string(),
        "saved": read_saved(&c.file).json(),
        "applied": applied(&c.file),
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
