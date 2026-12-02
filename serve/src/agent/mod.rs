//! Agent mode: the server offers tools to the model, runs the calls itself and loops until the model answers
//! (docs/design/agent-lane.md sections 7 and 8). baro-serve holds no tool-specific code: tools are MCP servers named
//! in `profiles/agent/*.toml`, read through `agentkit`; this module is the policy around them. The BARO_AGENT*
//! variables are read in `main.rs` (`agent_cfg`) so the settings checks see them.

use super::*;
use agentkit::profile::{self, Grant, Profile, ServerEntry};
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

pub mod audit;
pub mod backend;
pub mod http;
pub mod run;
pub mod session;
#[cfg(test)]
mod tests;

pub use backend::{ChatBackend, RealBackend};
use session::{Conn, Session};

pub struct Cfg {
    /// BARO_AGENT: profile for requests without the field and the suffix; None = agent mode is opt-in per request.
    pub default: Option<String>,
    pub profiles_dir: PathBuf,
    /// BARO_AGENT_HOST=1: servers with `grant = "session"` can be granted at all.
    pub host: bool,
    pub dir: PathBuf,
    pub max_steps: u32,
    pub max_seconds: u32,
    pub approval_wait: Duration,
    pub idle: Duration,
    pub session_ttl: Duration,
}

pub struct Agent {
    pub cfg: Cfg,
    pub port: u16,
    /// `127.0.0.1:PORT`, `localhost:PORT`, `[::1]:PORT` and the bind address: what `judge` treats as this server.
    pub self_addrs: Vec<String>,
    sessions: Mutex<HashMap<String, Arc<Session>>>,
    pool: tokio::sync::Mutex<HashMap<String, Arc<Conn>>>,
}

static GLOBAL: OnceLock<Arc<Agent>> = OnceLock::new();

/// Called once by `main`; before it (and in unit tests of the old routes) `global` is None and every request takes the old path.
pub fn install(a: Arc<Agent>) {
    let _ = GLOBAL.set(a);
}

pub fn global() -> Option<&'static Arc<Agent>> {
    GLOBAL.get()
}

pub fn valid_name(s: &str) -> bool {
    !s.is_empty() && s.len() <= 64 && !s.starts_with('.') && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-' || b == b'.')
}

fn api(code: StatusCode, msg: impl Into<String>) -> ApiError {
    ApiError::Plain(code, msg.into())
}

/// What the request asked for after `select`.
#[derive(Debug, PartialEq)]
pub struct Selection {
    pub profile: String,
    pub session: Option<String>,
    pub max_steps: Option<u32>,
    pub max_seconds: Option<u32>,
}

/// The switch of design 7.1: body field `agent`, else model suffix `+agent[:NAME]`, else BARO_AGENT. The suffix is cut
/// from `body.model` whenever it is there. A body with none of the three is not touched: the old path, byte for byte.
pub fn select(body: &mut Value, cfg: &Cfg) -> Result<Option<Selection>, ApiError> {
    let mut suffix: Option<Option<String>> = None;
    if let Some(m) = body.get("model").and_then(Value::as_str) {
        if let Some(cut) = m.strip_suffix("+agent") {
            suffix = Some(None);
            body["model"] = json!(cut);
        } else if let Some(pos) = m.rfind("+agent:") {
            let name = m[pos + "+agent:".len()..].to_string();
            if !valid_name(&name) {
                return Err(bad("model suffix +agent:NAME needs a profile name of letters, digits, _, - and ."));
            }
            suffix = Some(Some(name));
            body["model"] = json!(&m[..pos]);
        }
    }
    let suffix_profile = suffix.clone().flatten();
    let fallback = || suffix_profile.clone().or_else(|| cfg.default.clone()).unwrap_or_else(|| "default".into());
    let field = body.get("agent").cloned().filter(|v| !v.is_null());
    let sel = match field {
        Some(Value::Bool(false)) => {
            body.as_object_mut().map(|o| o.remove("agent"));
            return Ok(None);
        }
        Some(Value::Bool(true)) => Selection { profile: "default".into(), session: None, max_steps: None, max_seconds: None },
        Some(Value::String(name)) => Selection { profile: name, session: None, max_steps: None, max_seconds: None },
        Some(Value::Object(o)) => {
            let num = |k: &str| o.get(k).and_then(Value::as_u64).map(|n| n.min(u32::MAX as u64) as u32);
            Selection {
                profile: o.get("profile").and_then(Value::as_str).map(String::from).unwrap_or_else(fallback),
                session: o.get("session").and_then(Value::as_str).map(String::from),
                max_steps: num("max_steps"),
                max_seconds: num("max_seconds"),
            }
        }
        Some(_) => return Err(bad("agent: false, true, a profile name or {\"profile\",\"session\",\"max_steps\",\"max_seconds\"}")),
        None if suffix.is_some() || cfg.default.is_some() => {
            Selection { profile: fallback(), session: None, max_steps: None, max_seconds: None }
        }
        None => return Ok(None),
    };
    if !valid_name(&sel.profile) {
        return Err(bad("agent profile names use letters, digits, _, - and ."));
    }
    Ok(Some(sel))
}

impl Agent {
    pub fn new(cfg: Cfg, port: u16, bind: &str) -> Agent {
        let mut self_addrs = vec![format!("127.0.0.1:{port}"), format!("localhost:{port}"), format!("[::1]:{port}")];
        if !bind.is_empty() && !self_addrs.iter().any(|a| a == bind) {
            self_addrs.push(bind.to_string());
        }
        Agent { cfg, port, self_addrs, sessions: Default::default(), pool: Default::default() }
    }

    pub fn health(&self) -> Value {
        json!({"default": self.cfg.default, "host": self.cfg.host,
               "sessions": self.sessions.lock().unwrap_or_else(|e| e.into_inner()).len()})
    }

    pub fn config(&self) -> Value {
        json!({"default": self.cfg.default, "host": self.cfg.host, "profiles_dir": self.cfg.profiles_dir,
               "limits": {"max_steps": self.cfg.max_steps, "max_seconds": self.cfg.max_seconds}})
    }

    fn profiles_dir(&self) -> Result<&std::path::Path, ApiError> {
        if self.cfg.profiles_dir.is_dir() {
            Ok(&self.cfg.profiles_dir)
        } else {
            Err(bad(format!("no agent profiles directory at {}: set BARO_AGENT_PROFILES", self.cfg.profiles_dir.display())))
        }
    }

    /// One profile from its file, read on each use so an edit applies to the next session.
    pub fn profile(&self, name: &str) -> Result<Arc<Profile>, ApiError> {
        let dir = self.profiles_dir()?;
        let path = dir.join(format!("{name}.toml"));
        if !valid_name(name) || !path.is_file() {
            return Err(bad(format!("unknown agent profile {name}")));
        }
        profile::load(&path).map(Arc::new).map_err(|e| bad(format!("agent profile {name}: {e}")))
    }

    pub fn profiles(&self) -> Result<Value, ApiError> {
        let dir = self.profiles_dir()?;
        let mut rows: Vec<(String, Result<Profile, String>)> = profile::load_dir(dir);
        rows.sort_by(|a, b| a.0.cmp(&b.0));
        Ok(Value::Array(
            rows.into_iter()
                .map(|(name, r)| match r {
                    Err(e) => json!({"name": name, "error": e}),
                    Ok(p) => json!({"name": p.name, "description": p.description, "max_steps": p.max_steps, "max_seconds": p.max_seconds,
                        "servers": p.servers.iter().map(|s| json!({"name": s.spec.name,
                            "grant": if s.grant == Grant::Open { "open" } else { "session" },
                            "tools": s.tools.iter().map(|t| json!({"name": format!("{}{}", s.prefix, t.name),
                                "class": if t.class == profile::Class::Read { "read" } else { "mutate" }})).collect::<Vec<_>>()}))
                            .collect::<Vec<_>>()}),
                })
                .collect(),
        ))
    }

    fn new_session(&self, profile: Arc<Profile>, grants: Vec<String>, ephemeral: bool) -> Result<Arc<Session>, ApiError> {
        let s = Session::new(&self.cfg.dir, profile, grants, ephemeral, if ephemeral { self.cfg.idle } else { self.cfg.session_ttl })
            .map(Arc::new)
            .map_err(|e| api(StatusCode::INTERNAL_SERVER_ERROR, e))?;
        self.sessions.lock().unwrap_or_else(|e| e.into_inner()).insert(s.id.clone(), s.clone());
        Ok(s)
    }

    /// `POST /v1/agent/sessions`: grants need BARO_AGENT_HOST=1 and must name `grant = "session"` servers of the profile.
    pub fn create_session(&self, profile_name: &str, grants: Vec<String>) -> Result<Arc<Session>, ApiError> {
        if !grants.is_empty() && !self.cfg.host {
            return Err(api(StatusCode::FORBIDDEN, "host tools are off: start baro-serve with BARO_AGENT_HOST=1 to grant them"));
        }
        let profile = self.profile(profile_name)?;
        for g in &grants {
            if !profile.servers.iter().any(|s| s.spec.name == *g && s.grant == Grant::Session) {
                return Err(bad(format!("grant {g}: profile {profile_name} has no server with grant = \"session\" of that name")));
            }
        }
        let mut grants = grants;
        grants.dedup();
        self.new_session(profile, grants, false)
    }

    fn ephemeral(&self, profile_name: &str) -> Result<Arc<Session>, ApiError> {
        let profile = self.profile(profile_name)?;
        self.new_session(profile, Vec::new(), true)
    }

    pub fn session(&self, id: &str) -> Option<Arc<Session>> {
        self.sessions.lock().unwrap_or_else(|e| e.into_inner()).get(id).cloned()
    }

    pub async fn delete_session(&self, id: &str) -> bool {
        let s = self.sessions.lock().unwrap_or_else(|e| e.into_inner()).remove(id);
        match s {
            Some(s) => {
                s.close().await;
                true
            }
            None => false,
        }
    }

    /// The connection for a server entry: open servers are shared and start on first use, session servers belong to the session.
    pub async fn conn(&self, sess: &Session, entry: &ServerEntry) -> Result<Arc<Conn>, String> {
        if entry.grant == Grant::Open {
            let key = format!("{:?}", entry.spec);
            let mut pool = self.pool.lock().await;
            if let Some(c) = pool.get(&key) {
                return Ok(c.clone());
            }
            let c = connect(entry).await?;
            pool.insert(key, c.clone());
            Ok(c)
        } else {
            let mut m = sess.clients.lock().await;
            if let Some(c) = m.get(&entry.spec.name) {
                return Ok(c.clone());
            }
            let c = connect(entry).await?;
            m.insert(entry.spec.name.clone(), c.clone());
            Ok(c)
        }
    }

    /// A connection that failed at the transport is dropped; the next call starts the server again.
    pub async fn evict(&self, sess: &Session, entry: &ServerEntry) {
        let dead = if entry.grant == Grant::Open {
            self.pool.lock().await.remove(&format!("{:?}", entry.spec))
        } else {
            sess.clients.lock().await.remove(&entry.spec.name)
        };
        if let Some(c) = dead.and_then(|c| Arc::try_unwrap(c).ok()) {
            c.client.close().await;
        }
    }

    /// Session servers of an idle session stop (they start again on the next run); expired sessions and idle
    /// ephemeral ones leave the table (their audit stays on disk).
    pub async fn reap(&self) {
        let all: Vec<Arc<Session>> = self.sessions.lock().unwrap_or_else(|e| e.into_inner()).values().cloned().collect();
        for s in all {
            let idle = s.idle_for().unwrap_or_default();
            if (s.ephemeral && idle > self.cfg.idle) || (now_ms_u64() > s.expires_ms && !s.running()) {
                self.delete_session(&s.id).await;
            } else if idle > self.cfg.idle {
                s.close_clients().await;
            }
        }
    }

    pub fn spawn_reaper(self: &Arc<Self>) {
        let me = self.clone();
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(Duration::from_secs(30)).await;
                me.reap().await;
            }
        });
    }

    pub async fn shutdown(&self) {
        let ids: Vec<String> = self.sessions.lock().unwrap_or_else(|e| e.into_inner()).keys().cloned().collect();
        for id in ids {
            self.delete_session(&id).await;
        }
        let pool: Vec<Arc<Conn>> = self.pool.lock().await.drain().map(|(_, c)| c).collect();
        for c in pool {
            if let Ok(c) = Arc::try_unwrap(c) {
                c.client.close().await;
            }
        }
    }
}

fn now_ms_u64() -> u64 {
    session::now_ms()
}

async fn connect(entry: &ServerEntry) -> Result<Arc<Conn>, String> {
    let client = agentkit::mcp::Client::connect(&entry.spec).await.map_err(|e| format!("{}: {e}", entry.spec.name))?;
    let defs = client.list_tools().await.map_err(|e| format!("{}: {e}", entry.spec.name))?;
    Ok(Arc::new(Conn { client, defs }))
}

/// One agent request: `POST /v1/chat/completions` after `select` said yes.
pub async fn chat<B: ChatBackend>(agent: Arc<Agent>, backend: B, sel: Selection, body: Value) -> Result<Response, ApiError> {
    if body.get("messages").and_then(Value::as_array).is_none_or(|m| m.is_empty()) {
        return Err(bad("messages is empty"));
    }
    let sess = match &sel.session {
        Some(id) => {
            let s = agent.session(id).ok_or_else(|| api(StatusCode::NOT_FOUND, format!("unknown agent session {id}")))?;
            if body["agent"].get("profile").and_then(Value::as_str).is_some_and(|p| p != s.profile.name) {
                return Err(bad(format!("session {id} runs profile {}", s.profile.name)));
            }
            s
        }
        None => agent.ephemeral(&sel.profile)?,
    };
    let run_id = format!("r-{}", session::random_hex(6).map_err(|e| api(StatusCode::INTERNAL_SERVER_ERROR, e))?);
    let guard = sess
        .begin_run(&run_id)
        .ok_or_else(|| api(StatusCode::CONFLICT, format!("session {} is already running a request", sess.id)))?;
    let cap = |profile: u32, env: u32, req: Option<u32>| profile.min(env).min(req.unwrap_or(u32::MAX));
    let opts = run::RunOpts {
        run: run_id,
        max_steps: cap(sess.profile.max_steps, agent.cfg.max_steps, sel.max_steps),
        max_seconds: cap(sess.profile.max_seconds, agent.cfg.max_seconds, sel.max_seconds),
    };
    if body.get("stream") == Some(&json!(true)) {
        return Ok(run::stream(agent, sess, backend, body, opts, guard));
    }
    let out = run::run(&agent, &sess, &backend, body, opts, None).await;
    drop(guard);
    Ok(run::response(out))
}
