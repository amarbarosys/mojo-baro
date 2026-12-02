//! One agent session: its grants, approval key, pending approval, event log and subscribers, session-scoped
//! MCP connections. The approval key is held here and goes nowhere else: not into an event, the audit file, a log
//! line or a prompt (it is also in `secrets`, so `redact` and `judge` treat it like any other secret).

use super::audit::Audit;
use agentkit::mcp::{Client, ToolDef};
use agentkit::profile::Profile;
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::{mpsc, oneshot};

pub struct Conn {
    pub client: Client,
    pub defs: Vec<ToolDef>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decision {
    Approve,
    Deny,
    Timeout,
    Cancelled,
}

impl Decision {
    pub fn word(self) -> &'static str {
        match self {
            Decision::Approve => "approve",
            Decision::Deny => "deny",
            Decision::Timeout => "timeout",
            Decision::Cancelled => "cancelled",
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum Resolve {
    Done,
    AlreadyResolved,
    Unknown,
}

struct Pending {
    id: String,
    approval: Value,
    tx: oneshot::Sender<Decision>,
}

#[derive(Default)]
struct Inner {
    running: bool,
    run: Option<String>,
    seq: u64,
    steps: u64,
    ms: u64,
    blobs: u64,
    cancelled: bool,
    pending: Option<Pending>,
    resolved: Vec<String>,
    subs: Vec<mpsc::UnboundedSender<Value>>,
    idle_since: Option<Instant>,
}

pub struct Session {
    pub id: String,
    pub profile: Arc<Profile>,
    pub grants: Vec<String>,
    pub ephemeral: bool,
    pub created_ms: u64,
    pub expires_ms: u64,
    key: String,
    secrets: Vec<String>,
    pub audit: Audit,
    inner: Mutex<Inner>,
    pub clients: tokio::sync::Mutex<HashMap<String, Arc<Conn>>>,
}

pub struct RunGuard {
    sess: Arc<Session>,
    started: Instant,
}

impl Drop for RunGuard {
    fn drop(&mut self) {
        self.sess.cancel();
        let mut g = self.sess.lock();
        g.running = false;
        g.run = None;
        g.ms += self.started.elapsed().as_millis() as u64;
        g.idle_since = Some(Instant::now());
    }
}

pub fn now_ms() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0)
}

/// `n` random bytes as hex, from the kernel. A failure is an error: a key must never fall back to something guessable.
pub fn random_hex(n: usize) -> Result<String, String> {
    use std::io::Read;
    let mut b = vec![0u8; n];
    std::fs::File::open("/dev/urandom").and_then(|mut f| f.read_exact(&mut b)).map_err(|e| format!("no random bytes: {e}"))?;
    Ok(b.iter().map(|x| format!("{x:02x}")).collect())
}

/// Equal without an early exit on the first differing byte.
pub fn same_key(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    let mut d = (a.len() ^ b.len()) as u8;
    for i in 0..a.len().min(b.len()) {
        d |= a[i] ^ b[i];
    }
    d == 0
}

/// Every string leaf of `v` through `agentkit::policy::redact`.
pub fn redact_value(v: &Value, secrets: &[String]) -> Value {
    match v {
        Value::String(s) => Value::String(agentkit::policy::redact(s, secrets)),
        Value::Array(a) => Value::Array(a.iter().map(|x| redact_value(x, secrets)).collect()),
        Value::Object(o) => Value::Object(o.iter().map(|(k, x)| (k.clone(), redact_value(x, secrets))).collect()),
        other => other.clone(),
    }
}

impl Session {
    pub fn new(base: &std::path::Path, profile: Arc<Profile>, grants: Vec<String>, ephemeral: bool, ttl: Duration) -> Result<Session, String> {
        let id = format!("{}{}", if ephemeral { "e-" } else { "s-" }, random_hex(12)?);
        let key = random_hex(24)?;
        let audit = Audit::create(base, &id).map_err(|e| format!("audit dir: {e}"))?;
        let mut secrets: Vec<String> = profile.secrets.iter().filter(|s| !s.is_empty()).cloned().collect();
        secrets.push(key.clone());
        let created_ms = now_ms();
        Ok(Session {
            id,
            profile,
            grants,
            ephemeral,
            created_ms,
            expires_ms: created_ms + ttl.as_millis() as u64,
            key,
            secrets,
            audit,
            inner: Mutex::new(Inner { idle_since: Some(Instant::now()), ..Default::default() }),
            clients: Default::default(),
        })
    }

    /// The key, once, for the creator of the session. Callers must not store or log it.
    pub fn take_key_for_creator(&self) -> String {
        self.key.clone()
    }

    pub fn key_matches(&self, presented: &str) -> bool {
        same_key(&self.key, presented)
    }

    /// Strings no tool argument may contain and no output may show: the profile's secrets and the approval key.
    pub fn secrets(&self) -> &[String] {
        &self.secrets
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn subscribe(&self) -> mpsc::UnboundedReceiver<Value> {
        let (tx, rx) = mpsc::unbounded_channel();
        self.lock().subs.push(tx);
        rx
    }

    /// Stamps `seq`, `ts`, `session`, `run`, `type` in front of `fields`, redacts, writes the audit line, fans out.
    pub fn emit(&self, run: &str, kind: &str, fields: Value) -> Value {
        let mut g = self.lock();
        g.seq += 1;
        let mut o = Map::new();
        o.insert("seq".into(), json!(g.seq));
        o.insert("ts".into(), json!(now_ms()));
        o.insert("session".into(), json!(self.id));
        o.insert("run".into(), json!(run));
        o.insert("type".into(), json!(kind));
        if let Value::Object(f) = fields {
            for (k, v) in f {
                o.insert(k, v);
            }
        }
        let ev = redact_value(&Value::Object(o), &self.secrets);
        if let Err(e) = self.audit.append(&ev.to_string()) {
            eprintln!("agent: audit write failed for {}: {e}", self.id);
        }
        g.subs.retain(|s| s.send(ev.clone()).is_ok());
        ev
    }

    /// Marks the session running; the guard it returns ends the run when dropped, also when the client hangs up.
    pub fn begin_run(self: &Arc<Self>, run: &str) -> Option<RunGuard> {
        let mut g = self.lock();
        if g.running {
            return None;
        }
        g.running = true;
        g.cancelled = false;
        g.run = Some(run.to_string());
        Some(RunGuard { sess: self.clone(), started: Instant::now() })
    }

    pub fn steps_used(&self) -> u64 {
        self.lock().steps
    }

    pub fn add_steps(&self, n: u64) {
        self.lock().steps += n;
    }

    pub fn cancelled(&self) -> bool {
        self.lock().cancelled
    }

    pub fn running(&self) -> bool {
        self.lock().running
    }

    /// Cancels the running run and answers a waiting approval with `cancelled`.
    pub fn cancel(&self) {
        let mut g = self.lock();
        g.cancelled = true;
        if let Some(p) = g.pending.take() {
            g.resolved.push(p.id.clone());
            let _ = p.tx.send(Decision::Cancelled);
        }
    }

    pub fn next_blob_id(&self) -> String {
        let mut g = self.lock();
        g.blobs += 1;
        format!("b{}", g.blobs)
    }

    pub fn idle_for(&self) -> Option<Duration> {
        let g = self.lock();
        if g.running { None } else { g.idle_since.map(|t| t.elapsed()) }
    }

    pub fn info(&self) -> Value {
        let g = self.lock();
        json!({"session": self.id, "profile": self.profile.name, "grants": self.grants,
               "state": if g.running { "running" } else { "idle" }, "created_at": self.created_ms,
               "pending": g.pending.as_ref().map(|p| vec![p.approval.clone()]).unwrap_or_default(),
               "used": {"steps": g.steps, "seconds": g.ms / 1000}, "last_seq": g.seq})
    }

    /// Emits `approval_required`, then waits for one decision: `resolve` from the approvals route, the timeout, or a cancel.
    pub async fn ask(&self, run: &str, step: u64, approval: Value, wait: Duration) -> Decision {
        let id = approval["id"].as_str().unwrap_or("").to_string();
        let (tx, rx) = oneshot::channel();
        {
            let mut g = self.lock();
            if g.cancelled {
                return Decision::Cancelled;
            }
            g.pending = Some(Pending { id: id.clone(), approval: approval.clone(), tx });
        }
        self.emit(run, "approval_required", json!({"step": step, "approval": approval}));
        let decision = match tokio::time::timeout(wait, rx).await {
            Ok(Ok(d)) => d,
            Ok(Err(_)) => Decision::Cancelled,
            Err(_) => {
                let mut g = self.lock();
                match g.pending.take() {
                    Some(p) if p.id == id => {
                        g.resolved.push(id.clone());
                        Decision::Timeout
                    }
                    other => {
                        g.pending = other;
                        Decision::Timeout
                    }
                }
            }
        };
        self.emit(run, "approval_resolved", json!({"id": id, "decision": decision.word()}));
        decision
    }

    /// The approvals route: one decision for the pending approval `aid`.
    pub fn resolve(&self, aid: &str, d: Decision) -> Resolve {
        let mut g = self.lock();
        if g.pending.as_ref().is_some_and(|p| p.id == aid) {
            let p = g.pending.take().expect("checked above");
            g.resolved.push(p.id);
            let _ = p.tx.send(d);
            Resolve::Done
        } else if g.resolved.iter().any(|r| r == aid) {
            Resolve::AlreadyResolved
        } else {
            Resolve::Unknown
        }
    }

    /// Stops the session's own MCP servers (process groups); they start again on the next run.
    pub async fn close_clients(&self) {
        let conns: Vec<Arc<Conn>> = self.clients.lock().await.drain().map(|(_, c)| c).collect();
        for c in conns {
            if let Ok(c) = Arc::try_unwrap(c) {
                c.client.close().await;
            }
        }
    }

    /// Answers a pending approval with `cancelled` and stops the session's servers.
    pub async fn close(&self) {
        self.cancel();
        self.close_clients().await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn profile() -> Arc<Profile> {
        Arc::new(Profile {
            name: "t".into(),
            description: String::new(),
            max_steps: 4,
            max_seconds: 60,
            max_result_chars: 1000,
            max_total_result_chars: 4000,
            system: None,
            servers: Vec::new(),
            secrets: vec![String::new(), "tok-SECRET".into()],
        })
    }

    fn scratch(tag: &str) -> std::path::PathBuf {
        let p = std::env::temp_dir().join(format!("baro-sess-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        p
    }

    #[test]
    fn keys_compare_whole_and_ids_differ() {
        assert!(same_key("abc", "abc") && !same_key("abc", "abd") && !same_key("abc", "ab") && !same_key("", "a"));
        assert_ne!(random_hex(8).unwrap(), random_hex(8).unwrap());
        assert_eq!(random_hex(16).unwrap().len(), 32);
    }

    #[test]
    fn events_carry_the_stamp_and_never_the_key_or_a_secret() {
        let base = scratch("emit");
        let s = Session::new(&base, profile(), vec![], false, Duration::from_secs(60)).unwrap();
        let key = s.take_key_for_creator();
        let mut rx = s.subscribe();
        let ev = s.emit("r1", "tool_call", json!({"step": 1, "args": {"q": format!("x {key} y tok-SECRET z")}}));
        assert_eq!(ev["seq"], 1);
        assert_eq!(ev["type"], "tool_call");
        assert_eq!(ev["session"], s.id.as_str());
        let line = ev.to_string();
        assert!(!line.contains(&key) && !line.contains("tok-SECRET"), "{line}");
        assert_eq!(rx.try_recv().unwrap()["seq"], 1);
        let file = std::fs::read_to_string(s.audit.dir().join("audit.jsonl")).unwrap();
        assert!(!file.contains(&key) && !file.contains("tok-SECRET"));
        assert!(s.secrets().iter().all(|x| !x.is_empty()), "an empty secret would block every call");
        let _ = std::fs::remove_dir_all(&base);
    }

    #[tokio::test]
    async fn one_decision_resolves_and_the_second_is_a_conflict() {
        let base = scratch("ask");
        let s = Arc::new(Session::new(&base, profile(), vec![], false, Duration::from_secs(60)).unwrap());
        let s2 = s.clone();
        let waiter = tokio::spawn(async move { s2.ask("r1", 1, json!({"id": "a1", "tool": "t"}), Duration::from_secs(5)).await });
        while s.info()["pending"].as_array().unwrap().is_empty() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert_eq!(s.resolve("zz", Decision::Approve), Resolve::Unknown);
        assert_eq!(s.resolve("a1", Decision::Approve), Resolve::Done);
        assert_eq!(s.resolve("a1", Decision::Deny), Resolve::AlreadyResolved);
        assert_eq!(waiter.await.unwrap(), Decision::Approve);
        let _ = std::fs::remove_dir_all(&base);
    }

    #[tokio::test]
    async fn timeout_and_cancel_end_the_wait() {
        let base = scratch("wait");
        let s = Arc::new(Session::new(&base, profile(), vec![], false, Duration::from_secs(60)).unwrap());
        assert_eq!(s.ask("r1", 1, json!({"id": "a1"}), Duration::from_millis(30)).await, Decision::Timeout);
        assert_eq!(s.resolve("a1", Decision::Approve), Resolve::AlreadyResolved);
        let s2 = s.clone();
        let waiter = tokio::spawn(async move { s2.ask("r1", 2, json!({"id": "a2"}), Duration::from_secs(5)).await });
        while s.info()["pending"].as_array().unwrap().is_empty() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        s.cancel();
        assert_eq!(waiter.await.unwrap(), Decision::Cancelled);
        assert!(s.cancelled());
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn one_run_at_a_time() {
        let base = scratch("run");
        let s = Session::new(&base, profile(), vec![], true, Duration::from_secs(60)).unwrap();
        let s = Arc::new(s);
        let g = s.begin_run("r1").expect("first run starts");
        assert!(s.begin_run("r2").is_none());
        assert!(s.idle_for().is_none());
        s.add_steps(2);
        drop(g);
        assert!(s.running() == false && s.idle_for().is_some());
        assert_eq!(s.info()["used"]["steps"], 2);
        assert!(s.begin_run("r2").is_some());
        assert!(s.id.starts_with("e-"));
        let _ = std::fs::remove_dir_all(&base);
    }
}
