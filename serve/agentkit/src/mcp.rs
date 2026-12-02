//! Client for MCP tools (protocol 2024-11-05, 2025-03-26, 2025-06-18: tools/list and tools/call are the same).
//!
//! Two transports. Stdio: newline-delimited JSON-RPC, child in its own process group, environment cleared
//! except PATH HOME LANG and the names the profile passes, stderr to a log file. Streamable HTTP: one POST per
//! message, `Mcp-Session-Id` of initialize echoed, reply read as JSON or as a server-sent event stream.
//! One `Client` has one request in flight; a late reply to a timed-out request is skipped by id.

use serde_json::{json, Value};
use std::path::PathBuf;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::Mutex;

const PROTOCOL: &str = "2025-06-18";
const DEFAULT_STARTUP_MS: u64 = 10_000;
const DEFAULT_CALL_MS: u64 = 60_000;
/// One reply (a line on stdio, a body or event on HTTP) larger than this is a transport error, not memory growth.
const MAX_MESSAGE_BYTES: usize = 64 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq)]
pub enum Transport {
    Stdio { command: Vec<String> },
    Http { url: String, headers: Vec<(String, String)> },
}

#[derive(Debug, Clone, PartialEq)]
pub struct ServerSpec {
    pub name: String,
    pub transport: Transport,
    pub env: Vec<(String, String)>,
    pub cwd: Option<PathBuf>,
    pub startup_ms: u64,
    pub call_ms: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ToolDef {
    pub name: String,
    pub description: String,
    pub input_schema: Value,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Content {
    Text(String),
    Image { mime: String, data_b64: String },
}

#[derive(Debug, Clone, PartialEq)]
pub struct CallResult {
    pub is_error: bool,
    pub content: Vec<Content>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum McpError {
    Spawn(String),
    Transport(String),
    Timeout,
    Protocol(String),
    Rpc { code: i64, message: String },
}

impl std::fmt::Display for McpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            McpError::Spawn(m) => write!(f, "spawn: {m}"),
            McpError::Transport(m) => write!(f, "transport: {m}"),
            McpError::Timeout => write!(f, "timeout"),
            McpError::Protocol(m) => write!(f, "protocol: {m}"),
            McpError::Rpc { code, message } => write!(f, "rpc {code}: {message}"),
        }
    }
}

impl std::error::Error for McpError {}

struct StdioBackend {
    child: Child,
    stdin: Option<ChildStdin>,
    out: BufReader<ChildStdout>,
    pending: Vec<u8>,
    pgid: i32,
}

impl Drop for StdioBackend {
    fn drop(&mut self) {
        if self.pgid > 0 {
            unsafe {
                libc::kill(-self.pgid, libc::SIGKILL);
            }
        }
    }
}

struct HttpBackend {
    cli: reqwest::Client,
    url: String,
    headers: Vec<(String, String)>,
    session: Option<String>,
}

enum Backend {
    Stdio(StdioBackend),
    Http(HttpBackend),
}

struct Inner {
    next_id: u64,
    backend: Backend,
}

/// One connected MCP server. `server_info()` returns the whole `initialize` result
/// (`serverInfo`, `protocolVersion`, `capabilities`, `instructions`).
pub struct Client {
    info: Value,
    call_ms: u64,
    inner: Mutex<Inner>,
}

fn ms(v: u64, default: u64) -> Duration {
    Duration::from_millis(if v == 0 { default } else { v })
}

fn log_file(name: &str) -> std::process::Stdio {
    let dir = match std::env::var_os("BARO_AGENT_DIR") {
        Some(d) => PathBuf::from(d).join("logs"),
        None => PathBuf::from(std::env::var_os("HOME").unwrap_or_default()).join(".cache/baro/agent/logs"),
    };
    let safe: String = name.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' }).collect();
    let open = || -> std::io::Result<std::fs::File> {
        std::fs::create_dir_all(&dir)?;
        std::fs::OpenOptions::new().create(true).append(true).open(dir.join(format!("{safe}.stderr.log")))
    };
    match open() {
        Ok(f) => std::process::Stdio::from(f),
        Err(_) => std::process::Stdio::null(),
    }
}

fn spawn_stdio(spec: &ServerSpec, command: &[String]) -> Result<StdioBackend, McpError> {
    let (prog, args) = command.split_first().ok_or_else(|| McpError::Spawn("empty command".into()))?;
    let mut cmd = Command::new(prog);
    cmd.args(args).env_clear();
    for k in ["PATH", "HOME", "LANG"] {
        if let Ok(v) = std::env::var(k) {
            cmd.env(k, v);
        }
    }
    for (k, v) in &spec.env {
        cmd.env(k, v);
    }
    if let Some(d) = &spec.cwd {
        cmd.current_dir(d);
    }
    cmd.stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(log_file(&spec.name))
        .process_group(0)
        .kill_on_drop(true);
    let mut child = cmd.spawn().map_err(|e| McpError::Spawn(format!("{prog}: {e}")))?;
    let pgid = child.id().map(|p| p as i32).unwrap_or(0);
    let stdin = child.stdin.take();
    let stdout = child.stdout.take().ok_or_else(|| McpError::Spawn("no stdout".into()))?;
    Ok(StdioBackend { child, stdin, out: BufReader::new(stdout), pending: Vec::new(), pgid })
}

impl StdioBackend {
    async fn write_line(&mut self, v: &Value) -> Result<(), McpError> {
        let stdin = self.stdin.as_mut().ok_or_else(|| McpError::Transport("stdin closed".into()))?;
        let mut line = v.to_string();
        line.push('\n');
        stdin.write_all(line.as_bytes()).await.map_err(|e| McpError::Transport(format!("write: {e}")))?;
        stdin.flush().await.map_err(|e| McpError::Transport(format!("flush: {e}")))
    }

    /// Cancel safe: bytes read so far stay in `pending` when the future is dropped by a timeout.
    async fn read_line(&mut self) -> Result<Vec<u8>, McpError> {
        loop {
            if let Some(i) = self.pending.iter().position(|&b| b == b'\n') {
                let mut line: Vec<u8> = self.pending.drain(..=i).collect();
                line.pop();
                return Ok(line);
            }
            let chunk = self.out.fill_buf().await.map_err(|e| McpError::Transport(format!("read: {e}")))?;
            if chunk.is_empty() {
                return Err(McpError::Transport("server closed stdout".into()));
            }
            let n = chunk.len();
            self.pending.extend_from_slice(chunk);
            self.out.consume(n);
            if self.pending.len() > MAX_MESSAGE_BYTES && !self.pending.contains(&b'\n') {
                return Err(McpError::Transport(format!("server line over {MAX_MESSAGE_BYTES} bytes")));
            }
        }
    }

    async fn exchange(&mut self, id: u64, msg: &Value) -> Result<Value, McpError> {
        self.write_line(msg).await?;
        loop {
            let line = self.read_line().await?;
            let Ok(v) = serde_json::from_slice::<Value>(&line) else { continue };
            if v.get("method").is_some() {
                if let Some(rid) = v.get("id") {
                    let reply = if v["method"] == "ping" {
                        json!({"jsonrpc": "2.0", "id": rid, "result": {}})
                    } else {
                        json!({"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": "method not found"}})
                    };
                    self.write_line(&reply).await?;
                }
                continue;
            }
            if v.get("id") == Some(&json!(id)) {
                return rpc_result(v);
            }
        }
    }

    async fn close(&mut self) {
        self.stdin.take();
        let _ = tokio::time::timeout(Duration::from_millis(300), self.child.wait()).await;
        if self.pgid > 0 {
            unsafe {
                libc::kill(-self.pgid, libc::SIGKILL);
            }
        }
        let _ = self.child.wait().await;
        self.pgid = 0;
    }
}

fn rpc_result(v: Value) -> Result<Value, McpError> {
    if let Some(e) = v.get("error") {
        return Err(McpError::Rpc {
            code: e.get("code").and_then(Value::as_i64).unwrap_or(0),
            message: e.get("message").and_then(Value::as_str).unwrap_or("").to_string(),
        });
    }
    match v.get("result") {
        Some(r) => Ok(r.clone()),
        None => Err(McpError::Protocol("reply has neither result nor error".into())),
    }
}

impl HttpBackend {
    async fn post(&mut self, msg: &Value) -> Result<reqwest::Response, McpError> {
        let mut rb = self
            .cli
            .post(&self.url)
            .header("Content-Type", "application/json")
            .header("Accept", "application/json, text/event-stream")
            .header("MCP-Protocol-Version", PROTOCOL);
        for (k, v) in &self.headers {
            rb = rb.header(k.as_str(), v.as_str());
        }
        if let Some(s) = &self.session {
            rb = rb.header("Mcp-Session-Id", s.as_str());
        }
        let resp = rb.body(msg.to_string()).send().await.map_err(|e| McpError::Transport(format!("http: {e}")))?;
        if self.session.is_none() {
            if let Some(s) = resp.headers().get("mcp-session-id").and_then(|h| h.to_str().ok()) {
                self.session = Some(s.to_string());
            }
        }
        let status = resp.status();
        if !status.is_success() {
            return Err(McpError::Transport(format!("http status {}", status.as_u16())));
        }
        Ok(resp)
    }

    async fn notify(&mut self, msg: &Value) -> Result<(), McpError> {
        self.post(msg).await.map(|_| ())
    }

    async fn exchange(&mut self, id: u64, msg: &Value) -> Result<Value, McpError> {
        let mut resp = self.post(msg).await?;
        let sse = resp
            .headers()
            .get("content-type")
            .and_then(|h| h.to_str().ok())
            .map(|c| c.to_ascii_lowercase().starts_with("text/event-stream"))
            .unwrap_or(false);
        if !sse {
            let mut body: Vec<u8> = Vec::new();
            while let Some(c) = resp.chunk().await.map_err(|e| McpError::Transport(format!("http body: {e}")))? {
                body.extend_from_slice(&c);
                if body.len() > MAX_MESSAGE_BYTES {
                    return Err(McpError::Transport(format!("http body over {MAX_MESSAGE_BYTES} bytes")));
                }
            }
            let v: Value = serde_json::from_slice(&body).map_err(|e| McpError::Protocol(format!("reply is not JSON: {e}")))?;
            return pick_reply(v, id)?.ok_or_else(|| McpError::Protocol("no reply with the request id".into()));
        }
        let mut buf: Vec<u8> = Vec::new();
        let mut data = String::new();
        loop {
            while let Some(i) = buf.iter().position(|&b| b == b'\n') {
                let raw: Vec<u8> = buf.drain(..=i).collect();
                let line = String::from_utf8_lossy(&raw);
                let line = line.trim_end_matches(['\n', '\r']);
                if let Some(d) = line.strip_prefix("data:") {
                    if !data.is_empty() {
                        data.push('\n');
                    }
                    data.push_str(d.strip_prefix(' ').unwrap_or(d));
                } else if line.is_empty() && !data.is_empty() {
                    let ev = std::mem::take(&mut data);
                    if let Ok(v) = serde_json::from_str::<Value>(&ev) {
                        if let Some(r) = pick_reply(v, id)? {
                            return Ok(r);
                        }
                    }
                }
            }
            match resp.chunk().await.map_err(|e| McpError::Transport(format!("http stream: {e}")))? {
                Some(c) => {
                    buf.extend_from_slice(&c);
                    if buf.len() + data.len() > MAX_MESSAGE_BYTES {
                        return Err(McpError::Transport(format!("event stream over {MAX_MESSAGE_BYTES} bytes")));
                    }
                }
                None => {
                    if !data.is_empty() {
                        if let Ok(v) = serde_json::from_str::<Value>(&data) {
                            if let Some(r) = pick_reply(v, id)? {
                                return Ok(r);
                            }
                        }
                    }
                    return Err(McpError::Protocol("event stream ended without a reply".into()));
                }
            }
        }
    }
}

/// A reply object, or a batch holding one, matched by id: Ok(None) when it is some other message.
fn pick_reply(v: Value, id: u64) -> Result<Option<Value>, McpError> {
    let items = match v {
        Value::Array(a) => a,
        other => vec![other],
    };
    for it in items {
        if it.get("method").is_none() && it.get("id") == Some(&json!(id)) {
            return rpc_result(it).map(Some);
        }
    }
    Ok(None)
}

impl Inner {
    async fn rpc(&mut self, method: &str, params: Value, dur: Duration) -> Result<Value, McpError> {
        self.next_id += 1;
        let id = self.next_id;
        let msg = json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params});
        let fut = async {
            match &mut self.backend {
                Backend::Stdio(s) => s.exchange(id, &msg).await,
                Backend::Http(h) => h.exchange(id, &msg).await,
            }
        };
        match tokio::time::timeout(dur, fut).await {
            Ok(r) => r,
            Err(_) => Err(McpError::Timeout),
        }
    }

    async fn notify(&mut self, method: &str, dur: Duration) -> Result<(), McpError> {
        let msg = json!({"jsonrpc": "2.0", "method": method});
        let fut = async {
            match &mut self.backend {
                Backend::Stdio(s) => s.write_line(&msg).await,
                Backend::Http(h) => h.notify(&msg).await,
            }
        };
        match tokio::time::timeout(dur, fut).await {
            Ok(r) => r,
            Err(_) => Err(McpError::Timeout),
        }
    }
}

impl Client {
    /// initialize + notifications/initialized
    pub async fn connect(spec: &ServerSpec) -> Result<Client, McpError> {
        let startup = ms(spec.startup_ms, DEFAULT_STARTUP_MS);
        let backend = match &spec.transport {
            Transport::Stdio { command } => Backend::Stdio(spawn_stdio(spec, command)?),
            Transport::Http { url, headers } => Backend::Http(HttpBackend {
                cli: reqwest::Client::builder().build().map_err(|e| McpError::Transport(format!("http client: {e}")))?,
                url: url.clone(),
                headers: headers.clone(),
                session: None,
            }),
        };
        let mut inner = Inner { next_id: 0, backend };
        let params = json!({"protocolVersion": PROTOCOL, "capabilities": {}, "clientInfo": {"name": "baro-agentkit", "version": "0.1"}});
        let info = inner.rpc("initialize", params, startup).await?;
        inner.notify("notifications/initialized", startup).await?;
        Ok(Client { info, call_ms: spec.call_ms, inner: Mutex::new(inner) })
    }

    pub fn server_info(&self) -> &Value {
        &self.info
    }

    /// follows nextCursor
    pub async fn list_tools(&self) -> Result<Vec<ToolDef>, McpError> {
        let mut out = Vec::new();
        let mut cursor: Option<String> = None;
        for _ in 0..100 {
            let params = match &cursor {
                Some(c) => json!({"cursor": c}),
                None => json!({}),
            };
            let r = self.inner.lock().await.rpc("tools/list", params, ms(self.call_ms, DEFAULT_CALL_MS)).await?;
            let tools = r.get("tools").and_then(Value::as_array).ok_or_else(|| McpError::Protocol("tools/list: no tools array".into()))?;
            for t in tools {
                let name = t.get("name").and_then(Value::as_str).ok_or_else(|| McpError::Protocol("tool without a name".into()))?;
                out.push(ToolDef {
                    name: name.to_string(),
                    description: t.get("description").and_then(Value::as_str).unwrap_or("").to_string(),
                    input_schema: t.get("inputSchema").cloned().unwrap_or_else(|| json!({"type": "object"})),
                });
            }
            match r.get("nextCursor").and_then(Value::as_str) {
                Some(c) if !c.is_empty() => cursor = Some(c.to_string()),
                _ => return Ok(out),
            }
        }
        Err(McpError::Protocol("tools/list: more than 100 pages".into()))
    }

    pub async fn call(&self, name: &str, args: &Value) -> Result<CallResult, McpError> {
        let params = json!({"name": name, "arguments": args});
        let r = self.inner.lock().await.rpc("tools/call", params, ms(self.call_ms, DEFAULT_CALL_MS)).await?;
        let mut content = Vec::new();
        for c in r.get("content").and_then(Value::as_array).map(|a| a.as_slice()).unwrap_or(&[]) {
            match c.get("type").and_then(Value::as_str) {
                Some("text") => content.push(Content::Text(c.get("text").and_then(Value::as_str).unwrap_or("").to_string())),
                Some("image") => content.push(Content::Image {
                    mime: c.get("mimeType").and_then(Value::as_str).unwrap_or("image/png").to_string(),
                    data_b64: c.get("data").and_then(Value::as_str).unwrap_or("").to_string(),
                }),
                _ => {
                    let text = c.pointer("/resource/text").and_then(Value::as_str).map(str::to_string).unwrap_or_else(|| c.to_string());
                    content.push(Content::Text(text));
                }
            }
        }
        Ok(CallResult { is_error: r.get("isError").and_then(Value::as_bool).unwrap_or(false), content })
    }

    /// stdio: close stdin, wait, kill the process group. HTTP: end the session.
    pub async fn close(self) {
        let mut inner = self.inner.into_inner();
        match &mut inner.backend {
            Backend::Stdio(s) => s.close().await,
            Backend::Http(h) => {
                if let Some(sid) = h.session.take() {
                    let mut rb = h.cli.delete(&h.url).header("Mcp-Session-Id", sid);
                    for (k, v) in &h.headers {
                        rb = rb.header(k.as_str(), v.as_str());
                    }
                    let _ = tokio::time::timeout(Duration::from_millis(500), rb.send()).await;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex as StdMutex};
    use tokio::io::AsyncReadExt;
    use tokio::net::TcpListener;

    fn fake_spec(env: Vec<(String, String)>, call_ms: u64) -> ServerSpec {
        let script = format!("{}/tests/fake_mcp.sh", env!("CARGO_MANIFEST_DIR"));
        ServerSpec {
            name: "fake".into(),
            transport: Transport::Stdio { command: vec!["bash".into(), script] },
            env,
            cwd: None,
            startup_ms: 5000,
            call_ms,
        }
    }

    fn text(r: &CallResult) -> String {
        r.content.iter().filter_map(|c| if let Content::Text(t) = c { Some(t.as_str()) } else { None }).collect::<Vec<_>>().join("")
    }

    #[tokio::test]
    async fn stdio_handshake_list_and_call() {
        let c = Client::connect(&fake_spec(vec![], 5000)).await.unwrap();
        assert_eq!(c.server_info()["serverInfo"]["name"], "fake");
        let tools = c.list_tools().await.unwrap();
        assert_eq!(tools.iter().map(|t| t.name.as_str()).collect::<Vec<_>>(), vec!["echo", "bare", "two"]);
        assert_eq!(tools[1].input_schema, json!({"type": "object"}));
        assert_eq!(tools[2].description, "second page");
        let r = c.call("echo", &json!({"text": "hi \"q\""})).await.unwrap();
        assert!(!r.is_error);
        assert_eq!(text(&r), r#"{"text":"hi \"q\""}"#);
        c.close().await;
    }

    #[tokio::test]
    async fn stdio_image_error_and_rpc_error() {
        let c = Client::connect(&fake_spec(vec![], 5000)).await.unwrap();
        let r = c.call("image", &json!({})).await.unwrap();
        assert_eq!(r.content[1], Content::Image { mime: "image/png".into(), data_b64: "aGk=".into() });
        let r = c.call("err", &json!({})).await.unwrap();
        assert!(r.is_error);
        assert_eq!(text(&r), "tool failed");
        let e = c.call("nope", &json!({})).await.unwrap_err();
        assert_eq!(e, McpError::Rpc { code: -32602, message: "unknown tool nope".into() });
        c.close().await;
    }

    #[tokio::test]
    async fn stdio_skips_noise_and_stale_replies() {
        let c = Client::connect(&fake_spec(vec![], 5000)).await.unwrap();
        let r = c.call("noise", &json!({})).await.unwrap();
        assert_eq!(text(&r), "real");
        let r = c.call("echo", &json!({"a": 1})).await.unwrap();
        assert_eq!(text(&r), r#"{"a":1}"#);
        c.close().await;
    }

    #[test]
    fn client_can_be_shared_across_tasks() {
        fn send_sync<T: Send + Sync>() {}
        send_sync::<Client>();
    }

    #[tokio::test]
    async fn stdio_call_timeout() {
        let c = Client::connect(&fake_spec(vec![], 300)).await.unwrap();
        let t0 = std::time::Instant::now();
        assert_eq!(c.call("slow", &json!({})).await.unwrap_err(), McpError::Timeout);
        assert!(t0.elapsed() < Duration::from_millis(2500));
        c.close().await;
    }

    #[tokio::test]
    async fn stdio_environment_is_cleared_except_passed_names() {
        std::env::set_var("AGENTKIT_TEST_SECRET", "leak");
        let spec = fake_spec(vec![("AGENTKIT_TEST_PASSED".into(), "ok".into())], 5000);
        let c = Client::connect(&spec).await.unwrap();
        let r = c.call("env", &json!({"name": "AGENTKIT_TEST_SECRET"})).await.unwrap();
        assert_eq!(text(&r), "AGENTKIT_TEST_SECRET=UNSET");
        let r = c.call("env", &json!({"name": "AGENTKIT_TEST_PASSED"})).await.unwrap();
        assert_eq!(text(&r), "AGENTKIT_TEST_PASSED=ok");
        let r = c.call("env", &json!({"name": "PATH"})).await.unwrap();
        assert!(!text(&r).ends_with("UNSET"));
        c.close().await;
    }

    #[tokio::test]
    async fn stdio_close_kills_the_process_group() {
        let c = Client::connect(&fake_spec(vec![], 5000)).await.unwrap();
        let pid: i32 = text(&c.call("kid", &json!({})).await.unwrap()).trim().parse().unwrap();
        assert_eq!(unsafe { libc::kill(pid, 0) }, 0, "grandchild must be alive before close");
        c.close().await;
        let mut dead = false;
        for _ in 0..40 {
            let gone = unsafe { libc::kill(pid, 0) } != 0;
            let zombie = std::fs::read_to_string(format!("/proc/{pid}/stat")).map(|s| s.contains(") Z ")).unwrap_or(true);
            if gone || zombie {
                dead = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert!(dead, "grandchild {pid} survived close");
    }

    #[tokio::test]
    async fn stdio_spawn_failures() {
        let mut spec = fake_spec(vec![], 1000);
        spec.transport = Transport::Stdio { command: vec!["/nonexistent/agentkit-no-such-binary".into()] };
        assert!(matches!(Client::connect(&spec).await, Err(McpError::Spawn(_))));
        spec.transport = Transport::Stdio { command: vec![] };
        assert!(matches!(Client::connect(&spec).await, Err(McpError::Spawn(_))));
        spec.transport = Transport::Stdio { command: vec!["bash".into(), "-c".into(), "exit 0".into()] };
        assert!(matches!(Client::connect(&spec).await, Err(McpError::Transport(_))));
        spec.transport = Transport::Stdio { command: vec!["bash".into(), "-c".into(), "sleep 5".into()] };
        spec.startup_ms = 300;
        assert_eq!(Client::connect(&spec).await.err().unwrap(), McpError::Timeout);
    }

    type Seen = Arc<StdMutex<Vec<String>>>;

    async fn http_responder() -> (String, Seen) {
        let l = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap();
        let seen: Seen = Arc::new(StdMutex::new(Vec::new()));
        let s2 = seen.clone();
        tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = l.accept().await else { break };
                let seen = s2.clone();
                tokio::spawn(async move {
                    let mut buf = Vec::new();
                    let mut tmp = [0u8; 4096];
                    let head_end;
                    loop {
                        let n = sock.read(&mut tmp).await.unwrap_or(0);
                        if n == 0 {
                            return;
                        }
                        buf.extend_from_slice(&tmp[..n]);
                        if let Some(p) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            head_end = p + 4;
                            break;
                        }
                    }
                    let head = String::from_utf8_lossy(&buf[..head_end]).to_string();
                    let clen: usize = head.lines().find_map(|l| l.to_ascii_lowercase().strip_prefix("content-length:").map(|v| v.trim().parse().unwrap())).unwrap_or(0);
                    while buf.len() < head_end + clen {
                        let n = sock.read(&mut tmp).await.unwrap_or(0);
                        if n == 0 {
                            break;
                        }
                        buf.extend_from_slice(&tmp[..n]);
                    }
                    let body = String::from_utf8_lossy(&buf[head_end..head_end + clen]).to_string();
                    seen.lock().unwrap().push(format!("{}\n{}", head.replace("\r\n", "|"), body));
                    let v: Value = serde_json::from_str(&body).unwrap_or(Value::Null);
                    let id = v["id"].clone();
                    let method = v["method"].as_str().unwrap_or("").to_string();
                    let resp = match method.as_str() {
                        "initialize" => {
                            let b = json!({"jsonrpc": "2.0", "id": id, "result": {"protocolVersion": "2025-06-18", "capabilities": {}, "serverInfo": {"name": "httpfake", "version": "1"}}}).to_string();
                            format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nMcp-Session-Id: sess-42\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", b.len(), b)
                        }
                        "tools/list" => {
                            let b = format!("event: message\ndata: {}\n\n", json!({"jsonrpc": "2.0", "id": id, "result": {"tools": [{"name": "t1", "description": "d", "inputSchema": {"type": "object"}}]}}));
                            format!("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", b.len(), b)
                        }
                        "tools/call" => {
                            let b = format!(": keepalive\n\nevent: message\ndata: {}\n\ndata: {}\n\n", json!({"jsonrpc": "2.0", "method": "notifications/progress", "params": {}}), json!({"jsonrpc": "2.0", "id": id, "result": {"content": [{"type": "text", "text": "pong"}]}}));
                            format!("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", b.len(), b)
                        }
                        "" if head.starts_with("DELETE") => "HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_string(),
                        _ if id.is_null() => "HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_string(),
                        _ => "HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_string(),
                    };
                    let _ = tokio::io::AsyncWriteExt::write_all(&mut sock, resp.as_bytes()).await;
                });
            }
        });
        (format!("http://{addr}/mcp"), seen)
    }

    #[tokio::test]
    async fn http_json_and_event_stream_with_session_echo() {
        let (url, seen) = http_responder().await;
        let spec = ServerSpec {
            name: "h".into(),
            transport: Transport::Http { url, headers: vec![("Authorization".into(), "Bearer tok".into())] },
            env: vec![],
            cwd: None,
            startup_ms: 3000,
            call_ms: 3000,
        };
        let c = Client::connect(&spec).await.unwrap();
        assert_eq!(c.server_info()["serverInfo"]["name"], "httpfake");
        let tools = c.list_tools().await.unwrap();
        assert_eq!(tools[0].name, "t1");
        let r = c.call("anything", &json!({"x": 1})).await.unwrap();
        assert_eq!(text(&r), "pong");
        c.close().await;
        let seen = seen.lock().unwrap().clone();
        assert!(seen[0].contains("\"method\":\"initialize\""));
        assert!(!seen[0].to_ascii_lowercase().contains("mcp-session-id"), "initialize must carry no session id");
        for (i, s) in seen.iter().enumerate().filter(|(_, s)| s.starts_with("POST")) {
            let low = s.to_ascii_lowercase();
            assert!(low.contains("accept: application/json, text/event-stream"), "request {i} lacks Accept: {s}");
            assert!(low.contains("authorization: bearer tok"), "request {i} lacks the bearer header");
        }
        for s in &seen[1..] {
            assert!(s.to_ascii_lowercase().contains("mcp-session-id: sess-42"), "later request lacks the session id: {s}");
        }
        assert!(seen.iter().any(|s| s.starts_with("DELETE")), "close must end the session");
    }

    #[tokio::test]
    async fn http_status_error_is_transport() {
        let (url, _seen) = http_responder().await;
        let spec = ServerSpec { name: "h".into(), transport: Transport::Http { url, headers: vec![] }, env: vec![], cwd: None, startup_ms: 3000, call_ms: 3000 };
        let c = Client::connect(&spec).await.unwrap();
        let e = c.inner.lock().await.rpc("other/method", json!({}), Duration::from_secs(2)).await.unwrap_err();
        assert_eq!(e, McpError::Transport("http status 401".into()));
        c.close().await;
    }
}
