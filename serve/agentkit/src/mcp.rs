//! Client for MCP tools (protocol 2024-11-05, 2025-03-26, 2025-06-18: tools/list and tools/call are the same).

use serde_json::Value;
use std::path::PathBuf;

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

pub struct Client {
    info: Value,
}

impl Client {
    /// initialize + notifications/initialized
    pub async fn connect(_spec: &ServerSpec) -> Result<Client, McpError> {
        Err(McpError::Protocol("unimplemented".into()))
    }

    pub fn server_info(&self) -> &Value {
        &self.info
    }

    /// follows nextCursor
    pub async fn list_tools(&self) -> Result<Vec<ToolDef>, McpError> {
        Err(McpError::Protocol("unimplemented".into()))
    }

    pub async fn call(&self, _name: &str, _args: &Value) -> Result<CallResult, McpError> {
        Err(McpError::Protocol("unimplemented".into()))
    }

    /// stdio: close stdin, wait, kill the process group
    pub async fn close(self) {}
}
