//! Agent profile loader: `profiles/agent/NAME.toml` (design section 6).

use crate::mcp::ServerSpec;
use serde_json::{Map, Value};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Grant {
    Open,
    Session,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Class {
    Read,
    Mutate,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ToolRule {
    pub name: String,
    pub class: Class,
    pub pin: Map<String, Value>,
    pub describe: Option<String>,
    pub display: Option<String>,
    pub url_args: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ServerEntry {
    pub spec: ServerSpec,
    pub grant: Grant,
    pub prefix: String,
    pub tools: Vec<ToolRule>,
    pub allow_hosts: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Profile {
    pub name: String,
    pub description: String,
    pub max_steps: u32,
    pub max_seconds: u32,
    pub max_result_chars: usize,
    pub max_total_result_chars: usize,
    pub system: Option<String>,
    pub servers: Vec<ServerEntry>,
    pub secrets: Vec<String>,
}

pub fn load(_path: &Path) -> Result<Profile, String> {
    Err("unimplemented".into())
}

pub fn load_dir(_dir: &Path) -> Vec<(String, Result<Profile, String>)> {
    Vec::new()
}
