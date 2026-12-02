//! Per-family tool-call wires: pure functions (design sections 5 and 10).

use serde_json::{Map, Value};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Wire {
    QwenXml,
    HermesJson,
    LlamaJson,
    GraniteList,
    SparkArgKey,
    Unknown,
}

pub type Call = (String, Map<String, Value>);

pub fn detect(_chat_template: Option<&str>) -> Wire {
    Wire::Unknown
}

/// (content left, calls); a call is accepted only when its name is in `tool_names`
pub fn parse(_wire: Wire, text: &str, _tool_names: &[String]) -> (String, Vec<Call>) {
    (text.to_string(), Vec::new())
}

/// Hand-check form: every call the wire finds, whatever its name.
pub fn parse_unrestricted(_wire: Wire, text: &str) -> (String, Vec<Call>) {
    (text.to_string(), Vec::new())
}

pub fn template_renders_tools(_chat_template: &str) -> bool {
    false
}

pub fn template_takes_tool_role(_chat_template: &str) -> bool {
    false
}

/// only when the template renders no tools
pub fn prompt_hint(_wire: Wire, _tools: &Value) -> Option<String> {
    None
}
