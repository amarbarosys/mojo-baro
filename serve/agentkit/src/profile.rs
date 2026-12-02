//! Agent profile loader: `profiles/agent/NAME.toml` (design section 6).
//!
//! Strict on purpose: an unknown key, a missing `class` or `grant`, a name that differs from the file stem and
//! a duplicate public tool name are load errors, not defaults. Expansions `${REPO}` `${HOME}` `${ENV:NAME}`
//! `${FILE:path}` apply only to `command`, `url`, `headers`, `env`, `cwd` and `secrets`. An unset `${ENV:}` or a
//! missing `${FILE:}` is an error there, except inside `secrets`, where the entry is dropped (a machine without
//! that token still loads the profile). `${ENV:NAME:-default}` falls back to `default` (possibly empty) when NAME
//! is unset or empty, so a server that needs a token only at call time (`Bearer ${ENV:TOK:-}`) does not stop the
//! whole profile from loading; the call then fails with the server's own 401. Values read through `${FILE:}` of 8 or more characters
//! are added to `secrets`, so a token file named in a header is redacted without being listed twice; an `${ENV:}` value
//! is a secret only when `secrets` lists it.

use crate::mcp::{ServerSpec, Transport};
use serde_json::{Map, Value};
use std::path::{Path, PathBuf};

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

type Table = toml::map::Map<String, toml::Value>;

struct Expander {
    repo: Option<PathBuf>,
    learned: Vec<String>,
}

impl Expander {
    /// Expands every `${...}` in `s`; `lenient` turns an unset ENV or missing FILE into `None`.
    fn expand(&mut self, s: &str, lenient: bool) -> Result<Option<String>, String> {
        let mut out = String::new();
        let mut rest = s;
        while let Some(i) = rest.find("${") {
            out.push_str(&rest[..i]);
            let after = &rest[i + 2..];
            let end = after.find('}').ok_or_else(|| format!("unterminated ${{ in {s:?}"))?;
            let key = &after[..end];
            rest = &after[end + 1..];
            let value = if key == "REPO" {
                Some(self.repo.clone().ok_or("${REPO} used but the repository root was not found (no ancestor holding serve/ and profiles/; set BARO_REPO)")?.to_string_lossy().into_owned())
            } else if key == "HOME" {
                Some(std::env::var("HOME").map_err(|_| "${HOME} used but HOME is unset".to_string())?)
            } else if let Some(spec) = key.strip_prefix("ENV:") {
                let (name, default) = match spec.split_once(":-") {
                    Some((n, d)) => (n, Some(d)),
                    None => (spec, None),
                };
                match std::env::var(name) {
                    Ok(v) if !v.is_empty() => Some(v),
                    _ if default.is_some() => default.map(str::to_string),
                    _ if lenient => None,
                    _ => return Err(format!("${{ENV:{name}}} is unset")),
                }
            } else if let Some(p) = key.strip_prefix("FILE:") {
                let p = self.expand(p, false)?.unwrap_or_default();
                match std::fs::read_to_string(&p) {
                    Ok(t) => {
                        let t = t.trim_end_matches(['\n', '\r']).to_string();
                        self.learn(&t);
                        Some(t)
                    }
                    Err(e) if lenient => {
                        let _ = e;
                        None
                    }
                    Err(e) => return Err(format!("${{FILE:{p}}}: {e}")),
                }
            } else {
                return Err(format!("unknown expansion ${{{key}}}"));
            };
            match value {
                Some(v) => out.push_str(&v),
                None => return Ok(None),
            }
        }
        out.push_str(rest);
        Ok(Some(out))
    }

    fn learn(&mut self, v: &str) {
        if v.len() >= 8 && !self.learned.iter().any(|x| x == v) {
            self.learned.push(v.to_string());
        }
    }

    fn strict(&mut self, s: &str, what: &str) -> Result<String, String> {
        self.expand(s, false).map(|o| o.unwrap_or_default()).map_err(|e| format!("{what}: {e}"))
    }
}

fn find_repo() -> Option<PathBuf> {
    if let Some(r) = std::env::var_os("BARO_REPO") {
        return Some(PathBuf::from(r));
    }
    None
}

fn repo_above(path: &Path) -> Option<PathBuf> {
    let abs = std::fs::canonicalize(path).ok()?;
    abs.ancestors().skip(1).find(|d| d.join("serve").is_dir() && d.join("profiles").is_dir()).map(Path::to_path_buf)
}

fn only_keys(t: &Table, allowed: &[&str], what: &str) -> Result<(), String> {
    for k in t.keys() {
        if !allowed.contains(&k.as_str()) {
            return Err(format!("{what}: unknown key {k:?} (allowed: {})", allowed.join(", ")));
        }
    }
    Ok(())
}

fn req_str(t: &Table, key: &str, what: &str) -> Result<String, String> {
    match t.get(key) {
        Some(toml::Value::String(s)) => Ok(s.clone()),
        Some(_) => Err(format!("{what}: {key} must be a string")),
        None => Err(format!("{what}: missing {key}")),
    }
}

fn opt_str(t: &Table, key: &str, what: &str) -> Result<Option<String>, String> {
    match t.get(key) {
        None => Ok(None),
        Some(toml::Value::String(s)) => Ok(Some(s.clone())),
        Some(_) => Err(format!("{what}: {key} must be a string")),
    }
}

fn str_array(t: &Table, key: &str, what: &str) -> Result<Vec<String>, String> {
    match t.get(key) {
        None => Ok(Vec::new()),
        Some(toml::Value::Array(a)) => a
            .iter()
            .map(|v| v.as_str().map(str::to_string).ok_or_else(|| format!("{what}: {key} must hold strings")))
            .collect(),
        Some(_) => Err(format!("{what}: {key} must be an array of strings")),
    }
}

fn opt_uint(t: &Table, key: &str, default: u64, what: &str) -> Result<u64, String> {
    match t.get(key) {
        None => Ok(default),
        Some(toml::Value::Integer(i)) if *i >= 0 => Ok(*i as u64),
        Some(_) => Err(format!("{what}: {key} must be a non-negative integer")),
    }
}

fn to_json(v: &toml::Value) -> Value {
    match v {
        toml::Value::String(s) => Value::String(s.clone()),
        toml::Value::Integer(i) => Value::from(*i),
        toml::Value::Float(f) => serde_json::Number::from_f64(*f).map(Value::Number).unwrap_or(Value::Null),
        toml::Value::Boolean(b) => Value::Bool(*b),
        toml::Value::Datetime(d) => Value::String(d.to_string()),
        toml::Value::Array(a) => Value::Array(a.iter().map(to_json).collect()),
        toml::Value::Table(t) => Value::Object(t.iter().map(|(k, v)| (k.clone(), to_json(v))).collect()),
    }
}

fn valid_public_name(n: &str) -> bool {
    !n.is_empty() && n.len() <= 64 && n.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
}

fn parse_tool(t: &Table, server: &str) -> Result<ToolRule, String> {
    let name = req_str(t, "name", &format!("server {server}: tool"))?;
    let what = format!("tool {name} of server {server}");
    only_keys(t, &["name", "class", "pin", "describe", "display", "url_args"], &what)?;
    let class = match t.get("class") {
        None => return Err(format!("{what}: missing class (read or mutate, no default)")),
        Some(toml::Value::String(s)) if s == "read" => Class::Read,
        Some(toml::Value::String(s)) if s == "mutate" => Class::Mutate,
        Some(other) => return Err(format!("{what}: class must be \"read\" or \"mutate\", got {other}")),
    };
    let pin = match t.get("pin") {
        None => Map::new(),
        Some(toml::Value::Table(p)) => p.iter().map(|(k, v)| (k.clone(), to_json(v))).collect(),
        Some(_) => return Err(format!("{what}: pin must be a table")),
    };
    Ok(ToolRule { name, class, pin, describe: opt_str(t, "describe", &what)?, display: opt_str(t, "display", &what)?, url_args: str_array(t, "url_args", &what)? })
}

fn parse_server(t: &Table, ex: &mut Expander) -> Result<ServerEntry, String> {
    let name = req_str(t, "name", "server")?;
    let what = format!("server {name}");
    only_keys(t, &["name", "transport", "command", "url", "headers", "env_pass", "env", "cwd", "grant", "prefix", "startup_ms", "call_ms", "allow_hosts", "tool"], &what)?;
    let grant = match t.get("grant") {
        None => return Err(format!("{what}: missing grant (open or session, no default)")),
        Some(toml::Value::String(s)) if s == "open" => Grant::Open,
        Some(toml::Value::String(s)) if s == "session" => Grant::Session,
        Some(other) => return Err(format!("{what}: grant must be \"open\" or \"session\", got {other}")),
    };
    let transport = match req_str(t, "transport", &what)?.as_str() {
        "stdio" => {
            let cmd = str_array(t, "command", &what)?;
            if cmd.is_empty() {
                return Err(format!("{what}: stdio needs a non-empty command array"));
            }
            let mut command = Vec::new();
            for c in &cmd {
                command.push(ex.strict(c, &format!("{what}: command"))?);
            }
            Transport::Stdio { command }
        }
        "http" => {
            let url = ex.strict(&req_str(t, "url", &what)?, &format!("{what}: url"))?;
            if !(url.starts_with("http://") || url.starts_with("https://")) {
                return Err(format!("{what}: url must start with http:// or https://"));
            }
            let mut headers = Vec::new();
            match t.get("headers") {
                None => {}
                Some(toml::Value::Table(h)) => {
                    for (k, v) in h {
                        let v = v.as_str().ok_or_else(|| format!("{what}: header {k} must be a string"))?;
                        headers.push((k.clone(), ex.strict(v, &format!("{what}: header {k}"))?));
                    }
                }
                Some(_) => return Err(format!("{what}: headers must be a table")),
            }
            Transport::Http { url, headers }
        }
        other => return Err(format!("{what}: transport must be \"stdio\" or \"http\", got {other:?}")),
    };
    let mut env = Vec::new();
    for n in str_array(t, "env_pass", &what)? {
        if let Ok(v) = std::env::var(&n) {
            env.push((n, v));
        }
    }
    match t.get("env") {
        None => {}
        Some(toml::Value::Table(e)) => {
            for (k, v) in e {
                let v = v.as_str().ok_or_else(|| format!("{what}: env {k} must be a string"))?;
                let v = ex.strict(v, &format!("{what}: env {k}"))?;
                env.retain(|(n, _)| n != k);
                env.push((k.clone(), v));
            }
        }
        Some(_) => return Err(format!("{what}: env must be a table")),
    }
    let cwd = match opt_str(t, "cwd", &what)? {
        Some(c) => Some(PathBuf::from(ex.strict(&c, &format!("{what}: cwd"))?)),
        None => None,
    };
    let prefix = opt_str(t, "prefix", &what)?.unwrap_or_default();
    let mut tools = Vec::new();
    match t.get("tool") {
        None => {}
        Some(toml::Value::Array(a)) => {
            for item in a {
                let tt = item.as_table().ok_or_else(|| format!("{what}: [[server.tool]] must be tables"))?;
                tools.push(parse_tool(tt, &name)?);
            }
        }
        Some(_) => return Err(format!("{what}: tool must be an array of tables ([[server.tool]])")),
    }
    for r in &tools {
        if !valid_public_name(&format!("{prefix}{}", r.name)) {
            return Err(format!("{what}: public name {:?} is not a valid function name (letters, digits, _ and -, at most 64)", format!("{prefix}{}", r.name)));
        }
    }
    let spec = ServerSpec { name, transport, env, cwd, startup_ms: opt_uint(t, "startup_ms", 5000, &what)?, call_ms: opt_uint(t, "call_ms", 60_000, &what)? };
    Ok(ServerEntry { spec, grant, prefix, tools, allow_hosts: str_array(t, "allow_hosts", &what)? })
}

/// Parses profile text. `stem` is the file name without `.toml`; `repo` feeds `${REPO}`.
pub fn load_str(text: &str, stem: &str, repo: Option<PathBuf>) -> Result<Profile, String> {
    let root: Table = text.parse::<Table>().map_err(|e| format!("toml: {e}"))?;
    only_keys(&root, &["agent", "server"], "profile")?;
    let agent = match root.get("agent") {
        Some(toml::Value::Table(a)) => a,
        _ => return Err("missing [agent] table".into()),
    };
    only_keys(agent, &["name", "description", "max_steps", "max_seconds", "max_result_chars", "max_total_result_chars", "system", "secrets"], "[agent]")?;
    let name = req_str(agent, "name", "[agent]")?;
    if name != stem {
        return Err(format!("[agent] name {name:?} does not match the file name {stem:?}"));
    }
    let mut ex = Expander { repo, learned: Vec::new() };
    let mut servers = Vec::new();
    match root.get("server") {
        None => {}
        Some(toml::Value::Array(a)) => {
            for item in a {
                let t = item.as_table().ok_or("[[server]] must be tables")?;
                servers.push(parse_server(t, &mut ex)?);
            }
        }
        Some(_) => return Err("server must be an array of tables ([[server]])".into()),
    }
    let mut seen_servers: Vec<&str> = Vec::new();
    let mut seen_tools: Vec<String> = Vec::new();
    for s in &servers {
        if seen_servers.contains(&s.spec.name.as_str()) {
            return Err(format!("duplicate server {:?}", s.spec.name));
        }
        seen_servers.push(&s.spec.name);
        for r in &s.tools {
            let public = format!("{}{}", s.prefix, r.name);
            if seen_tools.contains(&public) {
                return Err(format!("duplicate public tool name {public:?} (server {})", s.spec.name));
            }
            seen_tools.push(public);
        }
    }
    let mut secrets = Vec::new();
    for s in str_array(agent, "secrets", "[agent]")? {
        match ex.expand(&s, true).map_err(|e| format!("[agent] secrets: {e}"))? {
            Some(v) if !v.is_empty() => secrets.push(v),
            _ => {}
        }
    }
    for v in ex.learned.drain(..) {
        if !secrets.contains(&v) {
            secrets.push(v);
        }
    }
    let uint = |k: &str, d: u64| opt_uint(agent, k, d, "[agent]");
    let (max_steps, max_seconds) = (uint("max_steps", 16)?, uint("max_seconds", 600)?);
    let (max_result_chars, max_total) = (uint("max_result_chars", 12_000)?, uint("max_total_result_chars", 60_000)?);
    if max_steps == 0 || max_seconds == 0 || max_result_chars == 0 || max_total == 0 {
        return Err("[agent] limits must be at least 1".into());
    }
    Ok(Profile {
        name,
        description: opt_str(agent, "description", "[agent]")?.unwrap_or_default(),
        max_steps: max_steps.min(u32::MAX as u64) as u32,
        max_seconds: max_seconds.min(u32::MAX as u64) as u32,
        max_result_chars: max_result_chars as usize,
        max_total_result_chars: max_total as usize,
        system: opt_str(agent, "system", "[agent]")?,
        servers,
        secrets,
    })
}

pub fn load(path: &Path) -> Result<Profile, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let stem = path.file_stem().and_then(|s| s.to_str()).ok_or("profile file name is not UTF-8")?;
    load_str(&text, stem, find_repo().or_else(|| repo_above(path))).map_err(|e| format!("{}: {e}", path.display()))
}

pub fn load_dir(dir: &Path) -> Vec<(String, Result<Profile, String>)> {
    let mut files: Vec<PathBuf> = match std::fs::read_dir(dir) {
        Ok(rd) => rd.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().is_some_and(|x| x == "toml")).collect(),
        Err(_) => return Vec::new(),
    };
    files.sort();
    files.into_iter().map(|p| (p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default(), load(&p))).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const HOST: &str = r#"
[agent]
name = "host"
description = "Web, browser, hercule shell and files."
max_steps = 16
max_seconds = 600
max_result_chars = 12000
max_total_result_chars = 60000
system = "Use ${REPO} literally here."
secrets = ["${ENV:AGENTKIT_T_SECRET_A}", "${ENV:AGENTKIT_T_UNSET_ZZ}"]

[[server]]
name = "hercule"
transport = "stdio"
command = ["${REPO}/.work/agent/hercule-mcp", "--read-roots", "${REPO}:${HOME}/x", "--write-roots", "${REPO}/.work/agent/ws"]
env_pass = []
grant = "session"
prefix = ""
startup_ms = 5000
call_ms = 60000

  [[server.tool]]
  name = "hercule_run"
  class = "mutate"
  display = "command"

  [[server.tool]]
  name = "hercule_read"
  class = "read"
  pin = { port = 9261, flag = true }
  url_args = ["url"]
  describe = "short"

[[server]]
name = "web"
transport = "http"
url = "http://127.0.0.1:13211/mcp"
headers = { Authorization = "Bearer ${FILE:testdata/profile/token.txt}" }
grant = "open"
prefix = "w_"
allow_hosts = ["eval.local"]

  [[server.tool]]
  name = "web_fetch"
  class = "read"
"#;

    fn with_token_path(text: &str) -> String {
        text.replace("testdata/profile/token.txt", &format!("{}/testdata/profile/token.txt", env!("CARGO_MANIFEST_DIR")))
    }

    #[test]
    fn parses_the_design_example() {
        let p = load_str(&with_token_path(HOST), "host", Some(PathBuf::from("/repo"))).unwrap();
        assert_eq!((p.max_steps, p.max_seconds, p.max_result_chars, p.max_total_result_chars), (16, 600, 12000, 60000));
        assert_eq!(p.system.as_deref(), Some("Use ${REPO} literally here."), "system is not expanded");
        let h = &p.servers[0];
        assert_eq!(h.grant, Grant::Session);
        let home = std::env::var("HOME").unwrap();
        assert_eq!(
            h.spec.transport,
            Transport::Stdio { command: vec!["/repo/.work/agent/hercule-mcp".into(), "--read-roots".into(), format!("/repo:{home}/x"), "--write-roots".into(), "/repo/.work/agent/ws".into()] }
        );
        assert_eq!((h.spec.startup_ms, h.spec.call_ms), (5000, 60000));
        assert_eq!(h.tools[0], ToolRule { name: "hercule_run".into(), class: Class::Mutate, pin: Map::new(), describe: None, display: Some("command".into()), url_args: vec![] });
        assert_eq!(h.tools[1].pin, json!({"port": 9261, "flag": true}).as_object().unwrap().clone());
        assert_eq!(h.tools[1].url_args, vec!["url".to_string()]);
        let w = &p.servers[1];
        assert_eq!((w.grant, w.prefix.as_str(), w.allow_hosts.clone()), (Grant::Open, "w_", vec!["eval.local".to_string()]));
        match &w.spec.transport {
            Transport::Http { url, headers } => {
                assert_eq!(url, "http://127.0.0.1:13211/mcp");
                assert_eq!(headers, &vec![("Authorization".to_string(), "Bearer tok-file-secret-0042".to_string())]);
            }
            t => panic!("{t:?}"),
        }
    }

    #[test]
    fn secrets_drop_unset_env_and_learn_file_values() {
        std::env::set_var("AGENTKIT_T_SECRET_A", "secret-value-A1");
        let p = load_str(&with_token_path(HOST), "host", Some(PathBuf::from("/repo"))).unwrap();
        assert!(p.secrets.contains(&"secret-value-A1".to_string()), "{:?}", p.secrets);
        assert_eq!(p.secrets.iter().filter(|s| s.as_str() == "secret-value-A1").count(), 1, "listed once");
        assert!(p.secrets.contains(&"tok-file-secret-0042".to_string()), "a ${{FILE:}} value is redacted without being listed: {:?}", p.secrets);
        assert!(!p.secrets.iter().any(|s| s.is_empty()), "an empty secret would redact everything");
    }

    #[test]
    fn missing_class_is_a_load_error_naming_the_tool() {
        let text = HOST.replace("  name = \"hercule_run\"\n  class = \"mutate\"", "  name = \"hercule_run\"");
        let e = load_str(&with_token_path(&text), "host", Some(PathBuf::from("/repo"))).unwrap_err();
        assert!(e.contains("hercule_run") && e.contains("missing class"), "{e}");
    }

    #[test]
    fn missing_grant_unknown_key_and_name_mismatch_fail() {
        let t = with_token_path(HOST);
        let e = load_str(&t.replace("grant = \"session\"\n", ""), "host", Some(PathBuf::from("/r"))).unwrap_err();
        assert!(e.contains("missing grant"), "{e}");
        let e = load_str(&t.replace("max_steps = 16", "max_step = 16"), "host", Some(PathBuf::from("/r"))).unwrap_err();
        assert!(e.contains("unknown key") && e.contains("max_step"), "{e}");
        let e = load_str(&t, "other", Some(PathBuf::from("/r"))).unwrap_err();
        assert!(e.contains("does not match"), "{e}");
        let e = load_str(&t.replace("class = \"read\"\n  pin", "class = \"readonly\"\n  pin"), "host", Some(PathBuf::from("/r"))).unwrap_err();
        assert!(e.contains("class must be"), "{e}");
    }

    #[test]
    fn unset_env_in_a_command_or_header_is_an_error_but_not_in_secrets() {
        let t = with_token_path(HOST).replace("${HOME}/x", "${ENV:AGENTKIT_T_UNSET_QQ}");
        let e = load_str(&t, "host", Some(PathBuf::from("/r"))).unwrap_err();
        assert!(e.contains("AGENTKIT_T_UNSET_QQ") && e.contains("unset"), "{e}");
        let t = HOST.replace("testdata/profile/token.txt", "/nonexistent/agentkit-token");
        let e = load_str(&t, "host", Some(PathBuf::from("/r"))).unwrap_err();
        assert!(e.contains("/nonexistent/agentkit-token"), "{e}");
    }

    #[test]
    fn env_default_form_falls_back_when_unset_or_empty_and_prefers_a_set_value() {
        std::env::set_var("AGENTKIT_T_EMPTY", "");
        std::env::set_var("AGENTKIT_T_SETURL", "http://127.0.0.1:9999/mcp");
        let mk = |url: &str, auth: &str| {
            format!("[agent]\nname = \"d\"\n[[server]]\nname = \"cua\"\ntransport = \"http\"\nurl = \"{url}\"\nheaders = {{ Authorization = \"Bearer {auth}\" }}\ngrant = \"session\"\n")
        };
        let p = load_str(&mk("${ENV:AGENTKIT_T_UNSET_URL:-http://127.0.0.1:13211/mcp}", "${ENV:AGENTKIT_T_EMPTY:-}"), "d", None).unwrap();
        assert_eq!(p.servers[0].spec.transport, Transport::Http { url: "http://127.0.0.1:13211/mcp".into(), headers: vec![("Authorization".into(), "Bearer ".into())] });
        let p = load_str(&mk("${ENV:AGENTKIT_T_SETURL:-http://other/mcp}", "x"), "d", None).unwrap();
        assert_eq!(p.servers[0].spec.transport, Transport::Http { url: "http://127.0.0.1:9999/mcp".into(), headers: vec![("Authorization".into(), "Bearer x".into())] });
        assert!(p.secrets.is_empty(), "an ENV value is a secret only when the secrets list names it");
        let e = load_str(&mk("${ENV:AGENTKIT_T_UNSET_URL}", "x"), "d", None).unwrap_err();
        assert!(e.contains("AGENTKIT_T_UNSET_URL") && e.contains("unset"), "{e}");
    }

    #[test]
    fn repo_expansion_without_a_repo_is_an_error() {
        let e = load_str(&with_token_path(HOST), "host", None).unwrap_err();
        assert!(e.contains("${REPO}"), "{e}");
    }

    #[test]
    fn duplicates_and_bad_names_fail() {
        let t = with_token_path(HOST);
        let e = load_str(&t.replace("name = \"web\"", "name = \"hercule\""), "host", Some(PathBuf::from("/r"))).unwrap_err();
        assert!(e.contains("duplicate server"), "{e}");
        let e = load_str(&t.replace("prefix = \"w_\"", "prefix = \"\"").replace("name = \"web_fetch\"", "name = \"hercule_run\""), "host", Some(PathBuf::from("/r"))).unwrap_err();
        assert!(e.contains("duplicate public tool name"), "{e}");
        let e = load_str(&t.replace("prefix = \"w_\"", "prefix = \"w x\""), "host", Some(PathBuf::from("/r"))).unwrap_err();
        assert!(e.contains("valid function name"), "{e}");
    }

    #[test]
    fn minimal_profile_gets_the_documented_defaults() {
        let p = load_str("[agent]\nname = \"min\"\n", "min", None).unwrap();
        assert_eq!((p.max_steps, p.max_seconds, p.max_result_chars, p.max_total_result_chars), (16, 600, 12000, 60000));
        assert!(p.servers.is_empty() && p.secrets.is_empty() && p.system.is_none());
    }

    #[test]
    fn load_dir_reports_each_file_on_its_own() {
        let dir = format!("{}/testdata/profile/dir", env!("CARGO_MANIFEST_DIR"));
        let got = load_dir(Path::new(&dir));
        let names: Vec<&str> = got.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(names, vec!["bad", "good"]);
        assert!(got[0].1.as_ref().unwrap_err().contains("missing class"));
        assert_eq!(got[1].1.as_ref().unwrap().servers[0].tools[0].name, "web_search");
    }
}
