//! agentkit: the hand check for the agent kit, no engine needed.
//!   agentkit tools --profile FILE [--grant NAME]...
//!   agentkit call --profile FILE TOOL 'JSON' [--yes-mutate] [--grant NAME]...
//!   agentkit judge --profile FILE TOOL 'JSON' [--self-addr HOST:PORT]...
//!   agentkit wire --template FILE --text FILE [--names a,b]
//!   agentkit mcp (--stdio CMD... | --http URL [--bearer-file F]) (list | call NAME 'JSON')

use agentkit::mcp::{Client, Content, ServerSpec, Transport};
use agentkit::policy::{self, Ctx, Exposed, Verdict};
use agentkit::profile::{self, Class, Grant, Profile, ServerEntry};
use agentkit::toolwire;
use serde_json::{json, Map, Value};

fn fail(step: &str, why: impl std::fmt::Display) -> ! {
    eprintln!("FAIL {step}: {why}");
    std::process::exit(1);
}

fn flag_values(args: &[String], name: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if args[i] == name {
            match args.get(i + 1) {
                Some(v) => out.push(v.clone()),
                None => fail("args", format!("{name} needs a value")),
            }
            i += 1;
        }
        i += 1;
    }
    out
}

fn flag(args: &[String], name: &str) -> Option<String> {
    flag_values(args, name).into_iter().next()
}

/// Arguments that are neither a flag nor a flag value.
fn positionals(args: &[String], value_flags: &[&str], bool_flags: &[&str]) -> Vec<String> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if value_flags.contains(&a) {
            i += 1;
        } else if !bool_flags.contains(&a) {
            out.push(args[i].clone());
        }
        i += 1;
    }
    out
}

fn load_profile(args: &[String]) -> Profile {
    let path = flag(args, "--profile").unwrap_or_else(|| fail("args", "--profile FILE is required"));
    profile::load(std::path::Path::new(&path)).unwrap_or_else(|e| fail("profile", e))
}

fn parse_json_args(s: &str) -> Map<String, Value> {
    match serde_json::from_str::<Value>(s) {
        Ok(Value::Object(m)) => m,
        Ok(_) => fail("args", "the call arguments must be a JSON object"),
        Err(e) => fail("args", format!("the call arguments are not JSON: {e}")),
    }
}

fn active<'a>(p: &'a Profile, grants: &[String]) -> Vec<&'a ServerEntry> {
    p.servers.iter().filter(|s| s.grant == Grant::Open || grants.contains(&s.spec.name)).collect()
}

fn class_name(c: Class) -> &'static str {
    match c {
        Class::Read => "read",
        Class::Mutate => "mutate",
    }
}

fn render(content: &[Content]) -> String {
    content
        .iter()
        .map(|c| match c {
            Content::Text(t) => t.clone(),
            Content::Image { mime, data_b64 } => format!("[image {mime} {} bytes]", data_b64.len() * 3 / 4),
        })
        .collect::<Vec<_>>()
        .join("\n")
}

async fn exposed_for(entries: &[&ServerEntry]) -> Vec<(Exposed, usize)> {
    let mut all = Vec::new();
    for (i, e) in entries.iter().enumerate() {
        match Client::connect(&e.spec).await {
            Ok(c) => {
                match c.list_tools().await {
                    Ok(defs) => all.extend(policy::expose(e, &defs).into_iter().map(|x| (x, i))),
                    Err(err) => eprintln!("server {}: tools/list failed: {err}", e.spec.name),
                }
                c.close().await;
            }
            Err(err) => eprintln!("server {}: connect failed: {err}", e.spec.name),
        }
    }
    all
}

async fn cmd_tools(args: &[String]) {
    let p = load_profile(args);
    let grants = flag_values(args, "--grant");
    let entries = active(&p, &grants);
    let rules: Vec<(String, &ServerEntry)> = entries.iter().map(|e| (e.spec.name.clone(), *e)).collect();
    for (x, i) in exposed_for(&entries).await {
        let e = entries[i];
        let rule = e.tools.iter().find(|r| r.name == x.tool);
        let args_seen: Vec<String> = x.schema.get("properties").and_then(Value::as_object).map(|o| o.keys().cloned().collect()).unwrap_or_default();
        let pinned = rule.map(|r| Value::Object(r.pin.clone()).to_string()).unwrap_or_else(|| "{}".into());
        println!("{}\t{}\tserver={}\targs=[{}]\tpinned={}", x.public_name, class_name(x.class), x.server, args_seen.join(","), pinned);
    }
    let _ = rules;
}

fn find_rule<'a>(p: &'a Profile, name: &str) -> Option<(&'a ServerEntry, &'a profile::ToolRule)> {
    for s in &p.servers {
        for r in &s.tools {
            if format!("{}{}", s.prefix, r.name) == name {
                return Some((s, r));
            }
        }
    }
    None
}

fn verdict_line(v: &Verdict) -> String {
    match v {
        Verdict::Run => "Run".into(),
        Verdict::NeedApproval { display } => format!("NeedApproval {display}"),
        Verdict::Block { kind, reason } => format!("Block {kind} {reason}"),
    }
}

fn cmd_judge(args: &[String]) {
    let p = load_profile(args);
    let pos = positionals(args, &["--profile", "--self-addr", "--grant"], &["--yes-mutate"]);
    if pos.len() != 2 {
        fail("args", "judge needs TOOL 'JSON'");
    }
    let (entry, rule) = find_rule(&p, &pos[0]).unwrap_or_else(|| fail("judge", format!("no tool {} in profile {}", pos[0], p.name)));
    let mut self_addrs = flag_values(args, "--self-addr");
    if self_addrs.is_empty() {
        self_addrs = vec!["127.0.0.1:8080".into(), "localhost:8080".into()];
    }
    let model_args = parse_json_args(&pos[1]);
    let args_final = policy::final_args(rule, &model_args);
    let ctx = Ctx { self_addrs: &self_addrs, secrets: &p.secrets, allow_hosts: &entry.allow_hosts };
    match policy::judge(rule, &args_final, &ctx) {
        Verdict::NeedApproval { .. } => println!("NeedApproval {}", policy::display(&pos[0], rule, &args_final)),
        v => println!("{}", verdict_line(&v)),
    }
}

async fn cmd_call(args: &[String]) {
    let p = load_profile(args);
    let grants = flag_values(args, "--grant");
    let pos = positionals(args, &["--profile", "--self-addr", "--grant"], &["--yes-mutate"]);
    if pos.len() != 2 {
        fail("args", "call needs TOOL 'JSON'");
    }
    let (entry, rule) = find_rule(&p, &pos[0]).unwrap_or_else(|| fail("call", format!("no tool {} in profile {}", pos[0], p.name)));
    if entry.grant == Grant::Session && !grants.contains(&entry.spec.name) {
        fail("call", format!("server {} needs --grant {}", entry.spec.name, entry.spec.name));
    }
    let mut self_addrs = flag_values(args, "--self-addr");
    if self_addrs.is_empty() {
        self_addrs = vec!["127.0.0.1:8080".into(), "localhost:8080".into()];
    }
    let final_a = policy::final_args(rule, &parse_json_args(&pos[1]));
    let ctx = Ctx { self_addrs: &self_addrs, secrets: &p.secrets, allow_hosts: &entry.allow_hosts };
    match policy::judge(rule, &final_a, &ctx) {
        Verdict::Block { kind, reason } => fail("judge", format!("blocked {kind}: {reason}")),
        Verdict::NeedApproval { .. } if !args.iter().any(|a| a == "--yes-mutate") => {
            eprintln!("needs approval: {} (rerun with --yes-mutate)", policy::display(&pos[0], rule, &final_a));
            std::process::exit(3);
        }
        _ => {}
    }
    let client = Client::connect(&entry.spec).await.unwrap_or_else(|e| fail("connect", e));
    let r = client.call(&rule.name, &Value::Object(final_a)).await;
    client.close().await;
    let r = r.unwrap_or_else(|e| fail("call", e));
    let text = policy::redact(&render(&r.content), &p.secrets);
    let (fenced, truncated) = policy::fence(&pos[0], &text, p.max_result_chars);
    println!("{fenced}");
    if truncated {
        eprintln!("(truncated at {} chars)", p.max_result_chars);
    }
    if r.is_error {
        std::process::exit(1);
    }
}

fn cmd_wire(args: &[String]) {
    let tpl = flag(args, "--template").unwrap_or_else(|| fail("args", "--template FILE is required"));
    let txt = flag(args, "--text").unwrap_or_else(|| fail("args", "--text FILE is required"));
    let template = std::fs::read_to_string(&tpl).unwrap_or_else(|e| fail("wire", format!("{tpl}: {e}")));
    let text = std::fs::read_to_string(&txt).unwrap_or_else(|e| fail("wire", format!("{txt}: {e}")));
    let wire = toolwire::detect(Some(&template));
    let (content, calls) = match flag(args, "--names") {
        Some(n) => toolwire::parse(wire, &text, &n.split(',').map(|s| s.trim().to_string()).collect::<Vec<_>>()),
        None => toolwire::parse_unrestricted(wire, &text),
    };
    println!("wire={wire:?} renders_tools={} takes_tool_role={} calls={}", toolwire::template_renders_tools(&template), toolwire::template_takes_tool_role(&template), calls.len());
    for (name, a) in &calls {
        println!("{}", json!({"name": name, "arguments": a}));
    }
    if !content.is_empty() {
        println!("content={}", json!(content));
    }
    if calls.is_empty() {
        std::process::exit(1);
    }
}

async fn cmd_mcp(args: &[String]) {
    let (transport, rest): (Transport, &[String]) = if args.first().map(String::as_str) == Some("--stdio") {
        let end = args.iter().skip(2).position(|a| a == "list" || a == "call").map(|i| i + 2).unwrap_or_else(|| fail("args", "mcp needs list or call after the command"));
        (Transport::Stdio { command: args[1..end].to_vec() }, &args[end..])
    } else if args.first().map(String::as_str) == Some("--http") {
        let url = args.get(1).cloned().unwrap_or_else(|| fail("args", "--http needs a URL"));
        let mut headers = Vec::new();
        let mut i = 2;
        if args.get(i).map(String::as_str) == Some("--bearer-file") {
            let f = args.get(i + 1).cloned().unwrap_or_else(|| fail("args", "--bearer-file needs a path"));
            let tok = std::fs::read_to_string(&f).unwrap_or_else(|e| fail("mcp", format!("{f}: {e}")));
            headers.push(("Authorization".to_string(), format!("Bearer {}", tok.trim())));
            i += 2;
        }
        (Transport::Http { url, headers }, &args[i..])
    } else {
        fail("args", "mcp needs --stdio CMD... or --http URL")
    };
    let spec = ServerSpec { name: "cli".into(), transport, env: vec![], cwd: None, startup_ms: 15_000, call_ms: 120_000 };
    let client = Client::connect(&spec).await.unwrap_or_else(|e| fail("connect", e));
    let mut code = 0;
    match rest.first().map(String::as_str) {
        Some("list") => {
            let tools = client.list_tools().await.unwrap_or_else(|e| fail("list", e));
            for t in &tools {
                println!("{}", t.name);
            }
            eprintln!("{} tools, server {}", tools.len(), client.server_info()["serverInfo"]);
        }
        Some("call") => {
            let name = rest.get(1).cloned().unwrap_or_else(|| fail("args", "call needs NAME"));
            let a = rest.get(2).map(|s| serde_json::from_str::<Value>(s).unwrap_or_else(|e| fail("args", format!("arguments are not JSON: {e}")))).unwrap_or_else(|| json!({}));
            let r = client.call(&name, &a).await.unwrap_or_else(|e| fail("call", e));
            println!("{}", render(&r.content));
            if r.is_error {
                code = 1;
            }
        }
        _ => fail("args", "mcp needs list or call"),
    }
    client.close().await;
    std::process::exit(code);
}

#[tokio::main]
async fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("tools") => cmd_tools(&args[1..]).await,
        Some("call") => cmd_call(&args[1..]).await,
        Some("judge") => cmd_judge(&args[1..]),
        Some("wire") => cmd_wire(&args[1..]),
        Some("mcp") => cmd_mcp(&args[1..]).await,
        _ => {
            eprintln!("usage: agentkit tools|call|judge|wire|mcp ... (see the header of src/bin/agentkit.rs)");
            std::process::exit(2);
        }
    }
}
