//! Pins the class table of design section 6 against the profiles T3 ships in profiles/agent/*.toml.
//! `cargo test -- --ignored shipped_profiles_class_table` (the integrator runs it once the files exist).

use agentkit::profile::{self, Class, Grant, Profile};
use std::collections::BTreeMap;
use std::path::PathBuf;

const WEB: [(&str, Class); 2] = [("web_search", Class::Read), ("web_fetch", Class::Read)];
const BROWSER: [(&str, Class); 12] = [
    ("browser_snapshot", Class::Read),
    ("browser_tabs", Class::Read),
    ("browser_go", Class::Read),
    ("browser_open", Class::Read),
    ("browser_scroll", Class::Read),
    ("browser_wait_for", Class::Read),
    ("browser_ocr", Class::Read),
    ("browser_table", Class::Read),
    ("browser_click", Class::Mutate),
    ("browser_type", Class::Mutate),
    ("browser_set", Class::Mutate),
    ("browser_pick", Class::Mutate),
];
const HERCULE: [(&str, Class); 5] = [
    ("hercule_info", Class::Read),
    ("hercule_read", Class::Read),
    ("hercule_read_file", Class::Read),
    ("hercule_run", Class::Mutate),
    ("hercule_write_file", Class::Mutate),
];
const CUA: [(&str, Class); 7] = [
    ("cua_open", Class::Read),
    ("cua_screenshot", Class::Read),
    ("cua_status", Class::Read),
    ("cua_close", Class::Read),
    ("cua_action", Class::Mutate),
    ("cua_run_task", Class::Mutate),
    ("cua_control", Class::Mutate),
];
const NEVER: [&str; 8] = ["eval", "upload", "fetch", "config", "mail_", "deepseek_", "discourse", "youtube_upload"];

fn table(p: &Profile) -> BTreeMap<String, (Class, Grant)> {
    let mut m = BTreeMap::new();
    for s in &p.servers {
        for r in &s.tools {
            m.insert(format!("{}{}", s.prefix, r.name), (r.class, s.grant));
        }
    }
    m
}

fn expect(rows: &[&[(&str, Class)]], grants: &[(&str, Grant)]) -> BTreeMap<String, (Class, Grant)> {
    let mut m = BTreeMap::new();
    for set in rows {
        for (n, c) in set.iter() {
            let g = grants.iter().find(|(p, _)| n.starts_with(p)).map(|(_, g)| *g).unwrap_or(Grant::Open);
            m.insert(n.to_string(), (*c, g));
        }
    }
    m
}

#[test]
#[ignore = "needs profiles/agent/*.toml from the tools-eval lane"]
fn shipped_profiles_class_table() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../profiles/agent");
    let mut got: BTreeMap<String, Profile> = BTreeMap::new();
    for (name, r) in profile::load_dir(&dir) {
        got.insert(name.clone(), r.unwrap_or_else(|e| panic!("profile {name}: {e}")));
    }
    let sessions = [("hercule_", Grant::Session), ("cua_", Grant::Session)];
    let want: [(&str, BTreeMap<String, (Class, Grant)>); 4] = [
        ("default", expect(&[&WEB], &[])),
        ("browser", expect(&[&WEB, &BROWSER], &[])),
        ("host", expect(&[&WEB, &BROWSER, &HERCULE, &CUA], &sessions)),
        ("eval", expect(&[&WEB, &BROWSER, &HERCULE, &CUA], &sessions)),
    ];
    for (name, rows) in want {
        let p = got.get(name).unwrap_or_else(|| panic!("profiles/agent/{name}.toml is missing"));
        assert_eq!(table(p), rows, "profile {name}: class and grant table");
        for s in &p.servers {
            for r in &s.tools {
                let public = format!("{}{}", s.prefix, r.name);
                assert!(!NEVER.iter().any(|n| r.name == *n || (n.ends_with('_') && r.name.starts_with(n))), "{name}: {public} is never offered");
                if s.prefix == "browser_" {
                    assert_eq!(r.pin.get("port"), Some(&serde_json::json!(9261)), "{name}: {public} must pin port 9261");
                }
            }
        }
        if p.servers.iter().flat_map(|s| s.tools.iter().map(move |r| (s, r))).any(|(s, r)| s.prefix == "browser_" && (r.name == "go" || r.name == "open")) {
            for (s, r) in p.servers.iter().flat_map(|s| s.tools.iter().map(move |r| (s, r))) {
                if s.prefix == "browser_" && (r.name == "go" || r.name == "open") {
                    assert!(r.url_args.contains(&"url".to_string()), "{name}: browser_{} needs url_args = [\"url\"]", r.name);
                }
            }
        }
    }
    assert!(got["eval"].servers.iter().any(|s| !s.allow_hosts.is_empty()), "eval needs allow_hosts for the eval page server");
    assert!(got["host"].servers.iter().all(|s| s.allow_hosts.is_empty()), "host has no allow_hosts");
}
