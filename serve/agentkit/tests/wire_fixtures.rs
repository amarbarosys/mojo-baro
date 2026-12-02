//! Each family under testdata/wire/ holds its real chat template, the model's answers to the tool question in
//! question.json, and the calls a person read out of each answer (expect-N.json). family.json names the wire the
//! template must be detected as, the two template flags, and where the answers came from.

use agentkit::toolwire::{detect, parse, template_renders_tools, template_takes_tool_role, Wire};
use serde_json::{json, Value};
use std::path::PathBuf;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("testdata/wire")
}

fn wire_named(n: &str) -> Wire {
    match n {
        "QwenXml" => Wire::QwenXml,
        "HermesJson" => Wire::HermesJson,
        "LlamaJson" => Wire::LlamaJson,
        "SparkArgKey" => Wire::SparkArgKey,
        "Unknown" => Wire::Unknown,
        other => panic!("family.json names an unknown wire {other}"),
    }
}

fn families() -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(root()).unwrap().filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.join("family.json").is_file()).collect();
    v.sort();
    v
}

#[test]
fn five_families_are_present() {
    let names: Vec<String> = families().iter().map(|p| p.file_name().unwrap().to_string_lossy().into_owned()).collect();
    assert_eq!(names, vec!["granite", "llama", "ornith", "qwen25", "spark"]);
}

#[test]
fn templates_are_detected_and_flagged_as_recorded() {
    for dir in families() {
        let fam: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("family.json")).unwrap()).unwrap();
        let tpl = std::fs::read_to_string(dir.join("template.jinja")).unwrap();
        let name = dir.file_name().unwrap().to_string_lossy().into_owned();
        assert_eq!(detect(Some(&tpl)), wire_named(fam["wire"].as_str().unwrap()), "{name}: wire");
        assert_eq!(template_renders_tools(&tpl), fam["renders_tools"].as_bool().unwrap(), "{name}: renders_tools");
        assert_eq!(template_takes_tool_role(&tpl), fam["takes_tool_role"].as_bool().unwrap(), "{name}: takes_tool_role");
    }
}

#[test]
fn every_recorded_answer_parses_to_the_calls_read_by_hand() {
    let names: Vec<String> = ["get_weather", "get_time"].iter().map(|s| s.to_string()).collect();
    let mut total = 0;
    for dir in families() {
        let fam: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("family.json")).unwrap()).unwrap();
        let tpl = std::fs::read_to_string(dir.join("template.jinja")).unwrap();
        let wire = detect(Some(&tpl));
        let name = dir.file_name().unwrap().to_string_lossy().into_owned();
        let mut n = 0;
        for i in 1..=9 {
            let raw = dir.join(format!("raw-{i}.txt"));
            if !raw.is_file() {
                continue;
            }
            let expect: Value = serde_json::from_str(&std::fs::read_to_string(dir.join(format!("expect-{i}.json"))).unwrap_or_else(|_| panic!("{name}: raw-{i}.txt has no expect-{i}.json"))).unwrap();
            let (content, calls) = parse(wire, &std::fs::read_to_string(&raw).unwrap(), &names);
            let got: Vec<Value> = calls.iter().map(|(n, a)| json!({"name": n, "arguments": a})).collect();
            assert_eq!(Value::Array(got), expect["calls"], "{name}/raw-{i}.txt calls");
            assert_eq!(content, expect["content"].as_str().unwrap(), "{name}/raw-{i}.txt content");
            n += 1;
        }
        assert!(n >= 1, "{name}: no answers");
        if fam["source"] == "live" {
            assert!(n >= 3, "{name}: a live family keeps three answers, has {n}");
        }
        total += n;
    }
    assert!(total >= 11, "only {total} answers in all");
}
