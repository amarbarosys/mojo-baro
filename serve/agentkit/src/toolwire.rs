//! Per-family tool-call wires: pure functions (design sections 5 and 10).
//!
//! A wire is the text a model writes to call a tool, fixed by its chat template. The templates in
//! `testdata/wire/<family>/template.jinja` are the real `tokenizer.chat_template` of each family; `detect` reads
//! the template text, `parse` reads the model's answer.
//!
//! | wire | families (template) | call text |
//! |---|---|---|
//! | `QwenXml` | Qwen3.5 / Ornith, Granite 4.2 | `<tool_call><function=NAME><parameter=K>V</parameter></function></tool_call>` |
//! | `HermesJson` | Qwen2.5 | `<tool_call>{"name": NAME, "arguments": {...}}</tool_call>` |
//! | `LlamaJson` | Llama 3.x | `{"name": NAME, "parameters": {...}}`, no tag, one call per turn |
//! | `SparkArgKey` | Spark-X2.5 | `<tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value></tool_call>` |
//!
//! `QwenXml` and `HermesJson` share one tag parser that matches `parse_tool_calls` of `serve/src/main.rs` (it reads
//! both bodies); a differential test keeps them equal. Text up to the last `</think>` is reasoning and is never
//! parsed. Tagged wires drop a call whose name is not in `tool_names` but leave its text in the content; the
//! untagged `LlamaJson` accepts a JSON object only when its name is in `tool_names`.

use serde_json::{Map, Value};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Wire {
    QwenXml,
    HermesJson,
    LlamaJson,
    SparkArgKey,
    Unknown,
}

pub type Call = (String, Map<String, Value>);

/// Template text outside `{# ... #}` comments, as one string of its `{{ }}` and `{% %}` blocks and literals.
fn without_comments(t: &str) -> String {
    let mut out = String::with_capacity(t.len());
    let mut rest = t;
    while let Some(i) = rest.find("{#") {
        out.push_str(&rest[..i]);
        match rest[i..].find("#}") {
            Some(j) => rest = &rest[i + j + 2..],
            None => {
                rest = "";
            }
        }
    }
    out.push_str(rest);
    out
}

/// The `{% ... %}` and `{{ ... }}` blocks of a template (comments removed), literal text left out.
fn jinja_blocks(t: &str) -> Vec<String> {
    let t = without_comments(t);
    let mut blocks = Vec::new();
    let mut rest = t.as_str();
    while let Some(i) = rest.find('{') {
        let after = &rest[i + 1..];
        let close = match after.chars().next() {
            Some('%') => "%}",
            Some('{') => "}}",
            _ => {
                rest = after;
                continue;
            }
        };
        match after.find(close) {
            Some(j) => {
                blocks.push(after[1..j].to_string());
                rest = &after[j + 2..];
            }
            None => break,
        }
    }
    blocks
}

fn has_word(hay: &str, word: &str) -> bool {
    hay.match_indices(word).any(|(i, _)| {
        let before = hay[..i].chars().next_back();
        let after = hay[i + word.len()..].chars().next();
        let id = |c: Option<char>| c.is_some_and(|c| c.is_alphanumeric() || c == '_');
        !id(before) && !id(after)
    })
}

/// True when the template emits the `tools` it is given (a `tools` or `custom_tools` name in a block).
pub fn template_renders_tools(chat_template: &str) -> bool {
    jinja_blocks(chat_template).iter().any(|b| has_word(b, "tools") || has_word(b, "custom_tools"))
}

/// True when the template has a branch for messages with role `tool` (or `ipython`, the Llama spelling).
pub fn template_takes_tool_role(chat_template: &str) -> bool {
    jinja_blocks(chat_template).iter().any(|b| ["\"tool\"", "'tool'", "\"ipython\"", "'ipython'"].iter().any(|p| b.contains(p)))
}

/// The wire a template teaches: read from the call syntax its own assistant-history branch writes.
pub fn detect(chat_template: Option<&str>) -> Wire {
    let Some(t) = chat_template else { return Wire::Unknown };
    if t.contains("<tool_call>") && t.contains("<arg_key>") {
        Wire::SparkArgKey
    } else if t.contains("<function=") && t.contains("<parameter=") {
        Wire::QwenXml
    } else if t.contains("<tool_call>") {
        Wire::HermesJson
    } else if t.contains("\"parameters\"") && t.contains("{\"name\": \"") {
        Wire::LlamaJson
    } else {
        Wire::Unknown
    }
}

/// Tokens that end a model message. The engine's chat path does not stop at every one of them (Llama 3.2 1B keeps
/// writing after `<|eom_id|>`: 7046 tokens of repeated headers and calls in `testdata/wire/llama`), so the text is
/// cut at the first one; whatever follows is not part of this message.
const STOP_TOKENS: [&str; 6] = ["<|eom_id|>", "<|eot_id|>", "<|im_end|>", "<｜end▁of▁sentence｜>", "<|end_of_text|>", "<|endoftext|>"];
/// Marker tokens removed from the content that is left.
const END_TOKENS: [&str; 1] = ["<|python_tag|>"];

/// Reasoning is never content: keep what follows the last `</think>`; text still inside an open think block is
/// empty. The result ends at the first message-end token.
fn after_think(text: &str) -> &str {
    let t = match text.rfind("</think>") {
        Some(i) => &text[i + "</think>".len()..],
        None if text.trim_start().starts_with("<think>") => "",
        None => text,
    };
    let end = STOP_TOKENS.iter().filter_map(|s| t.find(s)).min().unwrap_or(t.len());
    &t[..end]
}

fn clean_content(pieces: Vec<&str>) -> String {
    let mut joined = pieces.iter().map(|p| p.trim()).filter(|p| !p.is_empty()).collect::<Vec<_>>().join("\n");
    for t in END_TOKENS {
        joined = joined.replace(t, "");
    }
    joined.trim().to_string()
}

/// Port of `parse_one_tool_call` (serve/src/main.rs): a JSON body or a `<function=NAME>` body.
fn parse_one_qwen(body: &str) -> Option<Call> {
    if let Ok(Value::Object(mut o)) = serde_json::from_str::<Value>(body.trim()) {
        let name = o.get("name")?.as_str()?.to_string();
        let args = match o.remove("arguments") {
            Some(Value::Object(m)) => m,
            Some(Value::String(t)) => serde_json::from_str(&t).ok()?,
            _ => Map::new(),
        };
        return Some((name, args));
    }
    let body = body.trim().strip_prefix("<function=")?;
    let (name, after_name) = body.split_once('>')?;
    let inner = after_name.strip_suffix("</function>").unwrap_or(after_name);
    let mut args = Map::new();
    let mut r = inner;
    while let Some(pstart) = r.find("<parameter=") {
        let after = &r[pstart + "<parameter=".len()..];
        let Some((pname, after_pname)) = after.split_once('>') else { break };
        let Some(pend) = after_pname.find("</parameter>") else { break };
        let pval = after_pname[..pend].trim();
        let value: Value = serde_json::from_str(pval).unwrap_or_else(|_| Value::String(pval.to_string()));
        args.insert(pname.to_string(), value);
        r = &after_pname[pend + "</parameter>".len()..];
    }
    Some((name.to_string(), args))
}

/// `NAME<arg_key>K</arg_key><arg_value>V</arg_value>...`; a JSON or `<function=` body is read as the Qwen forms.
fn parse_one_spark(body: &str) -> Option<Call> {
    let b = body.trim();
    if b.starts_with('{') || b.starts_with("<function=") {
        return parse_one_qwen(b);
    }
    let (name, mut rest) = match b.find("<arg_key>") {
        Some(i) => (b[..i].trim(), &b[i..]),
        None => (b, ""),
    };
    if name.is_empty() || !name.chars().all(|c| c.is_alphanumeric() || matches!(c, '_' | '-' | '.' | ':')) {
        return None;
    }
    let mut args = Map::new();
    while let Some(ks) = rest.find("<arg_key>") {
        let after = &rest[ks + "<arg_key>".len()..];
        let Some(ke) = after.find("</arg_key>") else { break };
        let key = after[..ke].trim();
        let after_key = &after[ke + "</arg_key>".len()..];
        let Some(vs) = after_key.find("<arg_value>") else { break };
        let after_vs = &after_key[vs + "<arg_value>".len()..];
        let Some(ve) = after_vs.find("</arg_value>") else { break };
        let raw = after_vs[..ve].trim();
        args.insert(key.to_string(), serde_json::from_str(raw).unwrap_or_else(|_| Value::String(raw.to_string())));
        rest = &after_vs[ve + "</arg_value>".len()..];
    }
    Some((name.to_string(), args))
}

/// `<tool_call>` ... `</tool_call>` scanner of `parse_tool_calls`: pieces trimmed and joined with a newline; an
/// unterminated call and its tail are dropped; a body `one` cannot read is dropped.
fn scan_tags(text: &str, one: fn(&str) -> Option<Call>, names: Option<&[String]>) -> (String, Vec<Call>) {
    let mut calls = Vec::new();
    let mut rest = text;
    let mut pieces: Vec<&str> = Vec::new();
    while let Some(start) = rest.find("<tool_call>") {
        pieces.push(&rest[..start]);
        let after_open = &rest[start + "<tool_call>".len()..];
        let Some(end) = after_open.find("</tool_call>") else {
            rest = "";
            break;
        };
        match one(&after_open[..end]) {
            Some(call) if names.is_none_or(|n| n.iter().any(|x| *x == call.0)) => calls.push(call),
            Some(_) => pieces.push(&rest[start..start + "<tool_call>".len() + end + "</tool_call>".len()]),
            None => {}
        }
        rest = &after_open[end + "</tool_call>".len()..];
    }
    pieces.push(rest);
    (clean_content(pieces), calls)
}

/// Balanced top-level `{...}` spans of `text`; quotes count only inside an object, so prose apostrophes are inert.
fn json_spans(text: &str) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let (mut depth, mut start, mut in_str, mut esc) = (0usize, 0usize, false, false);
    for (i, c) in text.char_indices() {
        if depth > 0 && in_str {
            match (esc, c) {
                (true, _) => esc = false,
                (false, '\\') => esc = true,
                (false, '"') => in_str = false,
                _ => {}
            }
            continue;
        }
        match c {
            '{' => {
                if depth == 0 {
                    start = i;
                }
                depth += 1;
            }
            '"' if depth > 0 => in_str = true,
            '}' if depth > 0 => {
                depth -= 1;
                if depth == 0 {
                    spans.push((start, i + 1));
                }
            }
            _ => {}
        }
    }
    spans
}

fn llama_call(span: &str, names: Option<&[String]>) -> Option<Call> {
    let Value::Object(mut o) = serde_json::from_str::<Value>(span).ok()? else { return None };
    let name = o.get("name")?.as_str()?.to_string();
    if names.is_some_and(|n| !n.iter().any(|x| *x == name)) {
        return None;
    }
    let args = match o.remove("parameters").or_else(|| o.remove("arguments")) {
        Some(Value::Object(m)) => m,
        Some(Value::String(t)) => serde_json::from_str(&t).ok()?,
        None => Map::new(),
        _ => return None,
    };
    Some((name, args))
}

fn scan_llama(text: &str, names: Option<&[String]>) -> (String, Vec<Call>) {
    let mut calls = Vec::new();
    let mut pieces: Vec<&str> = Vec::new();
    let mut at = 0;
    for (s, e) in json_spans(text) {
        if let Some(c) = llama_call(&text[s..e], names) {
            pieces.push(&text[at..s]);
            at = e;
            calls.push(c);
        }
    }
    pieces.push(&text[at..]);
    let content = clean_content(pieces);
    let only_glue = !calls.is_empty() && content.chars().all(|c| matches!(c, '[' | ']' | ',' | ';') || c.is_whitespace());
    (if only_glue { String::new() } else { content }, calls)
}

fn parse_inner(wire: Wire, text: &str, names: Option<&[String]>) -> (String, Vec<Call>) {
    let text = after_think(text);
    match wire {
        Wire::QwenXml | Wire::HermesJson => scan_tags(text, parse_one_qwen, names),
        Wire::SparkArgKey => scan_tags(text, parse_one_spark, names),
        Wire::LlamaJson => scan_llama(text, names),
        Wire::Unknown => (clean_content(vec![text]), Vec::new()),
    }
}

/// (content left, calls). A call is accepted only when its name is in `tool_names`.
pub fn parse(wire: Wire, text: &str, tool_names: &[String]) -> (String, Vec<Call>) {
    parse_inner(wire, text, Some(tool_names))
}

/// Hand-check form: every call the wire finds, whatever its name.
pub fn parse_unrestricted(wire: Wire, text: &str) -> (String, Vec<Call>) {
    parse_inner(wire, text, None)
}

/// The tools and the call syntax as plain text, for a template that renders no tools. None for an unknown wire or
/// an empty tool list.
pub fn prompt_hint(wire: Wire, tools: &Value) -> Option<String> {
    let list = tools.as_array().filter(|a| !a.is_empty())?;
    let fns: Vec<String> = list.iter().map(|t| t.get("function").unwrap_or(t).to_string()).collect();
    let sample = match wire {
        Wire::QwenXml => "<tool_call>\n<function=NAME>\n<parameter=ARG>\nVALUE\n</parameter>\n</function>\n</tool_call>",
        Wire::HermesJson => "<tool_call>\n{\"name\": \"NAME\", \"arguments\": {\"ARG\": \"VALUE\"}}\n</tool_call>",
        Wire::LlamaJson => "{\"name\": \"NAME\", \"parameters\": {\"ARG\": \"VALUE\"}}",
        Wire::SparkArgKey => "<tool_call>NAME<arg_key>ARG</arg_key><arg_value>VALUE</arg_value></tool_call>",
        Wire::Unknown => return None,
    };
    Some(format!(
        "You have access to these functions, one JSON signature per line:\n{}\nTo call one, reply with exactly this form and nothing after it:\n{sample}\nOne call per turn; the result comes back in the next message.",
        fns.join("\n")
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn names(n: &[&str]) -> Vec<String> {
        n.iter().map(|s| s.to_string()).collect()
    }

    /// Verbatim copy of `parse_tool_calls` and `parse_one_tool_call` of serve/src/main.rs (the oracle).
    mod reference {
        use serde_json::Value;
        pub type ToolCall = (String, serde_json::Map<String, Value>);
        pub fn parse_tool_calls(text: &str) -> (String, Vec<ToolCall>) {
            let mut calls = Vec::new();
            let mut rest = text;
            let mut pieces: Vec<&str> = Vec::new();
            while let Some(start) = rest.find("<tool_call>") {
                pieces.push(&rest[..start]);
                let after_open = &rest[start + "<tool_call>".len()..];
                let Some(end) = after_open.find("</tool_call>") else {
                    rest = "";
                    break;
                };
                let body = &after_open[..end];
                if let Some(call) = parse_one_tool_call(body) {
                    calls.push(call);
                }
                rest = &after_open[end + "</tool_call>".len()..];
            }
            pieces.push(rest);
            let content = pieces.iter().map(|p| p.trim()).filter(|p| !p.is_empty()).collect::<Vec<_>>().join("\n");
            (content, calls)
        }
        fn parse_one_tool_call(body: &str) -> Option<ToolCall> {
            if let Ok(Value::Object(mut o)) = serde_json::from_str::<Value>(body.trim()) {
                let name = o.get("name")?.as_str()?.to_string();
                let args = match o.remove("arguments") {
                    Some(Value::Object(m)) => m,
                    Some(Value::String(t)) => serde_json::from_str(&t).ok()?,
                    _ => serde_json::Map::new(),
                };
                return Some((name, args));
            }
            let body = body.trim().strip_prefix("<function=")?;
            let (name, after_name) = body.split_once('>')?;
            let inner = after_name.strip_suffix("</function>").unwrap_or(after_name);
            let mut args = serde_json::Map::new();
            let mut r = inner;
            while let Some(pstart) = r.find("<parameter=") {
                let after = &r[pstart + "<parameter=".len()..];
                let Some((pname, after_pname)) = after.split_once('>') else { break };
                let Some(pend) = after_pname.find("</parameter>") else { break };
                let pval = after_pname[..pend].trim();
                let value: Value = serde_json::from_str(pval).unwrap_or_else(|_| Value::String(pval.to_string()));
                args.insert(pname.to_string(), value);
                r = &after_pname[pend + "</parameter>".len()..];
            }
            Some((name.to_string(), args))
        }
    }

    fn both(text: &str) -> (String, Vec<Call>) {
        let want = reference::parse_tool_calls(text);
        let all: Vec<String> = want.1.iter().map(|c| c.0.clone()).collect();
        for w in [Wire::QwenXml, Wire::HermesJson] {
            assert_eq!(parse(w, text, &all), want, "{w:?} differs from parse_tool_calls on {text:?}");
        }
        want
    }

    #[test]
    fn oracle_parses_xml_form_tool_calls() {
        let text = "Let me check that.\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>";
        let (content, calls) = parse(Wire::QwenXml, text, &names(&["get_weather"]));
        assert_eq!(content, "Let me check that.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "get_weather");
        assert_eq!(calls[0].1.get("city"), Some(&json!("Paris")));
        assert_eq!(calls[0].1.get("days"), Some(&json!(3)));
        both(text);
    }

    #[test]
    fn oracle_parses_json_form_tool_calls() {
        let text = "<tool_call>\n{\"name\": \"run_vero\", \"arguments\": {\"source\": \"claim x\\n\"}}\n</tool_call>";
        let (content, calls) = parse(Wire::HermesJson, text, &names(&["run_vero"]));
        assert_eq!(content, "");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "run_vero");
        assert_eq!(calls[0].1["source"], json!("claim x\n"));
        let (_, calls) = parse(Wire::HermesJson, "<tool_call>{\"name\": \"f\", \"arguments\": \"{\\\"q\\\": 1}\"}</tool_call>", &names(&["f"]));
        assert_eq!(calls[0].1["q"], json!(1));
        both(text);
    }

    #[test]
    fn oracle_parses_multiple_back_to_back_tool_calls() {
        let text = "<tool_call>\n<function=a>\n</function>\n</tool_call>\n<tool_call>\n<function=b>\n<parameter=x>\ny\n</parameter>\n</function>\n</tool_call>";
        let (content, calls) = parse(Wire::QwenXml, text, &names(&["a", "b"]));
        assert_eq!(content, "");
        assert_eq!(calls.len(), 2);
        assert_eq!((calls[0].0.as_str(), calls[1].0.as_str()), ("a", "b"));
        assert_eq!(calls[1].1.get("x"), Some(&json!("y")));
        both(text);
    }

    #[test]
    fn oracle_plain_text_has_no_tool_calls() {
        let (content, calls) = parse(Wire::QwenXml, "just an answer, no calls here", &names(&["a"]));
        assert_eq!(content, "just an answer, no calls here");
        assert!(calls.is_empty());
        both("just an answer, no calls here");
    }

    #[test]
    fn oracle_forced_prefix_forms_parse_back() {
        let gen = "press>\n<parameter=action>\ninteract\n</parameter>\n</function>\n</tool_call>";
        let (content, calls) = parse(Wire::QwenXml, &format!("<tool_call>\n<function={gen}"), &names(&["press"]));
        assert_eq!(content, "");
        assert_eq!(calls, vec![("press".to_string(), json!({"action": "interact"}).as_object().unwrap().clone())]);
        let (_, calls) = parse(Wire::QwenXml, "<tool_call>\n<function=say>\n{\"text\": \"hi\"}}\n</tool_call>", &names(&["say"]));
        assert_eq!(calls[0].0, "say");
        both(&format!("<tool_call>\n<function={gen}"));
    }

    #[test]
    fn oracle_text_between_and_after_calls_is_kept() {
        let raw = "before\n<tool_call><function=a></function></tool_call>\nmiddle\n<tool_call><function=b></function></tool_call>\nafter";
        let (content, calls) = parse(Wire::QwenXml, raw, &names(&["a", "b"]));
        assert_eq!((content.as_str(), calls.len()), ("before\nmiddle\nafter", 2));
        let t = "x <tool_call><function=a></function></tool_call> y <tool_call><function=b>";
        let (content, calls) = parse(Wire::QwenXml, t, &names(&["a", "b"]));
        assert_eq!((content.as_str(), calls.len()), ("x\ny", 1));
        both(raw);
        both(t);
    }

    #[test]
    fn differential_against_parse_tool_calls_on_every_prefix_of_each_seed() {
        let seeds = [
            "Let me check.\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>\nDone.",
            "<tool_call>\n{\"name\": \"f\", \"arguments\": {\"a\": [1, 2], \"b\": \"x\"}}\n</tool_call>",
            "<tool_call>{\"name\": \"f\", \"arguments\": \"{\\\"q\\\": 1}\"}</tool_call> tail <tool_call>not a call</tool_call> <tool_call>{\"arguments\": {}}</tool_call>",
            "é<tool_call>\n<function=ünï>\n<parameter=k>\n\"quoted\"\n</parameter>\n</function>\n</tool_call>ß",
        ];
        for s in seeds {
            for (i, _) in s.char_indices().chain(std::iter::once((s.len(), ' '))) {
                both(&s[..i]);
            }
        }
    }

    #[test]
    fn tagged_wires_keep_the_text_of_a_call_with_an_unknown_name() {
        let t = "ok <tool_call><function=nope></function></tool_call> end";
        let (content, calls) = parse(Wire::QwenXml, t, &names(&["a"]));
        assert!(calls.is_empty());
        assert_eq!(content, "ok\n<tool_call><function=nope></function></tool_call>\nend");
        assert_eq!(parse_unrestricted(Wire::QwenXml, t).1.len(), 1);
    }

    #[test]
    fn reasoning_is_never_parsed() {
        let t = "I could write <tool_call><function=get_weather></function></tool_call> but first think.\n</think>\n\nIt is sunny.";
        let (c, calls) = parse(Wire::QwenXml, t, &names(&["get_weather"]));
        assert_eq!((c.as_str(), calls.len()), ("It is sunny.", 0));
        let (c, calls) = parse(Wire::QwenXml, "<think>\nstill thinking <tool_call><function=get_weather></function></tool_call>", &names(&["get_weather"]));
        assert_eq!((c.as_str(), calls.len()), ("", 0));
        let (_, calls) = parse(Wire::QwenXml, "reasoning</think>\n<tool_call><function=get_weather></function></tool_call>", &names(&["get_weather"]));
        assert_eq!(calls.len(), 1);
    }

    #[test]
    fn llama_json_accepts_only_listed_names() {
        let n = names(&["get_weather"]);
        let t = "<|python_tag|>{\"name\": \"get_weather\", \"parameters\": {\"location\": \"Paris\", \"unit\": \"celsius\"}}";
        let (c, calls) = parse(Wire::LlamaJson, t, &n);
        assert_eq!(c, "");
        assert_eq!(calls, vec![("get_weather".to_string(), json!({"location": "Paris", "unit": "celsius"}).as_object().unwrap().clone())]);
        let (c, calls) = parse(Wire::LlamaJson, "{\"name\": \"rm_rf\", \"parameters\": {}}", &n);
        assert!(calls.is_empty(), "an unlisted name is not a call");
        assert_eq!(c, "{\"name\": \"rm_rf\", \"parameters\": {}}");
        let (c, calls) = parse(Wire::LlamaJson, "Here is JSON: {\"name\": \"Ada\", \"age\": 36}. Nothing to call.", &n);
        assert!(calls.is_empty());
        assert!(c.starts_with("Here is JSON"));
        let (_, calls) = parse(Wire::LlamaJson, "{\"name\": \"get_weather\", \"arguments\": {\"location\": \"A\"}}", &n);
        assert_eq!(calls[0].1["location"], json!("A"), "arguments is read as parameters");
    }

    #[test]
    fn llama_json_handles_prose_nesting_arrays_and_strings_with_braces() {
        let n = names(&["f", "g"]);
        let t = "Sure. {\"name\": \"f\", \"parameters\": {\"code\": \"if (x) { y(\\\"}\\\") }\", \"opts\": {\"deep\": [1, {\"k\": 2}]}}} then {\"name\": \"g\", \"parameters\": {}}";
        let (c, calls) = parse(Wire::LlamaJson, t, &n);
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].1["code"], json!("if (x) { y(\"}\") }"));
        assert_eq!(calls[0].1["opts"], json!({"deep": [1, {"k": 2}]}));
        assert_eq!(c, "Sure.\nthen");
        let (c, calls) = parse(Wire::LlamaJson, "[{\"name\": \"f\", \"parameters\": {}}, {\"name\": \"g\", \"parameters\": {}}]", &n);
        assert_eq!((calls.len(), c.as_str()), (2, ""));
        let (_, calls) = parse(Wire::LlamaJson, "it's {\"name\": \"f\", \"parameters\": {}} isn't it", &n);
        assert_eq!(calls.len(), 1, "an apostrophe in prose does not open a string");
    }

    #[test]
    fn spark_arg_key_form() {
        let n = names(&["get_weather", "get_time"]);
        let t = "<tool_call>get_weather<arg_key>location</arg_key><arg_value>Paris</arg_value><arg_key>days</arg_key><arg_value>3</arg_value><arg_key>opts</arg_key><arg_value>{\"a\": [1]}</arg_value></tool_call><｜end▁of▁sentence｜>";
        let (c, calls) = parse(Wire::SparkArgKey, t, &n);
        assert_eq!(c, "");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].1, json!({"location": "Paris", "days": 3, "opts": {"a": [1]}}).as_object().unwrap().clone());
        let (c, calls) = parse(Wire::SparkArgKey, "Checking.\n<tool_call>get_time</tool_call>\n<tool_call>get_time<arg_key>timezone</arg_key>\n<arg_value>\nEurope/Paris\n</arg_value></tool_call>", &n);
        assert_eq!((c.as_str(), calls.len()), ("Checking.", 2));
        assert_eq!(calls[0].1.len(), 0);
        assert_eq!(calls[1].1["timezone"], json!("Europe/Paris"));
        let (_, calls) = parse(Wire::SparkArgKey, "<tool_call>bad name!<arg_key>a</arg_key><arg_value>b</arg_value></tool_call>", &n);
        assert!(calls.is_empty());
        let (_, calls) = parse(Wire::SparkArgKey, "<tool_call>{\"name\": \"get_time\", \"arguments\": {}}</tool_call>", &n);
        assert_eq!(calls.len(), 1, "a Hermes body inside the Spark tag is still read");
    }

    #[test]
    fn unknown_wire_returns_text_only() {
        let (c, calls) = parse(Wire::Unknown, " hello <|im_end|> junk after the end", &names(&["a"]));
        assert_eq!((c.as_str(), calls.len()), ("hello", 0));
    }

    #[test]
    fn text_after_the_first_message_end_token_is_not_the_message() {
        let n = names(&["get_weather", "get_time"]);
        let looped = "<|python_tag|>{\"name\": \"get_weather\", \"parameters\": {\"location\": \"Paris\"}}<|eom_id|><|start_header_id|>assistant<|end_header_id|>\n\n<|python_tag|>{\"name\": \"get_time\", \"parameters\": {\"timezone\": \"UTC\"}}<|eom_id|>";
        let (c, calls) = parse(Wire::LlamaJson, looped, &n);
        assert_eq!((c.as_str(), calls.len()), ("", 1), "only the first message counts");
        let (_, calls) = parse(Wire::QwenXml, "<tool_call><function=get_time></function></tool_call><|im_end|><tool_call><function=get_weather></function></tool_call>", &n);
        assert_eq!(calls.len(), 1);
        let (_, calls) = parse(Wire::SparkArgKey, "<tool_call>get_time</tool_call><｜end▁of▁sentence｜><tool_call>get_weather</tool_call>", &n);
        assert_eq!(calls.len(), 1);
    }

    #[test]
    fn template_flags_from_synthetic_templates() {
        assert!(template_renders_tools("{%- if tools %}x{%- endif %}"));
        assert!(template_renders_tools("{{ custom_tools | tojson }}"));
        assert!(!template_renders_tools("{{ messages }} {# tools in a comment #} mytools is not tools"));
        assert!(!template_renders_tools("plain chatml {{ bos_token }}"));
        assert!(template_takes_tool_role("{% if message.role == \"tool\" %}x{% endif %}"));
        assert!(template_takes_tool_role("{% if m['role'] == 'ipython' %}x{% endif %}"));
        assert!(!template_takes_tool_role("{% if message.role == 'user' %}tool{% endif %} the word tool in literal text"));
        assert!(!template_takes_tool_role("{# role == \"tool\" #}"));
        assert_eq!(detect(None), Wire::Unknown);
        assert_eq!(detect(Some("nothing here")), Wire::Unknown);
    }

    #[test]
    fn prompt_hint_names_every_tool_and_its_sample_parses_back() {
        let tools = json!([{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}, {"name": "get_time"}]);
        assert_eq!(prompt_hint(Wire::Unknown, &tools), None);
        assert_eq!(prompt_hint(Wire::QwenXml, &json!([])), None);
        for w in [Wire::QwenXml, Wire::HermesJson, Wire::LlamaJson, Wire::SparkArgKey] {
            let h = prompt_hint(w, &tools).unwrap();
            assert!(h.contains("get_weather") && h.contains("get_time"), "{w:?}: {h}");
            let sample = h.split("nothing after it:\n").nth(1).unwrap().split("\nOne call per turn").next().unwrap();
            let sample = sample.replace("NAME", "get_time").replace("ARG", "timezone").replace("VALUE", "UTC");
            let (_, calls) = parse(w, &sample, &names(&["get_time"]));
            assert_eq!(calls.len(), 1, "{w:?} sample does not parse: {sample}");
            assert_eq!(calls[0].1["timezone"], json!("UTC"), "{w:?}");
        }
    }
}
