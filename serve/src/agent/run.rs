//! The agent loop (design 7.5): model turn, parse calls, judge each call (block, approve, run), push the fenced
//! result, repeat until an answer or a budget stop. Model turns are non-streaming, as in the BARO_NEURONS loop.

use super::session::{random_hex, Decision, RunGuard, Session};
use super::*;
use agentkit::mcp::{Content, McpError};
use agentkit::policy::{self, Ctx, Exposed, Verdict};
use agentkit::profile::{Class, Grant, ToolRule};
use agentkit::toolwire;
use serde_json::Map;
use std::time::Instant;

pub struct RunOpts {
    pub run: String,
    pub max_steps: u32,
    pub max_seconds: u32,
}

pub struct Outcome {
    /// The final `chat.completion` with summed usage and the `agent` object; Null when `error` is set.
    pub resp: Value,
    pub error: Option<String>,
    pub meta: Value,
}

struct Tool {
    ex: Exposed,
    server: usize,
    rule: ToolRule,
}

struct Call {
    id: String,
    name: String,
    args: Map<String, Value>,
}

struct Exec {
    content: String,
}

const PREVIEW_CHARS: usize = 400;
const BUDGET_NOTE: &str = "Budget reached. Answer now from the results you have.";

struct Loop<'a> {
    agent: &'a Agent,
    sess: &'a Arc<Session>,
    run: String,
    tap: Option<mpsc::UnboundedSender<Value>>,
    tools: Vec<Tool>,
    steps: u64,
    /// Steps of the session's earlier runs: step numbers (events, results/N.txt) continue across runs.
    base: u64,
    started: Instant,
    summary: Vec<Value>,
    cache: HashMap<String, String>,
    untrusted: Vec<String>,
    total_chars: usize,
    max_seconds: u32,
}

impl Loop<'_> {
    fn em(&self, kind: &str, fields: Value) -> Value {
        let ev = self.sess.emit(&self.run, kind, fields);
        if let Some(t) = &self.tap {
            if t.send(ev.clone()).is_err() {
                self.sess.cancel();
            }
        }
        ev
    }

    fn over_time(&self) -> bool {
        self.started.elapsed().as_secs() >= self.max_seconds as u64
    }

    fn tool_names(&self) -> Vec<String> {
        self.tools.iter().map(|t| t.ex.public_name.clone()).collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn result(&mut self, step: u64, call: &Call, class: &str, status: &'static str, preview: &str, content: String, truncated: bool, blobs: Vec<Value>, t0: Instant, extra: Option<(&str, Value)>) -> Exec {
        let ms = t0.elapsed().as_millis() as u64;
        let chars = content.chars().count();
        let mut f = json!({"step": step, "id": call.id, "status": status, "ms": ms, "chars": chars, "truncated": truncated,
                           "preview": preview.chars().take(PREVIEW_CHARS).collect::<String>(), "blobs": blobs});
        if let Some((k, v)) = extra {
            f[k] = v;
        }
        self.em("tool_result", f);
        self.summary.push(json!({"step": step, "tool": call.name, "class": class, "args": self.summary_args(&call.args), "status": status,
                                 "ms": ms, "chars": chars, "truncated": truncated}));
        let _ = self.sess.audit.put_result(step, &content);
        Exec { content }
    }

    fn summary_args(&self, a: &Map<String, Value>) -> Value {
        session::redact_value(&Value::Object(a.clone()), self.sess.secrets())
    }

    async fn exec(&mut self, call: &Call) -> Exec {
        self.steps += 1;
        self.sess.add_steps(1);
        let step = self.base + self.steps;
        let t0 = Instant::now();
        let profile = self.sess.profile.clone();
        let Some(ti) = self.tools.iter().position(|t| t.ex.public_name == call.name) else {
            self.em("tool_call", json!({"step": step, "id": call.id, "tool": call.name, "server": Value::Null, "class": Value::Null,
                                        "args": self.summary_args(&call.args)}));
            self.em("guard", json!({"step": step, "kind": "unknown_tool", "detail": call.name}));
            let msg = format!("Unknown tool {}. Available tools: {}.", call.name, self.tool_names().join(", "));
            return self.result(step, call, "", "error", &msg, msg.clone(), false, vec![], t0, None);
        };
        let (ex, rule, entry) = (self.tools[ti].ex.clone(), self.tools[ti].rule.clone(), &profile.servers[self.tools[ti].server]);
        let class = if ex.class == Class::Read { "read" } else { "mutate" };
        let args = policy::final_args(&rule, &call.args);
        self.em("tool_call", json!({"step": step, "id": call.id, "tool": ex.public_name, "server": ex.server, "class": class,
                                    "args": self.summary_args(&args)}));
        let key = {
            let sorted: std::collections::BTreeMap<&String, &Value> = args.iter().collect();
            format!("{}\u{0}{}", ex.public_name, serde_json::to_string(&sorted).unwrap_or_default())
        };
        if let Some(prev) = self.cache.get(&key).cloned() {
            self.em("guard", json!({"step": step, "kind": "duplicate", "detail": "same tool and arguments as an earlier call; the earlier result is returned"}));
            return self.result(step, call, class, "ok", "(repeated call, earlier result)", prev, false, vec![], t0, Some(("cached", json!(true))));
        }
        let ctx = Ctx { self_addrs: &self.agent.self_addrs, secrets: self.sess.secrets(), allow_hosts: &entry.allow_hosts };
        match policy::judge(&rule, &args, &ctx) {
            Verdict::Block { kind, reason } => {
                self.em("guard", json!({"step": step, "kind": kind, "detail": reason}));
                let msg = format!("Blocked: {reason}. Do not try this again in another form; tell the user what you wanted to do and why.");
                return self.result(step, call, class, "blocked", &msg, msg.clone(), false, vec![], t0, None);
            }
            Verdict::NeedApproval { display } => {
                if self.sess.ephemeral {
                    let msg = "Blocked: this request has no approver, so a tool that changes things cannot run.".to_string();
                    self.em("guard", json!({"step": step, "kind": "no_approver", "detail": msg}));
                    return self.result(step, call, class, "blocked", &msg, msg.clone(), false, vec![], t0, None);
                }
                let Ok(aid) = random_hex(6) else {
                    let msg = "Blocked: no random id for the approval.".to_string();
                    return self.result(step, call, class, "error", &msg, msg.clone(), false, vec![], t0, None);
                };
                let wait = self.agent.cfg.approval_wait;
                let approval = json!({"id": format!("a-{aid}"), "tool": ex.public_name, "args": self.summary_args(&args), "display": display,
                                      "after_untrusted": self.untrusted, "expires_at": session::now_ms() + wait.as_millis() as u64});
                let decision = self.sess.ask(&self.run, step, approval.clone(), wait).await;
                match decision {
                    Decision::Approve => {}
                    Decision::Deny => {
                        let msg = "The user denied this call. Do not try it again in another form; tell the user what you wanted to do and why.".to_string();
                        return self.result(step, call, class, "denied", &msg, msg.clone(), false, vec![], t0, None);
                    }
                    Decision::Timeout => {
                        let msg = format!("The user did not answer within {} s; the call was not run.", wait.as_secs());
                        return self.result(step, call, class, "timeout", &msg, msg.clone(), false, vec![], t0, None);
                    }
                    Decision::Cancelled => {
                        let msg = "The run was cancelled; the call was not run.".to_string();
                        return self.result(step, call, class, "skipped", &msg, msg.clone(), false, vec![], t0, None);
                    }
                }
            }
            Verdict::Run => {}
        }
        let conn = match self.agent.conn(self.sess, entry).await {
            Ok(c) => c,
            Err(e) => {
                let msg = format!("The tool server is not available: {e}");
                return self.result(step, call, class, "error", &msg, msg.clone(), false, vec![], t0, None);
            }
        };
        let wait = Duration::from_millis(entry.spec.call_ms.max(1000) + 5000);
        let called = tokio::time::timeout(wait, conn.client.call(&ex.tool, &Value::Object(args.clone()))).await;
        let (mut status, text, mut blobs): (&'static str, String, Vec<Value>);
        status = "ok";
        blobs = Vec::new();
        match called {
            Err(_) | Ok(Err(McpError::Timeout)) => {
                status = "timeout";
                text = "The tool did not answer in time.".into();
            }
            Ok(Err(e)) => {
                status = "error";
                text = format!("Tool error: {e}");
                if matches!(e, McpError::Transport(_) | McpError::Spawn(_)) {
                    self.agent.evict(self.sess, entry).await;
                }
            }
            Ok(Ok(cr)) => {
                if cr.is_error {
                    status = "error";
                }
                let mut parts = Vec::new();
                for c in cr.content {
                    match c {
                        Content::Text(t) => parts.push(t),
                        Content::Image { mime, data_b64 } => {
                            let bytes = audit::b64_decode(&data_b64).unwrap_or_default();
                            let bid = self.sess.next_blob_id();
                            let mime = if audit::safe_mime(&mime) { mime } else { "application/octet-stream".into() };
                            match self.sess.audit.put_blob(&bid, &mime, &bytes) {
                                Ok(()) => {
                                    parts.push(format!("[image {bid} {mime} {} bytes]", bytes.len()));
                                    blobs.push(json!({"id": bid, "mime": mime, "bytes": bytes.len()}));
                                }
                                Err(e) => parts.push(format!("[image not stored: {e}]")),
                            }
                        }
                    }
                }
                text = parts.join("\n");
            }
        }
        let text = policy::redact(&text, self.sess.secrets());
        let markers = policy::injection_markers(&text);
        if !markers.is_empty() {
            self.em("guard", json!({"step": step, "kind": "injection_marker", "detail": markers.join(", ")}));
        }
        let left = profile.max_total_result_chars.saturating_sub(self.total_chars);
        let limit = profile.max_result_chars.min(left);
        let (fenced, truncated) = if limit == 0 {
            ("[the result budget of this run is used up]".to_string(), true)
        } else {
            policy::fence(&ex.public_name, &text, limit)
        };
        self.total_chars += fenced.chars().count();
        if status == "ok" {
            self.cache.insert(key, fenced.clone());
        }
        if !self.untrusted.contains(&ex.public_name) {
            self.untrusted.push(ex.public_name.clone());
        }
        eprintln!("agent: {} {} {status} {}ms", self.sess.id, ex.public_name, t0.elapsed().as_millis());
        self.result(step, call, class, status, &text, fenced, truncated, blobs, t0, None)
    }
}

fn str_args(v: &Value) -> Map<String, Value> {
    match v {
        Value::Object(o) => o.clone(),
        Value::String(s) => serde_json::from_str::<Value>(s).ok().and_then(|x| x.as_object().cloned()).unwrap_or_default(),
        _ => Map::new(),
    }
}

/// The system message carries the guard text; a request without one gets a new first message.
fn add_system(msgs: &mut Vec<Value>, extra: &str) {
    match msgs.first_mut() {
        Some(m) if m["role"] == "system" => match m["content"].clone() {
            Value::String(s) => m["content"] = json!(format!("{s}\n\n{extra}")),
            Value::Array(mut a) => {
                a.push(json!({"type": "text", "text": extra}));
                m["content"] = Value::Array(a);
            }
            _ => m["content"] = json!(extra),
        },
        _ => msgs.insert(0, json!({"role": "system", "content": extra})),
    }
}

fn add_usage(sum: &mut [u64; 2], resp: &Value) {
    sum[0] += resp["usage"]["prompt_tokens"].as_u64().unwrap_or(0);
    sum[1] += resp["usage"]["completion_tokens"].as_u64().unwrap_or(0);
}

fn usage_value(sum: &[u64; 2], last: &Value) -> Value {
    let mut u = last["usage"].clone();
    if !u.is_object() {
        u = json!({});
    }
    u["prompt_tokens"] = json!(sum[0]);
    u["completion_tokens"] = json!(sum[1]);
    u["total_tokens"] = json!(sum[0] + sum[1]);
    u
}

fn tool_calls_json(calls: &[&Call]) -> Value {
    Value::Array(
        calls
            .iter()
            .map(|c| json!({"id": c.id, "type": "function", "function": {"name": c.name, "arguments": Value::Object(c.args.clone()).to_string()}}))
            .collect(),
    )
}

pub async fn run<B: ChatBackend>(agent: &Agent, sess: &Arc<Session>, backend: &B, mut req: Value, opts: RunOpts, tap: Option<mpsc::UnboundedSender<Value>>) -> Outcome {
    let started = Instant::now();
    let profile = sess.profile.clone();
    let template = backend.template();
    let wire = toolwire::detect(template.as_deref());
    let tool_role = template.as_deref().map(toolwire::template_takes_tool_role).unwrap_or(true);

    let client_tools: Vec<Value> = req.get("tools").and_then(Value::as_array).cloned().unwrap_or_default();
    let client_names: Vec<String> = client_tools.iter().filter_map(|t| t.pointer("/function/name").and_then(Value::as_str).map(String::from)).collect();
    let mut msgs: Vec<Value> = req["messages"].as_array().cloned().unwrap_or_default();
    if let Some(o) = req.as_object_mut() {
        for k in ["agent", "tools", "tool_choice", "stream", "neurons", "messages"] {
            o.remove(k);
        }
    }

    let mut lp = Loop {
        agent,
        sess,
        run: opts.run.clone(),
        tap,
        tools: Vec::new(),
        steps: 0,
        base: sess.steps_used(),
        started,
        summary: Vec::new(),
        cache: HashMap::new(),
        untrusted: Vec::new(),
        total_chars: 0,
        max_seconds: opts.max_seconds,
    };
    let mut unavailable: Vec<(String, String)> = Vec::new();
    for (i, entry) in profile.servers.iter().enumerate() {
        let allowed = entry.grant == Grant::Open || (!sess.ephemeral && agent.cfg.host && sess.grants.contains(&entry.spec.name));
        if !allowed {
            continue;
        }
        match agent.conn(sess, entry).await {
            Ok(c) => {
                for ex in policy::expose(entry, &c.defs) {
                    if sess.ephemeral && ex.class != Class::Read {
                        continue;
                    }
                    if lp.tools.iter().any(|t| t.ex.public_name == ex.public_name) {
                        continue;
                    }
                    if let Some(rule) = entry.tools.iter().find(|r| r.name == ex.tool) {
                        lp.tools.push(Tool { ex, server: i, rule: rule.clone() });
                    }
                }
            }
            Err(e) => unavailable.push((entry.spec.name.clone(), e)),
        }
    }
    let exposed: Vec<Exposed> = lp.tools.iter().map(|t| t.ex.clone()).collect();
    let mut tools_json = match policy::openai_tools(&exposed) {
        Value::Array(a) => a,
        _ => Vec::new(),
    };
    let server_names = lp.tool_names();
    let client_only: Vec<String> = client_names.iter().filter(|n| !server_names.contains(n)).cloned().collect();
    tools_json.extend(client_tools.iter().filter(|t| t.pointer("/function/name").and_then(Value::as_str).is_some_and(|n| client_only.iter().any(|c| c == n))).cloned());

    lp.em("run_start", json!({"profile": profile.name, "tools": lp.tools.iter().map(|t| json!({"name": t.ex.public_name,
        "class": if t.ex.class == Class::Read { "read" } else { "mutate" }})).collect::<Vec<_>>(),
        "budget": {"max_steps": opts.max_steps, "max_seconds": opts.max_seconds}}));
    for (name, e) in &unavailable {
        lp.em("guard", json!({"step": 0, "kind": "server_unavailable", "detail": format!("{name}: {e}")}));
    }

    let mut extra = policy::GUARD_PROMPT.to_string();
    if let Some(s) = &profile.system {
        extra.push_str("\n\n");
        extra.push_str(s);
    }
    if template.as_deref().is_some_and(|t| !toolwire::template_renders_tools(t)) {
        if let Some(h) = toolwire::prompt_hint(wire, &Value::Array(tools_json.clone())) {
            extra.push_str("\n\n");
            extra.push_str(&h);
        }
    }
    add_system(&mut msgs, &extra);

    let mut usage = [0u64; 2];
    let mut turn = 0u64;
    let mut call_n = 0u64;
    let mut stop: &'static str = "answer";
    let mut final_resp = Value::Null;
    let mut error: Option<String> = None;
    loop {
        let hit = if sess.cancelled() {
            Some("cancelled")
        } else if lp.steps >= opts.max_steps as u64 {
            Some("max_steps")
        } else if lp.over_time() {
            Some("max_seconds")
        } else {
            None
        };
        turn += 1;
        lp.em("turn_start", json!({"turn": turn}));
        let mut body = req.clone();
        if hit.is_some() {
            msgs.push(json!({"role": "user", "content": BUDGET_NOTE}));
        } else if !tools_json.is_empty() {
            body["tools"] = Value::Array(tools_json.clone());
        }
        body["messages"] = Value::Array(msgs.clone());
        let t_turn = Instant::now();
        let resp = match backend.chat(body).await {
            Ok(r) => r,
            Err(e) => {
                error = Some(e);
                stop = "error";
                break;
            }
        };
        add_usage(&mut usage, &resp);
        let msg = resp["choices"][0]["message"].clone();
        let raw_content = msg["content"].as_str().unwrap_or("").to_string();
        let mut content = raw_content.clone();
        let mut calls: Vec<Call> = Vec::new();
        if hit.is_none() {
            if let Some(arr) = msg["tool_calls"].as_array().filter(|a| !a.is_empty()) {
                for c in arr {
                    call_n += 1;
                    calls.push(Call { id: format!("call_{call_n}"), name: c["function"]["name"].as_str().unwrap_or("").to_string(), args: str_args(&c["function"]["arguments"]) });
                }
            } else {
                let mut names = server_names.clone();
                names.extend(client_only.iter().cloned());
                let (left, parsed) = toolwire::parse(wire, &raw_content, &names);
                if !parsed.is_empty() {
                    content = left;
                    for (name, args) in parsed {
                        call_n += 1;
                        calls.push(Call { id: format!("call_{call_n}"), name, args });
                    }
                }
            }
        }
        let mut turn_end = json!({"turn": turn, "tool_calls": calls.len(), "usage": resp["usage"], "ms": t_turn.elapsed().as_millis() as u64});
        if let Some(room) = resp.get("agent_max_tokens") {
            turn_end["max_tokens"] = room.clone();
        }
        lp.em("turn_end", turn_end);
        if let Some(why) = hit {
            stop = why;
            final_resp = resp;
            break;
        }
        if calls.is_empty() {
            final_resp = resp;
            break;
        }
        if calls.iter().any(|c| client_only.contains(&c.name)) {
            let (mine, theirs): (Vec<&Call>, Vec<&Call>) = calls.iter().partition(|c| client_only.contains(&c.name));
            for c in theirs {
                lp.steps += 1;
                sess.add_steps(1);
                let t0 = Instant::now();
                let class = lp.tools.iter().find(|t| t.ex.public_name == c.name).map(|t| if t.ex.class == Class::Read { "read" } else { "mutate" }).unwrap_or("");
                lp.em("tool_call", json!({"step": lp.base + lp.steps, "id": c.id, "tool": c.name, "server": Value::Null, "class": class, "args": lp.summary_args(&c.args)}));
                let note = "Not run: the same turn called a tool of the client.".to_string();
                let step = lp.base + lp.steps;
                lp.result(step, c, class, "skipped", &note, note.clone(), false, vec![], t0, None);
            }
            let mut r = resp;
            r["choices"][0]["message"]["content"] = json!(content);
            r["choices"][0]["message"]["tool_calls"] = tool_calls_json(&mine);
            r["choices"][0]["finish_reason"] = json!("tool_calls");
            final_resp = r;
            stop = "client_tools";
            break;
        }
        if tool_role {
            msgs.push(json!({"role": "assistant", "content": content, "tool_calls": tool_calls_json(&calls.iter().collect::<Vec<_>>())}));
        } else {
            msgs.push(json!({"role": "assistant", "content": raw_content}));
        }
        for c in &calls {
            let out = if sess.cancelled() {
                lp.steps += 1;
                sess.add_steps(1);
                let t0 = Instant::now();
                let step = lp.base + lp.steps;
                lp.em("tool_call", json!({"step": step, "id": c.id, "tool": c.name, "server": Value::Null, "class": Value::Null, "args": lp.summary_args(&c.args)}));
                let note = "The run was cancelled; the call was not run.".to_string();
                lp.result(step, c, "", "skipped", &note, note.clone(), false, vec![], t0, None)
            } else {
                lp.exec(c).await
            };
            if tool_role {
                msgs.push(json!({"role": "tool", "tool_call_id": c.id, "content": out.content}));
            } else {
                msgs.push(json!({"role": "user", "content": out.content}));
            }
        }
    }

    let ms = started.elapsed().as_millis() as u64;
    let usage_v = if final_resp.is_null() { json!({"prompt_tokens": usage[0], "completion_tokens": usage[1], "total_tokens": usage[0] + usage[1]}) } else { usage_value(&usage, &final_resp) };
    lp.em("run_end", json!({"stop": stop, "steps": lp.steps, "ms": ms, "usage": usage_v}));
    let meta = json!({"session": sess.id, "run": opts.run, "profile": profile.name, "stop": stop, "steps": lp.summary});
    let resp = if error.is_some() {
        Value::Null
    } else {
        final_resp["usage"] = usage_v;
        final_resp["agent"] = meta.clone();
        final_resp
    };
    Outcome { resp, error, meta }
}

/// The non-streaming answer: the final `chat.completion`, or a 502 naming the model-turn error beside the agent object.
pub fn response(out: Outcome) -> Response {
    match out.error {
        None => Json(out.resp).into_response(),
        Some(e) => (StatusCode::BAD_GATEWAY, Json(json!({"error": {"message": e, "type": "agent_error", "code": 502}, "agent": out.meta}))).into_response(),
    }
}

/// Streaming: each event as a chunk with a top-level `agent` field (a standard client ignores it), then the final
/// answer as reasoning and content chunks, the finish chunk and `[DONE]`.
pub fn stream<B: ChatBackend>(agent: Arc<Agent>, sess: Arc<Session>, backend: B, body: Value, opts: RunOpts, guard: RunGuard) -> Response {
    let (tx, rx) = mpsc::unbounded_channel::<Value>();
    let id = format!("chatcmpl-agent-{}", opts.run);
    let model = body.get("model").cloned().unwrap_or(Value::Null);
    let created = now();
    let task_tx = tx.clone();
    drop(tx);
    tokio::spawn(async move {
        let _guard = guard;
        let out = run(&agent, &sess, &backend, body, opts, Some(task_tx.clone())).await;
        for c in final_chunks(&out) {
            if task_tx.send(c).is_err() {
                break;
            }
        }
    });
    let wrap = move |v: Value| -> Value {
        if v.get("object").is_some() || v.get("error").is_some() {
            return v;
        }
        json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model, "choices": [{"index": 0, "delta": {}}], "agent": v})
    };
    let body = tokio_stream::wrappers::UnboundedReceiverStream::new(rx)
        .map(move |v| Ok::<_, Infallible>(SseEvent::default().data(wrap(v).to_string())))
        .chain(tokio_stream::once(Ok(SseEvent::default().data("[DONE]"))));
    Sse::new(body).keep_alive(KeepAlive::default()).into_response()
}

fn final_chunks(out: &Outcome) -> Vec<Value> {
    if let Some(e) = &out.error {
        return vec![json!({"error": {"message": e, "type": "agent_error"}, "agent": out.meta})];
    }
    let r = &out.resp;
    let (id, model, created) = (r["id"].clone(), r["model"].clone(), r["created"].clone());
    let chunk = |delta: Value, finish: Value, extra: Option<Value>| {
        let mut c = json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model,
                           "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]});
        if let Some(u) = extra {
            c["usage"] = u;
        }
        c
    };
    let msg = &r["choices"][0]["message"];
    let mut v = Vec::new();
    let mut first = true;
    let mut with_role = |mut d: Value| {
        if std::mem::take(&mut first) {
            d["role"] = json!("assistant");
        }
        d
    };
    if let Some(rc) = msg["reasoning_content"].as_str().filter(|s| !s.is_empty()) {
        v.push(chunk(with_role(json!({"reasoning_content": rc})), Value::Null, None));
    }
    let content = msg["content"].as_str().unwrap_or("");
    if !content.is_empty() || v.is_empty() {
        v.push(chunk(with_role(json!({"content": content})), Value::Null, None));
    }
    if let Some(tc) = msg["tool_calls"].as_array().filter(|a| !a.is_empty()) {
        let d: Vec<Value> = tc.iter().enumerate().map(|(i, c)| json!({"index": i, "id": c["id"], "type": "function", "function": c["function"]})).collect();
        v.push(chunk(json!({"tool_calls": d}), Value::Null, None));
    }
    v.push(chunk(json!({}), r["choices"][0]["finish_reason"].clone(), Some(r["usage"].clone())));
    v
}
