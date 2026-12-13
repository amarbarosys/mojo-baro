//! Item 20: an OpenAI Batch subset over the local engine. Files and state live under `BARO_BATCH_DIR`
//! (default `$HOME/.cache/baro/batch`); every id is generated hex and never a client path.
//!
//! `POST /v1/files` (multipart, `purpose=batch`) stores a JSONL file; `POST /v1/batches` starts a batch on it;
//! `POST /v1/batch` (raw JSONL body) does both in one call. A batch runs as one task: `BARO_BATCH_CONC` requests in
//! flight (default the engine's capacity), longest prompt first, each through the normal non-stream path with
//! `priority: 0` (interactive requests outrank it). A result line is appended to the output file only when the request
//! is complete, and a restart resumes an unfinished batch from the `custom_id`s already written, so no request is
//! answered twice.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

use axum::extract::{Multipart, Path as UrlPath};
use axum::http::header;
use tokio::io::AsyncWriteExt;

use super::*;

const MAX_FILE: usize = 200 << 20;
const ALLOWED: [&str; 2] = ["/v1/chat/completions", "/v1/completions"];

fn dir() -> PathBuf {
    let d = std::env::var("BARO_BATCH_DIR").unwrap_or_else(|_| format!("{}/.cache/baro/batch", std::env::var("HOME").unwrap_or_default()));
    PathBuf::from(d)
}

fn hex16() -> String {
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seed = format!("{:?}{}{}", SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0), std::process::id(), N.fetch_add(1, Ordering::SeqCst));
    checkpoints::hex(&checkpoints::sha256(seed.as_bytes()))[..16].to_string()
}

/// `file-<16 hex>` or `batch_<16 hex>` only.
fn valid_id(id: &str, prefix: &str) -> bool {
    id.strip_prefix(prefix).is_some_and(|h| h.len() == 16 && h.bytes().all(|b| b.is_ascii_hexdigit()))
}

fn io_err(e: impl std::fmt::Display) -> ApiError {
    ApiError::Plain(StatusCode::INTERNAL_SERVER_ERROR, e.to_string())
}

fn not_found(what: &str, id: &str) -> ApiError {
    ApiError::Plain(StatusCode::NOT_FOUND, format!("{what} {id:?} not found"))
}

fn flags() -> &'static Mutex<HashMap<String, std::sync::Arc<AtomicBool>>> {
    static F: OnceLock<Mutex<HashMap<String, std::sync::Arc<AtomicBool>>>> = OnceLock::new();
    F.get_or_init(Default::default)
}

fn store_file(bytes: &[u8], filename: &str, purpose: &str) -> Result<Value, ApiError> {
    let id = format!("file-{}", hex16());
    std::fs::create_dir_all(dir()).map_err(io_err)?;
    std::fs::write(dir().join(&id), bytes).map_err(io_err)?;
    let meta = json!({"id": id, "object": "file", "bytes": bytes.len(), "filename": filename, "purpose": purpose, "created_at": now()});
    std::fs::write(dir().join(format!("{id}.meta.json")), meta.to_string()).map_err(io_err)?;
    Ok(meta)
}

fn load_json(path: &std::path::Path) -> Option<Value> {
    serde_json::from_slice(&std::fs::read(path).ok()?).ok()
}

fn save_batch(b: &Value) {
    let id = b["id"].as_str().unwrap_or("");
    let tmp = dir().join(format!("{id}.json.tmp"));
    if std::fs::write(&tmp, b.to_string()).is_ok() {
        let _ = std::fs::rename(&tmp, dir().join(format!("{id}.json")));
    }
}

fn load_batch(id: &str) -> Option<Value> {
    valid_id(id, "batch_").then(|| load_json(&dir().join(format!("{id}.json")))).flatten()
}

// ---- routes -------------------------------------------------------------------------------------------

pub async fn upload(mut mp: Multipart) -> Result<Json<Value>, ApiError> {
    let (mut purpose, mut file) = (String::new(), None);
    while let Some(mut field) = mp.next_field().await.map_err(|e| bad(e.to_string()))? {
        match field.name().unwrap_or("") {
            "purpose" => purpose = field.text().await.map_err(|e| bad(e.to_string()))?,
            "file" => {
                let name = field.file_name().unwrap_or("input.jsonl").to_string();
                let mut buf = Vec::new();
                while let Some(chunk) = field.chunk().await.map_err(|e| bad(e.to_string()))? {
                    buf.extend_from_slice(&chunk);
                    if buf.len() > MAX_FILE {
                        return Err(ApiError::Plain(StatusCode::PAYLOAD_TOO_LARGE, format!("file over {} MB", MAX_FILE >> 20)));
                    }
                }
                file = Some((name, buf));
            }
            _ => {}
        }
    }
    if purpose != "batch" {
        return Err(bad("purpose must be \"batch\""));
    }
    let (name, buf) = file.ok_or_else(|| bad("multipart field \"file\" is required"))?;
    Ok(Json(store_file(&buf, &name, "batch")?))
}

pub async fn content(UrlPath(id): UrlPath<String>) -> Result<Response, ApiError> {
    if !valid_id(&id, "file-") {
        return Err(not_found("file", &id));
    }
    let bytes = std::fs::read(dir().join(&id)).map_err(|_| not_found("file", &id))?;
    Ok(([(header::CONTENT_TYPE, "application/jsonl")], bytes).into_response())
}

#[derive(Deserialize)]
pub struct CreateReq {
    input_file_id: String,
    #[serde(default)]
    endpoint: Option<String>,
    #[serde(default)]
    completion_window: Option<String>,
}

fn create_batch(app: &Shared, input: &str, endpoint: &str, window: &str) -> Result<Value, ApiError> {
    if !valid_id(input, "file-") || !dir().join(input).exists() {
        return Err(not_found("input_file_id", input));
    }
    if !ALLOWED.contains(&endpoint) {
        return Err(bad(format!("endpoint must be one of {ALLOWED:?}")));
    }
    let text = std::fs::read_to_string(dir().join(input)).map_err(|_| bad("input file is not UTF-8 text"))?;
    let total = text.lines().filter(|l| !l.trim().is_empty()).count();
    let (out, err) = (store_file(b"", "output.jsonl", "batch_output")?, store_file(b"", "errors.jsonl", "batch_output")?);
    let id = format!("batch_{}", hex16());
    let b = json!({"id": id, "object": "batch", "endpoint": endpoint, "input_file_id": input, "completion_window": window,
        "status": "validating", "output_file_id": out["id"], "error_file_id": err["id"], "created_at": now(),
        "request_counts": {"total": total, "completed": 0, "failed": 0}});
    save_batch(&b);
    spawn_runner(app.clone(), id);
    Ok(b)
}

pub async fn create(State(app): State<Shared>, Json(r): Json<CreateReq>) -> Result<Json<Value>, ApiError> {
    Ok(Json(create_batch(&app, &r.input_file_id, r.endpoint.as_deref().unwrap_or("/v1/chat/completions"), r.completion_window.as_deref().unwrap_or("24h"))?))
}

/// `POST /v1/batch`: the raw JSONL body is upload + create in one call.
pub async fn create_raw(State(app): State<Shared>, body: axum::body::Bytes) -> Result<Json<Value>, ApiError> {
    if body.len() > MAX_FILE {
        return Err(ApiError::Plain(StatusCode::PAYLOAD_TOO_LARGE, format!("body over {} MB", MAX_FILE >> 20)));
    }
    let f = store_file(&body, "input.jsonl", "batch")?;
    Ok(Json(create_batch(&app, f["id"].as_str().unwrap_or(""), "/v1/chat/completions", "24h")?))
}

pub async fn get_one(UrlPath(id): UrlPath<String>) -> Result<Json<Value>, ApiError> {
    load_batch(&id).map(Json).ok_or_else(|| not_found("batch", &id))
}

pub async fn list() -> Json<Value> {
    let mut data: Vec<Value> = std::fs::read_dir(dir()).into_iter().flatten().flatten().filter_map(|e| {
        let n = e.file_name().to_string_lossy().into_owned();
        n.strip_suffix(".json").filter(|b| valid_id(b, "batch_")).and_then(|b| load_batch(b))
    }).collect();
    data.sort_by_key(|b| std::cmp::Reverse(b["created_at"].as_u64().unwrap_or(0)));
    Json(json!({"object": "list", "data": data}))
}

pub async fn cancel(UrlPath(id): UrlPath<String>) -> Result<Json<Value>, ApiError> {
    let mut b = load_batch(&id).ok_or_else(|| not_found("batch", &id))?;
    if !matches!(b["status"].as_str(), Some("validating" | "in_progress")) {
        return Err(bad(format!("batch is {}", b["status"])));
    }
    if let Some(f) = flags().lock().unwrap_or_else(|e| e.into_inner()).get(&id) {
        f.store(true, Ordering::SeqCst);
    }
    b["status"] = json!("cancelling");
    save_batch(&b);
    Ok(Json(b))
}

/// At boot: every batch that was `validating` or `in_progress` when the last process died continues.
pub fn resume(app: &Shared) {
    for e in std::fs::read_dir(dir()).into_iter().flatten().flatten() {
        let n = e.file_name().to_string_lossy().into_owned();
        let Some(id) = n.strip_suffix(".json").filter(|b| valid_id(b, "batch_")) else { continue };
        if matches!(load_batch(id).and_then(|b| b["status"].as_str().map(str::to_string)).as_deref(), Some("validating" | "in_progress" | "cancelling")) {
            eprintln!("batch: resuming {id}");
            spawn_runner(app.clone(), id.to_string());
        }
    }
}

// ---- runner -------------------------------------------------------------------------------------------

struct Item {
    custom_id: String,
    url: String,
    body: Value,
    weight: usize,
}

/// Parse the input file: valid items, plus (custom_id, message) for every line that is not one.
fn parse_input(text: &str) -> (Vec<Item>, Vec<(Value, String)>) {
    let (mut items, mut bad_lines) = (Vec::new(), Vec::new());
    let mut seen = HashSet::new();
    for (no, line) in text.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()) {
        let v: Value = match serde_json::from_str(line) {
            Ok(v) => v,
            Err(e) => {
                bad_lines.push((json!(format!("line-{}", no + 1)), format!("line {}: not JSON ({e})", no + 1)));
                continue;
            }
        };
        let cid = v["custom_id"].as_str().map(str::to_string);
        let fail = |m: &str| (cid.clone().map_or_else(|| json!(format!("line-{}", no + 1)), Value::from), format!("line {}: {m}", no + 1));
        let Some(c) = cid.clone().filter(|c| !c.is_empty()) else {
            bad_lines.push(fail("custom_id is required"));
            continue;
        };
        let url = v["url"].as_str().unwrap_or("").to_string();
        if v["method"].as_str().unwrap_or("POST") != "POST" || !ALLOWED.contains(&url.as_str()) {
            bad_lines.push(fail(&format!("method must be POST and url one of {ALLOWED:?}")));
        } else if !v["body"].is_object() {
            bad_lines.push(fail("body must be an object"));
        } else if !seen.insert(c.clone()) {
            bad_lines.push(fail("duplicate custom_id"));
        } else {
            items.push(Item { custom_id: c, url, weight: v["body"].to_string().len(), body: v["body"].clone() });
        }
    }
    (items, bad_lines)
}

/// The custom_ids with a line in `path`; a torn last line (the process died mid-write) is cut off first.
fn done_ids(path: &std::path::Path) -> HashSet<String> {
    let Ok(mut bytes) = std::fs::read(path) else { return HashSet::new() };
    if let Some(cut) = bytes.iter().rposition(|&b| b == b'\n').map(|i| i + 1).or(Some(0)).filter(|&c| c < bytes.len()) {
        bytes.truncate(cut);
        let _ = std::fs::write(path, &bytes);
    }
    String::from_utf8_lossy(&bytes).lines().filter_map(|l| serde_json::from_str::<Value>(l).ok()).filter_map(|v| v["custom_id"].as_str().map(str::to_string)).collect()
}

/// (answered with status < 400, failed) over the output file plus the error file.
fn count_lines(out: &std::path::Path, err: &std::path::Path) -> (u64, u64) {
    let read = |p: &std::path::Path| std::fs::read_to_string(p).unwrap_or_default().lines().filter_map(|l| serde_json::from_str::<Value>(l).ok()).collect::<Vec<_>>();
    let (o, e) = (read(out), read(err));
    let bad_out = o.iter().filter(|v| v["response"]["status_code"].as_u64().unwrap_or(0) >= 400).count() as u64;
    (o.len() as u64 - bad_out, bad_out + e.len() as u64)
}

fn spawn_runner(app: Shared, id: String) {
    let flag = std::sync::Arc::new(AtomicBool::new(load_batch(&id).is_some_and(|b| b["status"] == "cancelling")));
    flags().lock().unwrap_or_else(|e| e.into_inner()).insert(id.clone(), flag.clone());
    tokio::spawn(async move {
        if let Err(e) = run_batch(app, &id, flag).await {
            eprintln!("batch {id}: FAIL {e}");
            if let Some(mut b) = load_batch(&id) {
                b["status"] = json!("failed");
                b["errors"] = json!(e);
                save_batch(&b);
            }
        }
        flags().lock().unwrap_or_else(|e| e.into_inner()).remove(&id);
    });
}

async fn append(path: &std::path::Path, lock: &tokio::sync::Mutex<()>, line: &Value) -> Result<(), String> {
    let _g = lock.lock().await;
    let mut f = tokio::fs::OpenOptions::new().append(true).create(true).open(path).await.map_err(|e| e.to_string())?;
    f.write_all(format!("{line}\n").as_bytes()).await.map_err(|e| e.to_string())
}

async fn call(app: &Shared, it: &Item) -> (u16, Value) {
    let mut body = it.body.clone();
    body["stream"] = json!(false);
    if body.get("priority").is_none() {
        body["priority"] = json!(0);
    }
    let res = if it.url == "/v1/chat/completions" {
        chat_completions(State(app.clone()), Json(body)).await
    } else {
        match serde_json::from_value::<CompletionReq>(body) {
            Ok(r) => completions(State(app.clone()), Json(r)).await,
            Err(e) => Err(bad(e.to_string())),
        }
    };
    let resp = res.unwrap_or_else(IntoResponse::into_response);
    let code = resp.status().as_u16();
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap_or_default();
    (code, serde_json::from_slice(&bytes).unwrap_or(Value::Null))
}

async fn run_batch(app: Shared, id: &str, cancel: std::sync::Arc<AtomicBool>) -> Result<(), String> {
    let mut b = load_batch(id).ok_or("state file missing")?;
    let input = std::fs::read_to_string(dir().join(b["input_file_id"].as_str().unwrap_or(""))).map_err(|e| e.to_string())?;
    let (out_path, err_path) = (dir().join(b["output_file_id"].as_str().unwrap_or("")), dir().join(b["error_file_id"].as_str().unwrap_or("")));
    let (mut items, bad_lines) = parse_input(&input);
    let mut done = done_ids(&out_path);
    done.extend(done_ids(&err_path));
    let lock = std::sync::Arc::new(tokio::sync::Mutex::new(()));
    for (cid, msg) in bad_lines {
        if !done.contains(cid.as_str().unwrap_or("")) {
            append(&err_path, &lock, &json!({"id": format!("batch_req_{}", hex16()), "custom_id": cid, "response": null, "error": {"code": "invalid_request", "message": msg}})).await?;
        }
    }
    items.retain(|i| !done.contains(&i.custom_id));
    items.sort_by_key(|i| std::cmp::Reverse(i.weight));
    let conc = std::env::var("BARO_BATCH_CONC").ok().and_then(|s| s.parse().ok()).filter(|&c: &usize| c > 0).unwrap_or_else(|| (app.engine.pool_size() * app.engine.limits.seqs.unwrap_or(1) as usize).max(1));
    b["status"] = json!("in_progress");
    b["in_progress_at"] = json!(now());
    b["concurrency"] = json!(conc);
    save_batch(&b);
    eprintln!("batch {id}: {} requests to run ({} already done), {conc} in flight", items.len(), done.len());
    let sem = std::sync::Arc::new(tokio::sync::Semaphore::new(conc));
    let counts = std::sync::Arc::new(Mutex::new(count_lines(&out_path, &err_path)));
    let state = std::sync::Arc::new(tokio::sync::Mutex::new(b.clone()));
    let mut set = tokio::task::JoinSet::new();
    for it in items {
        let permit = sem.clone().acquire_owned().await.map_err(|e| e.to_string())?;
        if cancel.load(Ordering::SeqCst) {
            break;
        }
        let (app, lock, out_path, counts, state) = (app.clone(), lock.clone(), out_path.clone(), counts.clone(), state.clone());
        set.spawn(async move {
            let (code, body) = call(&app, &it).await;
            let rid = format!("batch_req_{}", hex16());
            let error = if code >= 400 { json!({"code": code, "message": body["error"]["message"]}) } else { Value::Null };
            let line = json!({"id": rid, "custom_id": it.custom_id, "response": {"status_code": code, "request_id": rid, "body": body}, "error": error});
            let wrote = append(&out_path, &lock, &line).await;
            drop(permit);
            if wrote.is_ok() {
                let (ok, failed) = {
                    let mut c = counts.lock().unwrap_or_else(|e| e.into_inner());
                    if code >= 400 { c.1 += 1 } else { c.0 += 1 }
                    *c
                };
                let mut st = state.lock().await;
                st["request_counts"]["completed"] = json!(ok);
                st["request_counts"]["failed"] = json!(failed);
                save_batch(&st);
            }
            wrote
        });
    }
    while let Some(r) = set.join_next().await {
        r.map_err(|e| e.to_string())??;
    }
    let mut b = state.lock().await.clone();
    let (ok, failed) = count_lines(&out_path, &err_path);
    b["request_counts"]["completed"] = json!(ok);
    b["request_counts"]["failed"] = json!(failed);
    b["status"] = json!(if cancel.load(Ordering::SeqCst) { "cancelled" } else { "completed" });
    b["completed_at"] = json!(now());
    save_batch(&b);
    eprintln!("batch {id}: {}", b["status"]);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_are_generated_hex_never_paths() {
        assert!(valid_id("file-0123456789abcdef", "file-"));
        assert!(!valid_id("file-../../etc/passwd", "file-"));
        assert!(!valid_id("file-0123456789abcdeg", "file-"));
        assert!(!valid_id("batch_0123456789abcdef", "file-"));
        assert_eq!(hex16().len(), 16);
        assert_ne!(hex16(), hex16());
    }

    #[test]
    fn input_lines_are_split_into_runnable_items_and_error_lines() {
        let text = [
            r#"{"custom_id":"a","method":"POST","url":"/v1/chat/completions","body":{"messages":[{"role":"user","content":"hi"}]}}"#,
            "not json",
            r#"{"custom_id":"b","method":"POST","url":"/etc/passwd","body":{}}"#,
            r#"{"method":"POST","url":"/v1/completions","body":{}}"#,
            r#"{"custom_id":"a","method":"POST","url":"/v1/completions","body":{}}"#,
            r#"{"custom_id":"c","url":"/v1/completions","body":{"prompt":"x"}}"#,
        ]
        .join("\n");
        let (items, bad_lines) = parse_input(&text);
        assert_eq!(items.iter().map(|i| i.custom_id.as_str()).collect::<Vec<_>>(), vec!["a", "c"]);
        assert_eq!(bad_lines.len(), 4);
        assert_eq!(bad_lines[1].0, json!("b"));
    }
}
