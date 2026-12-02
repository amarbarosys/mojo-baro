//! `/v1/agent/*` routes (design 7.2) and the loopback rule of section 8: a call that creates a session or decides an
//! approval must come from this machine, not through a proxy, not cross-origin, as JSON.

use super::audit;
use super::session::Decision;
use super::*;
use axum::body::Bytes;
use axum::extract::{ConnectInfo, Path as AxPath, Query};
use axum::http::{header, HeaderMap};
use std::net::SocketAddr;

pub fn routes<S: Clone + Send + Sync + 'static>(agent: Arc<Agent>) -> Router<S> {
    Router::new()
        .route("/v1/agent/config", get(config))
        .route("/v1/agent/profiles", get(profiles))
        .route("/v1/agent/sessions", post(create))
        .route("/v1/agent/sessions/{id}", get(info).delete(delete))
        .route("/v1/agent/sessions/{id}/events", get(events))
        .route("/v1/agent/sessions/{id}/approvals/{aid}", post(approve))
        .route("/v1/agent/sessions/{id}/cancel", post(cancel))
        .route("/v1/agent/sessions/{id}/audit", get(audit_lines))
        .route("/v1/agent/sessions/{id}/blobs/{bid}", get(blob))
        .with_state(agent)
}

/// Section 8: loopback peer, no proxy header, `Host` and `Origin` (when sent) this server's own loopback address,
/// `content-type: application/json` when the call has a body. `Err` holds the reason.
pub fn guard(peer: SocketAddr, h: &HeaderMap, port: u16, json_body: bool) -> Result<(), String> {
    if !peer.ip().to_canonical().is_loopback() {
        return Err(format!("peer {} is not loopback", peer.ip()));
    }
    for name in ["x-forwarded-for", "forwarded", "via"] {
        if h.contains_key(name) {
            return Err(format!("{name} header: calls through a proxy are refused"));
        }
    }
    let hosts = [format!("127.0.0.1:{port}"), format!("localhost:{port}"), format!("[::1]:{port}")];
    let text = |k: header::HeaderName| h.get(k).map(|v| v.to_str().unwrap_or("\u{0}").to_ascii_lowercase());
    if let Some(host) = text(header::HOST) {
        if !hosts.contains(&host) {
            return Err(format!("Host {host} is not this server's loopback address"));
        }
    }
    if let Some(origin) = text(header::ORIGIN) {
        if !hosts.iter().any(|x| origin == format!("http://{x}")) {
            return Err(format!("Origin {origin} is not this server"));
        }
    }
    if json_body && !text(header::CONTENT_TYPE).is_some_and(|c| c.starts_with("application/json")) {
        return Err("content-type must be application/json".into());
    }
    Ok(())
}

fn checked(a: &Agent, peer: SocketAddr, h: &HeaderMap, json_body: bool) -> Result<(), ApiError> {
    guard(peer, h, a.port, json_body).map_err(|m| api(StatusCode::FORBIDDEN, format!("agent: {m}")))
}

fn found(a: &Agent, id: &str) -> Result<Arc<session::Session>, ApiError> {
    a.session(id).ok_or_else(|| api(StatusCode::NOT_FOUND, format!("unknown agent session {id}")))
}

async fn config(State(a): State<Arc<Agent>>) -> Json<Value> {
    Json(a.config())
}

async fn profiles(State(a): State<Arc<Agent>>) -> Result<Json<Value>, ApiError> {
    a.profiles().map(Json)
}

async fn create(State(a): State<Arc<Agent>>, ConnectInfo(peer): ConnectInfo<SocketAddr>, h: HeaderMap, body: Bytes) -> Result<Response, ApiError> {
    checked(&a, peer, &h, true)?;
    let v: Value = serde_json::from_slice(&body).map_err(|e| bad(format!("body is not JSON: {e}")))?;
    let profile = v.get("profile").and_then(Value::as_str).map(String::from).or_else(|| a.cfg.default.clone()).unwrap_or_else(|| "default".into());
    let grants: Vec<String> = match v.get("grants") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(g)) => g.iter().map(|x| x.as_str().map(String::from).ok_or_else(|| bad("grants: server names"))).collect::<Result<_, _>>()?,
        Some(_) => return Err(bad("grants: an array of server names")),
    };
    let s = a.create_session(&profile, grants)?;
    let key = s.take_key_for_creator();
    let body = json!({"session": s.id, "approval_key": key, "profile": s.profile.name, "grants": s.grants, "expires_at": s.expires_ms});
    Ok(([(header::CACHE_CONTROL, "no-store")], Json(body)).into_response())
}

async fn info(State(a): State<Arc<Agent>>, AxPath(id): AxPath<String>) -> Result<Json<Value>, ApiError> {
    Ok(Json(found(&a, &id)?.info()))
}

async fn delete(State(a): State<Arc<Agent>>, ConnectInfo(peer): ConnectInfo<SocketAddr>, h: HeaderMap, AxPath(id): AxPath<String>) -> Result<StatusCode, ApiError> {
    checked(&a, peer, &h, false)?;
    if a.delete_session(&id).await {
        Ok(StatusCode::NO_CONTENT)
    } else {
        Err(api(StatusCode::NOT_FOUND, format!("unknown agent session {id}")))
    }
}

async fn cancel(State(a): State<Arc<Agent>>, ConnectInfo(peer): ConnectInfo<SocketAddr>, h: HeaderMap, AxPath(id): AxPath<String>) -> Result<Json<Value>, ApiError> {
    checked(&a, peer, &h, false)?;
    let s = found(&a, &id)?;
    let was = s.running();
    s.cancel();
    Ok(Json(json!({"session": id, "cancelled": was})))
}

async fn approve(
    State(a): State<Arc<Agent>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    h: HeaderMap,
    AxPath((id, aid)): AxPath<(String, String)>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    checked(&a, peer, &h, true)?;
    let s = found(&a, &id)?;
    let presented = h.get("x-baro-approval-key").and_then(|v| v.to_str().ok()).unwrap_or("");
    if !s.key_matches(presented) {
        return Err(api(StatusCode::FORBIDDEN, "agent: wrong approval key"));
    }
    let v: Value = serde_json::from_slice(&body).map_err(|e| bad(format!("body is not JSON: {e}")))?;
    let decision = match v.get("decision").and_then(Value::as_str) {
        Some("approve") => Decision::Approve,
        Some("deny") => Decision::Deny,
        _ => return Err(bad("decision: \"approve\" or \"deny\"")),
    };
    match s.resolve(&aid, decision) {
        session::Resolve::Done => Ok(Json(json!({"id": aid, "decision": decision.word()}))),
        session::Resolve::AlreadyResolved => Err(api(StatusCode::CONFLICT, format!("approval {aid} is already resolved"))),
        session::Resolve::Unknown => Err(api(StatusCode::NOT_FOUND, format!("no approval {aid} in session {id}"))),
    }
}

fn since(q: &HashMap<String, String>) -> u64 {
    q.get("since").and_then(|s| s.parse().ok()).unwrap_or(0)
}

async fn events(State(a): State<Arc<Agent>>, AxPath(id): AxPath<String>, Query(q): Query<HashMap<String, String>>) -> Result<Response, ApiError> {
    let s = found(&a, &id)?;
    let rx = s.subscribe();
    let replay = s.audit.lines_since(since(&q));
    let last = replay.last().map(|x| x.0).unwrap_or_else(|| since(&q));
    let past = tokio_stream::iter(replay.into_iter().map(|(_, l)| Ok::<_, Infallible>(SseEvent::default().event("agent").data(l))));
    let live = tokio_stream::wrappers::UnboundedReceiverStream::new(rx)
        .filter(move |v| v["seq"].as_u64().unwrap_or(0) > last)
        .map(|v| Ok::<_, Infallible>(SseEvent::default().event("agent").data(v.to_string())));
    Ok(Sse::new(past.chain(live)).keep_alive(KeepAlive::default()).into_response())
}

async fn audit_lines(State(a): State<Arc<Agent>>, AxPath(id): AxPath<String>, Query(q): Query<HashMap<String, String>>) -> Result<Response, ApiError> {
    let s = found(&a, &id)?;
    let text: String = s.audit.lines_since(since(&q)).into_iter().map(|(_, l)| l + "\n").collect();
    Ok(([(header::CONTENT_TYPE, "application/x-ndjson")], text).into_response())
}

async fn blob(State(a): State<Arc<Agent>>, AxPath((id, bid)): AxPath<(String, String)>) -> Result<Response, ApiError> {
    let s = found(&a, &id)?;
    let (mime, bytes) = s.audit.get_blob(&bid).ok_or_else(|| api(StatusCode::NOT_FOUND, format!("no blob {bid}")))?;
    let mime = if mime.starts_with("image/") && audit::safe_mime(&mime) { mime } else { "application/octet-stream".into() };
    Ok(([(header::CONTENT_TYPE, mime), (header::X_CONTENT_TYPE_OPTIONS, "nosniff".into())], bytes).into_response())
}
