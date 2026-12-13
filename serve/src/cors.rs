//! CORS (needed by the compare panel, item 26): opt-in allowlist of exact origins. A listed origin gets
//! `Access-Control-Allow-Origin: <that origin>` and its preflight (`OPTIONS`) is answered 204. Never `*`: a wildcard
//! lets any web page in the user's browser drive the local model. Unset = no CORS header anywhere, as before.

use axum::extract::Request as AxumRequest;
use axum::http::{header, HeaderValue, Method, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};

/// `BARO_CORS_ORIGINS` (comma list) plus every `--cors-origin`; `*` entries are refused.
pub fn origins() -> Vec<String> {
    std::env::var("BARO_CORS_ORIGINS")
        .unwrap_or_default()
        .split(',')
        .map(|o| o.trim().trim_end_matches('/').to_string())
        .filter(|o| {
            if o == "*" {
                eprintln!("cors: ignoring \"*\" in BARO_CORS_ORIGINS (list exact origins)");
            }
            !o.is_empty() && o != "*"
        })
        .collect()
}

fn decorate(res: &mut Response, origin: &HeaderValue) {
    let h = res.headers_mut();
    h.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, origin.clone());
    h.insert(header::ACCESS_CONTROL_ALLOW_HEADERS, HeaderValue::from_static("content-type, authorization"));
    h.insert(header::ACCESS_CONTROL_ALLOW_METHODS, HeaderValue::from_static("GET, POST, DELETE, OPTIONS"));
    h.append(header::VARY, HeaderValue::from_static("Origin"));
}

pub async fn layer(axum::extract::State(allow): axum::extract::State<std::sync::Arc<Vec<String>>>, req: AxumRequest, next: Next) -> Response {
    let origin = req.headers().get(header::ORIGIN).cloned().filter(|o| o.to_str().is_ok_and(|s| allow.iter().any(|a| a == s)));
    let Some(origin) = origin else { return next.run(req).await };
    let mut res = if req.method() == Method::OPTIONS { StatusCode::NO_CONTENT.into_response() } else { next.run(req).await };
    decorate(&mut res, &origin);
    res
}
