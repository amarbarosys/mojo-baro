//! P6-pwa: serves `serve/web/` (the PWA client) embedded at compile time.
//! `GET /` returns the app shell; `GET /web/*path` returns everything else
//! by exact match against the embedded table. No build step, no CDN: the
//! bytes shipped here are exactly the files in `serve/web/`.

use axum::extract::Path;
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};

struct Asset {
    path: &'static str,
    bytes: &'static [u8],
    content_type: &'static str,
}

const INDEX_HTML: &[u8] = include_bytes!("../web/index.html");

const ASSETS: &[Asset] = &[
    Asset { path: "index.html", bytes: INDEX_HTML, content_type: "text/html; charset=utf-8" },
    Asset {
        path: "app.js",
        bytes: include_bytes!("../web/app.js"),
        content_type: "text/javascript; charset=utf-8",
    },
    Asset {
        path: "app.css",
        bytes: include_bytes!("../web/app.css"),
        content_type: "text/css; charset=utf-8",
    },
    Asset {
        path: "settings.js",
        bytes: include_bytes!("../web/settings.js"),
        content_type: "text/javascript; charset=utf-8",
    },
    Asset {
        path: "settings.css",
        bytes: include_bytes!("../web/settings.css"),
        content_type: "text/css; charset=utf-8",
    },
    Asset {
        path: "settings-data.json",
        bytes: include_bytes!("../web/settings-data.json"),
        content_type: "application/json",
    },
    Asset {
        path: "agent.js",
        bytes: include_bytes!("../web/agent.js"),
        content_type: "text/javascript; charset=utf-8",
    },
    Asset {
        path: "agent.css",
        bytes: include_bytes!("../web/agent.css"),
        content_type: "text/css; charset=utf-8",
    },
    Asset {
        path: "manifest.webmanifest",
        bytes: include_bytes!("../web/manifest.webmanifest"),
        content_type: "application/manifest+json",
    },
    Asset {
        path: "sw.js",
        bytes: include_bytes!("../web/sw.js"),
        content_type: "text/javascript; charset=utf-8",
    },
    Asset {
        path: "icons/icon.svg",
        bytes: include_bytes!("../web/icons/icon.svg"),
        content_type: "image/svg+xml",
    },
    Asset {
        path: "feat/boot.js",
        bytes: include_bytes!("../web/feat/boot.js"),
        content_type: "text/javascript; charset=utf-8",
    },
    Asset {
        path: "feat/heatmap.js",
        bytes: include_bytes!("../web/feat/heatmap.js"),
        content_type: "text/javascript; charset=utf-8",
    },
    Asset {
        path: "feat/compare.js",
        bytes: include_bytes!("../web/feat/compare.js"),
        content_type: "text/javascript; charset=utf-8",
    },
    Asset {
        path: "feat/steer.js",
        bytes: include_bytes!("../web/feat/steer.js"),
        content_type: "text/javascript; charset=utf-8",
    },
    Asset {
        path: "feat/confidence.js",
        bytes: include_bytes!("../web/feat/confidence.js"),
        content_type: "text/javascript; charset=utf-8",
    },
    Asset {
        path: "feat/feat.css",
        bytes: include_bytes!("../web/feat/feat.css"),
        content_type: "text/css; charset=utf-8",
    },
];

/// `BARO_WEB_DIR` (dev mode for the page): files are read from that directory at request time, so an edit shows on reload
/// with no cargo build. A path with `..` or an absolute path is refused; a file that is not there falls back to the embedded table.
fn dev_dir() -> Option<std::path::PathBuf> {
    std::env::var_os("BARO_WEB_DIR").filter(|d| !d.is_empty()).map(Into::into)
}

fn safe(path: &str) -> bool {
    !path.starts_with('/') && !path.contains('\0') && !path.split('/').any(|p| p == "..")
}

fn type_of(path: &str) -> &'static str {
    match path.rsplit('.').next().unwrap_or("") {
        "html" => "text/html; charset=utf-8",
        "js" => "text/javascript; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "json" => "application/json",
        "webmanifest" => "application/manifest+json",
        "svg" => "image/svg+xml",
        _ => "application/octet-stream",
    }
}

pub async fn index() -> Response {
    if let Some(dir) = dev_dir() {
        if let Ok(b) = std::fs::read(dir.join("index.html")) {
            return serve(b, "text/html; charset=utf-8", false, true);
        }
    }
    serve(INDEX_HTML, "text/html; charset=utf-8", false, false)
}

pub async fn asset(Path(path): Path<String>) -> Response {
    if let Some(dir) = dev_dir() {
        if !safe(&path) {
            return (StatusCode::NOT_FOUND, "not found").into_response();
        }
        if let Ok(b) = std::fs::read(dir.join(&path)) {
            return serve(b, type_of(&path), path == "sw.js", true);
        }
    }
    match ASSETS.iter().find(|a| a.path == path) {
        Some(a) => serve(a.bytes, a.content_type, a.path == "sw.js", false),
        None => (StatusCode::NOT_FOUND, "not found").into_response(),
    }
}

fn serve(bytes: impl Into<axum::body::Body>, content_type: &'static str, service_worker: bool, no_store: bool) -> Response {
    let mut res = ([(header::CONTENT_TYPE, HeaderValue::from_static(content_type))], bytes.into()).into_response();
    if no_store {
        res.headers_mut().insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    }
    if service_worker {
        // sw.js lives under /web/ but registers with scope "/"; this header
        // is what Service Workers allow to grant a script control outside
        // its own directory (not part of the Fetch spec's normal
        // same-directory scope rule).
        res.headers_mut().insert("service-worker-allowed", HeaderValue::from_static("/"));
    }
    res
}
