//! The model side of the loop. `RealBackend` is one `chat_once` turn (non-streaming, body read back); tests script it.

use super::*;
use std::future::Future;

pub trait ChatBackend: Send + Sync + 'static {
    /// One model turn: a `chat.completion` object, or the error text.
    fn chat(&self, body: Value) -> impl Future<Output = Result<Value, String>> + Send;
    /// The model's chat template, for the tool-call wire and the tool-role check.
    fn template(&self) -> Option<String>;
}

pub struct RealBackend {
    app: Shared,
    template: Option<String>,
}

impl RealBackend {
    pub fn new(app: Shared) -> RealBackend {
        let template = app.text.as_ref().and_then(|t| t.chat_template().map(String::from));
        RealBackend { app, template }
    }
}

impl ChatBackend for RealBackend {
    async fn chat(&self, mut body: Value) -> Result<Value, String> {
        body["stream"] = json!(false);
        body["neurons"] = json!(false);
        let r = serde_json::from_value::<ChatReq>(body).map_err(|e| e.to_string())?;
        let resp = match chat_once(self.app.clone(), r).await {
            Ok(r) => r,
            Err(e) => e.into_response(),
        };
        let status = resp.status();
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX).await.map_err(|e| e.to_string())?;
        if !status.is_success() {
            return Err(format!("model turn failed, HTTP {}: {}", status.as_u16(), String::from_utf8_lossy(&bytes)));
        }
        serde_json::from_slice(&bytes).map_err(|e| format!("model turn sent no JSON: {e}"))
    }

    fn template(&self) -> Option<String> {
        self.template.clone()
    }
}
