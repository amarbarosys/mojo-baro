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

/// The engine refuses `prompt + max_tokens` over its window with `exceed_context_size_error`. A request that asks for
/// the whole window (max_tokens 16000 on TMAX 16384) leaves no room once tools and results grow the prompt: the turn
/// is retried once with the room the engine itself reports, less a small margin. None when there is too little room.
pub fn room_after_exceed(error_body: &[u8]) -> Option<u64> {
    let v: Value = serde_json::from_slice(error_body).ok()?;
    if v["error"]["type"] != "exceed_context_size_error" {
        return None;
    }
    let room = v["error"]["n_ctx"].as_u64()?.checked_sub(v["error"]["n_prompt_tokens"].as_u64()?)?;
    room.checked_sub(16).filter(|r| *r >= 512)
}

impl ChatBackend for RealBackend {
    async fn chat(&self, mut body: Value) -> Result<Value, String> {
        body["stream"] = json!(false);
        body["neurons"] = json!(false);
        if body.get("prefill").is_none() {
            body["prefill"] = json!(true);
        }
        if std::env::var("Q4X_MEM_CACHE").ok().as_deref() == Some("1") {
            if body.get("state_save").is_none() {
                body["state_save"] = json!("__mem__");
            }
            if body.get("state_load").is_none() {
                body["state_load"] = json!("__mem__");
            }
        }
        if body["chat_template_kwargs"].get("enable_thinking") != Some(&json!(true)) {
            if let Some(o) = body["chat_template_kwargs"].as_object_mut() {
                o.insert("enable_thinking".to_string(), json!(false));
            } else {
                body["chat_template_kwargs"] = json!({"enable_thinking": false});
            }
        }
        let mut clamped: Option<u64> = None;
        loop {
            let r = serde_json::from_value::<ChatReq>(body.clone()).map_err(|e| e.to_string())?;
            let resp = match chat_once(self.app.clone(), r).await {
                Ok(r) => r,
                Err(e) => e.into_response(),
            };
            let status = resp.status();
            let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX).await.map_err(|e| e.to_string())?;
            if status == StatusCode::BAD_REQUEST && clamped.is_none() {
                if let Some(room) = room_after_exceed(&bytes) {
                    eprintln!("agent: the prompt leaves {room} tokens of the window; max_tokens lowered to that for this turn");
                    body["max_tokens"] = json!(room);
                    body.as_object_mut().map(|o| o.remove("max_completion_tokens"));
                    clamped = Some(room);
                    continue;
                }
            }
            if !status.is_success() {
                return Err(format!("model turn failed, HTTP {}: {}", status.as_u16(), String::from_utf8_lossy(&bytes)));
            }
            let mut v: Value = serde_json::from_slice(&bytes).map_err(|e| format!("model turn sent no JSON: {e}"))?;
            if let Some(room) = clamped {
                v["agent_max_tokens"] = json!(room);
            }
            return Ok(v);
        }
    }

    fn template(&self) -> Option<String> {
        self.template.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_engines_own_room_becomes_the_retry_limit() {
        let e = json!({"error": {"code": 400, "type": "exceed_context_size_error", "n_prompt_tokens": 486, "n_ctx": 16384}}).to_string();
        assert_eq!(room_after_exceed(e.as_bytes()), Some(16384 - 486 - 16));
        let tight = json!({"error": {"type": "exceed_context_size_error", "n_prompt_tokens": 16000, "n_ctx": 16384}}).to_string();
        assert_eq!(room_after_exceed(tight.as_bytes()), None, "under 512 tokens of room is a real overflow");
        let other = json!({"error": {"type": "invalid_request_error", "n_prompt_tokens": 1, "n_ctx": 16384}}).to_string();
        assert_eq!(room_after_exceed(other.as_bytes()), None);
        assert_eq!(room_after_exceed(b"not json"), None);
    }
}
