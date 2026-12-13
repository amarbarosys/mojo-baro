//! Item 23: `POST /v1/rerank` (and `/rerank`). The default scorer is the embed sidecar (`embed.rs`, bge-small): cosine
//! between the query vector and each document vector, mapped to [0, 1]. A cross-encoder (`BARO_RERANK_MODEL`) is not
//! built: `embed/bge.mojo` has no classifier head and no query/document pair encoding, so a set `BARO_RERANK_MODEL`
//! answers 501 instead of silently scoring with the embedder.

use super::*;

#[derive(Deserialize)]
pub struct RerankReq {
    #[serde(default)]
    #[allow(dead_code)]
    model: Option<String>,
    query: String,
    documents: Vec<Value>,
    #[serde(default)]
    top_n: Option<usize>,
    #[serde(default)]
    return_documents: bool,
}

/// Documents as texts: each a string or `{"text": ...}`.
fn doc_texts(docs: &[Value]) -> Result<Vec<String>, ApiError> {
    docs.iter()
        .enumerate()
        .map(|(i, d)| match d {
            Value::String(s) => Ok(s.clone()),
            Value::Object(o) => o.get("text").and_then(Value::as_str).map(str::to_string).ok_or_else(|| bad(format!("documents[{i}]: an object needs a string text"))),
            _ => Err(bad(format!("documents[{i}]: a string or {{\"text\": ...}}"))),
        })
        .collect()
}

/// Rank by score, descending; ties keep the input order.
fn ranked(scores: &[f32], top_n: Option<usize>) -> Vec<(usize, f32)> {
    let mut r: Vec<(usize, f32)> = scores.iter().copied().enumerate().collect();
    r.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal).then(a.0.cmp(&b.0)));
    r.truncate(top_n.unwrap_or(usize::MAX));
    r
}

pub async fn rerank(State(app): State<Shared>, Json(r): Json<RerankReq>) -> Result<Json<Value>, ApiError> {
    if let Ok(m) = std::env::var("BARO_RERANK_MODEL") {
        if !m.is_empty() {
            return Err(ApiError::Plain(StatusCode::NOT_IMPLEMENTED, format!("BARO_RERANK_MODEL={m}: the cross-encoder scorer is not built (embed/bge.mojo has no classifier head); unset it to rank with {}", embed::MODEL)));
        }
    }
    if r.documents.is_empty() || r.documents.len() > 256 {
        return Err(bad(format!("documents: {} given, between 1 and 256", r.documents.len())));
    }
    if r.top_n == Some(0) {
        return Err(bad("top_n must be >= 1"));
    }
    let docs = doc_texts(&r.documents)?;
    let mut texts = vec![r.query.clone()];
    texts.extend(docs.iter().cloned());
    let rows = app.embed.embed(&texts).await.map_err(|e| {
        let code = if e.contains("build it with") { StatusCode::SERVICE_UNAVAILABLE } else { StatusCode::BAD_GATEWAY };
        ApiError::Plain(code, format!("embedder: {e}"))
    })?;
    let q = &rows[0].1;
    let scores: Vec<f32> = rows[1..].iter().map(|(_, v)| (q.iter().zip(v).map(|(a, b)| a * b).sum::<f32>() + 1.0) / 2.0).collect();
    let total: usize = rows.iter().map(|(n, _)| n).sum();
    let results: Vec<Value> = ranked(&scores, r.top_n)
        .into_iter()
        .map(|(i, s)| {
            let mut o = json!({"index": i, "relevance_score": s});
            if r.return_documents {
                o["document"] = json!({"text": docs[i]});
            }
            o
        })
        .collect();
    Ok(Json(json!({"model": embed::MODEL, "results": results, "usage": {"total_tokens": total}})))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranking_is_descending_stable_and_cut_by_top_n() {
        assert_eq!(ranked(&[0.2, 0.9, 0.9, 0.5], Some(3)), vec![(1, 0.9), (2, 0.9), (3, 0.5)]);
        assert_eq!(ranked(&[0.1], None).len(), 1);
    }

    #[test]
    fn documents_are_strings_or_text_objects() {
        assert_eq!(doc_texts(&[json!("a"), json!({"text": "b"})]).ok().unwrap(), vec!["a", "b"]);
        assert!(doc_texts(&[json!(3)]).is_err());
    }
}
