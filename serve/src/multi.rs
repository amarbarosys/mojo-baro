//! Items 6 and 7: `n`, `best_of` and self-consistency (`sc_n`) on `/v1/chat/completions`.
//!
//! A multi request fans out as `best_of` (default `n`) ordinary chat requests with seeds `seed + i`; on a `--parallel`
//! engine they decode in one rows step and share prefix pages, on a single-sequence engine they queue. The answers
//! are merged here: `choices[0..n)`, `usage` summed, per-choice `timings`. With `stream` the rows run to the end and
//! the merged result goes out as one SSE burst (chunks carry `index`): the rows decode together, so there is no single
//! token order to forward live.

use super::*;

/// True when the body asks for more than one engine request.
pub fn wanted(body: &Value) -> bool {
    let at = |k: &str| body.get(k).and_then(Value::as_i64).unwrap_or(0);
    at("n") > 1 || at("best_of") > 1 || at("sc_n") >= 2
}

fn random_seed() -> u64 {
    std::time::SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(1)
}

fn mean_logprob(choice: &Value) -> f64 {
    let lp: Vec<f64> = choice["logprobs"]["content"].as_array().map(|a| a.iter().filter_map(|e| e["logprob"].as_f64()).collect()).unwrap_or_default();
    if lp.is_empty() { f64::NEG_INFINITY } else { lp.iter().sum::<f64>() / lp.len() as f64 }
}

/// Majority vote over the extracted answers. Tie: the answer that appeared first. None answers abstain.
pub fn vote(answers: &[Option<String>]) -> (Option<usize>, Vec<(String, usize)>) {
    let mut votes: Vec<(String, usize)> = Vec::new();
    for a in answers.iter().flatten() {
        match votes.iter_mut().find(|(k, _)| k == a) {
            Some(v) => v.1 += 1,
            None => votes.push((a.clone(), 1)),
        }
    }
    let win = votes.iter().enumerate().fold(None::<(usize, usize)>, |b, (i, (_, c))| if b.is_none_or(|(_, bc)| *c > bc) { Some((i, *c)) } else { b }).map(|(i, _)| i);
    let row = win.and_then(|w| answers.iter().position(|a| a.as_deref() == Some(votes[w].0.as_str())));
    (row, votes)
}

async fn body_json(resp: Response) -> Result<Value, ApiError> {
    let (parts, body) = resp.into_parts();
    let bytes = axum::body::to_bytes(body, usize::MAX).await.map_err(|e| ApiError::Plain(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let v: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    if parts.status.is_success() {
        return Ok(v);
    }
    let msg = v["error"]["message"].as_str().unwrap_or("request failed").to_string();
    Err(ApiError::Plain(parts.status, msg))
}

pub async fn run(app: Shared, mut body: Value) -> Result<Response, ApiError> {
    let req: ChatReq = serde_json::from_value(body.clone()).map_err(|e| bad(e.to_string()))?;
    let f = &req.sampler;
    feat::validate(&app, f, &feat::Ctx { response_format: req.response_format.is_some(), checkpoint: req.checkpoint || req.checkpoint_id.is_some(), hidden: req.hidden, logits_topk: req.logits_topk.unwrap_or(0) > 0 })?;
    let sc = f.sc_n.filter(|&k| k >= 2);
    if sc.is_some() && (f.n.is_some_and(|n| n > 1) || f.best_of.is_some_and(|b| b > 1)) {
        return Err(bad("sc_n: cannot be combined with n or best_of"));
    }
    let n = f.n.unwrap_or(1) as usize;
    let rows = sc.map(|k| k as usize).unwrap_or_else(|| f.best_of.map_or(n, |b| b as usize));
    let rank = sc.is_none() && rows > n;
    if rank && app.engine.limits.seqs.unwrap_or(1) > 1 {
        return Err(ApiError::Typed(StatusCode::BAD_REQUEST, "best_of_needs_single_session", "best_of > n ranks by token logprob, which the --parallel engine refuses; use a single-session engine or best_of = n".into()));
    }
    let rule = f.sc_extract.clone().unwrap_or_else(|| "last_line".into());
    let client_logprobs = body.get("logprobs") == Some(&json!(true));
    let base = f.seed.unwrap_or_else(random_seed);
    {
        let o = body.as_object_mut().ok_or_else(|| bad("body is not an object"))?;
        for k in ["n", "best_of", "sc_n", "sc_extract"] {
            o.remove(k);
        }
        o.insert("stream".into(), json!(false));
        if rank {
            o.insert("logprobs".into(), json!(true));
            o.insert("top_logprobs".into(), json!(1));
        }
    }
    let mut set = tokio::task::JoinSet::new();
    for i in 0..rows {
        let mut b = body.clone();
        b["seed"] = json!(base.wrapping_add(i as u64));
        let (app, req) = (app.clone(), serde_json::from_value::<ChatReq>(b).map_err(|e| bad(e.to_string()))?);
        set.spawn(async move { (i, chat_once(app, req).await) });
    }
    let mut got: Vec<Option<Value>> = (0..rows).map(|_| None).collect();
    while let Some(j) = set.join_next().await {
        let (i, r) = j.map_err(|e| ApiError::Plain(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
        got[i] = Some(body_json(r?).await?);
    }
    let mut rowsv: Vec<Value> = got.into_iter().flatten().collect();
    let usage = sum_usage(&rowsv);
    let mut choices: Vec<Value> = rowsv
        .iter_mut()
        .map(|v| {
            let mut c = v["choices"][0].take();
            c["timings"] = v["timings"].clone();
            c
        })
        .collect();
    let mut extra = serde_json::Map::new();
    let keep: Vec<usize> = if let Some(k) = sc {
        let answers: Vec<Option<String>> = choices.iter().map(|c| c["message"]["content"].as_str().and_then(|t| feat::extract_answer(&rule, t))).collect();
        let (row, votes) = vote(&answers);
        let winner = row.and_then(|r| answers[r].clone());
        let top = votes.iter().map(|v| v.1).max().unwrap_or(0);
        extra.insert("self_consistency".into(), json!({
            "n": k, "winner": winner, "agreement": top as f64 / k as f64, "rule": rule,
            "votes": votes.iter().map(|(a, c)| json!({"answer": a, "count": c})).collect::<Vec<_>>(), "answers": answers}));
        vec![row.unwrap_or(0)]
    } else if rank {
        let scores: Vec<f64> = choices.iter().map(mean_logprob).collect();
        let mut order: Vec<usize> = (0..rows).collect();
        order.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap_or(std::cmp::Ordering::Equal));
        order.truncate(n);
        extra.insert("best_of".into(), json!({"generated": rows, "kept": n, "mean_logprob": scores.iter().map(|s| if s.is_finite() { json!(s) } else { Value::Null }).collect::<Vec<_>>()}));
        order
    } else {
        (0..rows).collect()
    };
    let mut out_choices = Vec::with_capacity(keep.len());
    for (idx, &src) in keep.iter().enumerate() {
        let mut c = choices[src].take();
        c["index"] = json!(idx);
        if rank && !client_logprobs {
            c["logprobs"] = Value::Null;
        }
        out_choices.push(c);
    }
    let mut resp = rowsv.swap_remove(0);
    resp["choices"] = Value::Array(out_choices);
    resp["usage"] = usage;
    if !extra.is_empty() {
        resp["baro"] = Value::Object(extra);
    }
    Ok(if req.stream { sse_burst(resp) } else { Json(resp).into_response() })
}

/// `usage` of every engine row added up (prompt tokens count once per row: each row is one engine request).
fn sum_usage(rows: &[Value]) -> Value {
    let add = |p: &str| rows.iter().map(|v| v.pointer(p).and_then(Value::as_u64).unwrap_or(0)).sum::<u64>();
    let mut u = rows[0]["usage"].clone();
    u["prompt_tokens"] = json!(add("/usage/prompt_tokens"));
    u["completion_tokens"] = json!(add("/usage/completion_tokens"));
    u["total_tokens"] = json!(add("/usage/total_tokens"));
    u["prompt_tokens_details"] = json!({"cached_tokens": add("/usage/prompt_tokens_details/cached_tokens")});
    u["rows"] = json!(rows.len());
    u
}

/// The merged result as SSE chunks (OpenAI shape, each chunk carries its choice `index`), one burst.
fn sse_burst(resp: Value) -> Response {
    let head = |c: &Value, delta: Value, fin: Value| {
        json!({"id": resp["id"], "object": "chat.completion.chunk", "created": resp["created"], "model": resp["model"],
               "choices": [{"index": c["index"], "delta": delta, "finish_reason": fin}]})
    };
    let mut chunks = Vec::new();
    for c in resp["choices"].as_array().cloned().unwrap_or_default() {
        let m = &c["message"];
        let mut delta = json!({"role": "assistant", "content": m["content"]});
        for k in ["reasoning_content", "tool_calls"] {
            if !m[k].is_null() {
                delta[k] = m[k].clone();
            }
        }
        chunks.push(head(&c, delta, Value::Null));
        chunks.push(head(&c, json!({}), c["finish_reason"].clone()));
    }
    let mut last = json!({"id": resp["id"], "object": "chat.completion.chunk", "created": resp["created"], "model": resp["model"],
                          "choices": [], "usage": resp["usage"], "timings": resp["timings"], "state_source": resp["state_source"]});
    if !resp["baro"].is_null() {
        last["baro"] = resp["baro"].clone();
    }
    chunks.push(last);
    let events = chunks.into_iter().map(|c| c.to_string()).chain(std::iter::once("[DONE]".to_string())).map(|d| Ok::<_, Infallible>(SseEvent::default().data(d)));
    Sse::new(tokio_stream::iter(events)).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_vote_takes_the_majority_and_the_first_row_of_the_winner() {
        let a = |s: &str| Some(s.to_string());
        let (row, votes) = vote(&[a("7"), a("9"), None, a("9"), a("7")]);
        assert_eq!(row, Some(0));
        assert_eq!(votes, vec![("7".to_string(), 2), ("9".to_string(), 2)]);
        let (row, votes) = vote(&[a("x"), a("y"), a("y")]);
        assert_eq!((row, votes[1].1), (Some(1), 2));
        assert_eq!(vote(&[None, None]).0, None);
    }

    #[test]
    fn usage_rows_are_summed() {
        let r = |p: u64, c: u64| json!({"usage": {"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c, "prompt_tokens_details": {"cached_tokens": 1}, "baro": {"cached_tokens": 1}}});
        let u = sum_usage(&[r(10, 5), r(10, 7)]);
        assert_eq!((u["prompt_tokens"].as_u64(), u["completion_tokens"].as_u64(), u["total_tokens"].as_u64(), u["prompt_tokens_details"]["cached_tokens"].as_u64()), (Some(20), Some(12), Some(32), Some(2)));
    }
}
