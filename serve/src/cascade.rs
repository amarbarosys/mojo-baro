//! Item 11: token cascade. The served model is the small one; `BARO_CASCADE_ENGINE` + `BARO_CASCADE_PACK` (or
//! `--cascade-engine`, `--cascade-pack`) name the big one. For `cascade: true`:
//!
//! 1. the small engine decodes `prompt + accepted` with `top_logprobs: 1`; a token whose probability is at least
//!    `cascade_threshold` is accepted and streamed;
//! 2. on the first token below it, the small request is cancelled, that token is dropped, and the big engine decodes
//!    `cascade_span` tokens from `prompt + accepted`, all accepted;
//! 3. back to 1, until a stop token or `max_tokens`.
//!
//! Boot refuses the pair unless both packs carry the same tokenizer sha256, because the cascade swaps token ids
//! between the two models. Each engine rebuilds its own prefix state on every switch (its own prefix chain helps; a
//! spark engine has none and pays a re-prefill per switch). Both legs are ordinary engine requests, so the output is
//! a chat response like any other, with `timings.cascade = {small_tokens, big_tokens, switches}`.

use std::path::Path;

use super::*;
use checkpoints::Identity;
use engine::{EnginePool, Event};

pub struct Cascade {
    pub engine: EnginePool,
}

pub fn enabled(app: &App) -> bool {
    app.cascade.is_some()
}

/// Spawn the big engine and check that its tokenizer is the small one's.
pub async fn init(engine: &Path, pack: &Path, env: &[(String, String)], small: &Identity) -> Result<Cascade, String> {
    let big = Identity::compute(pack, &pack.join("tokenizer.json"));
    match (&small.tokenizer_sha, &big.tokenizer_sha) {
        (Some(a), Some(b)) if a == b => {}
        (a, b) => return Err(format!("cascade: tokenizer sha256 differs or is unknown (small {a:?}, big {b:?}); a cascade swaps token ids and needs one tokenizer")),
    }
    let engine = EnginePool::spawn(engine, pack, 1, env).await?;
    eprintln!("cascade: big engine ready, limits {:?}", engine.limits);
    Ok(Cascade { engine })
}

/// One leg: the request `g` with a longer prompt and fewer tokens left.
fn leg(g: &Gen, extra: &[u32], n: u32, sample: protocol::SampleParams) -> Gen {
    let mut prompt = g.prompt.clone();
    prompt.extend_from_slice(extra);
    Gen {
        prompt, n, spec: g.spec, prefill: g.prefill, stream: true, stop: g.stop.clone(), ckpt: g.ckpt.clone(), state: (None, None), state_prefix: false, base_pos: 0,
        embeds: g.embeds.clone(), hidden_layer: g.hidden_layer, hidden_file: g.hidden_file.clone(), hidden_from: g.hidden_from, sample, schema: None, reasoning: g.reasoning, embed: None,
    }
}

/// How one engine leg ended.
enum End {
    /// The first token below the threshold (dropped); the rest of the leg was cancelled.
    Rejected,
    /// The engine finished the leg on its own; the word is its `finish`.
    Finished(Box<protocol::DoneStats>),
    Failed(String),
}

/// Run one leg to its end. `accept` decides per token; accepted tokens go to `tx` and `out`.
async fn run_leg(
    pool: &EnginePool, id: u64, mut rx: mpsc::UnboundedReceiver<Event>, tx: &mpsc::UnboundedSender<Event>, out: &mut Vec<u32>,
    threshold: Option<f64>, client_lp: bool,
) -> (End, usize) {
    let mut taken = 0;
    let mut rejected = false;
    while let Some(ev) = rx.recv().await {
        match ev {
            Event::Tok { tok, logprob, top_logprobs } if !rejected => {
                if let Some(t) = threshold {
                    let Some(lp) = logprob else { return (End::Failed("engine sent no logprob for a cascade token".into()), taken) };
                    if lp.exp() < t {
                        rejected = true;
                        pool.cancel(id).await;
                        continue;
                    }
                }
                out.push(tok);
                taken += 1;
                let ev = if client_lp { Event::Tok { tok, logprob, top_logprobs } } else { Event::Tok { tok, logprob: None, top_logprobs: Vec::new() } };
                if tx.send(ev).is_err() {
                    pool.cancel(id).await;
                    return (End::Failed("client closed".into()), taken);
                }
            }
            Event::Done(s) => return (if rejected { End::Rejected } else { End::Finished(s) }, taken),
            Event::Error(e) => return (End::Failed(e), taken),
            _ => {}
        }
    }
    (End::Failed("engine stream ended without a terminal event".into()), taken)
}

/// Submit the cascade's first leg and return a receiver that behaves like one engine request: `Tok` events as tokens
/// are accepted, then one `Done` whose `ext` carries the cascade counts (or one `Error`).
pub fn start(app: &Shared, g: &Gen, threshold: f64, span: u32) -> Result<(u64, mpsc::UnboundedReceiver<Event>), ApiError> {
    let big = &app.cascade.as_ref().ok_or_else(|| bad("cascade: no cascade engine"))?.engine;
    let (small_g, client_lp) = (leg(g, &[], g.n, protocol::SampleParams { top_logprobs: Some(1), ..g.sample.clone() }), g.sample.top_logprobs.is_some());
    let (first_id, first_rx) = check_and_submit(app, &small_g)?;
    let (tx, rx) = mpsc::unbounded_channel();
    let (app, g_prompt, stop, sample, n_total, spec, g_prefill, reasoning, tmax_big) = (
        app.clone(), g.prompt.clone(), g.stop.clone(), g.sample.clone(), fit_n(g.n, g.prompt.len(), app.engine.limits.tmax as u64) as usize, g.spec, g.prefill, g.reasoning, big.limits.tmax as usize,
    );
    let (g_embeds, g_ckpt) = (g.embeds.clone(), g.ckpt.clone());
    tokio::spawn(async move {
        let big = &app.cascade.as_ref().expect("checked at start").engine;
        let t0 = Instant::now();
        let mut acc: Vec<u32> = Vec::new();
        let (mut small_n, mut big_n, mut switches) = (0usize, 0usize, 0u32);
        let mut next = Some((first_id, first_rx));
        let finish = loop {
            if acc.len() >= n_total {
                break Ok(Box::new(protocol::DoneStats { finish: Some("length".into()), ..Default::default() }));
            }
            // small leg
            let (id, rx) = match next.take() {
                Some(x) => x,
                None => {
                    let gs = Gen { prompt: g_prompt.clone(), n: (n_total - acc.len()) as u32, spec, prefill: g_prefill, stream: true, stop: stop.clone(), ckpt: g_ckpt.clone(), state: (None, None), state_prefix: false, base_pos: 0,
                                   embeds: g_embeds.clone(), hidden_layer: None, hidden_file: None, hidden_from: None, sample: protocol::SampleParams { top_logprobs: Some(1), ..sample.clone() }, schema: None, reasoning, embed: None };
                    let gs = leg(&gs, &acc, gs.n, gs.sample.clone());
                    match check_and_submit(&app, &gs) {
                        Ok(x) => x,
                        Err(ApiError::Plain(_, m)) => break Err(m),
                        Err(_) => break Err("small engine refused the request".into()),
                    }
                }
            };
            let (end, took) = run_leg(&app.engine, id, rx, &tx, &mut acc, Some(threshold), client_lp).await;
            small_n += took;
            match end {
                End::Finished(s) => break Ok(s),
                End::Failed(e) => break Err(e),
                End::Rejected => {}
            }
            // big leg
            switches += 1;
            let n_big = span.min((n_total - acc.len()) as u32);
            let mut prompt = g_prompt.clone();
            prompt.extend_from_slice(&acc);
            if prompt.len() + n_big as usize > tmax_big {
                break Err(format!("cascade: prompt {} + {n_big} exceeds the big engine's window {tmax_big}", prompt.len()));
            }
            let mut bsample = sample.clone();
            bsample.top_logprobs = if client_lp { sample.top_logprobs } else { None };
            let (bid, brx) = match big.submit(prompt, n_big, spec, g_prefill, stop.clone(), g_ckpt.clone(), bsample, None, reasoning, (None, None), false, None, g_embeds.clone(), None, None, None) {
                Ok(x) => x,
                Err(e) => break Err(e),
            };
            let (end, took) = run_leg(big, bid, brx, &tx, &mut acc, None, client_lp).await;
            big_n += took;
            match end {
                End::Finished(s) if s.finish.as_deref() == Some("stop") => break Ok(s),
                End::Finished(_) | End::Rejected => {}
                End::Failed(e) => break Err(e),
            }
        };
        let ev = match finish {
            Ok(s) => {
                let wall = t0.elapsed().as_secs_f64();
                let mut stats = *s;
                stats.n = acc.len() as u32;
                stats.decode_s = wall;
                stats.tok_s = if wall > 0.0 { acc.len() as f64 / wall } else { 0.0 };
                stats.finish.get_or_insert_with(|| "length".into());
                stats.ext.insert("cascade".into(), json!({"small_tokens": small_n, "big_tokens": big_n, "switches": switches, "threshold": threshold, "span": span}));
                Event::Done(Box::new(stats))
            }
            Err(e) => Event::Error(e),
        };
        let _ = tx.send(ev);
    });
    Ok((first_id, rx))
}

/// Which accepted tokens came from which engine, for the protocol test: the threshold rule alone.
#[cfg(test)]
pub fn accept_run(probs: &[f64], threshold: f64) -> usize {
    probs.iter().take_while(|&&p| p >= threshold).count()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn threshold_zero_accepts_everything_and_one_nothing_below_certainty() {
        let p = [0.99, 0.99, 0.1];
        assert_eq!(accept_run(&p, 0.0), 3);
        assert_eq!(accept_run(&p, 0.5), 2);
        assert_eq!(accept_run(&p, 1.0), 0);
    }
}
