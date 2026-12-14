//! STUB engine for baro-serve protocol tests (label every check that uses it "stub", bench rule P31): it speaks the
//! serve/PROTOCOL.md wire with no model. Token at absolute position `p` (prompt length + tokens so far) is
//! `STUB_BASE + p`, with `logprob` ln(0.1) when `p % STUB_PERIOD == 3` and ln(0.99) otherwise (`top_logprobs` only when
//! the request asked), so a cascade of two stubs (`STUB_BASE` 0 and 1000) has a predictable id sequence. Every
//! request line goes to `STUB_LOG`; `STUB_MS` sleeps per token so a cancel line can land.

use std::io::{BufRead, Write};
use std::sync::mpsc;

fn main() {
    let base: i64 = std::env::var("STUB_BASE").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
    let period: i64 = std::env::var("STUB_PERIOD").ok().and_then(|s| s.parse().ok()).unwrap_or(5);
    let ms: u64 = std::env::var("STUB_MS").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
    let log = std::env::var("STUB_LOG").ok();
    let mut out = std::io::stdout().lock();
    writeln!(out, "{{\"ready\":true,\"tmax\":16384,\"mrows\":1,\"kmax\":1,\"spec_k\":0,\"pack\":\"stub\",\"kv\":\"f32\"}}").ok();
    out.flush().ok();
    let (tx, rx) = mpsc::channel::<String>();
    std::thread::spawn(move || {
        for l in std::io::stdin().lock().lines().map_while(Result::ok) {
            if tx.send(l).is_err() {
                break;
            }
        }
    });
    let mut pending: std::collections::VecDeque<String> = Default::default();
    loop {
        let line = match pending.pop_front() {
            Some(l) => l,
            None => match rx.recv() {
                Ok(l) => l,
                Err(_) => return,
            },
        };
        if let Some(p) = &log {
            if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(p) {
                writeln!(f, "{line}").ok();
            }
        }
        let Ok(v) = serde_json::from_str::<serde_json::Value>(&line) else { continue };
        if v.get("cancel").is_some() {
            continue;
        }
        let id = v["id"].as_u64().unwrap_or(0);
        let plen = v["prompt"].as_array().map_or(0, Vec::len) as i64;
        let n = v["n"].as_i64().unwrap_or(1);
        let lp_on = v["top_logprobs"].as_u64().unwrap_or(0) > 0;
        let mut finish = "length";
        for i in 0..n {
            if ms > 0 {
                std::thread::sleep(std::time::Duration::from_millis(ms));
            }
            while let Ok(l) = rx.try_recv() {
                if l.contains("\"cancel\"") {
                    finish = "cancelled";
                } else {
                    pending.push_back(l);
                }
            }
            if finish == "cancelled" {
                break;
            }
            let p = plen + i;
            let tok = base + p;
            if lp_on {
                let lp = if p % period == 3 { (0.1f64).ln() } else { (0.99f64).ln() };
                writeln!(out, "{{\"id\":{id},\"tok\":{tok},\"logprob\":{lp},\"top_logprobs\":[{{\"id\":{tok},\"logprob\":{lp}}}]}}").ok();
            } else {
                writeln!(out, "{{\"id\":{id},\"tok\":{tok}}}").ok();
            }
            out.flush().ok();
        }
        writeln!(out, "{{\"id\":{id},\"done\":true,\"n\":{n},\"prefill_s\":0.0,\"decode_s\":0.0,\"tok_s\":0.0,\"finish\":\"{finish}\"}}").ok();
        out.flush().ok();
    }
}
