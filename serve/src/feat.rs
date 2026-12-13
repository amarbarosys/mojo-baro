//! Features lane (docs/design/features-lane.md section 3): the request fields of table 3.1, forwarded to the engine
//! line, the one validation function (HTTP 400 naming the field), and the front-only knobs (`n`, `best_of`, `sc_n`,
//! `sc_extract`, `cascade*`) that are never forwarded.

use super::*;

/// `BARO_MAX_N`: upper bound of `n`, `best_of` and `sc_n`.
pub fn max_n() -> i64 {
    std::env::var("BARO_MAX_N").ok().and_then(|s| s.parse().ok()).filter(|&n| n >= 1).unwrap_or(8)
}

const DRAFTS: [&str; 5] = ["auto", "mtp", "ngram", "suffix", "off"];

/// Request context the field ranges alone cannot see.
pub struct Ctx {
    pub response_format: bool,
    pub checkpoint: bool,
    pub hidden: bool,
    pub logits_topk: bool,
}

fn err(field: &str, why: impl std::fmt::Display) -> ApiError {
    bad(format!("{field}: {why}"))
}

fn range(field: &str, v: Option<f64>, lo: f64, hi: f64, lo_open: bool, hi_open: bool) -> Result<(), ApiError> {
    let Some(x) = v else { return Ok(()) };
    let ok = x.is_finite() && (if lo_open { x > lo } else { x >= lo }) && (if hi_open { x < hi } else { x <= hi });
    let (l, r) = (if lo_open { '(' } else { '[' }, if hi_open { ')' } else { ']' });
    if ok { Ok(()) } else { Err(err(field, format!("{x} is outside {l}{lo}, {hi}{r}"))) }
}

fn irange(field: &str, v: Option<i64>, lo: i64, hi: i64) -> Result<(), ApiError> {
    match v {
        Some(x) if x < lo || x > hi => Err(err(field, format!("{x} is outside [{lo}, {hi}]"))),
        _ => Ok(()),
    }
}

/// `logit_bias` as the engine's pairs: the OpenAI object `{"id": bias}` or the wire form `[[id, bias], ...]`.
pub fn bias_pairs(v: &Value) -> Result<Vec<(i64, f64)>, ApiError> {
    let pair = |id: &Value, b: &Value| -> Result<(i64, f64), ApiError> {
        let id = match id {
            Value::String(s) => s.trim().parse::<i64>().ok(),
            x => x.as_i64(),
        };
        match (id, b.as_f64()) {
            (Some(i), Some(b)) if i >= 0 => Ok((i, b)),
            _ => Err(err("logit_bias", "each entry is a token id (>= 0) and a number")),
        }
    };
    let out: Vec<(i64, f64)> = match v {
        Value::Object(m) => m.iter().map(|(k, b)| pair(&Value::String(k.clone()), b)).collect::<Result<_, _>>()?,
        Value::Array(a) => a
            .iter()
            .map(|e| match e.as_array().map(Vec::as_slice) {
                Some([id, b]) => pair(id, b),
                _ => Err(err("logit_bias", "an array holds [id, bias] pairs")),
            })
            .collect::<Result<_, _>>()?,
        _ => return Err(err("logit_bias", "an object {\"id\": bias} or a list of [id, bias]")),
    };
    if out.len() > 256 {
        return Err(err("logit_bias", format!("{} pairs, at most 256", out.len())));
    }
    if let Some((_, b)) = out.iter().find(|(_, b)| !b.is_finite() || *b < -100.0 || *b > 100.0) {
        return Err(err("logit_bias", format!("bias {b} is outside [-100, 100]")));
    }
    Ok(out)
}

/// `lora` as the engine's pairs: `"name"`, `["a","b"]`, `[{"name":..,"scale":..}]` or `[["name", scale]]`.
pub fn lora_pairs(v: &Value) -> Result<Vec<(String, f64)>, ApiError> {
    let one = |e: &Value| -> Result<(String, f64), ApiError> {
        match e {
            Value::String(s) => Ok((s.clone(), 1.0)),
            Value::Object(o) => match (o.get("name").and_then(Value::as_str), o.get("scale").map_or(Some(1.0), Value::as_f64)) {
                (Some(n), Some(s)) => Ok((n.to_string(), s)),
                _ => Err(err("lora", "an object needs a string name and a number scale")),
            },
            Value::Array(a) => match a.as_slice() {
                [Value::String(n), s] if s.as_f64().is_some() => Ok((n.clone(), s.as_f64().unwrap_or(1.0))),
                _ => Err(err("lora", "a pair is [\"name\", scale]")),
            },
            _ => Err(err("lora", "a name, {\"name\",\"scale\"} or [\"name\", scale]")),
        }
    };
    let out: Vec<(String, f64)> = match v {
        Value::Array(a) if matches!(a.as_slice(), [Value::String(_), s] if s.is_number()) => vec![one(v)?],
        Value::Array(a) => a.iter().map(one).collect::<Result<_, _>>()?,
        other => vec![one(other)?],
    };
    if out.is_empty() || out.len() > 4 {
        return Err(err("lora", format!("{} adapters, between 1 and 4", out.len())));
    }
    if let Some((n, s)) = out.iter().find(|(_, s)| !s.is_finite() || *s < -4.0 || *s > 4.0) {
        return Err(err("lora", format!("scale {s} of {n} is outside [-4, 4]")));
    }
    Ok(out)
}

/// The one validation function: ranges and conflicts of table 3.1, named by field.
pub fn validate(app: &App, f: &SamplerFields, c: &Ctx) -> Result<(), ApiError> {
    if let Some(v) = &f.logit_bias {
        bias_pairs(v)?;
    }
    range("typical_p", f.typical_p, 0.0, 1.0, true, false)?;
    range("top_n_sigma", f.top_n_sigma, 0.0, f64::MAX, false, false)?;
    range("dynatemp_range", f.dynatemp_range, 0.0, f64::MAX, false, false)?;
    range("dynatemp_exponent", f.dynatemp_exponent, 0.0, f64::MAX, true, false)?;
    range("dry_multiplier", f.dry_multiplier, 0.0, f64::MAX, false, false)?;
    range("dry_base", f.dry_base, 1.0, f64::MAX, false, false)?;
    irange("dry_allowed_length", f.dry_allowed_length, 1, i32::MAX as i64)?;
    irange("dry_penalty_last_n", f.dry_penalty_last_n, -1, 4096)?;
    if let Some(b) = &f.dry_sequence_breakers {
        if b.len() > 16 {
            return Err(err("dry_sequence_breakers", format!("{} strings, at most 16", b.len())));
        }
        if let Some(s) = b.iter().find(|s| s.len() > 16) {
            return Err(err("dry_sequence_breakers", format!("{s:?} is longer than 16 bytes")));
        }
    }
    range("xtc_probability", f.xtc_probability, 0.0, 1.0, false, false)?;
    range("xtc_threshold", f.xtc_threshold, 0.0, 0.5, false, false)?;
    range("psv_scale", f.psv_scale, 0.0, f64::MAX, false, false)?;
    irange("fuse_mode", f.fuse_mode.map(i64::from), 0, 4)?;
    irange("dola_layer", f.dola_layer, -1, 1 << 16)?;
    range("dola_alpha", f.dola_alpha, 0.0, f64::MAX, false, false)?;
    range("dola_beta", f.dola_beta, 0.0, 1.0, true, true)?;
    if let Some(r) = &f.regex {
        if r.is_empty() || r.len() > 4096 {
            return Err(err("regex", format!("{} bytes, between 1 and 4096", r.len())));
        }
        if c.response_format {
            return Err(err("regex", "cannot be combined with response_format"));
        }
    }
    if let Some(d) = &f.draft {
        if !DRAFTS.contains(&d.as_str()) {
            return Err(err("draft", format!("{d:?} is not one of {DRAFTS:?}")));
        }
    }
    irange("think_budget", f.think_budget, 0, i32::MAX as i64)?;
    range("think_entropy", f.think_entropy, 0.0, f64::MAX, false, false)?;
    irange("think_entropy_run", f.think_entropy_run, 1, 1024)?;
    irange("priority", f.priority, 0, 9)?;
    if let Some(v) = &f.lora {
        let want = lora_pairs(v)?;
        let have = &app.engine.limits.lora;
        if let Some((n, _)) = want.iter().find(|(n, _)| !have.contains(n)) {
            return Err(err("lora", format!("unknown adapter {n:?}; this engine loaded {have:?} (/props)")));
        }
    }
    let m = max_n();
    irange("n", f.n, 1, m)?;
    irange("best_of", f.best_of, f.n.unwrap_or(1), m)?;
    if f.sc_n.is_some_and(|k| k != 0 && !(2..=m).contains(&k)) {
        return Err(err("sc_n", format!("{} is not 0 or between 2 and {m}", f.sc_n.unwrap_or(0))));
    }
    if let Some(e) = &f.sc_extract {
        if !matches!(e.as_str(), "last_line" | "last_number" | "boxed") && !e.strip_prefix("regex:").is_some_and(|r| regex_capture(r).is_some()) {
            return Err(err("sc_extract", "last_line, last_number, boxed or regex:<pattern with one capture group>"));
        }
    }
    range("cascade_threshold", f.cascade_threshold, 0.0, 1.0, false, false)?;
    irange("cascade_span", f.cascade_span, 1, 64)?;
    if f.sc_n.is_some_and(|k| k >= 2) && f.temperature.is_none_or(|t| t <= 0.0) {
        return Err(err("sc_n", "needs temperature > 0 (votes of identical greedy rows carry nothing)"));
    }
    if f.n.is_some_and(|k| k > 1) && (c.checkpoint || c.hidden || c.logits_topk) {
        return Err(err("n", "n > 1 cannot be combined with checkpoint, hidden or logits_topk"));
    }
    if f.cascade == Some(true) && (c.response_format || f.regex.is_some() || c.checkpoint) {
        return Err(err("cascade", "cannot be combined with response_format, regex or checkpoint (a grammar or state cannot follow the switch between engines)"));
    }
    if f.cascade == Some(true) && !crate::cascade::enabled(app) {
        return Err(err("cascade", "needs a cascade engine (BARO_CASCADE_ENGINE and BARO_CASCADE_PACK)"));
    }
    Ok(())
}

/// Copy the forwarded fields of table 3.1 into the engine's control block. Front-only fields stay out.
pub fn forward(f: &SamplerFields, p: &mut protocol::SampleParams) {
    let f32_ = |x: Option<f64>| x.map(|v| v as f32);
    let u32_ = |x: Option<i64>| x.and_then(|v| u32::try_from(v).ok());
    p.logit_bias = f.logit_bias.as_ref().and_then(|v| bias_pairs(v).ok());
    p.typical_p = f32_(f.typical_p);
    p.top_n_sigma = f32_(f.top_n_sigma);
    p.dynatemp_range = f32_(f.dynatemp_range);
    p.dynatemp_exponent = f32_(f.dynatemp_exponent);
    p.dry_multiplier = f32_(f.dry_multiplier);
    p.dry_base = f32_(f.dry_base);
    p.dry_allowed_length = u32_(f.dry_allowed_length);
    p.dry_penalty_last_n = f.dry_penalty_last_n.and_then(|v| i32::try_from(v).ok());
    p.dry_sequence_breakers = f.dry_sequence_breakers.clone();
    p.xtc_probability = f32_(f.xtc_probability);
    p.xtc_threshold = f32_(f.xtc_threshold);
    p.psv_scale = f32_(f.psv_scale);
    p.psv_seed = f.psv_seed;
    p.dola_layer = f.dola_layer.and_then(|v| i32::try_from(v).ok());
    p.dola_alpha = f32_(f.dola_alpha);
    p.dola_beta = f32_(f.dola_beta);
    p.regex = f.regex.clone();
    p.jump_forward = f.jump_forward;
    p.draft = f.draft.clone();
    p.think_budget = u32_(f.think_budget);
    p.think_entropy = f32_(f.think_entropy);
    p.think_entropy_run = u32_(f.think_entropy_run);
    p.priority = u32_(f.priority);
    p.lora = f.lora.as_ref().and_then(|v| lora_pairs(v).ok());
}

/// A think field is set: the engine needs the ids of `</think>` and `</think>\n\n` from this tokenizer and the
/// `reasoning` word (it was only sent with a schema before). Returns the `reasoning` value to send.
pub fn think_setup(t: &Text, f: &SamplerFields, p: &mut protocol::SampleParams, reasoning: Option<bool>, thinking_on: bool) -> Result<Option<bool>, ApiError> {
    if f.think_budget.is_none() && f.think_entropy.is_none() && f.think_entropy_run.is_none() {
        return Ok(reasoning);
    }
    let ids = |s: &str| t.encode(s, false).map_err(bad).and_then(|v| if v.is_empty() { Err(bad("think_budget: the tokenizer has no ids for </think>")) } else { Ok(v) });
    p.think_end = Some(ids("</think>")?);
    p.think_close = Some(ids("</think>\n\n")?);
    Ok(Some(reasoning.unwrap_or(thinking_on)))
}

/// `think_*` rides with `reasoning`, so `check_and_submit` accepts the pair without a schema.
pub fn think_active(p: &protocol::SampleParams) -> bool {
    p.think_end.is_some()
}

// ---- self-consistency answer extraction -------------------------------------------------------------

/// `regex:<pattern>`: a pattern with exactly one capture group. The crate has no regex dependency (Cargo.lock cannot
/// grow offline), so the supported shape is a literal prefix, one group of `\d+`, `.+`, `\w+`, `\S+` or `[class]+`,
/// and a literal suffix. Returns (prefix, class, suffix).
pub fn regex_capture(r: &str) -> Option<(String, String, String)> {
    let open = r.find('(')?;
    let close = r[open..].find(')')? + open;
    let class = &r[open + 1..close];
    let known = matches!(class, "\\d+" | ".+" | ".*" | "\\w+" | "\\S+") || (class.starts_with('[') && class.ends_with("]+") && class.len() > 3);
    if !known || r[close + 1..].contains('(') || r[..open].contains('(') {
        return None;
    }
    let lit = |s: &str| s.replace("\\.", ".").replace("\\(", "(").replace("\\)", ")").replace("\\s", " ");
    Some((lit(&r[..open]), class.to_string(), lit(&r[close + 1..])))
}

fn class_ok(class: &str, c: char) -> bool {
    match class {
        "\\d+" => c.is_ascii_digit(),
        ".+" | ".*" => c != '\n',
        "\\w+" => c.is_alphanumeric() || c == '_',
        "\\S+" => !c.is_whitespace(),
        k => {
            let body = &k[1..k.len() - 2];
            let (neg, body) = body.strip_prefix('^').map_or((false, body), |b| (true, b));
            let cs: Vec<char> = body.chars().collect();
            let mut hit = false;
            let mut i = 0;
            while i < cs.len() {
                if i + 2 < cs.len() && cs[i + 1] == '-' {
                    hit |= cs[i] <= c && c <= cs[i + 2];
                    i += 3;
                } else {
                    hit |= cs[i] == c;
                    i += 1;
                }
            }
            hit != neg
        }
    }
}

/// The vote key of one reply under `sc_extract`; None when the rule finds nothing (the row abstains).
pub fn extract_answer(rule: &str, text: &str) -> Option<String> {
    let text = text.trim();
    match rule {
        "last_line" => text.lines().rev().map(str::trim).find(|l| !l.is_empty()).map(str::to_string),
        "last_number" => {
            let b: Vec<char> = text.chars().collect();
            let mut end = b.len();
            while end > 0 && !b[end - 1].is_ascii_digit() {
                end -= 1;
            }
            let mut start = end;
            while start > 0 && (b[start - 1].is_ascii_digit() || b[start - 1] == '.' || b[start - 1] == ',') {
                start -= 1;
            }
            (end > start).then(|| b[start..end].iter().collect::<String>().replace(',', ""))
        }
        "boxed" => {
            let i = text.rfind("\\boxed{")? + 7;
            let mut depth = 1;
            for (k, ch) in text[i..].char_indices() {
                match ch {
                    '{' => depth += 1,
                    '}' => {
                        depth -= 1;
                        if depth == 0 {
                            return Some(text[i..i + k].trim().to_string());
                        }
                    }
                    _ => {}
                }
            }
            None
        }
        r => {
            let (pre, class, suf) = regex_capture(r.strip_prefix("regex:")?)?;
            let mut best = None;
            for (bi, _) in text.char_indices() {
                if !text[bi..].starts_with(&pre) {
                    continue;
                }
                let s = bi + pre.len();
                let mut e = s;
                for (off, ch) in text[s..].char_indices() {
                    if !class_ok(&class, ch) {
                        break;
                    }
                    e = s + off + ch.len_utf8();
                }
                while e > s || class.ends_with('*') {
                    if text[e..].starts_with(&suf) {
                        best = Some(text[s..e].to_string());
                        break;
                    }
                    if e == s {
                        break;
                    }
                    e -= text[..e].chars().next_back().map_or(1, char::len_utf8);
                }
            }
            best
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bias_accepts_the_openai_object_and_the_wire_pairs() {
        assert_eq!(bias_pairs(&json!({"15": -100, "7": 2.5})).ok().unwrap(), vec![(15, -100.0), (7, 2.5)]);
        assert_eq!(bias_pairs(&json!([[3, 1.0]])).ok().unwrap(), vec![(3, 1.0)]);
        assert!(bias_pairs(&json!({"x": 1})).is_err());
        assert!(bias_pairs(&json!({"1": 101})).is_err());
    }

    #[test]
    fn lora_forms_become_pairs() {
        assert_eq!(lora_pairs(&json!("a")).ok().unwrap(), vec![("a".to_string(), 1.0)]);
        assert_eq!(lora_pairs(&json!([{"name": "a", "scale": 0.5}, ["b", -1]])).ok().unwrap(), vec![("a".to_string(), 0.5), ("b".to_string(), -1.0)]);
        assert_eq!(lora_pairs(&json!(["a", 2])).ok().unwrap(), vec![("a".to_string(), 2.0)]);
        assert!(lora_pairs(&json!([["a", 9]])).is_err());
    }

    #[test]
    fn answers_are_extracted_by_the_four_rules() {
        assert_eq!(extract_answer("last_line", "think\n\nso 42\n").as_deref(), Some("so 42"));
        assert_eq!(extract_answer("last_number", "total 1,234.5 apples.").as_deref(), Some("1234.5"));
        assert_eq!(extract_answer("boxed", "x \\boxed{\\frac{1}{2}} done").as_deref(), Some("\\frac{1}{2}"));
        assert_eq!(extract_answer("regex:Answer: (\\d+)\\.", "so Answer: 17. ok").as_deref(), Some("17"));
        assert_eq!(extract_answer("regex:Answer: (\\d+)\\.", "no answer"), None);
        assert!(regex_capture("(a)(b)").is_none());
    }
}
