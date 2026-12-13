"use strict";
// Item 28: confidence badge. Per reply: geometric-mean probability of the answer tokens (thinking excluded),
// the lowest token, how many tokens fell under 0.5. green >= 0.85, amber >= 0.6, red below.
// With self-consistency (baro.self_consistency in the reply) the badge shows the vote agreement instead.

export function onRequest(ctx, body) {
  if (!ctx.state.confidence) return;
  body.logprobs = true;
  body.top_logprobs = Math.max(Number(body.top_logprobs) || 0, 1);
}

export function mount(ctx, sec) {
  const { h, state, save } = ctx;
  const on = h("input", { type: "checkbox", id: "feat-conf-on" });
  on.checked = Boolean(state.confidence);
  on.addEventListener("change", () => {
    state.confidence = on.checked;
    save();
  });
  sec.append(
    h("h3", { text: "Confidence badge" }),
    h("p", { class: "feat-note", text: "Shows one number under each reply: the geometric mean of the probabilities the model gave its answer tokens. Green 0.85 or more, amber 0.6 or more, red below. It tells how sure the model was while writing, not whether the answer is right." }),
    h("label", { class: "feat-check", for: "feat-conf-on" }, on, " Show a confidence badge under replies"),
    h("p", { class: "feat-cost", text: "Cost: asks the engine for the chosen token's logprob, which takes the request off the folded sampling head (unmeasured). With sc_n set, the badge shows the voting agreement instead." }),
  );
}

export function stats(rec) {
  const xs = rec.toks.filter((t) => !t.think && t.lp !== null && t.t !== "");
  if (!xs.length) return null;
  let sum = 0;
  let low = xs[0];
  let under = 0;
  for (const t of xs) {
    sum += t.lp;
    if (t.lp < low.lp) low = t;
    if (Math.exp(t.lp) < 0.5) under++;
  }
  return { n: xs.length, gm: Math.exp(sum / xs.length), low, lowP: Math.exp(low.lp), under };
}

export const level = (v) => (v >= 0.85 ? "g" : v >= 0.6 ? "a" : "r");
const word = { g: "high", a: "medium", r: "low" };

export function onDone(ctx, { rec, bar }) {
  const { h, state } = ctx;
  const sc = rec.baro && rec.baro.self_consistency;
  const s = stats(rec);
  if (sc && typeof sc.agreement === "number") {
    const lv = level(sc.agreement);
    bar.append(h("span", { class: `feat-badge ${lv}`, title: `self-consistency: ${sc.n} rows, ${Math.round(sc.agreement * sc.n)} agree on the winning answer`, text: `agreement ${sc.agreement.toFixed(2)} (${word[lv]})` }));
  } else if (state.confidence && s) {
    const lv = level(s.gm);
    const b = h("span", { class: `feat-badge ${lv}`, tabindex: "0", role: "status", "aria-label": `confidence ${s.gm.toFixed(2)}, ${word[lv]}`, text: `conf ${s.gm.toFixed(2)}` });
    b.title = `geometric mean probability of ${s.n} answer tokens: ${s.gm.toFixed(3)} (${word[lv]})\nlowest token ${JSON.stringify(s.low.t)} p=${s.lowP.toFixed(3)}\n${s.under} token(s) under 0.5`;
    bar.append(b, h("span", { class: "feat-chip", text: `lowest ${s.lowP.toFixed(2)} ${JSON.stringify(s.low.t.length > 12 ? s.low.t.slice(0, 12) + "…" : s.low.t)} · ${s.under} < 0.5` }));
  } else if (state.confidence) {
    bar.append(h("span", { class: "feat-chip", title: "The engine returned no logprobs for this reply", text: "confidence: no logprobs" }));
  }
}
