"use strict";
// Item 25: token heatmap. Each token of a finished reply is coloured by the probability the engine gave the
// chosen token; hover, tap or the arrow keys list the top alternatives with their probabilities.
// Data: choices[0].logprobs.content[0] = {id, logprob, top_logprobs: [{id, logprob}]} (ids, not text: the
// alternatives are turned into text with POST /detokenize and cached).

const TOP = 5;

export function onRequest(ctx, body) {
  if (!ctx.state.heatmap) return;
  body.logprobs = true;
  body.top_logprobs = Math.max(Number(body.top_logprobs) || 0, TOP);
}

export function mount(ctx, sec) {
  const { h, state, save } = ctx;
  const on = h("input", { type: "checkbox", id: "feat-heat-on" });
  on.checked = Boolean(state.heatmap);
  on.addEventListener("change", () => {
    state.heatmap = on.checked;
    save();
  });
  sec.append(
    h("h3", { text: "Token heatmap" }),
    h("p", { class: "feat-note", text: "Colours each token of the next replies by the probability the model gave it: red = unsure, clear = sure. Hover, tap or use the arrow keys on a reply to see the top 5 alternatives." }),
    h("label", { class: "feat-check", for: "feat-heat-on" }, on, " Colour replies by token probability"),
    h("p", { class: "feat-cost", text: "Cost: asking for logprobs takes the request off the folded sampling head and it cannot run with speculation, so decoding is slower than a plain request (unmeasured). The multi-session engine (--parallel) refuses logprobs." }),
  );
}

export const prob = (lp) => Math.exp(lp);
export const pct = (p) => (p >= 0.995 ? "100%" : p >= 0.1 ? (p * 100).toFixed(0) + "%" : (p * 100).toFixed(1) + "%");

function heat(p) {
  const hue = Math.round(125 * Math.pow(p, 2));
  const a = 0.1 + 0.5 * (1 - p);
  return `hsl(${hue} 70% 45% / ${a.toFixed(2)})`;
}

export function entropyBound(top) {
  const ps = top.map((t) => Math.exp(t.logprob));
  const s = ps.reduce((a, b) => a + b, 0);
  const rest = Math.max(0, 1 - s);
  let H = ps.reduce((a, p) => (p > 0 ? a - p * Math.log(p) : a), 0);
  if (rest > 1e-9) H -= rest * Math.log(rest);
  return { H, rest };
}

let tip = null;
function tipEl(h) {
  if (!tip) {
    tip = h("div", { class: "feat-tip", role: "tooltip", id: "feat-tip", hidden: true });
    document.body.append(tip);
    document.addEventListener("pointerdown", () => (tip.hidden = true), true);
    window.addEventListener("scroll", () => (tip.hidden = true), true);
  }
  return tip;
}

async function showTip(ctx, span, tok, idx) {
  const { h, detok } = ctx;
  const t = tipEl(h);
  t.hidden = false;
  t.replaceChildren(h("div", { class: "feat-tip-h", text: `token ${idx + 1}: ${JSON.stringify(tok.t)}  p=${pct(prob(tok.lp))}` }));
  if (!tok.top.length) {
    t.append(h("div", { class: "feat-tip-n", text: "no alternatives returned for this token" }));
  } else {
    const { H, rest } = entropyBound(tok.top);
    t.append(h("div", { class: "feat-tip-n", text: `entropy >= ${H.toFixed(2)} nats (top ${tok.top.length} plus the rest as one bucket, ${pct(rest)} left)` }));
    const rows = tok.top.map((a) => {
      const label = h("span", { class: "feat-alt-t", text: "…" });
      detok(a.id).then((s) => (label.textContent = JSON.stringify(s)));
      const p = prob(a.logprob);
      return h("div", { class: "feat-alt" + (a.id === tok.id ? " me" : "") }, label, h("span", { class: "feat-alt-p", text: pct(p) }), h("span", { class: "feat-alt-b" }, h("i", { style: `width:${Math.max(1, p * 100).toFixed(1)}%` })));
    });
    t.append(...rows);
  }
  const r = span.getBoundingClientRect();
  const w = Math.min(320, innerWidth - 16);
  t.style.maxWidth = w + "px";
  const left = Math.max(8, Math.min(r.left, innerWidth - w - 8));
  const below = r.bottom + 6 + t.offsetHeight < innerHeight;
  t.style.left = left + "px";
  t.style.top = (below ? r.bottom + 6 : Math.max(8, r.top - t.offsetHeight - 6)) + "px";
  span.setAttribute("aria-describedby", "feat-tip");
}

function hideTip(span) {
  if (tip) tip.hidden = true;
  if (span) span.removeAttribute("aria-describedby");
}

function view(ctx, rec) {
  const { h } = ctx;
  const box = h("div", { class: "feat-heat", tabindex: "0", role: "group", "aria-label": "Token heatmap, arrow keys move between tokens, Escape hides the tooltip" });
  const think = h("details", { class: "feat-think" }, h("summary", { text: "Thinking tokens" }));
  const spans = [];
  let thinkN = 0;
  rec.toks.forEach((tok, i) => {
    if (tok.t === "") return;
    const known = tok.lp !== null;
    const s = h("span", { class: "feat-tok" + (known ? "" : " nolp"), text: tok.t });
    if (known) s.style.background = heat(prob(tok.lp));
    s.dataset.i = String(i);
    (tok.think ? think : box).append(s);
    if (tok.think) thinkN++;
    spans.push([s, tok, i]);
  });
  if (thinkN) box.prepend(think);
  let cur = -1;
  const go = (k) => {
    if (!spans.length) return;
    const n = Math.max(0, Math.min(spans.length - 1, k));
    if (cur >= 0) spans[cur][0].classList.remove("on");
    cur = n;
    const [s, tok, i] = spans[n];
    s.classList.add("on");
    if (tok.lp !== null) showTip(ctx, s, tok, i);
    else hideTip(s);
  };
  box.addEventListener("keydown", (e) => {
    if (e.key === "ArrowRight") go(cur + 1);
    else if (e.key === "ArrowLeft") go(cur < 0 ? 0 : cur - 1);
    else if (e.key === "Home") go(0);
    else if (e.key === "End") go(spans.length - 1);
    else if (e.key === "Escape" && cur >= 0) {
      hideTip(spans[cur][0]);
      spans[cur][0].classList.remove("on");
      cur = -1;
      e.stopPropagation();
    } else return;
    e.preventDefault();
  });
  const hit = (e) => {
    const s = e.target.closest && e.target.closest(".feat-tok");
    if (!s || !box.contains(s)) return;
    const k = spans.findIndex((x) => x[0] === s);
    if (k >= 0) go(k);
  };
  box.addEventListener("mouseover", hit);
  box.addEventListener("click", hit);
  box.addEventListener("mouseleave", () => {
    if (cur >= 0) spans[cur][0].classList.remove("on");
    hideTip(null);
    cur = -1;
  });
  return box;
}

export function onDone(ctx, { bubble, rec, bar, orig }) {
  const { h, state } = ctx;
  const hasLp = rec.toks.some((t) => t.lp !== null);
  if (!hasLp) {
    if (state.heatmap) bar.append(h("span", { class: "feat-chip", title: "The engine returned no logprobs for this reply (an engine or path that refuses them)", text: "heatmap: no logprobs" }));
    return;
  }
  const heatBox = view(ctx, rec);
  heatBox.hidden = true;
  bubble.insertBefore(heatBox, orig.nextSibling);
  const btn = h("button", { class: "feat-btn", type: "button", "aria-pressed": "false", text: "Heatmap" });
  const set = (v) => {
    heatBox.hidden = !v;
    orig.hidden = v;
    btn.setAttribute("aria-pressed", String(v));
    if (!v) hideTip(null);
  };
  btn.addEventListener("click", () => set(heatBox.hidden));
  bar.prepend(btn);
  set(Boolean(state.heatmap));
}
