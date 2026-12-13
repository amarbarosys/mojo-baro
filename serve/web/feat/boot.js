"use strict";
// Lab: token heatmap, confidence badge, compare and steering panels (features lane items 25 to 28).
// Entry module. It builds its own DOM and talks to app.js only through the events below:
//   baro:request {body}               listeners may add fields to body before the fetch
//   baro:chunk   {obj, bubble}        every parsed SSE object of the reply
//   baro:done    {bubble, text, timings, usage}
//   window.baroApp = { get settings(), send(text) }
import * as heatmap from "./heatmap.js";
import * as confidence from "./confidence.js";
import * as compare from "./compare.js";
import * as steer from "./steer.js";

const LS_KEY = "baro.feat.v1";
const DEFAULTS = { heatmap: true, confidence: true, tab: "heatmap" };

export function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === false || v === null || v === undefined) continue;
    if (k === "class") el.className = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "text") el.textContent = v;
    else el.setAttribute(k, v === true ? "" : String(v));
  }
  for (const kid of kids.flat()) if (kid !== null && kid !== undefined && kid !== false) el.append(kid);
  return el;
}

function load() {
  try {
    return { ...DEFAULTS, ...JSON.parse(localStorage.getItem(LS_KEY) || "{}") };
  } catch {
    return { ...DEFAULTS };
  }
}

const state = load();
const save = () => {
  try {
    localStorage.setItem(LS_KEY, JSON.stringify(state));
  } catch {
    /* private mode or quota: the panel still works for this page view */
  }
};

const records = new WeakMap();
const detokCache = new Map();
const app = () => window.baroApp || { settings: { serverUrl: location.origin } };
const serverUrl = () => (app().settings && app().settings.serverUrl) || location.origin;

async function detok(id) {
  if (detokCache.has(id)) return detokCache.get(id);
  let s = "?";
  try {
    const r = await fetch(new URL("/detokenize", serverUrl()), { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ tokens: [id] }) });
    if (r.ok) s = (await r.json()).content;
  } catch {
    /* offline: keep the placeholder */
  }
  detokCache.set(id, s);
  return s;
}

const ctx = { state, save, h, records, detok, serverUrl, app };
const mods = [heatmap, confidence, steer, compare];

function newRecord() {
  return { toks: [], text: "", think: "", timings: null, usage: null, baro: null, ready: false };
}

// The server holds streamed text back (tool-call detection, think split), so a chunk's text is not the text of its
// token. Tokens are recorded by id; their text is resolved after the reply with POST /detokenize (ids, cached).
function onChunk(e) {
  const { obj, bubble } = e.detail || {};
  if (!obj || !bubble) return;
  let rec = records.get(bubble);
  if (!rec) records.set(bubble, (rec = newRecord()));
  if (obj.timings) rec.timings = obj.timings;
  if (obj.usage) rec.usage = obj.usage;
  if (obj.baro) rec.baro = obj.baro;
  const ch = obj.choices && obj.choices[0];
  if (!ch) return;
  const d = ch.delta || ch.message || {};
  if (typeof d.reasoning_content === "string") rec.think += d.reasoning_content;
  if (typeof d.content === "string") rec.text += d.content;
  const lp = ch.logprobs && ch.logprobs.content && ch.logprobs.content[0];
  const id = lp ? lp.id : Array.isArray(ch.tokens) && ch.tokens.length === 1 ? ch.tokens[0] : null;
  if (id !== null) rec.toks.push({ id, t: "", think: false, lp: lp ? lp.logprob : null, top: lp && lp.top_logprobs ? lp.top_logprobs : [] });
}

const MAX_DISTINCT = 4000;

async function resolve(rec) {
  if (rec.ready) return;
  const ids = [...new Set(rec.toks.map((k) => k.id))].filter((i) => !detokCache.has(i));
  if (ids.length <= MAX_DISTINCT) {
    for (let i = 0; i < ids.length; i += 24) await Promise.all(ids.slice(i, i + 24).map(detok));
  }
  let cum = 0;
  for (const k of rec.toks) {
    k.t = detokCache.has(k.id) ? detokCache.get(k.id) : "";
    k.think = cum < rec.think.length;
    cum += k.t.length;
  }
  rec.ready = true;
}

async function onDone(e) {
  const { bubble, timings, usage } = e.detail || {};
  if (!bubble) return;
  const rec = records.get(bubble) || newRecord();
  records.set(bubble, rec);
  if (timings) rec.timings = timings;
  if (usage) rec.usage = usage;
  if (bubble.querySelector(".feat-bar")) return;
  const bar = h("div", { class: "feat-bar" });
  const orig = h("div", { class: "feat-orig" });
  while (bubble.firstChild) orig.append(bubble.firstChild);
  bubble.append(orig);
  if (rec.toks.some((k) => k.lp !== null)) await resolve(rec);
  const parts = { bubble, rec, bar, orig };
  for (const m of [confidence, heatmap]) m.onDone(ctx, parts);
  if (bar.childElementCount) bubble.append(bar);
}

document.addEventListener("baro:request", (e) => {
  const body = e.detail && e.detail.body;
  if (!body) return;
  for (const m of mods) if (m.onRequest) m.onRequest(ctx, body);
});
document.addEventListener("baro:chunk", onChunk);
document.addEventListener("baro:done", onDone);

function buildPanel() {
  const backdrop = h("div", { class: "feat-backdrop", hidden: true });
  const tabs = h("div", { class: "feat-tabs", role: "tablist", "aria-label": "Lab sections" });
  const body = h("div", { class: "feat-body" });
  const panel = h("aside", { class: "feat-panel", role: "dialog", "aria-label": "Lab", "aria-modal": "true", tabindex: "-1", hidden: true });
  const closeBtn = h("button", { class: "feat-x", type: "button", "aria-label": "Close Lab", text: "×" });
  panel.append(h("div", { class: "feat-head" }, h("strong", { text: "Lab" }), h("span", { class: "feat-sub", text: "experimental" }), closeBtn), tabs, body);
  const sections = {};
  const tabEls = {};
  const order = [
    ["heatmap", "Heatmap", heatmap],
    ["confidence", "Confidence", confidence],
    ["compare", "Compare", compare],
    ["steer", "Steering", steer],
  ];
  const select = (id) => {
    state.tab = id;
    save();
    for (const [k] of order) {
      const on = k === id;
      sections[k].hidden = !on;
      const t = tabEls[k];
      t.setAttribute("aria-selected", String(on));
      t.tabIndex = on ? 0 : -1;
      t.classList.toggle("on", on);
    }
  };
  for (const [id, label, mod] of order) {
    const sec = h("section", { class: "feat-sec", id: "feat-sec-" + id, role: "tabpanel", hidden: true });
    mod.mount(ctx, sec);
    sections[id] = sec;
    const tab = h("button", { class: "feat-tab", type: "button", role: "tab", id: "feat-tab-" + id, "aria-controls": sec.id, text: label });
    tab.addEventListener("click", () => select(id));
    tab.addEventListener("keydown", (ev) => {
      const i = order.findIndex((o) => o[0] === id);
      const j = ev.key === "ArrowRight" ? (i + 1) % order.length : ev.key === "ArrowLeft" ? (i + order.length - 1) % order.length : -1;
      if (j >= 0) {
        select(order[j][0]);
        tabs.children[j].focus();
        ev.preventDefault();
      }
    });
    tabEls[id] = tab;
    tabs.append(tab);
    body.append(sec);
  }
  select(order.some((o) => o[0] === state.tab) ? state.tab : "heatmap");
  const btn = h("button", { class: "btn-sm feat-lab-btn", id: "feat-lab-btn", type: "button", title: "Lab: heatmap, confidence, compare, steering", "aria-haspopup": "dialog", text: "Lab" });
  const open = () => {
    backdrop.hidden = false;
    panel.hidden = false;
    panel.focus();
  };
  const close = () => {
    backdrop.hidden = true;
    panel.hidden = true;
    btn.focus();
  };
  btn.addEventListener("click", open);
  closeBtn.addEventListener("click", close);
  backdrop.addEventListener("click", close);
  panel.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape") close();
  });
  (document.querySelector("header .header-right") || document.body).prepend(btn);
  document.body.append(backdrop, panel);
}

buildPanel();
