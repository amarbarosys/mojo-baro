"use strict";
// Settings UI of baro-serve. Everything it shows comes from /web/settings-data.json (generated from docs/settings.toml);
// no setting key is written in this file. Request fields are live per chat; every other kind is staged and applied
// through POST /v1/settings. Contract: docs/design/settings-lane.md section 6, routes: section 5.
(() => {
  const LS_KEY = "baro.settings.v4";
  const LS_OLD = "baro.settings.v3";
  const DATA_URL = "/web/settings-data.json";
  const API = "/v1/settings";
  const CLIENT_DEFAULTS = { "sampling.temperature": "0.7", "sampling.max_tokens": "16000" };
  const LOCK_TEXT = {
    "model-shape": "taken from the model file by tools/baro; change the model to change it",
    launcher: "chosen by the launcher (pack, port, relaunch command); start the server differently to change it",
  };
  const STATUSES = ["stable", "experimental", "bench-only"];
  const POLL_MS = 1000;
  const POLL_MAX_MS = 910000;

  // ---- tiny helpers ---------------------------------------------------------------------------------------------
  const h = (tag, attrs, ...kids) => {
    const el = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v === false || v === null || v === undefined) continue;
      if (k === "class") el.className = v;
      else if (k === "text") el.textContent = v;
      else el.setAttribute(k, v === true ? "" : v);
    }
    for (const kid of kids.flat()) if (kid !== null && kid !== undefined && kid !== false) el.append(kid);
    return el;
  };
  const slug = (s) => String(s).replace(/[^A-Za-z0-9_-]/g, "_");
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const truthy = (t) => /^(1|true|on|yes)$/i.test(String(t).trim());
  const has = (o, k) => Object.prototype.hasOwnProperty.call(o, k);
  const readLS = (k) => { try { const r = localStorage.getItem(k); return r ? JSON.parse(r) : null; } catch { return null; } };
  const writeLS = (k, v) => { try { localStorage.setItem(k, JSON.stringify(v)); } catch { /* private mode, quota */ } };

  // ---- browser store: request values, device values, ui flags ----------------------------------------------------
  function migrateV3(old) {
    const request = {};
    const num = [["temperature", "sampling.temperature", 0.7], ["maxTokens", "sampling.max_tokens", 16000], ["topP", "sampling.top_p", 1],
      ["topK", "sampling.top_k", 0], ["minP", "sampling.min_p", 0], ["frequencyPenalty", "sampling.frequency_penalty", 0],
      ["presencePenalty", "sampling.presence_penalty", 0]];
    for (const [f, key, def] of num) if (old[f] !== undefined && old[f] !== null && old[f] !== "" && Number(old[f]) !== def) request[key] = String(old[f]);
    if (old.seed !== undefined && old.seed !== null && old.seed !== "") request["sampling.seed"] = String(old.seed);
    if (old.stopSequences) request["request.stop"] = String(old.stopSequences);
    if (old.spec === true) request["request.spec"] = "true";
    if (old.thinking === false) request["chat_template_kwargs.enable_thinking"] = "false";
    if (old.hidden === true) request["request.hidden"] = "true";
    if (old.logprobs === true) request["request.logprobs"] = "true";
    if (old.jsonSchema) request["request.response_format"] = String(old.jsonSchema);
    const device = {};
    if (old.serverUrl && old.serverUrl !== location.origin) device.serverUrl = old.serverUrl;
    if (old.systemPrompt) device.systemPrompt = old.systemPrompt;
    return { request, device, ui: {} };
  }
  function loadStore() {
    const s = readLS(LS_KEY);
    if (s && typeof s === "object") return { request: s.request || {}, device: s.device || {}, ui: s.ui || {} };
    const old = readLS(LS_OLD);
    const fresh = old && typeof old === "object" ? migrateV3(old) : { request: {}, device: {}, ui: {} };
    writeLS(LS_KEY, fresh);
    return fresh;
  }
  const store = loadStore();
  const saveStore = () => writeLS(LS_KEY, store);

  // ---- state ----------------------------------------------------------------------------------------------------
  const S = {
    data: null, byKey: new Map(), args: [], pageHash: "", loadError: "",
    srv: null, srvState: "init", srvError: "",
    staged: { values: {}, args: {} },
    view: { tab: null, query: "", status: new Set(STATUSES), section: "", hit: null },
    rows: new Map(), invalid: new Map(), built: false,
    apply: { phase: "idle", text: "", failure: "", busy: null },
    ready: null,
  };
  let root = null, backdrop = null, lastFocus = null;
  const ui = {};

  // ---- request side: path and wire -------------------------------------------------------------------------------
  const synth = (key) => {
    const seg = key.split(".");
    return { key, path: seg[0] === "sampling" || seg[0] === "request" ? seg.slice(1) : seg, wire: "scalar", type: "auto", kind: "request" };
  };
  const describe = (key) => S.byKey.get(key) || synth(key);
  function toWire(e, text) {
    const t = String(text);
    if (e.wire === "csv-list") {
      const a = t.split(",").map((x) => x.trim()).filter(Boolean);
      return a.length ? { value: a } : {};
    }
    if (e.wire === "json" || e.wire === "json-schema") {
      if (!t.trim()) return {};
      let v;
      try { v = JSON.parse(t); } catch (err) { return { error: `Invalid JSON: ${err.message}` }; }
      if (e.wire === "json") return { value: v };
      return { value: { type: "json_schema", json_schema: { name: "response", schema: v } } };
    }
    if (t === "") return {};
    if (e.type === "bool") return { value: truthy(t) };
    if (e.type === "int" || e.type === "float") { const n = Number(t); return Number.isFinite(n) ? { value: n } : { error: "Not a number" }; }
    if (e.type === "auto") {
      if (/^(true|false)$/i.test(t.trim())) return { value: truthy(t) };
      if (t.trim() !== "" && Number.isFinite(Number(t))) return { value: Number(t) };
    }
    return { value: t };
  }
  function setPath(obj, path, value) {
    let o = obj;
    path.slice(0, -1).forEach((p) => { if (typeof o[p] !== "object" || o[p] === null) o[p] = {}; o = o[p]; });
    o[path[path.length - 1]] = value;
  }
  function requestBody() {
    const out = {};
    const keys = new Set([...Object.keys(store.request), ...Object.keys(CLIENT_DEFAULTS)]);
    for (const key of keys) {
      const known = S.byKey.get(key);
      if (known && known.kind !== "request") continue;
      const text = store.request[key] !== undefined ? store.request[key] : CLIENT_DEFAULTS[key];
      if (text === undefined) continue;
      const e = describe(key);
      const r = toWire(e, text);
      if (r.value !== undefined) setPath(out, e.path || synth(key).path, r.value);
    }
    return out;
  }
  function checkRequest(e) {
    const t = store.request[e.key];
    const r = t === undefined ? {} : toWire(e, t);
    if (r.error) S.invalid.set(e.key, r.error); else S.invalid.delete(e.key);
    return r.error || "";
  }
  function firstInvalid() {
    for (const key of Object.keys(store.request)) { const e = describe(key); if (e.kind === "request" && checkRequest(e)) return key; }
    return null;
  }
  const device = () => ({ serverUrl: store.device.serverUrl || location.origin, systemPrompt: store.device.systemPrompt || "" });

  // ---- data and server ------------------------------------------------------------------------------------------
  function fnv64(bytes) {
    let x = 0xcbf29ce484222325n;
    const p = 0x100000001b3n, m = (1n << 64n) - 1n;
    for (const b of bytes) { x ^= BigInt(b); x = (x * p) & m; }
    return x.toString(16).padStart(16, "0");
  }
  async function fetchData(cache) {
    const r = await fetch(DATA_URL, { cache });
    if (!r.ok) throw new Error(`${DATA_URL}: HTTP ${r.status}`);
    const buf = new Uint8Array(await r.arrayBuffer());
    return { json: JSON.parse(new TextDecoder().decode(buf)), hash: fnv64(buf) };
  }
  function setData(d, hash) {
    S.data = d;
    S.pageHash = hash;
    S.byKey = new Map(d.settings.map((e) => [e.key, e]));
    S.args = (d.serve_args || []).map((a) => ({
      key: a.flag, label: a.flag, kind: "arg", isArg: true, type: a.type || "string", min: a.min === undefined ? null : a.min, max: a.max === undefined ? null : a.max,
      summary: a.summary || "", help: "", restart: true, level: "basic", status: "stable", lock: "", default: null, choices: [], models: [], section: "",
    }));
    S.rows.clear();
    S.built = false;
  }
  async function loadSrv() {
    try {
      const r = await fetch(API, { cache: "no-store" });
      if (r.status === 404 || r.status === 405) { S.srv = null; S.srvState = "absent"; S.srvError = ""; return null; }
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      S.srv = await r.json();
      S.srvState = "ok";
      S.srvError = "";
      return S.srv;
    } catch (err) {
      S.srv = null; S.srvState = "error"; S.srvError = String(err.message || err);
      return null;
    }
  }
  async function init() {
    try {
      let d = await fetchData("default");
      setData(d.json, d.hash);
      await loadSrv();
      if (S.srv && S.srv.data_hash && S.srv.data_hash !== S.pageHash) {
        d = await fetchData("reload");
        setData(d.json, d.hash);
      }
      S.loadError = "";
    } catch (err) {
      S.loadError = String(err.message || err);
    }
    if (S.data && !S.view.tab) S.view.tab = S.data.tabs[0].id;
    if (root && backdrop && !backdrop.hidden) renderAll();
  }

  // ---- state of one setting -------------------------------------------------------------------------------------
  const bucket = (e) => (e.isArg ? S.staged.args : S.staged.values);
  const savedMap = (e) => {
    const sv = S.srv && S.srv.saved;
    return (sv && (e.isArg ? sv.args : sv.values)) || {};
  };
  const appliedMap = (e) => {
    const ap = S.srv && S.srv.applied;
    return ap ? (e.isArg ? ap.args : ap.values) || {} : null;
  };
  const isStaged = (e) => e.kind !== "request" && has(bucket(e), e.key);
  function curText(e) {
    if (e.kind === "request") return store.request[e.key];
    if (isStaged(e)) { const v = bucket(e)[e.key]; return v === null ? undefined : v; }
    return e.secret ? undefined : savedMap(e)[e.key];
  }
  const isSet = (e) => (e.kind === "request" ? store.request[e.key] !== undefined : isStaged(e) ? bucket(e)[e.key] !== null : savedMap(e)[e.key] !== undefined);
  const runningText = (e) => (S.srv && S.srv.env && !e.isArg ? S.srv.env[e.key] : undefined);
  const lockedReason = (e) => (e.lock ? LOCK_TEXT[e.lock] || e.lock : "");
  function readOnlyReason(e) {
    if (e.kind === "request") return "";
    if (e.lock) return lockedReason(e);
    if (S.srvState === "absent") return "This server has no settings route (older binary): shown read-only.";
    if (S.srvState !== "ok") return "Settings route not read yet: shown read-only.";
    if (S.srv.write && !S.srv.write.enabled) return S.srv.write.reason || "Writes are disabled on this server.";
    return "";
  }
  function savedNotApplied(e) {
    if (e.kind === "request" || !S.srv) return false;
    const s = savedMap(e)[e.key];
    const a = appliedMap(e);
    return a === null ? s !== undefined : s !== a[e.key];
  }
  const defaultText = (e) => (CLIENT_DEFAULTS[e.key] !== undefined ? CLIENT_DEFAULTS[e.key] : e.default);

  // ---- controls -------------------------------------------------------------------------------------------------
  function makeControl(e, id) {
    const ph = () => {
      const run = runningText(e);
      const d = defaultText(e);
      if (CLIENT_DEFAULTS[e.key] !== undefined) return `${CLIENT_DEFAULTS[e.key]} (page default)`;
      return run !== undefined ? `running: ${run}` : d !== null && d !== undefined && d !== "" ? `default: ${d}` : "unset";
    };
    let el;
    if (e.wire === "json" || e.wire === "json-schema") {
      el = h("textarea", { id, rows: 4, spellcheck: "false", placeholder: e.wire === "json-schema" ? "Optional JSON schema" : "Optional JSON" });
      return { el, read: () => el.value, write: (t) => { el.value = t === undefined ? "" : t; } };
    }
    if (e.type === "bool") {
      el = h("input", { id, type: "checkbox", role: "switch" });
      const text = h("span", { class: "st-switch-text" });
      const wrap = h("label", { class: "st-switch", for: id }, el, text);
      const effective = (t) => (t !== undefined ? truthy(t) : runningText(e) !== undefined ? truthy(runningText(e)) : truthy(defaultText(e) || "false"));
      const label = () => { text.textContent = el.checked ? "On" : "Off"; };
      return {
        el: wrap, input: el, refreshText: label,
        read: () => (e.kind === "request" ? (el.checked ? "true" : "false") : el.checked ? "1" : "0"),
        write: (t) => { el.checked = effective(t); label(); },
      };
    }
    if (e.choices && e.choices.length) {
      el = h("select", { id }, h("option", { value: "", text: "(not set)" }), e.choices.map((c) => h("option", { value: c, text: c })));
      return { el, read: () => el.value, write: (t) => { el.value = t === undefined ? "" : t; } };
    }
    if (e.type === "int" || e.type === "float") {
      el = h("input", { id, type: "number", inputmode: e.type === "int" ? "numeric" : "decimal", step: e.type === "int" ? "1" : "any", min: e.min === null || e.min === undefined ? false : String(e.min), max: e.max === null || e.max === undefined ? false : String(e.max) });
    } else {
      // A secret is typed blind and never read back: the server answers a mask for it, so the box starts empty.
      el = h("input", { id, type: e.secret ? "password" : "text", autocomplete: e.secret ? "new-password" : "off", autocapitalize: "off", spellcheck: "false" });
    }
    return { el, read: () => el.value.trim(), write: (t) => { el.value = t === undefined ? "" : t; el.placeholder = e.wire === "csv-list" ? "a, b, c" : ph(); } };
  }

  function buildRow(e) {
    const id = `st-in-${slug(e.key)}`;
    const ctl = makeControl(e, id);
    const input = ctl.input || ctl.el;
    const badges = h("div", { class: "st-badges" });
    const meta = h("div", { class: "st-meta" });
    const more = h("div", { class: "st-more", id: `${id}-more`, hidden: true });
    const err = h("p", { class: "st-err", id: `${id}-err`, role: "alert" });
    const reset = h("button", { type: "button", class: "st-link", text: "Reset to default" });
    const toggle = h("button", { type: "button", class: "st-link", "aria-expanded": "false", "aria-controls": more.id, text: "Details" });
    toggle.addEventListener("click", () => {
      const open = more.hidden;
      more.hidden = !open;
      toggle.setAttribute("aria-expanded", String(open));
      toggle.textContent = open ? "Hide details" : "Details";
    });
    input.setAttribute("aria-describedby", `${id}-sum ${err.id}`);
    const row = h("article", { class: "st-row", "data-key": e.key, id: `row-${slug(e.key)}` },
      h("div", { class: "st-text" },
        h("label", { class: "st-label", for: id, text: e.label || e.key }),
        h("code", { class: "st-key", text: e.key }),
        h("p", { class: "st-sum", id: `${id}-sum`, text: e.summary })),
      h("div", { class: "st-ctl" }, ctl.el, err),
      badges, meta, more);
    const rec = { e, el: row, ctl, input, badges, meta, more, err, reset, toggle, id, lockNote: null };
    S.rows.set(e.key, rec);

    if (e.help) more.append(h("p", { class: "st-help", text: e.help }));
    const facts = [];
    if (e.models && e.models.length) facts.push(`Models: ${e.models.join(", ")}`);
    if (e.section) facts.push(`Section: ${e.section}`);
    facts.push(`Kind: ${e.isArg ? "server flag" : e.kind}`, `Level: ${e.level}`, `Status: ${e.status}`);
    if ((e.type === "int" || e.type === "float") && ((e.min !== null && e.min !== undefined) || (e.max !== null && e.max !== undefined))) {
      facts.push(`Range: ${e.min === null || e.min === undefined ? "any" : e.min} to ${e.max === null || e.max === undefined ? "any" : e.max}`);
    }
    if (e.choices && e.choices.length) facts.push(`Choices: ${e.choices.join(", ")}`);
    more.append(h("p", { class: "st-facts", text: facts.join("  |  ") }));

    const onEdit = () => {
      if (e.kind === "request") {
        const t = ctl.read();
        if (t === "") delete store.request[e.key]; else store.request[e.key] = t;
        saveStore();
        const msg = checkRequest(e);
        err.textContent = msg;
        input.setAttribute("aria-invalid", msg ? "true" : "false");
      } else {
        let t = ctl.read();
        if (t === "") t = null;
        const base = savedMap(e)[e.key];
        // An empty secret box means "no change" (its saved value is never in the box); Reset to default removes it.
        if (t === (base === undefined ? null : base) || (e.secret && t === null)) delete bucket(e)[e.key]; else bucket(e)[e.key] = t;
        const bad = validateStaged(e, t);
        err.textContent = bad;
        input.setAttribute("aria-invalid", bad ? "true" : "false");
        if (S.apply.phase === "idle") S.apply = { phase: "idle", text: "", failure: "", busy: null };
        renderBar();
      }
      if (ctl.refreshText) ctl.refreshText();
      refreshRow(rec);
    };
    input.addEventListener(e.type === "bool" || input.tagName === "SELECT" ? "change" : "input", onEdit);
    reset.addEventListener("click", () => {
      if (e.kind === "request") { delete store.request[e.key]; saveStore(); S.invalid.delete(e.key); }
      else if (savedMap(e)[e.key] !== undefined) bucket(e)[e.key] = null;
      else delete bucket(e)[e.key];
      err.textContent = "";
      input.setAttribute("aria-invalid", "false");
      syncControl(rec);
      refreshRow(rec);
      renderBar();
      input.focus();
    });
    syncControl(rec);
    if (e.kind === "request" && store.request[e.key] !== undefined) {
      const msg = checkRequest(e);
      err.textContent = msg;
      input.setAttribute("aria-invalid", msg ? "true" : "false");
    }
    refreshRow(rec);
    return rec;
  }

  function validateStaged(e, t) {
    if (t === null) return "";
    if (e.type === "int" || e.type === "float") {
      const n = Number(t);
      if (!Number.isFinite(n)) return "Not a number.";
      if (e.type === "int" && !Number.isInteger(n)) return "Whole number needed.";
      if (e.min !== null && e.min !== undefined && n < e.min) return `Below the minimum (${e.min}).`;
      if (e.max !== null && e.max !== undefined && n > e.max) return `Above the maximum (${e.max}).`;
    }
    return "";
  }

  function syncControl(rec) {
    const { e, ctl, input } = rec;
    input.disabled = e.kind !== "request" && Boolean(readOnlyReason(e));
    ctl.write(curText(e));
  }

  const badge = (text, tone) => h("span", { class: `st-badge st-${tone}`, text });
  function refreshRow(rec) {
    const { e } = rec;
    const b = [];
    b.push(badge(e.status, e.status === "experimental" ? "warn" : e.status === "bench-only" ? "mute" : "ok"));
    if (e.kind !== "request" && e.restart) b.push(badge("restart needed", "info"));
    if (e.lock) b.push(badge(`locked: ${e.lock}`, "bad"));
    if (isStaged(e)) b.push(badge("changed, not saved", "warn"));
    else if (savedNotApplied(e)) b.push(badge("saved, not applied", "warn"));
    rec.badges.replaceChildren(...b);
    const m = [];
    const d = defaultText(e);
    if (CLIENT_DEFAULTS[e.key] !== undefined) m.push(h("span", { text: `Sent by this page unless set: ${CLIENT_DEFAULTS[e.key]}. Server default when omitted: ${e.default === null ? "unset" : e.default}.` }));
    else m.push(h("span", { text: `Default: ${d === null || d === undefined || d === "" ? "unset" : d}` }));
    const run = runningText(e);
    if (e.kind !== "request" && !e.isArg && S.srv && S.srv.env) m.push(h("span", { text: run !== undefined ? `Running: ${run}` : e.kind === "build" ? "Running: compiled into the engine" : "Running: unset" }));
    const sv = e.kind !== "request" ? savedMap(e)[e.key] : undefined;
    if (sv !== undefined) m.push(h("span", { text: `Saved: ${sv}` }));
    if (isSet(e) || rec.err.textContent) { rec.reset.disabled = Boolean(readOnlyReason(e)); m.push(rec.reset); }
    m.push(rec.toggle);
    rec.meta.replaceChildren(...m);
    const ro = e.kind !== "request" ? readOnlyReason(e) : "";
    rec.el.classList.toggle("st-ro", Boolean(ro));
    if (e.lock && !rec.lockNote) { rec.lockNote = h("p", { class: "st-lock", text: `Locked: ${lockedReason(e)}.` }); rec.more.prepend(rec.lockNote); }
  }
  const refreshAll = () => { for (const rec of S.rows.values()) { syncControl(rec); refreshRow(rec); } };

  function ensureBuilt() {
    if (S.built || !S.data) return;
    for (const e of S.data.settings) buildRow(e);
    for (const a of S.args) buildRow(a);
    S.built = true;
  }

  // ---- view -----------------------------------------------------------------------------------------------------
  const tabList = () => (S.data ? [...S.data.tabs, { id: "device", title: "This device", groups: [] }] : []);
  const tabOf = (e) => (S.data.tabs.find((t) => t.groups.includes(e.group)) || S.data.tabs[0]).id;
  const inTab = (t) => S.data.settings.filter((e) => t.groups.includes(e.group));
  const matches = (e, q) => {
    const hay = `${e.key}\n${e.label}\n${e.summary}\n${e.help}`.toLowerCase();
    return q.toLowerCase().split(/\s+/).filter(Boolean).every((w) => hay.includes(w));
  };
  function selectTab(id) {
    S.view.tab = id; S.view.query = ""; ui.search.value = ""; S.view.section = "";
    renderAll();
    const t = ui.tabs.querySelector(`[data-tab="${id}"]`);
    if (t) t.focus();
  }

  function renderTabs() {
    ui.tabs.replaceChildren(...tabList().map((t) => {
      const n = t.groups.length ? inTab(t).length : t.id === "launch" ? S.args.length + (S.data.flags || []).length : t.id === "capabilities" ? (S.data.capabilities || []).length : 0;
      const sel = !S.view.query && S.view.tab === t.id;
      const btn = h("button", { type: "button", role: "tab", class: "st-tab", id: `st-tab-${t.id}`, "aria-selected": String(sel), tabindex: S.view.tab === t.id ? "0" : "-1", "data-tab": t.id },
        t.title, n ? h("span", { class: "st-tabn", text: String(n) }) : null);
      btn.addEventListener("click", () => selectTab(t.id));
      return btn;
    }));
  }
  function renderFilters(tab) {
    const kids = [];
    if (tab && tab.groups.length && !S.view.query) {
      kids.push(h("div", { class: "st-chips", role: "group", "aria-label": "Status filter" }, STATUSES.map((s) => {
        const on = S.view.status.has(s);
        const c = h("button", { type: "button", class: "st-chip", "aria-pressed": String(on), text: s });
        c.addEventListener("click", () => { if (on) S.view.status.delete(s); else S.view.status.add(s); renderAll(); });
        return c;
      })));
      const sections = [...new Set(inTab(tab).map((e) => e.section).filter(Boolean))];
      if (sections.length > 1) {
        kids.push(h("div", { class: "st-chips", role: "group", "aria-label": "Section filter" },
          ["", ...sections].map((s) => {
            const on = S.view.section === s;
            const c = h("button", { type: "button", class: "st-chip", "aria-pressed": String(on), text: s || "all sections" });
            c.addEventListener("click", () => { S.view.section = s; renderAll(); });
            return c;
          })));
      }
    }
    ui.filters.replaceChildren(...kids);
  }
  function renderBanner() {
    const notes = [];
    if (S.loadError) notes.push(h("p", { class: "st-note st-note-bad", role: "alert", text: `The settings list could not be loaded (${S.loadError}). Chat request fields still work with the values stored here.` }));
    if (S.srvState === "absent") notes.push(h("p", { class: "st-note", text: "This server has no settings route (older binary). Chat request fields work; engine and server settings are shown read-only with their explanations." }));
    if (S.srvState === "error") notes.push(h("p", { class: "st-note st-note-bad", role: "alert", text: `Could not read ${API}: ${S.srvError}. Engine and server settings are read-only.` }));
    if (S.srv) {
      if (S.srv.write && !S.srv.write.enabled) notes.push(h("p", { class: "st-note", text: `Writes are disabled: ${S.srv.write.reason || "no reason given"}. Settings are read-only here.` }));
      if (S.srv.restart && S.srv.restart.mode === "none") {
        notes.push(h("p", { class: "st-note", text: `Restart is not available: ${S.srv.restart.reason || "started without tools/baro serve"}. Save only still works; it takes effect when you start the server again.` }),
          h("p", { class: "st-note" }, "To enable Apply and restart, start the server with ", h("code", { text: "tools/baro-settings.sh serve-supervised tools/baro serve MODEL.gguf --port N" }), "."));
      }
      if (S.srv.last_error) notes.push(h("p", { class: "st-note st-note-bad", role: "alert" }, h("strong", { text: "Last apply failed and was rolled back: " }), S.srv.last_error));
      if (S.srv.file) notes.push(h("p", { class: "st-note st-note-mute", text: `Saved file: ${S.srv.file}` }));
    }
    ui.banner.replaceChildren(...notes);
  }

  function rowList(entries) {
    ensureBuilt();
    return entries.map((e) => { const r = S.rows.get(e.key); return r && r.el; }).filter(Boolean);
  }
  function renderSettingsList(tab) {
    const q = S.view.query.trim();
    let list, count;
    if (q) {
      const hits = S.data.settings.filter((e) => matches(e, q));
      count = `${hits.length} of ${S.data.settings.length} settings match`;
      const kids = [];
      for (const t of S.data.tabs) {
        const mine = hits.filter((e) => t.groups.includes(e.group));
        if (mine.length) kids.push(h("h3", { class: "st-h3", text: `${t.title} (${mine.length})` }), ...rowList(mine));
      }
      list = kids.length ? kids : [h("p", { class: "st-empty", text: `No setting matches "${q}". Search covers key, name, summary and help.` })];
    } else {
      const all = inTab(tab);
      const adv = Boolean(store.ui.advanced);
      const pass = (e) => S.view.status.has(e.status) && (!S.view.section || e.section === S.view.section);
      const shown = all.filter((e) => (adv || e.level === "basic") && pass(e));
      const hiddenAdv = adv ? 0 : all.filter((e) => e.level !== "basic" && pass(e)).length;
      count = `${shown.length} of ${all.length} settings${hiddenAdv ? `, ${hiddenAdv} advanced hidden` : ""}`;
      const kids = [];
      if (tab.id === S.data.tabs[0].id && S.data.presets && S.data.presets.length) kids.push(presetStrip());
      kids.push(...rowList(shown));
      if (!shown.length) kids.push(h("p", { class: "st-empty", text: hiddenAdv ? "No basic settings match. Turn on Show advanced to see the rest." : "No setting matches the filters." }));
      list = kids;
    }
    ui.count.textContent = count;
    ui.list.replaceChildren(...list);
  }
  function presetStrip() {
    const note = h("p", { class: "st-note st-note-mute", id: "st-preset-note", text: "A preset sets several values at once. Chat request values apply now; the rest are staged." });
    const items = S.data.presets.map((p) => {
      const b = h("button", { type: "button", class: "st-btn", "aria-describedby": "st-preset-note", text: p.name });
      b.addEventListener("click", () => applyPreset(p));
      return h("li", {}, b, h("span", { class: "st-presum", text: p.summary }));
    });
    return h("section", { class: "st-presets", "aria-label": "Presets" }, h("h3", { class: "st-h3", text: "Presets" }), note, h("ul", { class: "st-presetlist" }, items));
  }
  function applyPreset(p) {
    ensureBuilt();
    let live = 0, staged = 0, skipped = 0;
    for (const [key, val] of Object.entries(p.values || {})) {
      const e = S.byKey.get(key);
      if (!e || (e.kind !== "request" && readOnlyReason(e))) { skipped++; continue; }
      if (e.kind === "request") { store.request[key] = String(val); live++; continue; }
      const t = e.type === "bool" ? (truthy(val) ? "1" : "0") : String(val);
      if (t === savedMap(e)[key]) delete bucket(e)[key]; else bucket(e)[key] = t;
      staged++;
    }
    saveStore();
    refreshAll();
    renderBar(`Preset ${p.name}: ${live} chat request values set, ${staged} staged${skipped ? `, ${skipped} skipped (locked or read-only)` : ""}.`);
  }

  function renderLaunch() {
    ensureBuilt();
    ui.count.textContent = `${S.args.length} server flags, ${(S.data.flags || []).length} program flags`;
    const flags = (S.data.flags || []).map((f) => {
      const link = f.setting && S.byKey.has(f.setting) ? h("button", { type: "button", class: "st-link", text: `Open setting ${f.setting}` }) : null;
      if (link) link.addEventListener("click", () => jumpTo(f.setting));
      return h("li", { class: "st-flag" },
        h("code", { class: "st-key", text: f.flag }), h("span", { class: "st-badge st-mute", text: f.tool }),
        h("p", { class: "st-sum", text: f.meaning }),
        f.setting && !link ? h("p", { class: "st-note st-note-mute", text: `Related setting: ${f.setting}` }) : null,
        link, f.gui ? h("p", { class: "st-note st-note-mute", text: `In this GUI: ${f.gui}` }) : null);
    });
    ui.list.replaceChildren(
      h("h3", { class: "st-h3", text: "Server flags (saved with the settings, applied at restart)" }),
      ...rowList(S.args),
      h("h3", { class: "st-h3", text: "Program flags (set on the command line; shown for reference)" }),
      h("ul", { class: "st-flaglist" }, flags));
  }
  function renderCaps() {
    ui.count.textContent = `${(S.data.capabilities || []).length} capabilities`;
    const cards = (S.data.capabilities || []).map((c) => {
      const line = (k, v) => (v ? h("p", { class: "st-cline" }, h("strong", { text: `${k}: ` }), v) : null);
      const links = (c.settings || []).map((k) => {
        if (!S.byKey.has(k)) return h("span", { class: "st-key", text: k });
        const b = h("button", { type: "button", class: "st-link", text: k });
        b.addEventListener("click", () => jumpTo(k));
        return b;
      });
      return h("li", { class: "st-cap" },
        h("div", { class: "st-caphead" }, h("h3", { class: "st-h3", text: c.name }), h("span", { class: `st-badge ${c.status === "WORKS" ? "st-ok" : "st-warn"}`, text: c.status })),
        line("Turn on", c.enable), line("Default", c.default), line("Best standard", c.best), line("Check", c.check), line("In this GUI", c.gui), line("Source", c.source),
        links.length ? h("div", { class: "st-clinks" }, h("strong", { text: "Settings: " }), links) : null);
    });
    ui.list.replaceChildren(h("ul", { class: "st-caplist" }, cards));
  }
  function renderDevice() {
    ui.count.textContent = "Stored in this browser only";
    const dev = device();
    const addr = h("input", { id: "st-dev-addr", type: "text", inputmode: "url", autocomplete: "off", placeholder: location.origin, value: store.device.serverUrl || "", "aria-describedby": "st-dev-addr-sum" });
    const sys = h("textarea", { id: "st-dev-sys", rows: 5, placeholder: "Optional system prompt...", "aria-describedby": "st-dev-sys-sum" });
    sys.value = dev.systemPrompt;
    addr.addEventListener("input", () => { const v = addr.value.trim(); if (v) store.device.serverUrl = v; else delete store.device.serverUrl; saveStore(); });
    sys.addEventListener("input", () => { if (sys.value) store.device.systemPrompt = sys.value; else delete store.device.systemPrompt; saveStore(); });
    const clear = h("button", { type: "button", class: "st-btn st-primary", id: "st-clear", text: "Clear conversation" });
    clear.addEventListener("click", () => { window.dispatchEvent(new Event("baro:clear-conversation")); close(); });
    const rowOf = (label, sum, sumId, ctl, forId) => h("article", { class: "st-row" },
      h("div", { class: "st-text" }, forId ? h("label", { class: "st-label", for: forId, text: label }) : h("span", { class: "st-label", text: label }),
        h("code", { class: "st-key", text: "browser" }), h("p", { class: "st-sum", id: sumId, text: sum })),
      h("div", { class: "st-ctl" }, ctl));
    ui.list.replaceChildren(
      h("p", { class: "st-note st-note-mute", text: "These belong to this browser, not to the server, so they are not in the settings list." }),
      rowOf("Server address", `Where this page sends chat requests; empty means this server (${location.origin}). Engine and server settings always use the server that served this page.`, "st-dev-addr-sum", addr, "st-dev-addr"),
      rowOf("System prompt", "Text put first in every conversation this page sends; empty means none.", "st-dev-sys-sum", sys, "st-dev-sys"),
      rowOf("Conversation", "Delete the saved conversation of this browser; the next message starts a fresh one.", "st-clear-sum", clear, null));
  }

  function renderAll() {
    if (!root) return;
    if (!S.data) {
      ui.tabs.replaceChildren(); ui.filters.replaceChildren(); renderBanner();
      ui.count.textContent = "";
      ui.list.replaceChildren(h("p", { class: "st-empty", text: S.loadError ? "The settings list is not available." : "Loading settings..." }));
      renderBar();
      return;
    }
    if (!S.view.tab) S.view.tab = S.data.tabs[0].id;
    const tab = tabList().find((t) => t.id === S.view.tab) || S.data.tabs[0];
    renderTabs();
    renderFilters(tab);
    renderBanner();
    if (S.view.query.trim()) renderSettingsList(tab);
    else if (tab.id === "launch") renderLaunch();
    else if (tab.id === "capabilities") renderCaps();
    else if (tab.id === "device") renderDevice();
    else renderSettingsList(tab);
    ui.advanced.checked = Boolean(store.ui.advanced);
    ui.scroll.scrollTop = 0;
    renderBar();
  }

  function jumpTo(key) {
    const e = S.byKey.get(key);
    if (!e || !S.data || !root) return false;
    ensureBuilt();
    S.view.query = ""; ui.search.value = ""; S.view.section = ""; S.view.status = new Set(STATUSES);
    S.view.tab = tabOf(e);
    if (e.level !== "basic") { store.ui.advanced = true; saveStore(); }
    renderAll();
    const rec = S.rows.get(key);
    if (S.view.hit) S.view.hit.classList.remove("st-hit");
    rec.el.classList.add("st-hit");
    S.view.hit = rec.el;
    rec.el.scrollIntoView({ block: "center" });
    (rec.input.disabled ? rec.toggle : rec.input).focus({ preventScroll: true });
    return true;
  }

  // ---- change bar and apply -------------------------------------------------------------------------------------
  function counts() {
    let n = 0, m = 0;
    for (const k of Object.keys(S.staged.values)) { n++; const e = S.byKey.get(k); if (!e || e.restart) m++; }
    for (const k of Object.keys(S.staged.args)) { n++; m++; void k; }
    return { n, m };
  }
  function blockReason() {
    if (S.srvState !== "ok") return S.srvState === "absent" ? "This server has no settings route." : "The settings route could not be read.";
    if (S.srv.write && !S.srv.write.enabled) return S.srv.write.reason || "Writes are disabled.";
    return "";
  }
  function restartBlock() {
    const b = blockReason();
    if (b) return b;
    if (S.srv.restart && S.srv.restart.mode !== "relaunch") return S.srv.restart.reason || "Restart is not available on this server.";
    return "";
  }
  function renderBar(flash) {
    if (!ui.bar) return;
    const { n, m } = counts();
    const busy = S.apply.phase === "posting" || S.apply.phase === "restarting";
    const kids = [];
    if (flash) S.apply.text = flash;
    if (S.apply.failure) kids.push(h("p", { class: "st-fail", role: "alert" }, h("strong", { text: "Apply failed, rolled back. " }), S.apply.failure));
    if (S.apply.text) kids.push(h("p", { class: "st-applytext", role: "status", text: S.apply.text }));
    if (S.apply.busy === "engine_busy") {
      const f = h("button", { type: "button", class: "st-btn", text: "Restart anyway" });
      f.addEventListener("click", () => applySettings(true, true));
      kids.push(f);
    }
    if (n > 0) {
      const rb = restartBlock(), bb = blockReason();
      const apply = h("button", { type: "button", class: "st-btn st-primary", disabled: busy || Boolean(rb) || n === 0, text: "Apply and restart" });
      const save = h("button", { type: "button", class: "st-btn", disabled: busy || Boolean(bb) || n === 0, text: "Save only" });
      const disc = h("button", { type: "button", class: "st-btn", disabled: busy || n === 0, text: "Discard" });
      apply.addEventListener("click", () => applySettings(true, false));
      save.addEventListener("click", () => applySettings(false, false));
      disc.addEventListener("click", discard);
      kids.push(h("p", { class: "st-count", text: `${n} change${n === 1 ? "" : "s"}, ${m} need${m === 1 ? "s" : ""} a restart` }), h("div", { class: "st-btnrow" }, apply, save, disc));
      if (rb || bb) kids.push(h("p", { class: "st-note st-note-mute", text: `Apply and restart is disabled: ${rb || bb}` }));
      if (rb && !bb) {
        const cmd = ((S.srv.restart && S.srv.restart.command) || []).join(" ");
        kids.push(h("p", { class: "st-note st-note-mute" }, "Start command: ", h("code", { text: cmd || "tools/baro-settings.sh serve-supervised tools/baro serve MODEL.gguf --port N" })));
      }
    } else if (S.srvState === "ok" && !busy) {
      // Values saved earlier with "Save only" (or saved under a server the supervisor did not start) wait for a restart.
      const pending = [...S.byKey.values(), ...S.args].filter(savedNotApplied).length;
      if (pending > 0) {
        const rb = restartBlock();
        const go = h("button", { type: "button", class: "st-btn st-primary", disabled: Boolean(rb), text: "Restart to apply" });
        go.addEventListener("click", () => applySettings(true, false));
        kids.push(h("p", { class: "st-count", text: `${pending} saved setting${pending === 1 ? "" : "s"} not applied yet` }), h("div", { class: "st-btnrow" }, go));
        if (rb) kids.push(h("p", { class: "st-note st-note-mute", text: `Restart is disabled: ${rb}` }));
      }
    }
    ui.bar.hidden = kids.length === 0;
    ui.bar.replaceChildren(...kids);
  }
  function discard() {
    S.staged = { values: {}, args: {} };
    S.apply = { phase: "idle", text: "", failure: "", busy: null };
    for (const rec of S.rows.values()) { rec.err.textContent = ""; rec.input.setAttribute("aria-invalid", "false"); }
    refreshAll();
    renderBar();
  }
  function setRowErr(key, msg) {
    const rec = S.rows.get(key);
    if (!rec) return;
    rec.err.textContent = msg;
    rec.input.setAttribute("aria-invalid", "true");
    refreshRow(rec);
  }
  async function applySettings(restart, force) {
    const bad = [...S.rows.values()].find((r) => r.e.kind !== "request" && isStaged(r.e) && r.err.textContent);
    if (bad) { jumpTo(bad.e.key); return; }
    const body = { values: { ...S.staged.values }, args: { ...S.staged.args }, restart, force };
    S.apply = { phase: "posting", text: restart ? "Saving and asking the server to restart..." : "Saving...", failure: "", busy: null };
    renderBar();
    let r, j = null;
    try {
      r = await fetch(API, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });
      j = await r.json().catch(() => null);
    } catch (err) {
      S.apply = { phase: "idle", text: "", failure: `Could not reach the server: ${err.message || err}`, busy: null };
      renderBar();
      return;
    }
    if (!r.ok) {
      const er = (j && j.error) || {};
      const msg = er.message || `HTTP ${r.status}`;
      S.apply = { phase: "idle", text: "", failure: "", busy: er.type === "engine_busy" ? "engine_busy" : null };
      if (er.type === "engine_busy") S.apply.text = `The engine is busy: ${msg} Restart anyway drops the running request.`;
      else S.apply.failure = `${er.type || "error"}: ${msg}`;
      if (er.key && S.byKey.has(er.key)) { jumpTo(er.key); setRowErr(er.key, msg); }
      renderBar();
      return;
    }
    if (j && j.restart === "scheduled") { pollRestart(body); return; }
    S.staged = { values: {}, args: {} };
    await loadSrv();
    refreshAll();
    S.apply = { phase: "idle", text: `Saved ${((j && j.changed) || []).length} change(s). They take effect the next time the server starts.`, failure: "", busy: null };
    renderBanner();
    renderBar();
  }
  const same = (a, b) => a === b || (a !== undefined && b !== undefined && a !== "" && b !== "" && Number.isFinite(Number(a)) && Number(a) === Number(b));
  function appliedMatches(sent, srv) {
    const ap = srv && srv.applied;
    if (!ap) return false;
    for (const [k, v] of Object.entries(sent.values)) {
      const got = (ap.values || {})[k];
      const secret = S.byKey.has(k) && S.byKey.get(k).secret;  // the server answers a mask: only "set or not" can be compared
      if (v === null ? got !== undefined : secret ? got === undefined : !same(got, v)) return false;
    }
    for (const [k, v] of Object.entries(sent.args)) { const got = (ap.args || {})[k]; if (v === null ? got !== undefined : !same(got, v)) return false; }
    return true;
  }
  function readBack(srv) {
    const en = srv.engine || {};
    const parts = ["tmax", "kv", "spec_k", "seqs"].filter((k) => en[k] !== undefined && en[k] !== null).map((k) => `${k} ${en[k]}`);
    return `Engine read-back from the server: ${parts.join(", ") || "no engine fields"}.`;
  }
  async function pollRestart(sent) {
    const t0 = Date.now();
    let sawDown = false;
    const preMatch = appliedMatches(sent, S.srv);
    const preError = S.srv ? S.srv.last_error : null;
    const prePid = S.srv ? S.srv.pid : undefined;  // the new server is another process: its pid says the restart happened
    const done = (state) => { S.apply = { phase: "idle", text: "", failure: "", busy: null, ...state }; refreshAll(); renderBanner(); renderBar(); };
    S.apply = { phase: "restarting", text: "Restarting: waiting for the server...", failure: "", busy: null };
    renderBar();
    while (Date.now() - t0 < POLL_MAX_MS) {
      await sleep(POLL_MS);
      let r = null;
      try { r = await fetch("/health", { cache: "no-store" }); } catch { sawDown = true; }
      if (!r) { S.apply.text = "Restarting: the server is not answering yet..."; renderBar(); continue; }
      if (r.status !== 200) {
        sawDown = true;
        const word = await r.json().then((x) => x.status).catch(() => "");
        S.apply.text = `Restarting: ${word || `HTTP ${r.status}`}...`;
        renderBar();
        continue;
      }
      const srv = await loadSrv();
      if (!srv) continue;
      const knowPid = prePid !== undefined && srv.pid !== undefined;
      if (knowPid && srv.pid === prePid) { S.apply.text = "Restarting: the old server is shutting down..."; renderBar(); continue; }
      const fresh = knowPid || sawDown;
      const settled = fresh || !preMatch || Date.now() - t0 > 8000;
      if (srv.last_error && (fresh || srv.last_error !== preError)) return done({ failure: srv.last_error });
      if (srv.applied === null) { S.apply.text = "Restarting: the new server is up, waiting for its applied values..."; renderBar(); continue; }
      if (settled && appliedMatches(sent, srv)) { S.staged = { values: {}, args: {} }; return done({ text: `Applied. ${readBack(srv)}` }); }
      if (fresh) return done({ failure: `The server is back, but its applied values differ from what was sent. ${readBack(srv)}` });
    }
    done({ failure: `The server did not come back within ${Math.round(POLL_MAX_MS / 1000)} s. Look at the .log file beside the saved file.` });
  }

  // ---- shell ----------------------------------------------------------------------------------------------------
  function ensureRoot() {
    backdrop = document.getElementById("settings-backdrop");
    root = document.getElementById("settings-root");
    if (!backdrop || !root) return false;
    if (root.dataset.built) return true;
    root.dataset.built = "1";
    ui.search = h("input", { id: "st-search", type: "search", autocomplete: "off", placeholder: "Search every setting" });
    ui.count = h("p", { class: "st-countline", id: "st-countline", "aria-live": "polite" });
    ui.advanced = h("input", { id: "st-advanced", type: "checkbox" });
    ui.tabs = h("div", { class: "st-tabs", role: "tablist", "aria-label": "Settings groups" });
    ui.filters = h("div", { class: "st-filters" });
    ui.banner = h("div", { class: "st-banner" });
    ui.list = h("div", { class: "st-list" });
    ui.scroll = h("div", { class: "st-scroll", tabindex: "-1" },
      h("div", { class: "st-tools" }, ui.count, h("label", { class: "st-switch st-adv", for: "st-advanced" }, ui.advanced, h("span", { text: "Show advanced" }))),
      ui.filters, ui.banner, ui.list);
    ui.bar = h("div", { class: "st-bar", hidden: true });
    ui.close = h("button", { type: "button", class: "st-btn", id: "st-close", text: "Close" });
    ui.search.addEventListener("input", () => { S.view.query = ui.search.value; renderAll(); });
    ui.advanced.addEventListener("change", () => { store.ui.advanced = ui.advanced.checked; saveStore(); renderAll(); });
    ui.close.addEventListener("click", close);
    ui.tabs.addEventListener("keydown", (ev) => {
      if (!["ArrowRight", "ArrowLeft", "Home", "End"].includes(ev.key)) return;
      const tabs = [...ui.tabs.querySelectorAll("[role=tab]")];
      const i = tabs.indexOf(document.activeElement);
      if (i < 0) return;
      const to = ev.key === "Home" ? 0 : ev.key === "End" ? tabs.length - 1 : (i + (ev.key === "ArrowRight" ? 1 : tabs.length - 1)) % tabs.length;
      ev.preventDefault();
      selectTab(tabs[to].dataset.tab);
    });
    root.replaceChildren(
      h("div", { class: "st-top" },
        h("div", { class: "st-titlerow" }, h("h2", { id: "st-title", text: "Settings" }), ui.close),
        h("div", { class: "st-searchrow" },
          h("label", { class: "st-searchlabel", for: "st-search", text: "Search settings" }), ui.search),
        ui.tabs),
      ui.scroll, ui.bar);
    return true;
  }

  async function open(key) {
    if (!ensureRoot()) return;
    lastFocus = document.activeElement;
    backdrop.hidden = false;
    document.body.style.overflow = "hidden";
    renderAll();
    ui.search.focus({ preventScroll: true });
    await S.ready;
    await loadSrv();
    if (S.data && S.srv && S.srv.data_hash && S.srv.data_hash !== S.pageHash) {
      try { const d = await fetchData("reload"); setData(d.json, d.hash); } catch { /* keep the list we have */ }
    }
    if (S.built) refreshAll();
    renderAll();
    if (key) jumpTo(key);
  }
  function close() {
    if (!backdrop || backdrop.hidden) return;
    backdrop.hidden = true;
    document.body.style.overflow = "";
    window.dispatchEvent(new Event("baro:settings-closed"));
    if (lastFocus && lastFocus.focus) lastFocus.focus();
  }
  document.addEventListener("keydown", (ev) => {
    if (!backdrop || backdrop.hidden) return;
    if (ev.key === "Escape") { ev.preventDefault(); close(); return; }
    if (ev.key !== "Tab") return;
    const sheet = backdrop.querySelector(".sheet");
    const f = [...sheet.querySelectorAll("button, input, select, textarea")].filter((n) => !n.disabled && !n.closest("[hidden]") && n.offsetParent !== null && n.tabIndex >= 0);
    if (!f.length) return;
    const first = f[0], last = f[f.length - 1];
    if (ev.shiftKey && (document.activeElement === first || !sheet.contains(document.activeElement))) { ev.preventDefault(); last.focus(); }
    else if (!ev.shiftKey && document.activeElement === last) { ev.preventDefault(); first.focus(); }
  });

  // ---- self check: counts what the page really draws -------------------------------------------------------------
  function selfCheck() {
    if (!S.data) return { error: "settings data not loaded", loadError: S.loadError };
    if (!ensureRoot()) return { error: "no #settings-root in the page" };
    ensureBuilt();
    const keep = { tab: S.view.tab, query: S.view.query, status: S.view.status, section: S.view.section, adv: store.ui.advanced };
    store.ui.advanced = true; S.view.status = new Set(STATUSES); S.view.section = ""; S.view.query = "";
    const drawn = new Set();
    for (const t of S.data.tabs) if (t.groups.length) { S.view.tab = t.id; renderAll(); ui.list.querySelectorAll(".st-row[data-key]").forEach((n) => drawn.add(n.dataset.key)); }
    const withControl = [...drawn].filter((k) => { const r = S.rows.get(k); return r && r.el.querySelector("input, select, textarea") && r.el.querySelector(".st-sum").textContent; });
    S.view.tab = "launch"; renderAll();
    const argsDrawn = ui.list.querySelectorAll(".st-row[data-key]").length;
    const flagsDrawn = ui.list.querySelectorAll(".st-flag").length;
    S.view.tab = "capabilities"; renderAll();
    const capsDrawn = ui.list.querySelectorAll(".st-cap").length;
    store.ui.advanced = keep.adv; S.view.status = keep.status; S.view.section = keep.section; S.view.query = keep.query; S.view.tab = keep.tab;
    renderAll();
    return {
      settings: { rendered: withControl.length, expected: S.data.settings.length, reachable_by_key_search: S.data.settings.filter((e) => matches(e, e.key)).length },
      serve_args: { rendered: argsDrawn, expected: (S.data.serve_args || []).length },
      flags: { rendered: flagsDrawn, expected: (S.data.flags || []).length },
      capabilities: { rendered: capsDrawn, expected: (S.data.capabilities || []).length },
      missing: S.data.settings.filter((e) => !withControl.includes(e.key)).map((e) => e.key),
      data_hash: { page: S.pageHash, server: S.srv ? S.srv.data_hash || null : null },
      server: S.srvState,
    };
  }

  S.ready = init();
  window.BaroSettings = { open, close, requestBody, selfCheck, device, firstInvalid, jumpTo };
})();
