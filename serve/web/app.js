"use strict";

const LS_CONV = "baro.conversation";

function loadJSON(key, fallback) {
  try {
    const raw = localStorage.getItem(key);
    return raw ? JSON.parse(raw) : fallback;
  } catch {
    return fallback;
  }
}

function saveJSON(key, value) {
  try {
    localStorage.setItem(key, JSON.stringify(value));
  } catch {
    /* private mode / quota */
  }
}

// serverUrl and systemPrompt are browser state; every request field and server setting lives in settings.js
let settings = BaroSettings.device();
let conversation = loadJSON(LS_CONV, []);
let pendingAbort = null;
let pendingResponseId = null;

const messagesEl = document.getElementById("messages");
const emptyHint = document.getElementById("empty-hint");
const composer = document.getElementById("composer");
const promptEl = document.getElementById("message-input");
const sendBtn = document.getElementById("send-button");
const micBtn = document.getElementById("mic");
const settingsBtn = document.getElementById("settings-btn");
const newChatBtn = document.getElementById("new-chat-btn");
const settingsBackdrop = document.getElementById("settings-backdrop");

const modelSelect = document.getElementById("model-select");
const modelLoadBtn = document.getElementById("model-load-btn");
const modelStopBtn = document.getElementById("model-stop-btn");
const statusPill = document.getElementById("status-pill");
const telemetryBadge = document.getElementById("telemetry-badge");

/* Lightweight Markdown & Thinking Parser */
function parseMarkdown(text) {
  if (!text) return "";
  
  // 1. Separate <think> reasoning blocks if present
  let thinkHtml = "";
  let mainText = text;
  
  const thinkMatch = text.match(/<think>([\s\S]*?)(?:<\/think>|$)/i);
  if (thinkMatch) {
    const thinkContent = escapeHtml(thinkMatch[1].trim());
    const isComplete = text.includes("</think>");
    const openAttr = isComplete ? "" : " open";
    thinkHtml = `<details class="reasoning-box"${openAttr}><summary>Thinking Process</summary><div class="reasoning-content">${thinkContent}</div></details>`;
    mainText = text.replace(/<think>[\s\S]*?(?:<\/think>|$)/i, "").trim();
  }
  
  // 2. Code blocks ```lang ... ```
  let html = escapeHtml(mainText);
  html = html.replace(/```(\w*)\n([\s\S]*?)```/g, (match, lang, code) => {
    return `<pre><button class="copy-btn" onclick="copyCode(this)">Copy</button><code>${code}</code></pre>`;
  });
  
  // 3. Inline code `code`
  html = html.replace(/`([^`]+)`/g, '<code>$1</code>');
  
  // 4. Bold **text**
  html = html.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  
  // 5. Line breaks
  html = html.replace(/\n/g, '<br>');
  
  return thinkHtml + html;
}

function escapeHtml(str) {
  return str
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#039;");
}

window.copyCode = function(btn) {
  const code = btn.nextElementSibling ? btn.nextElementSibling.innerText : "";
  if (!code) return;
  navigator.clipboard.writeText(code).then(() => {
    const orig = btn.innerText;
    btn.innerText = "Copied!";
    setTimeout(() => { btn.innerText = orig; }, 1500);
  });
};

function renderMessages() {
  messagesEl.querySelectorAll(".msg").forEach((n) => n.remove());
  emptyHint.hidden = conversation.length > 0;
  for (const m of conversation) {
    messagesEl.appendChild(bubbleFor(m.role, m.content));
  }
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

function bubbleFor(role, text) {
  const el = document.createElement("div");
  el.className = `msg ${role}`;
  if (role === "assistant") {
    el.dataset.role = "assistant-message";
    el.innerHTML = parseMarkdown(text);
  } else {
    el.textContent = text;
  }
  return el;
}

function scrollToEnd() {
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

function setBusy(busy) {
  sendBtn.disabled = false;
  sendBtn.classList.toggle("stop", busy);
  sendBtn.textContent = busy ? "■" : "➤";
  promptEl.disabled = busy;
}

/* Model Management & Status Polling */
async function fetchModels() {
  try {
    const r = await fetch(new URL("/api/models", settings.serverUrl));
    if (!r.ok) {
      // a plain baro-serve has no model launcher: it serves one pack, named by /health
      const h = await fetch(new URL("/health", settings.serverUrl));
      const hj = h.ok ? await h.json() : null;
      modelSelect.innerHTML = hj ? `<option value="">${String(hj.pack || "served model").split("/").pop()} (baro-serve)</option>`
                                 : `<option value="">Model service unavailable</option>`;
      modelLoadBtn.hidden = Boolean(hj);
      return;
    }
    const models = await r.json();
    modelSelect.innerHTML = "";
    if (models.length === 0) {
      modelSelect.innerHTML = `<option value="">No models found</option>`;
      return;
    }
    for (const m of models) {
      const opt = document.createElement("option");
      opt.value = m.path;
      opt.textContent = `${m.name} (${m.size_gb} GB)`;
      modelSelect.appendChild(opt);
    }
  } catch {
    modelSelect.innerHTML = `<option value="">Model service unavailable</option>`;
  }
}

async function checkStatus() {
  try {
    const r = await fetch(new URL("/api/status", settings.serverUrl));
    if (!r.ok) {
      const h = await fetch(new URL("/health", settings.serverUrl));
      const hj = h.ok ? await h.json() : null;
      if (!hj || hj.status !== "ok") throw new Error("Offline");
      statusPill.className = "status-pill ready";
      statusPill.title = `baro-serve: ${hj.pack || "?"}, engine ${hj.engine_state || "?"}, tmax ${(hj.limits || {}).tmax || "?"}`;
      modelStopBtn.hidden = true;
      return;
    }
    const st = await r.json();
    if (st.status === "running") {
      statusPill.className = "status-pill ready";
      statusPill.title = `Loaded: ${st.model} (PID ${st.pid})`;
      modelStopBtn.hidden = false;
    } else {
      statusPill.className = "status-pill offline";
      statusPill.title = "Offline / No Model Loaded";
      modelStopBtn.hidden = true;
    }
  } catch {
    statusPill.className = "status-pill offline";
    statusPill.title = "Backend Service Offline";
    modelStopBtn.hidden = true;
  }
}

modelLoadBtn.addEventListener("click", async () => {
  const selectedModel = modelSelect.value;
  if (!selectedModel) return;

  statusPill.className = "status-pill loading";
  statusPill.title = "Loading model...";
  modelLoadBtn.disabled = true;

  try {
    const r = await fetch(new URL("/api/load", settings.serverUrl), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: selectedModel })
    });
    const res = await r.json();
    if (!r.ok) throw new Error(res.error || "Failed to load model");
    
    // Poll until backend service port responds
    let retries = 0;
    while (retries < 60) {
      await new Promise((res) => setTimeout(res, 1000));
      try {
        const sr = await fetch(new URL("/api/status", settings.serverUrl));
        const st = await sr.json();
        if (st.status === "running") break;
      } catch {}
      retries++;
    }
  } catch (err) {
    alert(`Load Error: ${err.message}`);
  } finally {
    modelLoadBtn.disabled = false;
    checkStatus();
  }
});

modelStopBtn.addEventListener("click", async () => {
  try {
    await fetch(new URL("/api/stop", settings.serverUrl), { method: "POST" });
  } catch {}
  checkStatus();
});

function buildMessages(userText) {
  const msgs = [];
  if (settings.systemPrompt) msgs.push({ role: "system", content: settings.systemPrompt });
  for (const m of conversation) msgs.push({ role: m.role, content: m.content });  // sendMessage already pushed userText
  return msgs;
}

async function sendMessage(userText) {
  conversation.push({ role: "user", content: userText });
  saveJSON(LS_CONV, conversation);
  renderMessages();

  const assistantBubble = bubbleFor("assistant", "");
  emptyHint.hidden = true;
  messagesEl.appendChild(assistantBubble);
  scrollToEnd();

  const controller = new AbortController();
  pendingAbort = controller;
  pendingResponseId = null;
  setBusy(true);

  let text = "";
  let thought = "";
  let tokenCount = 0;
  let startTime = performance.now();
  let ttft = 0;

  telemetryBadge.textContent = "0 tok/s | TTFT: --";

  const fuseModel = activeFuseModel();
  let fuseDom = null;
  const outEl = () => (fuseDom ? fuseDom.speaker : assistantBubble);
  let timings = null;
  let usage = null;

  try {
    const reqBody = fuseModel ? fuseBody(userText, fuseModel) : {
        messages: buildMessages(userText),
        stream: true,
        ...BaroSettings.requestBody(),
        ...(window.baroAgent ? window.baroAgent.requestFields() : {}),
      };
    // Lab panels (serve/web/feat/) listen here and may add fields to the request before it is sent.
    document.dispatchEvent(new CustomEvent("baro:request", { detail: { body: reqBody } }));
    const resp = await fetch(new URL("/v1/chat/completions", settings.serverUrl), {
      method: "POST",
      headers: { "content-type": "application/json" },
      signal: controller.signal,
      body: JSON.stringify(reqBody),
    });

    if (!resp.ok || !resp.body) {
      const detail = await resp.text();
      throw new Error(`HTTP ${resp.status}: ${detail.slice(0, 300)}`);
    }

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";

    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;

      if (tokenCount === 0) {
        ttft = Math.round(performance.now() - startTime);
      }

      buf += decoder.decode(value, { stream: true });
      const events = buf.split("\n\n");
      buf = events.pop() ?? "";

      for (const evt of events) {
        const line = evt.split("\n").find((l) => l.startsWith("data:"));
        if (!line) continue;
        const payload = line.slice(5).trim();
        if (payload === "[DONE]") continue;

        let obj;
        try {
          obj = JSON.parse(payload);
        } catch {
          continue;
        }

        if (obj.id) pendingResponseId = obj.id;
        if (obj.agent && window.baroAgent) window.baroAgent.onChunk(obj);
        if (obj.fuse && typeof obj.fuse === "object") {
          const isMember = typeof obj.fuse.member === "string" && obj.fuse.phase;
          if (isMember || obj.fuse.preset !== undefined) {
            fuseDom = fuseDom || fuseMakeDom(assistantBubble);
            if (isMember) fuseDom.member(obj.fuse); else fuseDom.meta(obj.fuse);
          }
        }
        if (obj.timings) timings = obj.timings;
        if (obj.usage) usage = obj.usage;
        document.dispatchEvent(new CustomEvent("baro:chunk", { detail: { obj, bubble: assistantBubble } }));
        const delta = obj.choices && obj.choices[0] && obj.choices[0].delta;
        // the <think> steps arrive as reasoning_content; show them dimmed above the answer, not as an empty bubble
        const dt = delta && typeof delta.reasoning_content === "string" ? delta.reasoning_content : "";
        const dc = delta && typeof delta.content === "string" ? delta.content : "";
        if (dt || dc) {
          thought += dt;
          text += dc;
          tokenCount++;

          const elapsedSec = (performance.now() - startTime) / 1000;
          const tokSec = (tokenCount / Math.max(elapsedSec, 0.001)).toFixed(1);
          telemetryBadge.textContent = `${tokSec} tok/s | TTFT: ${ttft}ms`;

          outEl().innerHTML = (thought ? `<div class="think">${parseMarkdown(thought)}</div>` : "") + parseMarkdown(text);
          scrollToEnd();
        }
      }
    }
  } catch (err) {
    if (err.name !== "AbortError") {
      outEl().innerHTML = parseMarkdown(text || `*(error: ${err.message})*`);
    }
  } finally {
    pendingAbort = null;
    setBusy(false);
  }

  document.dispatchEvent(new CustomEvent("baro:done", { detail: { bubble: assistantBubble, text, timings, usage } }));
  conversation.push({ role: "assistant", content: text });
  saveJSON(LS_CONV, conversation);
}

// The one handle the Lab panels get on the app (serve/web/feat/boot.js).
window.baroApp = { get settings() { return settings; }, send: sendMessage };

async function stopGeneration() {
  if (!pendingAbort) return;
  pendingAbort.abort();
  if (pendingResponseId) {
    try {
      await fetch(new URL("/v1/cancel", settings.serverUrl), {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ id: pendingResponseId }),
      });
    } catch {
      /* best effort */
    }
  }
}

composer.addEventListener("submit", (e) => {
  e.preventDefault();
  if (pendingAbort) {
    stopGeneration();
    return;
  }
  const text = promptEl.value.trim();
  if (!text) return;
  const bad = BaroSettings.firstInvalid();
  if (bad) { BaroSettings.open(bad); return; }
  promptEl.value = "";
  autoGrow();
  sendMessage(text);
});

promptEl.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    composer.requestSubmit();
  }
});

function autoGrow() {
  promptEl.style.height = "auto";
  promptEl.style.height = `${Math.min(promptEl.scrollHeight, 140)}px`;
}
promptEl.addEventListener("input", autoGrow);

newChatBtn.addEventListener("click", () => {
  if (pendingAbort) stopGeneration();
  conversation = [];
  saveJSON(LS_CONV, conversation);
  renderMessages();
  telemetryBadge.textContent = "0 tok/s";
});

settingsBtn.addEventListener("click", () => BaroSettings.open());
settingsBackdrop.addEventListener("click", (e) => {
  if (e.target === settingsBackdrop) BaroSettings.close();
});
window.addEventListener("baro:settings-closed", () => {
  settings = BaroSettings.device();
  fetchModels();
  checkStatus();
  if (fuse.use || fuse.enabled !== null) fuseRefresh();
});
window.addEventListener("baro:clear-conversation", () => {
  conversation = [];
  saveJSON(LS_CONV, conversation);
  renderMessages();
  telemetryBadge.textContent = "0 tok/s";
});

// Voice input (P3a): PCM WAV -> POST /v1/audio/transcriptions.
// Hidden outside a secure context, since getUserMedia requires one.
if (window.isSecureContext && navigator.mediaDevices && (window.AudioContext || window.webkitAudioContext)) {
  micBtn.hidden = false;
  let recording = null;

  function wavBlob(samples, rate) {
    const b = new ArrayBuffer(44 + samples.length * 2);
    const v = new DataView(b);
    const text = (at, s) => [...s].forEach((c, i) => v.setUint8(at + i, c.charCodeAt(0)));
    text(0, "RIFF"); v.setUint32(4, 36 + samples.length * 2, true); text(8, "WAVE");
    text(12, "fmt "); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
    v.setUint32(24, rate, true); v.setUint32(28, rate * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
    text(36, "data"); v.setUint32(40, samples.length * 2, true);
    samples.forEach((x, i) => v.setInt16(44 + i * 2, Math.max(-1, Math.min(1, x)) * 0x7fff, true));
    return new Blob([b], { type: "audio/wav" });
  }

  micBtn.addEventListener("click", async () => {
    if (recording) {
      recording.stop();
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const Context = window.AudioContext || window.webkitAudioContext;
      const context = new Context();
      const source = context.createMediaStreamSource(stream);
      const processor = context.createScriptProcessor(4096, 1, 1);
      const sink = context.createGain();
      const chunks = [];
      sink.gain.value = 0;
      processor.onaudioprocess = (e) => chunks.push(new Float32Array(e.inputBuffer.getChannelData(0)));
      source.connect(processor); processor.connect(sink); sink.connect(context.destination);
      recording = { stop() {
        const rate = context.sampleRate;
        source.disconnect(); processor.disconnect(); sink.disconnect(); stream.getTracks().forEach((t) => t.stop());
        context.close(); recording = null; micBtn.classList.remove("recording");
        const samples = new Float32Array(chunks.reduce((n, x) => n + x.length, 0));
        chunks.reduce((at, x) => (samples.set(x, at), at + x.length), 0);
        const form = new FormData();
        form.append("file", wavBlob(samples, rate), "voice.wav");
        form.append("response_format", "text");
        void (async () => { try {
          const r = await fetch(new URL("/v1/audio/transcriptions", settings.serverUrl), {
            method: "POST",
            body: form,
          });
          const text = await r.text();
          if (r.ok && text) {
            promptEl.value = (promptEl.value ? `${promptEl.value} ` : "") + text.trim();
            promptEl.dispatchEvent(new Event("input"));
            promptEl.focus();
          }
        } catch {
          /* transcription unavailable; the typed path still works */
        }})();
      }};
      micBtn.classList.add("recording");
    } catch {
      /* mic permission denied or unavailable */
    }
  });
}

/* Fuse: docs/design/xfuse.md 2.2, 3.3, 3.5. Members, presets, load/unload, chat with model "fuse:<name>". */
const LS_FUSE = "baro.fuse.v1";
const FUSE_NAME_RE = /^[a-z0-9][a-z0-9-]{0,31}$/;
const FUSE_UNAVAILABLE = "unavailable: engine or pack not found";
const FUSE_ARMS = [["speaker_alone", "alone"], ["text", "text"], ["latent", "latent"], ["latent_shuffled", "shuffled"], ["latent_nocontent", "no-content"], ["latent_random", "random"]];
const fuse = {
  enabled: null, members: [], presets: [], loaded: null,
  use: (loadJSON(LS_FUSE, {}) || {}).use || null,
  ed: null, showBridge: false, timer: null, lastFocus: null,
};
const $f = (id) => field(`fuse-${id}`);

function h(tag, props, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v === false || v == null) continue;
    if (k === "class") el.className = v;
    else if (k === "text") el.textContent = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat()) if (kid != null && kid !== false) el.append(kid);
  return el;
}

const fuseMember = (id) => fuse.members.find((m) => m.id === id);
const fuseMemberName = (id) => (fuseMember(id) || {}).name || id;

function activeFuseModel() {
  if (fuse.enabled !== true || !fuse.use) return null;
  return fuse.presets.some((p) => p.name === fuse.use) ? `fuse:${fuse.use}` : null;
}

function fuseBody(userText, model) {
  return {
    model,
    messages: buildMessages(userText),
    stream: true,
    temperature: settings.temperature,
    max_tokens: Number(settings.maxTokens) || 16000,
    top_p: Number(settings.topP), top_k: Number(settings.topK), min_p: Number(settings.minP),
    ...(settings.seed === null || settings.seed === "" ? {} : { seed: Number(settings.seed) }),
    ...(settings.stopSequences ? { stop: settings.stopSequences.split(",").map((s) => s.trim()).filter(Boolean) } : {}),
  };
}

function fuseMakeDom(bubble) {
  const keep = bubble.innerHTML;
  bubble.innerHTML = "";
  const membersEl = h("div", { class: "fuse-members-live" });
  const speaker = h("div", { class: "fuse-speaker" });
  speaker.innerHTML = keep;
  bubble.append(membersEl, speaker);
  const blocks = new Map();
  const PHASE = { start: "starting", think: "thinking", answer: "answering", bridge: "bridge", done: "done" };
  const v = (x) => (x === undefined || x === null ? "?" : x);
  return {
    speaker,
    member(f) {
      let b = blocks.get(f.member);
      if (!b) {
        const phase = h("span", { class: "fm-phase" });
        const think = h("div", { class: "fm-think" });
        const answer = h("div", { class: "fm-answer" });
        membersEl.append(h("details", { class: "fuse-member-block", "data-member": f.member },
          h("summary", {}, h("span", { class: "fm-name", text: fuseMemberName(f.member) }), phase),
          h("div", { class: "fm-body" }, think, answer)));
        b = { phase, think, answer };
        blocks.set(f.member, b);
      }
      b.phase.textContent = PHASE[f.phase] || String(f.phase);
      if (typeof f.delta === "string" && f.delta) {
        if (f.phase === "think") b.think.textContent += f.delta;
        else if (f.phase === "answer") b.answer.textContent += f.delta;
      }
      scrollToEnd();
    },
    meta(f) {
      const line = h("div", { class: "fuse-meta", "data-role": "fuse-meta" });
      const items = [`fuse:${f.preset}`, `arm ${v(f.arm)}`, h("span", { class: `pill ${f.badge === "measured" ? "measured" : "unmeasured"}`, text: v(f.badge) })];
      const eng = (e, tag) => `${e.id}${tag} tmax ${v(e.tmax)} kv ${v(e.kv)} vram ${v(e.vram_mb)} MB`;
      for (const m of f.members || []) {
        items.push(eng(m, ""));
        if (m.bridge || m.soft_rows !== undefined) items.push(`bridge ${m.bridge ? String(m.bridge).split("/").pop() : "?"} soft rows ${v(m.soft_rows)}`);
      }
      if (f.speaker) items.push(eng(f.speaker, " (speaker)"));
      items.forEach((it, i) => { if (i) line.append(" | "); line.append(it); });
      bubble.append(line);
      scrollToEnd();
    },
  };
}

async function fuseCall(method, path, body) {
  try {
    const r = await fetch(new URL(path, settings.serverUrl), {
      method,
      ...(body === undefined ? {} : { headers: { "content-type": "application/json" }, body: JSON.stringify(body) }),
    });
    let data = null;
    try { data = await r.json(); } catch { /* not JSON */ }
    const e = (data && data.error) || null;
    // the machine word is error.code in spec 3.3 but error.type on the built server (code is the HTTP number there)
    const word = e ? (typeof e.code === "string" ? e.code : e.type || "") : "";
    const extra = e ? Object.entries(e).filter(([k]) => !["message", "type", "code", "key"].includes(k)) : [];
    return { ok: r.ok, status: r.status, data, code: word, key: (e && e.key) || "", message: (e && e.message) || (r.ok ? "" : `HTTP ${r.status}`), extra };
  } catch (err) {
    return { ok: false, status: 0, data: null, code: "network", key: "", message: `server unreachable: ${err.message}`, extra: [] };
  }
}

function updateFuseBtn() {
  const model = activeFuseModel();
  $f("btn").classList.toggle("active", Boolean(model));
  $f("btn").title = model ? `Chat uses ${model}` : "Fuse models";
}

function fuseSetState(text, kind) {
  const el = $f("state");
  el.textContent = text;
  el.className = kind === "err" ? "fuse-note ferr" : kind === "ok" ? "fuse-note fuse-ok" : "fuse-note";
}

async function fuseRefresh() {
  const [m, p] = await Promise.all([fuseCall("GET", "/v1/fuse/members"), fuseCall("GET", "/v1/fuse/presets")]);
  if (m.status === 404 || p.status === 404) {
    fuse.enabled = false; fuse.members = []; fuse.presets = []; fuse.loaded = null;
  } else if (!m.ok || !p.ok) {
    fuse.enabled = null;
    updateFuseBtn();
    return (m.ok ? p : m).message;
  } else {
    fuse.enabled = true;
    fuse.members = m.data.data || [];
    fuse.presets = p.data.data || [];
    fuse.loaded = p.data.loaded || null;
  }
  updateFuseBtn();
  return "";
}

function fuseSaveUse() { saveJSON(LS_FUSE, { use: fuse.use }); }

function renderFuse() {
  const on = fuse.enabled === true;
  $f("off").hidden = fuse.enabled !== false;
  $f("body").hidden = !on;
  if (!on) return;
  const free = fuse.members.filter((m) => m.available).length;
  fuseSetState(`Fusion is on: ${fuse.presets.length} preset${fuse.presets.length === 1 ? "" : "s"}, ${free} of ${fuse.members.length} members available.`);
  renderPresets();
  renderEditor();
  renderLoadButtons();
}

function renderLoadButtons() {
  const preset = fuse.presets.find((p) => p.name === fuse.use);
  $f("load").disabled = !preset;
  $f("load").textContent = preset ? `Load ${preset.name}` : "Load";
  const note = $f("use-line");
  if (!fuse.use) note.textContent = "Chat uses the normal model. Press Use on a preset to chat with it; Load starts its engines.";
  else if (!preset) note.textContent = `The selected preset ${fuse.use} is not on this server; chat uses the normal model.`;
  else note.textContent = `Chat uses fuse:${fuse.use}. Press Using again to go back to the normal model.`;
}

function presetCounts(p) {
  const ms = p.measured;
  if (!ms) return null;
  const c = ms.correct || {};
  return `verdict ${ms.verdict} | n ${ms.n} | ` + FUSE_ARMS.map(([k, label]) => `${label} ${c[k] === undefined ? "?" : c[k]}`).join(" | ");
}

function renderPresets() {
  const ul = $f("presets");
  ul.textContent = "";
  if (!fuse.presets.length) ul.append(h("li", { class: "fuse-empty", text: "No presets yet. Build one below." }));
  for (const p of fuse.presets) {
    const using = p.name === fuse.use;
    const measured = p.badge === "measured" && p.measured;
    const roster = (p.members || []).map((m) => `${fuseMemberName(m.id)} (w ${m.weight})`).join(", ");
    const counts = presetCounts(p);
    const delBtn = p.source === "user" ? h("button", { type: "button", class: "danger", "data-act": "delete", "aria-label": `Delete ${p.name}`, text: "Delete" }) : null;
    ul.append(h("li", { class: `fuse-preset${using ? " using" : ""}`, "data-name": p.name },
      h("div", { class: "fuse-preset-main" },
        h("div", { class: "fuse-preset-title" },
          h("strong", { text: p.name }),
          h("span", { class: "pill", text: p.source }),
          h("span", { class: "pill", text: p.channel }),
          h("span", { class: `pill ${measured ? "measured" : "unmeasured"}`, text: measured ? `measured | ${p.measured.verdict}` : "unmeasured" }),
          p.name === fuse.loaded ? h("span", { class: "pill loaded", text: "loaded" }) : null,
          using ? h("span", { class: "pill using", text: "in use" }) : null),
        p.description ? h("p", { text: p.description }) : null,
        h("p", { text: `${fuseMemberName(p.speaker)} speaks; ${roster || "no members"}` }),
        counts ? h("p", { class: "counts", text: counts }) : null),
      h("div", { class: "fuse-preset-actions" },
        h("button", { type: "button", "data-act": "use", "aria-pressed": using ? "true" : "false", "aria-label": `Use ${p.name}`, text: using ? "Using" : "Use" }),
        h("button", { type: "button", "data-act": "edit", "aria-label": `${p.source === "shipped" ? "View" : "Edit"} ${p.name}`, text: p.source === "shipped" ? "View" : "Edit" }),
        h("button", { type: "button", "data-act": "dup", "aria-label": `Duplicate ${p.name}`, text: "Duplicate" }),
        delBtn)));
  }
}

$f("presets").addEventListener("click", async (e) => {
  const btn = e.target.closest("button[data-act]");
  if (!btn) return;
  const name = btn.closest("li").dataset.name;
  const p = fuse.presets.find((x) => x.name === name);
  if (!p) return;
  const act = btn.dataset.act;
  if (act === "use") {
    fuse.use = fuse.use === name ? null : name;
    fuseSaveUse(); updateFuseBtn(); renderPresets(); renderLoadButtons();
    const again = $f("presets").querySelector(`li[data-name="${name}"] button[data-act="use"]`);
    if (again) again.focus();
  } else if (act === "edit") {
    edSet(edFromPreset(p));
    $f("name").focus();
  } else if (act === "dup") {
    edSet(edCopy(edFromPreset(p)));
    $f("name").focus();
  } else if (act === "delete") {
    if (!btn.classList.contains("confirm")) {
      btn.classList.add("confirm"); btn.textContent = "Confirm delete";
      setTimeout(() => { btn.classList.remove("confirm"); btn.textContent = "Delete"; }, 4000);
      return;
    }
    btn.disabled = true;
    const r = await fuseCall("DELETE", `/v1/fuse/presets/${encodeURIComponent(name)}`);
    if (!r.ok) {
      fuseSetState(`Delete ${name} failed: ${r.message}`, "err");
      btn.disabled = false;
      return;
    }
    if (fuse.use === name) { fuse.use = null; fuseSaveUse(); }
    if (fuse.ed && fuse.ed.name === name && fuse.ed.src === "user") edSet(edBlank());
    await fuseRefresh();
    renderFuse();
    fuseSetState(`Deleted ${name}.`, "ok");
  }
});

/* engines: load, unload, status */
function renderStatus(st) {
  const box = $f("status");
  box.textContent = "";
  if (!st) { box.append(h("p", { class: "fuse-note", text: "Status unavailable." })); return; }
  if (fuse.loaded !== (st.loaded || null)) { fuse.loaded = st.loaded || null; renderPresets(); }
  box.append(h("p", { class: "fuse-note", text: st.loaded ? `Loaded preset: ${st.loaded}` : "No preset loaded." }));
  if ((st.engines || []).length) {
    const row = (cells, tag) => h("tr", {}, cells.map((c) => h(tag, { text: String(c) })));
    box.append(h("div", { class: "tablewrap" }, h("table", {},
      h("thead", {}, row(["member", "role", "state", "tmax", "kv", "vram MB", "gtt MB"], "th")),
      h("tbody", {}, st.engines.map((e) => row([e.member, e.role, e.state, e.tmax ?? "?", e.kv ?? "?", e.vram_mb ?? "?", e.gtt_mb ?? "?"], "td"))))));
  }
  const vr = st.vram;
  if (vr && vr.total_mb) {
    const pct = Math.min(100, Math.round((100 * vr.used_mb) / vr.total_mb));
    box.append(h("p", { class: "fuse-note", text: `Card VRAM: ${vr.used_mb} of ${vr.total_mb} MB used (${pct}%), GTT ${vr.gtt_used_mb ?? "?"} MB` }),
      h("div", { class: "fuse-bar", role: "img", "aria-label": `VRAM ${pct} percent used` }, h("span", { style: `width:${pct}%` })));
  }
}

async function fuseStatus() {
  const r = await fuseCall("GET", "/v1/fuse/status");
  renderStatus(r.ok ? r.data : null);
}

async function fuseLoadAction(kind) {
  const loadBtn = $f("load"), unloadBtn = $f("unload");
  $f("load-err").textContent = "";
  loadBtn.disabled = unloadBtn.disabled = true;
  $f("status").setAttribute("aria-busy", "true");
  fuseSetState(kind === "load" ? `Loading ${fuse.use}: the engines are starting, this can take a while.` : "Unloading the engines.");
  const r = kind === "load" ? await fuseCall("POST", "/v1/fuse/load", { preset: fuse.use }) : await fuseCall("POST", "/v1/fuse/unload");
  $f("status").removeAttribute("aria-busy");
  unloadBtn.disabled = false;
  if (r.ok) {
    renderStatus(r.data);
    fuseSetState(kind === "load" ? `Loaded ${fuse.use}.` : "Unloaded.", "ok");
  } else {
    const more = r.extra.map(([k, v]) => `${k} ${typeof v === "object" ? JSON.stringify(v) : v}`).join(", ");
    $f("load-err").textContent = `${r.code ? `[${r.code}] ` : ""}${r.message}${more ? ` (${more})` : ""}`;
    fuseSetState(`${kind === "load" ? "Load" : "Unload"} failed.`, "err");
    fuseStatus();
  }
  renderLoadButtons();
}
$f("load").addEventListener("click", () => fuseLoadAction("load"));
$f("unload").addEventListener("click", () => fuseLoadAction("unload"));

/* editor */
function edBlank() {
  const first = fuse.members.find((m) => m.available && m.soft_pad_id >= 0) || fuse.members.find((m) => m.available) || fuse.members[0];
  return { src: "new", readonly: false, name: "", description: "", speaker: first ? first.id : "", channel: "text", share: "all", max_member_tokens: 16000, max_soft_rows: 2048, prefix_wrap: "bare", members: [] };
}

function edFromPreset(p) {
  return {
    src: p.source, readonly: p.source === "shipped", name: p.name, description: p.description || "", speaker: p.speaker, channel: p.channel,
    share: p.share || "all", max_member_tokens: p.max_member_tokens || 16000, max_soft_rows: p.max_soft_rows || 2048, prefix_wrap: p.prefix_wrap || "bare",
    members: (p.members || []).map((m) => ({ id: m.id, weight: m.weight, resident: m.resident !== false, system: m.system || "", hidden_layer: m.hidden_layer == null ? "" : String(m.hidden_layer), bridge: m.bridge || "" })),
  };
}

function edCopy(ed) {
  const base = (ed.name || "preset").slice(0, 26).replace(/-+$/, "") || "preset";
  const taken = new Set(fuse.presets.map((p) => p.name));
  let name = `${base}-copy`;
  for (let i = 2; taken.has(name); i++) name = `${base}-copy-${i}`.slice(0, 32);
  return { ...ed, members: ed.members.map((m) => ({ ...m })), src: "new", readonly: false, name };
}

function edSet(ed) {
  fuse.ed = ed;
  fuse.showBridge = false;
  edClearErrors();
  $f("form-ok").textContent = "";
  renderEditor();
}

function edChannelReason() {
  const ed = fuse.ed;
  const sp = fuseMember(ed.speaker);
  if (!sp) return { text: "Pick a speaker first." };
  if (sp.soft_pad_id < 0) return { text: `Speaker ${sp.name} has no soft-prefix pad token (soft_pad_id -1), so it cannot read latent rows.` };
  if (!ed.members.length) return { text: "Add a member first." };
  const missing = ed.members.filter((m) => Number(m.weight) > 0 && !String(m.bridge).trim());
  if (missing.length) return { text: `No bridge file for ${missing.map((m) => fuseMemberName(m.id)).join(", ")}.`, bridge: true };
  return null;
}

function renderEditor() {
  const ed = fuse.ed || (fuse.ed = edBlank());
  $f("editor-title").textContent = ed.src === "new" ? "New preset" : ed.readonly ? `Preset ${ed.name} (shipped, read-only)` : `Edit preset ${ed.name}`;
  $f("name").value = ed.name; $f("name").disabled = ed.readonly;
  $f("desc").value = ed.description; $f("desc").disabled = ed.readonly;
  const sel = $f("speaker");
  sel.textContent = "";
  for (const m of fuse.members) {
    const isMember = ed.members.some((x) => x.id === m.id);
    const why = !m.available ? FUSE_UNAVAILABLE : isMember ? "already a member" : "";
    const bad = (!m.available || isMember) && m.id !== ed.speaker;
    sel.append(h("option", { value: m.id, disabled: bad, text: why ? `${m.name} (${why})` : m.name }));
  }
  sel.value = ed.speaker; sel.disabled = ed.readonly;
  renderMembers();
  renderChannel();
  $f("dup").disabled = ed.src === "new";
}

function renderChannel() {
  const ed = fuse.ed;
  const reason = edChannelReason();
  for (const r of document.querySelectorAll('input[name="fuse-channel"]')) {
    const latent = r.value !== "text";
    r.checked = r.value === ed.channel;
    r.disabled = ed.readonly || (latent && Boolean(reason));
    r.parentElement.classList.toggle("disabled", r.disabled && !ed.readonly);
  }
  const note = $f("channel-note");
  note.textContent = "";
  if (reason) {
    note.append(`latent and both are off: ${reason.text} `);
    if (reason.bridge && !ed.readonly && !fuse.showBridge && ed.channel === "text") {
      note.append(h("button", { type: "button", id: "fuse-show-bridge", text: "Set bridge files", onclick: () => { fuse.showBridge = true; renderMembers(); const b = $f("members").querySelector("input[data-field=bridge]"); if (b) b.focus(); } }));
    }
  } else {
    note.append({ text: "Member answers reach the speaker as written notes.", latent: "Member hidden states reach the speaker as bridge rows.", both: "Written notes and bridge rows together." }[ed.channel] || "");
  }
  renderSave(reason);
  renderAdd();
}

function renderSave(reason) {
  const ed = fuse.ed;
  reason = reason === undefined ? edChannelReason() : reason;
  const blocked = ed.readonly || (ed.channel !== "text" && Boolean(reason));
  $f("save").disabled = blocked;
  $f("save-note").textContent = ed.readonly ? "Shipped presets are read-only. Press Duplicate to edit a copy." : blocked ? `Save is off: ${reason.text}` : "";
  const hide = ed.readonly;
  $f("add-sel").disabled = hide; $f("add-btn").disabled = hide;
}

function renderAdd() {
  const ed = fuse.ed;
  const sel = $f("add-sel");
  sel.textContent = "";
  const full = ed.members.length >= 3;
  sel.append(h("option", { value: "", text: full ? "Three members at most" : "Add a member..." }));
  for (const m of fuse.members) {
    if (m.id === ed.speaker || ed.members.some((x) => x.id === m.id)) continue;
    sel.append(h("option", { value: m.id, disabled: !m.available, text: m.available ? m.name : `${m.name} (${FUSE_UNAVAILABLE})` }));
  }
  sel.disabled = ed.readonly || full;
  $f("add-btn").disabled = ed.readonly || full;
}

function renderMembers() {
  const ed = fuse.ed;
  const box = $f("members");
  box.textContent = "";
  if (!ed.members.length) box.append(h("p", { class: "fuse-empty", text: "No members yet. A member thinks first and hands its notes to the speaker." }));
  const latentUi = ed.channel !== "text" || fuse.showBridge;
  for (const m of ed.members) {
    const meta = fuseMember(m.id);
    const id = (k) => `fm-${m.id}-${k}`;
    const dis = ed.readonly;
    box.append(h("div", { class: `fuse-member${meta && meta.available ? "" : " warn"}`, "data-id": m.id },
      h("div", { class: "fuse-member-head" },
        h("strong", { text: meta ? meta.name : m.id }),
        dis ? null : h("button", { type: "button", "data-remove": m.id, "aria-label": `Remove ${meta ? meta.name : m.id}`, text: "Remove" })),
      meta && !meta.available ? h("p", { class: "fuse-warn", text: FUSE_UNAVAILABLE }) : null,
      h("div", { class: "field-grid" },
        h("div", { class: "field" },
          h("label", { for: id("w"), text: "Weight" }),
          h("input", { id: id("w"), type: "number", min: "0", step: "0.1", value: String(m.weight), "data-field": "weight", disabled: dis, title: "Order of the notes: higher weight first. 0 skips the member.", "aria-describedby": id("wh") }),
          h("p", { id: id("wh"), class: "hint", text: "Order of the notes, 0 skips." })),
        h("div", { class: "field" },
          h("label", { class: "check", title: "On: the engine stays loaded. Off: it starts and stops with each request." },
            h("input", { type: "checkbox", "data-field": "resident", checked: m.resident, disabled: dis }), "Resident"))),
      h("div", { class: "field" },
        h("label", { for: id("s"), text: "System text (optional)" }),
        h("textarea", { id: id("s"), rows: "2", "data-field": "system", disabled: dis, text: m.system })),
      latentUi ? h("div", { class: "field-grid" },
        h("div", { class: "field" },
          h("label", { for: id("l"), text: "Hidden layer" }),
          h("input", { id: id("l"), type: "number", min: "0", step: "1", value: m.hidden_layer, placeholder: meta ? `default ${meta.layers - 2}` : "default", "data-field": "hidden_layer", disabled: dis })),
        h("div", { class: "field" },
          h("label", { for: id("b"), text: "Bridge file" }),
          h("input", { id: id("b"), type: "text", value: m.bridge, placeholder: "/path/to/step-300.xbr", spellcheck: "false", "data-field": "bridge", disabled: dis }))) : null));
  }
}

$f("members").addEventListener("input", (e) => {
  const input = e.target.closest("[data-field]");
  if (!input || !fuse.ed) return;
  const m = fuse.ed.members.find((x) => x.id === input.closest(".fuse-member").dataset.id);
  const k = input.dataset.field;
  m[k] = input.type === "checkbox" ? input.checked : input.value;
  if (k === "weight" || k === "bridge") renderChannel();
});
$f("members").addEventListener("click", (e) => {
  const btn = e.target.closest("button[data-remove]");
  if (!btn) return;
  fuse.ed.members = fuse.ed.members.filter((m) => m.id !== btn.dataset.remove);
  renderEditor();
  $f("add-sel").focus();
});
$f("add-btn").addEventListener("click", () => {
  const id = $f("add-sel").value;
  if (!id || !fuseMember(id) || !fuseMember(id).available) return;
  fuse.ed.members.push({ id, weight: 1, resident: true, system: "", hidden_layer: "", bridge: "" });
  renderEditor();
  const w = $f("members").querySelector(`.fuse-member[data-id="${id}"] input[data-field=weight]`);
  if (w) w.focus();
});
$f("name").addEventListener("input", () => { if (fuse.ed) { fuse.ed.name = $f("name").value; } });
$f("desc").addEventListener("input", () => { if (fuse.ed) fuse.ed.description = $f("desc").value; });
$f("speaker").addEventListener("change", () => { fuse.ed.speaker = $f("speaker").value; renderEditor(); });
for (const r of document.querySelectorAll('input[name="fuse-channel"]')) {
  r.addEventListener("change", () => { if (r.checked) { fuse.ed.channel = r.value; renderMembers(); renderChannel(); } });
}
$f("new").addEventListener("click", () => { edSet(edBlank()); $f("name").focus(); });
$f("dup").addEventListener("click", () => { edSet(edCopy(fuse.ed)); $f("name").focus(); });

const FUSE_KEY_SLOT = { description: "description", name: "name", speaker: "speaker", channel: "channel", hidden_layer: "members", bridge: "members", weight: "members", resident: "members", system: "members", members: "members" };
const FUSE_FORM_KEYS = ["max_member_tokens", "max_soft_rows", "prefix_wrap", "share", "measured"];

function fuseErrSlot(r) {
  if (r.code === "fuse_preset_readonly") return "name";
  if (r.key) {
    const k = String(r.key);
    if (k.startsWith("member")) return "members";
    if (FUSE_KEY_SLOT[k]) return FUSE_KEY_SLOT[k];
    if (FUSE_FORM_KEYS.includes(k)) return "form";
  }
  let best = null, at = Infinity;
  for (const k of [...Object.keys(FUSE_KEY_SLOT), ...FUSE_FORM_KEYS]) {
    const i = r.message.search(new RegExp(`\\b${k}\\b`));
    if (i >= 0 && i < at) { best = k; at = i; }
  }
  return FUSE_KEY_SLOT[best] || "form";
}

function edClearErrors() {
  for (const slot of ["name", "description", "speaker", "channel", "members", "form"]) $f(`${slot}-err`).textContent = "";
  for (const f of $f("form").querySelectorAll(".field.bad")) f.classList.remove("bad");
}

function edShowError(slot, text) {
  const el = $f(`${slot}-err`);
  el.textContent = text;
  const f = el.closest(".field");
  if (f) f.classList.add("bad");
}

function edBody() {
  const ed = fuse.ed;
  const latent = ed.channel !== "text";
  return {
    name: ed.name.trim(), description: ed.description, speaker: ed.speaker, channel: ed.channel, share: ed.share,
    max_member_tokens: ed.max_member_tokens, max_soft_rows: ed.max_soft_rows, prefix_wrap: ed.prefix_wrap,
    members: ed.members.map((m) => ({
      id: m.id, weight: String(m.weight).trim() === "" ? NaN : Number(m.weight), resident: Boolean(m.resident),
      ...(m.system.trim() ? { system: m.system } : {}),
      ...(latent && String(m.hidden_layer).trim() !== "" ? { hidden_layer: Number(m.hidden_layer) } : {}),
      ...(latent && m.bridge.trim() ? { bridge: m.bridge.trim() } : {}),
    })),
  };
}

function edValidate(body) {
  const bad = [];
  if (!FUSE_NAME_RE.test(body.name)) bad.push(["name", "Name must be 1 to 32 characters: lowercase letters, digits and dashes, starting with a letter or digit."]);
  if (!body.speaker) bad.push(["speaker", "Pick a speaker."]);
  if (!body.members.length) bad.push(["members", "Add at least one member."]);
  for (const m of body.members) {
    if (!Number.isFinite(m.weight) || m.weight < 0) bad.push(["members", `Weight of ${fuseMemberName(m.id)} must be a number of 0 or more.`]);
    if (m.hidden_layer !== undefined && !(Number.isInteger(m.hidden_layer) && m.hidden_layer >= 0)) bad.push(["members", `Hidden layer of ${fuseMemberName(m.id)} must be a whole number of 0 or more.`]);
  }
  const reason = body.channel !== "text" ? edChannelReason() : null;
  if (reason) bad.push(["channel", reason.text]);
  return bad;
}

$f("form").addEventListener("submit", async (e) => {
  e.preventDefault();
  if (!fuse.ed || fuse.ed.readonly) return;
  edClearErrors();
  $f("form-ok").textContent = "";
  const body = edBody();
  const bad = edValidate(body);
  if (bad.length) {
    for (const [slot, text] of bad) edShowError(slot, text);
    const first = $f("form").querySelector(".field.bad input, .field.bad select");
    if (first) first.focus();
    return;
  }
  $f("save").disabled = true;
  const r = await fuseCall("PUT", `/v1/fuse/presets/${encodeURIComponent(body.name)}`, body);
  if (!r.ok) {
    const slot = fuseErrSlot(r);
    edShowError(slot, slot === "form" ? `${r.code ? `[${r.code}] ` : ""}${r.message}` : r.message);
    renderSave();
    return;
  }
  const err = await fuseRefresh();
  const saved = (r.data && r.data.name && r.data) || fuse.presets.find((p) => p.name === body.name);
  if (saved) fuse.ed = edFromPreset(saved);
  renderFuse();
  fuseSetState(err || `Saved ${body.name}.`, err ? "err" : "ok");
  $f("form-ok").textContent = `Saved ${body.name} (${(saved && saved.badge) || "unmeasured"}).`;
});

/* open, close, focus */
function fuseFocusables() {
  return [...$f("sheet").querySelectorAll("button, input, select, textarea, summary, [tabindex]:not([tabindex='-1'])")]
    .filter((el) => !el.disabled && el.offsetParent !== null);
}

async function openFuse() {
  fuse.lastFocus = document.activeElement;
  $f("backdrop").hidden = false;
  $f("sheet").focus();
  fuseSetState("Loading...");
  $f("off").hidden = true; $f("body").hidden = true;
  const err = await fuseRefresh();
  if (err) { fuseSetState(`Cannot reach the fuse routes: ${err}`, "err"); return; }
  if (fuse.enabled === false) {
    fuseSetState("Fusion is off on this server.");
    $f("off").hidden = false;
    return;
  }
  if (!fuse.ed) fuse.ed = edBlank();
  renderFuse();
  fuseStatus();
  clearInterval(fuse.timer);
  fuse.timer = setInterval(fuseStatus, 3000);
}

function closeFuse() {
  $f("backdrop").hidden = true;
  clearInterval(fuse.timer);
  fuse.timer = null;
  if (fuse.lastFocus && fuse.lastFocus.focus) fuse.lastFocus.focus();
}

$f("btn").addEventListener("click", openFuse);
$f("close").addEventListener("click", closeFuse);
$f("backdrop").addEventListener("click", (e) => { if (e.target === $f("backdrop")) closeFuse(); });
$f("backdrop").addEventListener("keydown", (e) => {
  if (e.key === "Escape") { e.preventDefault(); closeFuse(); return; }
  if (e.key !== "Tab") return;
  const els = fuseFocusables();
  if (!els.length) return;
  const first = els[0], last = els[els.length - 1];
  if (e.shiftKey && (document.activeElement === first || document.activeElement === $f("sheet"))) { e.preventDefault(); last.focus(); }
  else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first.focus(); }
});

if ("serviceWorker" in navigator) {
  navigator.serviceWorker.register("/web/sw.js", { scope: "/" }).catch(() => {});
}

// Initial Setup
renderMessages();
fetchModels();
checkStatus();
setInterval(checkStatus, 5000);
if (fuse.use) fuseRefresh();
