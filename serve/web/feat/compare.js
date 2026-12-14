"use strict";
// Item 26: compare. The same messages go to two servers (A = the app's server address, B = a second address),
// two columns stream side by side, each with TTFT, tok/s and joules per token when the server reports them.
// Server B on another origin must allow this page: start it with BARO_CORS_ORIGINS=<this origin>.

export function mount(ctx, sec) {
  const { h, state, save, app } = ctx;
  state.compare = { b: "", prompt: "", extraA: "", extraB: "", ...(state.compare || {}) };
  const c = state.compare;
  const field = (id, label, el) => [h("label", { for: "feat-cmp-" + id, text: label }), el];
  const bUrl = h("input", { id: "feat-cmp-b", type: "text", placeholder: "http://127.0.0.1:8095", inputmode: "url", autocomplete: "off" });
  bUrl.value = c.b;
  const prompt = h("textarea", { id: "feat-cmp-prompt", rows: "3", placeholder: "Message sent to both servers" });
  prompt.value = c.prompt;
  const exA = h("input", { id: "feat-cmp-xa", type: "text", placeholder: '{"spec": true}', spellcheck: "false", autocomplete: "off" });
  const exB = h("input", { id: "feat-cmp-xb", type: "text", placeholder: '{"spec": false}', spellcheck: "false", autocomplete: "off" });
  exA.value = c.extraA;
  exB.value = c.extraB;
  const run = h("button", { type: "button", class: "feat-btn primary", text: "Run on both" });
  const stop = h("button", { type: "button", class: "feat-btn danger", text: "Stop", disabled: true });
  const mk = (tag) => ({
    head: h("div", { class: "feat-col-h", text: tag }),
    stat: h("div", { class: "feat-col-s", "aria-live": "polite", text: "idle" }),
    out: h("div", { class: "feat-col-o", tabindex: "0", "aria-label": `Reply of ${tag}` }),
    hint: h("div", { class: "feat-col-hint" }),
  });
  const A = mk("A");
  const B = mk("B");
  const cols = h("div", { class: "feat-cols" }, ...[A, B].map((x) => h("div", { class: "feat-col" }, x.head, x.stat, x.out, x.hint)));
  const store = () => {
    c.b = bUrl.value.trim();
    c.prompt = prompt.value;
    c.extraA = exA.value;
    c.extraB = exB.value;
    save();
  };
  for (const el of [bUrl, prompt, exA, exB]) el.addEventListener("input", store);
  let aborts = [];

  async function stream(col, base, extraText, msgs, isB, ctl) {
    col.out.textContent = "";
    col.hint.textContent = "";
    col.stat.textContent = "waiting";
    col.head.textContent = (isB ? "B " : "A ") + base;
    let extra = {};
    if (extraText.trim()) {
      try {
        extra = JSON.parse(extraText);
      } catch (e) {
        col.stat.textContent = "extra fields are not JSON: " + e.message;
        return;
      }
    }
    const s = app().settings || {};
    const body = { messages: msgs, stream: true, temperature: Number(s.temperature) || 0, max_tokens: Number(s.maxTokens) || 16000, ...(s.seed === null || s.seed === "" || s.seed === undefined ? {} : { seed: Number(s.seed) }), ...extra };
    const t0 = performance.now();
    let tFirst = 0;
    let tLast = 0;
    let n = 0;
    let usage = null;
    let timings = null;
    const paint = (done) => {
      const ttft = tFirst ? Math.round(tFirst - t0) + " ms" : "--";
      const toks = usage && usage.completion_tokens ? usage.completion_tokens : n;
      const dec = (done ? tLast : performance.now()) - tFirst;
      const tps = tFirst && toks > 1 && dec > 0 ? ((toks - 1) / (dec / 1000)).toFixed(1) : "--";
      const j = timings && typeof timings.j_per_token === "number" ? `  ${timings.j_per_token.toFixed(3)} J/tok` : "";
      col.stat.textContent = `${done ? "done" : "running"}  TTFT ${ttft}  ${tps} tok/s  ${toks} tok${j}`;
    };
    try {
      const r = await fetch(new URL("/v1/chat/completions", base), { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body), signal: ctl.signal });
      if (!r.ok || !r.body) throw new Error(`HTTP ${r.status}: ${(await r.text()).slice(0, 300)}`);
      const rd = r.body.getReader();
      const dec = new TextDecoder();
      let buf = "";
      for (;;) {
        const { done, value } = await rd.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        const evs = buf.split("\n\n");
        buf = evs.pop() ?? "";
        for (const ev of evs) {
          const line = ev.split("\n").find((l) => l.startsWith("data:"));
          if (!line) continue;
          const p = line.slice(5).trim();
          if (p === "[DONE]") continue;
          let o;
          try {
            o = JSON.parse(p);
          } catch {
            continue;
          }
          if (o.usage) usage = o.usage;
          if (o.timings) timings = o.timings;
          const d = o.choices && o.choices[0] && o.choices[0].delta;
          const piece = d ? (d.reasoning_content || "") + (d.content || "") : "";
          if (piece) {
            const now = performance.now();
            if (!tFirst) tFirst = now;
            tLast = now;
            n++;
            col.out.textContent += piece;
            paint(false);
          }
        }
      }
      paint(true);
    } catch (e) {
      if (e.name === "AbortError") {
        paint(true);
        col.stat.textContent += "  (stopped)";
        return;
      }
      col.stat.textContent = "failed: " + e.message;
      if (isB && e instanceof TypeError) col.hint.textContent = `The browser blocked the request to ${base}. Start that server with BARO_CORS_ORIGINS=${location.origin} (exact origin, no wildcard) and check the address.`;
    }
  }

  run.addEventListener("click", async () => {
    store();
    const text = prompt.value.trim();
    if (!text) {
      A.stat.textContent = B.stat.textContent = "write a message first";
      return;
    }
    const s = app().settings || {};
    const msgs = [...(s.systemPrompt ? [{ role: "system", content: s.systemPrompt }] : []), { role: "user", content: text }];
    const a = (s.serverUrl || location.origin).trim();
    const b = bUrl.value.trim() || a;
    aborts = [new AbortController(), new AbortController()];
    run.disabled = true;
    stop.disabled = false;
    await Promise.all([stream(A, a, exA.value, msgs, false, aborts[0]), stream(B, b, exB.value, msgs, true, aborts[1])]);
    run.disabled = false;
    stop.disabled = true;
  });
  stop.addEventListener("click", () => aborts.forEach((x) => x.abort()));

  sec.append(
    h("h3", { text: "Compare two servers" }),
    h("p", { class: "feat-note", text: "Sends the same message to two servers at once and shows both replies with time to first token, tokens per second and joules per token (when the server measures it). A is the server address from Settings. Leave B empty to run twice on A with different extra fields, for example speculation on and off. Both columns share one GPU when A and B are the same server, so run them one after the other for clean speed numbers." }),
    h("div", { class: "feat-form" }, ...field("b", "Server B address", bUrl), ...field("prompt", "Message", prompt), ...field("xa", "Extra request fields for A (JSON, optional)", exA), ...field("xb", "Extra request fields for B (JSON, optional)", exB)),
    h("div", { class: "feat-row" }, run, stop),
    cols,
    h("p", { class: "feat-cost", text: "Server B on another origin needs BARO_CORS_ORIGINS set to this page's origin; the panel prints the exact line when the browser blocks the call." }),
  );
}
