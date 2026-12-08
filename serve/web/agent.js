"use strict";

/* Agent panel for baro-serve agent mode. Contract: docs/design/agent-lane.md sections 7.1 to 7.4.
   All text that comes from tools is untrusted: it is only ever placed with textContent. */
(function () {
  const root = document.getElementById("agent-panel");
  const openBtn = document.getElementById("agent-btn");
  if (!root || !openBtn) return;

  const LS_AGENT = "baro.agent.v1"; // only {on, profile}: never grants, never the approval key

  const TOOL_DOC = {
    web_search: "Searches the web and returns titles, links and snippets.",
    web_fetch: "Fetches one web page and returns its text.",
    browser_snapshot: "Reads the text and structure of the page open in the agent's own browser.",
    browser_tabs: "Lists the tabs of the agent's own browser.",
    browser_go: "Opens a URL in the current tab of the agent's own browser.",
    browser_open: "Opens a new tab with a URL in the agent's own browser.",
    browser_scroll: "Scrolls the page in the agent's own browser.",
    browser_wait_for: "Waits until text or an element appears on the page.",
    browser_ocr: "Reads text out of a screenshot of the page.",
    browser_table: "Extracts a table from the page.",
    browser_click: "Clicks an element on the page in the agent's own browser.",
    browser_type: "Types text into a field on the page.",
    browser_set: "Sets the value of a form field on the page.",
    browser_pick: "Picks an option in a list on the page.",
    hercule_info: "Shows which folders and commands the host tool may use.",
    hercule_read: "Runs one read-only command (ls, cat, git log) in a sandbox with no network.",
    hercule_read_file: "Reads a part of one file inside the allowed folders.",
    hercule_run: "Runs a shell command in a sandbox that can only write inside the work folder.",
    hercule_write_file: "Writes one file inside the work folder.",
    cua_open: "Opens a virtual desktop that the model can drive.",
    cua_screenshot: "Takes a screenshot of the virtual desktop and lists what is on it.",
    cua_action: "Does one click, key press or typing step on the virtual desktop.",
    cua_close: "Closes the virtual desktop.",
    cua_run_task: "Hands a whole task to the desktop agent, which runs it on its own.",
    cua_status: "Reads the progress of a desktop agent task.",
    cua_control: "Pauses, cancels, approves or steers a desktop agent task.",
  };

  const STATUS_CLASS = { ok: "ok", error: "bad", denied: "bad", blocked: "bad", timeout: "warn", skipped: "mute" };

  /* ---- small helpers ---- */
  function h(tag, attrs, ...kids) {
    const n = document.createElement(tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        if (v === null || v === undefined || v === false) continue;
        if (k === "class") n.className = v;
        else if (k === "text") n.textContent = v;
        else if (k === "checked" || k === "disabled" || k === "value" || k === "hidden" || k === "max") n[k] = v;
        else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
        else n.setAttribute(k, v === true ? "" : String(v));
      }
    }
    for (const kid of kids) if (kid !== null && kid !== undefined && kid !== false) n.append(kid);
    return n;
  }
  const enc = encodeURIComponent;
  function base() {
    try { if (typeof settings !== "undefined" && settings.serverUrl) return settings.serverUrl; } catch { /* use origin */ }
    return location.origin;
  }
  const api = (path) => new URL(path, base()).toString();
  function loadPrefs() { try { return JSON.parse(localStorage.getItem(LS_AGENT)) || {}; } catch { return {}; } }
  function savePrefs() { try { localStorage.setItem(LS_AGENT, JSON.stringify({ on: S.on, profile: S.profile })); } catch { /* no storage */ } }
  const toMs = (v) => (typeof v === "number" ? (v > 1e12 ? v : v * 1000) : Date.parse(v));
  const fmtClock = (ms) => new Date(ms).toTimeString().slice(0, 8);
  const compact = (v) => { try { return JSON.stringify(v); } catch { return String(v); } };
  const pretty = (v) => { try { return JSON.stringify(v, null, 2); } catch { return String(v); } };
  async function readError(r) {
    let t = "";
    try { t = await r.text(); } catch { /* ignore */ }
    try { const j = JSON.parse(t); const e = j.error; return String((e && (e.message || e)) || j.message || t); } catch { return t.slice(0, 200); }
  }

  /* ---- state; the approval key lives only in this closure variable ---- */
  let approvalKey = null;
  const prefs = loadPrefs();
  const S = {
    open: false, tab: "setup", on: Boolean(prefs.on), profile: prefs.profile || "",
    cfg: null, profiles: [], loadError: "", grants: new Set(),
    session: null, expiresAt: null, es: null, esTimer: null, esFails: 0, lastSeq: 0,
    seen: new Set(), events: [], viewSession: null, notice: "",
    run: { id: null, active: false, startTs: 0, maxSteps: 0, maxSeconds: 0, steps: 0, ms: 0, stop: "", profile: "" },
    stepEls: new Map(), stepTool: new Map(), apprEls: new Map(), apprStep: new Map(), shot: null,
    audit: { lines: [], filter: "", raw: false, loaded: false, err: "" },
  };

  /* ---- skeleton ---- */
  const live = h("div", { class: "ag-live", "aria-live": "polite", role: "status" });
  const setupEl = h("section", { id: "ag-setup", class: "ag-tabpanel", role: "tabpanel", "aria-labelledby": "ag-tab-setup" });
  const runEl = h("section", { id: "ag-run", class: "ag-tabpanel", role: "tabpanel", "aria-labelledby": "ag-tab-run", hidden: true });
  const auditEl = h("section", { id: "ag-audit", class: "ag-tabpanel", role: "tabpanel", "aria-labelledby": "ag-tab-audit", hidden: true });
  const tabBtns = {};
  const tabsEl = h("div", { class: "ag-tabs", role: "tablist", "aria-label": "Agent panel sections" });
  for (const [id, label] of [["setup", "Setup"], ["run", "Run"], ["audit", "Audit"]]) {
    const b = h("button", { type: "button", role: "tab", id: `ag-tab-${id}`, "aria-controls": `ag-${id}`, class: "ag-tab", onclick: () => setTab(id) });
    b.append(h("span", { text: label }), h("span", { class: "ag-dot", hidden: true }));
    tabBtns[id] = b;
    tabsEl.append(b);
  }
  tabsEl.addEventListener("keydown", (e) => {
    const ids = ["setup", "run", "audit"];
    const at = ids.indexOf(S.tab);
    if (e.key === "ArrowRight") { setTab(ids[(at + 1) % 3]); tabBtns[S.tab].focus(); e.preventDefault(); }
    if (e.key === "ArrowLeft") { setTab(ids[(at + 2) % 3]); tabBtns[S.tab].focus(); e.preventDefault(); }
  });
  const closeBtn = h("button", { type: "button", class: "ag-close", "aria-label": "Close agent panel", text: "×", onclick: () => setOpen(false) });
  root.append(
    h("div", { class: "ag-head" }, h("h2", { text: "Agent" }), closeBtn),
    tabsEl,
    h("div", { class: "ag-body" }, setupEl, runEl, auditEl),
    live
  );

  const badgeEl = h("span", { class: "ag-badge", hidden: true });
  openBtn.append(badgeEl);

  function setOpen(open) {
    S.open = open;
    root.hidden = !open;
    document.body.classList.toggle("agent-open", open);
    openBtn.setAttribute("aria-expanded", String(open));
    if (open) { if (!S.cfg && !S.loadError) loadMeta(); setTab(S.tab); }
  }
  function setTab(id) {
    S.tab = id;
    for (const t of Object.keys(tabBtns)) {
      tabBtns[t].setAttribute("aria-selected", String(t === id));
      tabBtns[t].tabIndex = t === id ? 0 : -1;
    }
    setupEl.hidden = id !== "setup";
    runEl.hidden = id !== "run";
    auditEl.hidden = id !== "audit";
    if (id === "audit") { if (S.session || S.viewSession) loadAudit(); else renderAudit(); }
    updateBadges();
  }
  openBtn.addEventListener("click", () => setOpen(!S.open));
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !lightbox.hidden) closeLightbox();
  });

  /* ---- profile and config ---- */
  async function loadMeta() {
    S.loadError = "";
    try {
      const [c, p] = await Promise.all([fetch(api("/v1/agent/config")), fetch(api("/v1/agent/profiles"))]);
      if (!c.ok || !p.ok) throw new Error(`this server has no agent mode (HTTP ${c.ok ? p.status : c.status})`);
      S.cfg = await c.json();
      S.profiles = await p.json();
      if (!S.profiles.some((x) => x.name === S.profile)) {
        S.profile = (S.cfg.default && S.profiles.some((x) => x.name === S.cfg.default) ? S.cfg.default : (S.profiles[0] || {}).name) || "";
      }
    } catch (err) {
      S.cfg = null;
      S.loadError = String(err.message || err);
    }
    renderSetup();
  }
  const curProfile = () => S.profiles.find((x) => x.name === S.profile) || null;

  /* ---- Setup tab ---- */
  function control(explain, ...inner) {
    return h("div", { class: "ag-ctl" }, ...inner, h("p", { class: "ag-explain", text: explain }));
  }
  function section(title, ...kids) {
    return h("div", { class: "ag-sec" }, h("h3", { text: title }), ...kids);
  }
  function renderSetup() {
    const kids = [];
    if (S.loadError) {
      kids.push(h("p", { class: "ag-note bad", text: S.loadError }));
      kids.push(h("button", { type: "button", class: "ag-btn", text: "Retry", onclick: loadMeta }));
      kids.push(h("p", { class: "ag-explain", text: "Agent mode needs a baro-serve build with the agent routes and a profiles directory (BARO_AGENT_PROFILES)." }));
      setupEl.replaceChildren(...kids);
      return;
    }
    if (!S.cfg) {
      setupEl.replaceChildren(h("p", { class: "ag-empty", text: "Loading agent settings..." }));
      return;
    }
    const prof = curProfile();
    const sessionOn = Boolean(S.session);

    kids.push(section("Agent mode",
      control("When on, every chat message goes out in agent mode: the model may call the tools below and the server runs them.",
        h("label", { class: "ag-check" },
          h("input", { type: "checkbox", id: "ag-on", checked: S.on, onchange: (e) => { S.on = e.target.checked; savePrefs(); } }),
          h("span", { text: "Use tools in chat" })))));

    const sel = h("select", { id: "ag-profile", class: "ag-input", "aria-label": "Agent profile", disabled: sessionOn,
      onchange: (e) => { S.profile = e.target.value; S.grants.clear(); savePrefs(); renderSetup(); } });
    for (const p of S.profiles) sel.append(h("option", { value: p.name, text: p.name }));
    sel.value = S.profile;
    const profKids = [control(sessionOn ? "A profile cannot change while a session runs: end the session first." : "A profile picks which tools the model gets and how many steps and seconds one run may use.", sel)];
    if (prof) {
      profKids.push(h("p", { class: "ag-desc", text: prof.description || "" }));
      profKids.push(h("p", { class: "ag-explain", text: `Budget per run: up to ${prof.max_steps} tool steps and ${prof.max_seconds} seconds.` }));
    } else {
      profKids.push(h("p", { class: "ag-note", text: "No profiles found in the profiles directory." }));
    }
    kids.push(section("Profile", ...profKids));

    if (prof) {
      const toolKids = [h("p", { class: "ag-explain", text: "Read tools run by themselves. Tools marked \"needs approval\" stop and wait for your click on the exact call." })];
      for (const srv of prof.servers || []) toolKids.push(serverBlock(srv));
      kids.push(section("Tools in this profile", ...toolKids));

      const sessionServers = (prof.servers || []).filter((s) => s.grant === "session");
      if (sessionServers.length) {
        const hostOn = Boolean(S.cfg.host);
        const gk = [];
        if (!hostOn) gk.push(h("p", { class: "ag-note warn", text: "Host access is off on this server: start the server with BARO_AGENT_HOST=1." }));
        for (const srv of sessionServers) {
          gk.push(h("div", { class: "ag-ctl" },
            h("label", { class: "ag-check" },
              h("input", { type: "checkbox", checked: S.grants.has(srv.name) && hostOn, disabled: !hostOn || sessionOn,
                onchange: (e) => { if (e.target.checked) S.grants.add(srv.name); else S.grants.delete(srv.name); } }),
              h("span", { text: `Allow ${srv.name}` })),
            h("p", { class: "ag-explain", text: `Lets the model use the ${srv.name} tools in this session only. Every changing call still waits for your click.` })));
        }
        kids.push(section("Host access (off by default)", ...gk));
      }
    }

    const sessKids = [];
    if (sessionOn) {
      sessKids.push(h("p", { class: "ag-kv" }, h("span", { text: "Session " }), h("code", { text: S.session })));
      if (S.expiresAt) sessKids.push(h("p", { class: "ag-explain", text: `Expires ${new Date(toMs(S.expiresAt)).toLocaleTimeString()}.` }));
      sessKids.push(control("Stops this session's tool servers and throws away the approval key held by this page.",
        h("button", { type: "button", class: "ag-btn", id: "ag-end", text: "End session", onclick: endSession })));
    } else {
      sessKids.push(control("A session keeps your host grants and gives this page the key to approve calls. Without one, only read tools of open servers run.",
        h("button", { type: "button", class: "ag-btn primary", id: "ag-start", text: "Start session", disabled: !prof, onclick: startSession })));
    }
    if (S.notice) sessKids.push(h("p", { class: "ag-note bad", text: S.notice }));
    kids.push(section("Session", ...sessKids));

    const lim = S.cfg.limits || {};
    kids.push(h("p", { class: "ag-explain ag-foot", text: `Server: default profile ${S.cfg.default || "none"}, host access ${S.cfg.host ? "on" : "off"}, hard caps ${lim.max_steps || "?"} steps and ${lim.max_seconds || "?"} s.` }));
    setupEl.replaceChildren(...kids);
  }

  function serverBlock(srv) {
    const open = srv.grant !== "session";
    const list = h("ul", { class: "ag-tools" });
    for (const t of srv.tools || []) {
      const mut = t.class === "mutate";
      list.append(h("li", null,
        h("div", { class: "ag-toolrow" },
          h("code", { text: t.name }),
          h("span", { class: `ag-pill ${mut ? "warn" : "ok"}`, text: mut ? "needs approval" : "read" })),
        TOOL_DOC[t.name] ? h("p", { class: "ag-explain", text: TOOL_DOC[t.name] }) : null));
    }
    return h("div", { class: "ag-server" },
      h("div", { class: "ag-serverhead" },
        h("strong", { text: srv.name }),
        h("span", { class: `ag-pill ${open ? "mute" : "warn"}`, text: open ? "open" : "needs session grant" })),
      list);
  }

  /* ---- sessions ---- */
  async function startSession() {
    S.notice = "";
    const btn = document.getElementById("ag-start");
    if (btn) btn.disabled = true;
    try {
      const r = await fetch(api("/v1/agent/sessions"), {
        method: "POST", headers: { "content-type": "application/json" },
        body: JSON.stringify({ profile: S.profile, grants: [...S.grants] }),
      });
      if (!r.ok) throw new Error(`HTTP ${r.status}: ${await readError(r)}`);
      const j = await r.json();
      approvalKey = j.approval_key || null;
      S.session = j.session; S.expiresAt = j.expires_at || null;
      S.viewSession = j.session; S.lastSeq = 0;
      resetRunView();
      connectEvents();
      S.on = true; savePrefs();
    } catch (err) {
      S.notice = `Session not started: ${err.message}`;
    }
    renderSetup();
  }
  async function endSession() {
    const sid = S.session;
    S.notice = "";
    if (sid) {
      try {
        const r = await fetch(api(`/v1/agent/sessions/${enc(sid)}`), { method: "DELETE" });
        if (!r.ok && r.status !== 404) S.notice = `Server answered HTTP ${r.status} to the delete.`;
      } catch (err) { S.notice = `Could not reach the server: ${err.message}`; }
    }
    dropSession();
    renderSetup();
  }
  function dropSession() {
    approvalKey = null;
    S.session = null; S.expiresAt = null;
    closeEvents();
    for (const id of [...S.apprEls.keys()]) closeApproval(id, "session ended");
    S.run.active = false;
    renderRunHead();
    updateBadges();
  }

  /* ---- event stream with resume ---- */
  function closeEvents() {
    if (S.es) { S.es.close(); S.es = null; }
    if (S.esTimer) { clearTimeout(S.esTimer); S.esTimer = null; }
    S.esFails = 0;
  }
  function connectEvents() {
    closeEvents();
    const sid = S.session;
    if (!sid) return;
    const es = new EventSource(api(`/v1/agent/sessions/${enc(sid)}/events?since=${S.lastSeq}`));
    S.es = es;
    const onEv = (e) => { S.esFails = 0; try { handle(JSON.parse(e.data)); } catch { /* ignore a bad line */ } };
    es.addEventListener("agent", onEv);
    es.onmessage = onEv;
    es.onerror = () => {
      es.close();
      if (S.es !== es) return;
      S.es = null;
      S.esFails++;
      const retry = () => { if (S.session === sid) S.esTimer = setTimeout(connectEvents, Math.min(10000, 1000 * 2 ** Math.min(S.esFails, 4))); };
      fetch(api(`/v1/agent/sessions/${enc(sid)}`)).then((r) => {
        if (S.session !== sid) return;
        if (r.status === 404) { S.notice = "The server no longer knows this session."; dropSession(); renderSetup(); return; }
        retry();
      }).catch(retry);
    };
  }

  /* ---- Run tab ---- */
  const apprList = h("div", { class: "ap-list" });
  const apprEmpty = h("p", { class: "ag-empty", text: "Nothing is waiting for you." });
  const apprCount = h("span", { class: "ag-count", text: "0" });
  const runStatus = h("p", { class: "ag-kv", text: "No run yet." });
  const stepsMeter = h("progress", { class: "ag-meter", max: 1, value: 0, "aria-label": "Steps used" });
  const stepsText = h("span", { class: "ag-meter-text", text: "0 / 0" });
  const secsMeter = h("progress", { class: "ag-meter", max: 1, value: 0, "aria-label": "Seconds used" });
  const secsText = h("span", { class: "ag-meter-text", text: "0 / 0" });
  const cancelBtn = h("button", { type: "button", class: "ag-btn", id: "ag-cancel", text: "Cancel run", disabled: true, onclick: cancelRun });
  const stepList = h("div", { class: "ag-steps", "aria-label": "Live steps" });
  const stepEmpty = h("p", { class: "ag-empty", text: "Steps appear here when the model calls a tool." });
  const shotBox = h("div", { class: "ag-shot" }, h("p", { class: "ag-empty", text: "No screenshot yet." }));

  runEl.append(
    h("div", { class: "ag-sec" },
      h("h3", {}, "Waiting for your approval ", apprCount),
      h("p", { class: "ag-explain", text: "A changing call stops here until you approve or deny it. You see the exact call." }),
      apprList, apprEmpty),
    h("div", { class: "ag-sec" },
      h("h3", { text: "Run" }),
      runStatus,
      h("div", { class: "ag-meterrow" }, h("span", { class: "ag-meter-label", text: "Steps" }), stepsMeter, stepsText),
      h("div", { class: "ag-meterrow" }, h("span", { class: "ag-meter-label", text: "Seconds" }), secsMeter, secsText),
      h("p", { class: "ag-explain", text: "The budget caps tool steps and wall time for one run; the model must answer when it is used up." }),
      h("div", { class: "ag-ctl" }, cancelBtn, h("p", { class: "ag-explain", text: "Stops the running run; the model then answers from what it has." }))),
    h("div", { class: "ag-sec" },
      h("h3", { text: "Steps" }),
      h("div", { class: "ag-ctl" },
        h("button", { type: "button", class: "ag-btn", text: "Clear list", onclick: () => { stepList.replaceChildren(stepEmpty); S.stepEls.clear(); } }),
        h("p", { class: "ag-explain", text: "Empties this list only; the audit log keeps everything." })),
      stepList),
    h("div", { class: "ag-sec" },
      h("h3", { text: "Latest screenshot" }),
      h("p", { class: "ag-explain", text: "The newest image a tool returned. Click it to enlarge." }),
      shotBox)
  );
  stepList.append(stepEmpty);

  async function cancelRun() {
    const sid = S.session || S.viewSession;
    if (!sid) return;
    cancelBtn.disabled = true;
    try { await fetch(api(`/v1/agent/sessions/${enc(sid)}/cancel`), { method: "POST" }); } catch { /* run_end will tell */ }
  }

  function resetRunView() {
    S.run = { id: null, active: false, startTs: 0, maxSteps: 0, maxSeconds: 0, steps: 0, ms: 0, stop: "", profile: "" };
    S.stepEls.clear(); S.stepTool.clear();
    stepList.replaceChildren(stepEmpty);
    for (const id of [...S.apprEls.keys()]) closeApproval(id, "");
    S.shot = null;
    shotBox.replaceChildren(h("p", { class: "ag-empty", text: "No screenshot yet." }));
    renderRunHead();
  }

  function renderRunHead() {
    const r = S.run;
    if (!r.id) runStatus.textContent = "No run yet.";
    else if (r.active) runStatus.textContent = `Running (profile ${r.profile}).`;
    else runStatus.textContent = `Finished: ${r.stop || "?"}.`;
    runStatus.className = `ag-kv ${r.id && !r.active ? (r.stop === "answer" ? "ok" : "warn") : ""}`;
    const secs = r.active ? Math.max(0, (Date.now() - r.startTs) / 1000) : r.ms / 1000;
    stepsMeter.max = Math.max(1, r.maxSteps); stepsMeter.value = Math.min(r.steps, Math.max(1, r.maxSteps));
    stepsText.textContent = `${r.steps} / ${r.maxSteps || "?"}`;
    secsMeter.max = Math.max(1, r.maxSeconds); secsMeter.value = Math.min(secs, Math.max(1, r.maxSeconds));
    secsText.textContent = `${secs.toFixed(0)} / ${r.maxSeconds || "?"}`;
    cancelBtn.disabled = !(r.active && (S.session || S.viewSession));
  }

  function badge(text, cls) { return h("span", { class: `ag-pill ${cls || ""}`, text }); }

  function stepEl(runId, step, tool) {
    const key = `${runId}:${step}`;
    let s = S.stepEls.get(key);
    if (s) return s;
    if (stepEmpty.parentNode) stepEmpty.remove();
    const el = h("div", { class: "ag-step" });
    const head = h("div", { class: "ag-stephead" }, h("span", { class: "ag-n", text: `#${step}` }), h("strong", { text: tool || "?" }));
    const stat = badge("running", "mute");
    el.append(head);
    s = { el, head, stat, args: null, appr: null, out: null };
    head.append(stat);
    S.stepEls.set(key, s);
    stepList.append(el);
    while (stepList.children.length > 400) stepList.firstChild.remove();
    if (S.tab === "run" && !S.apprEls.size) el.scrollIntoView({ block: "nearest" });
    return s;
  }
  function addRow(cls, text, strong) {
    if (stepEmpty.parentNode) stepEmpty.remove();
    const el = h("div", { class: `ag-row ${cls}` }, strong ? h("strong", { text: strong + " " }) : null, h("span", { text }));
    stepList.append(el);
    while (stepList.children.length > 400) stepList.firstChild.remove();
    return el;
  }

  /* one handler for chat-stream chunks (window.baroAgent.onChunk) and session SSE events */
  function handle(ev) {
    if (!ev || typeof ev !== "object" || !ev.type) return;
    if (typeof ev.seq === "number") {
      const k = `${ev.session || ""}:${ev.seq}`;
      if (S.seen.has(k)) return;
      S.seen.add(k);
      if (S.seen.size > 5000) S.seen = new Set([...S.seen].slice(-2500));
      if (!ev.session || ev.session === S.session || !S.session) S.lastSeq = Math.max(S.lastSeq, ev.seq);
    }
    if (ev.session && !S.session) S.viewSession = ev.session;
    S.events.push(ev);
    if (S.events.length > 2000) S.events.shift();
    switch (ev.type) {
      case "run_start": {
        S.run = { id: ev.run, active: true, startTs: ev.ts || Date.now(), maxSteps: (ev.budget || {}).max_steps || 0,
          maxSeconds: (ev.budget || {}).max_seconds || 0, steps: 0, ms: 0, stop: "", profile: ev.profile || "" };
        const names = (ev.tools || []).map((t) => `${t.name}${t.class === "mutate" ? "*" : ""}`).join(", ");
        addRow("start", `${ev.profile || ""}: ${names || "no tools"}`, "Run started");
        break;
      }
      case "turn_start": addRow("turn", `turn ${ev.turn}`); break;
      case "turn_end": addRow("turn", `turn ${ev.turn} done, ${ev.tool_calls || 0} tool call(s), ${ev.ms || 0} ms`); break;
      case "tool_call": {
        S.stepTool.set(`${ev.run}:${ev.step}`, ev.tool);
        const s = stepEl(ev.run, ev.step, ev.tool);
        s.head.insertBefore(badge(ev.class === "mutate" ? "needs approval" : "read", ev.class === "mutate" ? "warn" : "ok"), s.stat);
        s.args = h("pre", { class: "ag-args", text: compact(ev.args) });
        s.el.append(s.args);
        S.run.steps = Math.max(S.run.steps, ev.step || 0);
        break;
      }
      case "approval_required": addApproval(ev); break;
      case "approval_resolved": {
        const sid = S.apprStep.get(ev.id);
        closeApproval(ev.id, ev.decision);
        const s = sid && S.stepEls.get(sid);
        if (s) {
          if (!s.appr) { s.appr = h("p", { class: "ag-apprline" }); s.el.append(s.appr); }
          s.appr.textContent = `Approval: ${ev.decision}`;
          s.appr.className = `ag-apprline ${ev.decision === "approve" ? "ok" : "bad"}`;
        }
        break;
      }
      case "tool_result": {
        const s = stepEl(ev.run, ev.step, S.stepTool.get(`${ev.run}:${ev.step}`));
        s.stat.textContent = ev.status;
        s.stat.className = `ag-pill ${STATUS_CLASS[ev.status] || "mute"}`;
        s.head.append(h("span", { class: "ag-ms", text: `${ev.ms || 0} ms${ev.chars ? `, ${ev.chars} chars` : ""}${ev.truncated ? ", cut" : ""}` }));
        if (ev.preview) { s.out = h("pre", { class: "ag-preview", text: ev.preview }); s.el.append(s.out); }
        for (const b of ev.blobs || []) if (String(b.mime).startsWith("image/")) showShot(ev, b);
        break;
      }
      case "guard": {
        const row = addRow("guard", `${ev.kind}${ev.detail ? ": " + ev.detail : ""}`, "Guard");
        row.setAttribute("role", "alert");
        break;
      }
      case "run_end":
        S.run.active = false; S.run.stop = ev.stop || ""; S.run.ms = ev.ms || 0;
        S.run.steps = Math.max(S.run.steps, ev.steps || 0);
        addRow(ev.stop === "answer" ? "end" : "guard", `${ev.stop} after ${ev.steps || 0} step(s), ${ev.ms || 0} ms`, "Run ended");
        if (S.open && S.tab === "audit") loadAudit();
        break;
      default: break;
    }
    renderRunHead();
    updateBadges();
  }

  /* ---- approvals ---- */
  function addApproval(ev) {
    const a = ev.approval || {};
    if (!a.id || S.apprEls.has(a.id)) return;
    S.apprStep.set(a.id, `${ev.run}:${ev.step}`);
    const s = stepEl(ev.run, ev.step, a.tool);
    s.stat.textContent = "waiting"; s.stat.className = "ag-pill warn";
    const canAnswer = Boolean(S.session && approvalKey && (!ev.session || ev.session === S.session));
    const err = h("p", { class: "ag-note bad", hidden: true, role: "alert" });
    const approve = h("button", { type: "button", class: "ag-btn primary ag-approve", text: "Approve", disabled: !canAnswer, onclick: () => decide(a.id, "approve") });
    const deny = h("button", { type: "button", class: "ag-btn ag-deny", text: "Deny", disabled: !canAnswer, onclick: () => decide(a.id, "deny") });
    const count = h("span", { class: "ap-count" });
    const card = h("div", { class: "ap-card", role: "group", "aria-label": `Approval for ${a.tool}` },
      h("div", { class: "ap-head" }, h("strong", { text: a.tool || "tool" }), badge("needs approval", "warn"), count),
      h("p", { class: "ap-label", text: "Exact call (what runs if you approve)" }),
      h("pre", { class: "ap-display", text: a.display || "" }),
      h("details", { class: "ap-args" }, h("summary", { text: "Full arguments (JSON)" }), h("pre", { text: pretty(a.args) })),
      (a.after_untrusted || []).length
        ? h("p", { class: "ag-note warn", text: `This call follows content from: ${a.after_untrusted.join(", ")}. Text from pages and tools is untrusted: check that the call is what you want.` })
        : null,
      canAnswer ? null : h("p", { class: "ag-explain", text: "This page holds no approval key for this session, so it cannot answer. Start a session here to approve calls." }),
      h("div", { class: "ap-actions" }, deny, approve),
      err);
    S.apprEls.set(a.id, { card, approve, deny, err, count, expires: a.expires_at ? toMs(a.expires_at) : 0, tool: a.tool });
    apprList.append(card);
    live.textContent = `Approval needed for ${a.tool}`;
    if (!S.open) setOpen(true);
    setTab("run");
    tickApprovals();
    card.scrollIntoView({ block: "center" });
  }
  async function decide(id, decision) {
    const e = S.apprEls.get(id);
    if (!e || !S.session || !approvalKey) return;
    e.approve.disabled = true; e.deny.disabled = true; e.err.hidden = true;
    try {
      const r = await fetch(api(`/v1/agent/sessions/${enc(S.session)}/approvals/${enc(id)}`), {
        method: "POST",
        headers: { "content-type": "application/json", "x-baro-approval-key": approvalKey },
        body: JSON.stringify({ decision, note: "" }),
      });
      if (r.ok) return; // the card closes when approval_resolved arrives
      const why = r.status === 403 ? "refused: wrong key or not a loopback request" : r.status === 409 ? "already resolved" : `HTTP ${r.status}`;
      e.err.textContent = `Decision not accepted (${why}). ${await readError(r)}`.trim();
      e.err.hidden = false;
      if (r.status !== 409) { e.approve.disabled = false; e.deny.disabled = false; }
    } catch (err) {
      e.err.textContent = `Could not send the decision: ${err.message}`;
      e.err.hidden = false; e.approve.disabled = false; e.deny.disabled = false;
    }
  }
  function closeApproval(id, why) {
    const e = S.apprEls.get(id);
    if (!e) return;
    e.card.remove();
    S.apprEls.delete(id);
    if (why) live.textContent = `Approval for ${e.tool}: ${why}`;
    updateBadges();
  }
  function tickApprovals() {
    for (const e of S.apprEls.values()) {
      if (!e.expires) { e.count.textContent = ""; continue; }
      const left = Math.ceil((e.expires - Date.now()) / 1000);
      e.count.textContent = left > 0 ? `${left} s left` : "expired";
      e.count.classList.toggle("late", left <= 15);
    }
  }
  function updateBadges() {
    const n = S.apprEls.size;
    apprCount.textContent = String(n);
    apprEmpty.hidden = n > 0;
    badgeEl.hidden = n === 0;
    badgeEl.textContent = String(n);
    tabBtns.run.querySelector(".ag-dot").hidden = n === 0 || S.tab === "run";
    openBtn.setAttribute("aria-label", n ? `Agent panel, ${n} approval(s) waiting` : "Agent panel");
  }
  setInterval(() => { if (S.apprEls.size) tickApprovals(); if (S.run.active) renderRunHead(); }, 500);

  /* ---- screenshot ---- */
  const lightbox = h("div", { class: "ag-lightbox", role: "dialog", "aria-modal": "true", "aria-label": "Screenshot", hidden: true });
  const lbImg = h("img", { alt: "Screenshot enlarged" });
  const lbClose = h("button", { type: "button", class: "ag-btn", text: "Close", onclick: () => closeLightbox() });
  lightbox.append(lbImg, lbClose);
  lightbox.addEventListener("click", (e) => { if (e.target === lightbox) closeLightbox(); });
  document.body.append(lightbox);
  let lbFrom = null;
  function openLightbox(src, from) { lbImg.src = src; lightbox.hidden = false; lbFrom = from; lbClose.focus(); }
  function closeLightbox() { lightbox.hidden = true; lbImg.removeAttribute("src"); if (lbFrom) lbFrom.focus(); }
  function showShot(ev, b) {
    const tool = S.stepTool.get(`${ev.run}:${ev.step}`) || "tool";
    const sid = ev.session || S.viewSession;
    const src = api(`/v1/agent/sessions/${enc(sid)}/blobs/${enc(b.id)}`);
    S.shot = { src, tool, step: ev.step };
    const img = h("img", { src, alt: `Screenshot returned by ${tool}`, loading: "lazy" });
    const open = h("button", { type: "button", class: "ag-shotbtn", "aria-label": `Enlarge screenshot from ${tool}` }, img);
    open.addEventListener("click", () => openLightbox(src, open));
    shotBox.replaceChildren(open, h("p", { class: "ag-explain", text: `From ${tool}, step ${ev.step}, ${b.mime}, ${b.bytes} bytes.` }));
  }

  /* ---- Audit tab ---- */
  const auditBody = h("div", { class: "ag-audit-body" });
  const auditNote = h("p", { class: "ag-explain" });
  const filterIn = h("input", { type: "text", id: "ag-filter", class: "ag-input", placeholder: "filter text", "aria-label": "Filter audit lines",
    oninput: (e) => { S.audit.filter = e.target.value; renderAudit(); } });
  const rawIn = h("input", { type: "checkbox", id: "ag-raw", onchange: (e) => { S.audit.raw = e.target.checked; renderAudit(); } });
  auditEl.append(
    h("div", { class: "ag-sec" },
      h("h3", { text: "Audit log" }),
      h("p", { class: "ag-explain", text: "Every step of this session as the server wrote it to its audit file." }),
      h("div", { class: "ag-ctl" }, h("button", { type: "button", class: "ag-btn", id: "ag-refresh", text: "Refresh", onclick: () => loadAudit() }),
        h("p", { class: "ag-explain", text: "Reloads the audit file of this session." })),
      h("div", { class: "ag-ctl" }, filterIn, h("p", { class: "ag-explain", text: "Shows only the lines that contain this text." })),
      h("div", { class: "ag-ctl" }, h("label", { class: "ag-check" }, rawIn, h("span", { text: "Raw lines" })),
        h("p", { class: "ag-explain", text: "Shows the lines as stored instead of a table." })),
      auditNote, auditBody));

  async function loadAudit() {
    const sid = S.session || S.viewSession;
    if (!sid) { S.audit.err = "No session yet: start one or send a message in agent mode."; renderAudit(); return; }
    try {
      const r = await fetch(api(`/v1/agent/sessions/${enc(sid)}/audit?since=0`));
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      const text = await r.text();
      S.audit.lines = text.split("\n").filter((l) => l.trim()).map((raw) => { try { return { raw, ev: JSON.parse(raw) }; } catch { return { raw, ev: null }; } });
      S.audit.err = ""; S.audit.loaded = true;
    } catch (err) {
      S.audit.err = `Audit not loaded: ${err.message}`;
    }
    renderAudit();
  }
  function summary(ev) {
    switch (ev.type) {
      case "run_start": return `profile ${ev.profile}`;
      case "tool_call": return `${ev.tool} ${compact(ev.args)}`;
      case "approval_required": return `${(ev.approval || {}).tool}: ${(ev.approval || {}).display}`;
      case "approval_resolved": return `${ev.id}: ${ev.decision}`;
      case "tool_result": return `${ev.status}${ev.preview ? ": " + ev.preview : ""}`;
      case "guard": return `${ev.kind}${ev.detail ? ": " + ev.detail : ""}`;
      case "run_end": return `${ev.stop}, ${ev.steps} step(s)`;
      case "turn_end": return `${ev.tool_calls || 0} tool call(s)`;
      default: return "";
    }
  }
  function renderAudit() {
    const a = S.audit;
    if (a.err) { auditNote.textContent = a.err; auditBody.replaceChildren(); return; }
    if (!a.loaded) { auditNote.textContent = "Not loaded yet."; auditBody.replaceChildren(); return; }
    const f = a.filter.trim().toLowerCase();
    const rows = a.lines.filter((l) => !f || l.raw.toLowerCase().includes(f));
    const shown = rows.slice(0, 500);
    auditNote.textContent = `${rows.length} of ${a.lines.length} line(s)${rows.length > shown.length ? ", first 500 shown" : ""}.`;
    if (a.raw) {
      auditBody.replaceChildren(h("pre", { class: "ag-raw", text: shown.map((l) => l.raw).join("\n") }));
      return;
    }
    const table = h("table", { class: "ag-table" });
    table.append(h("thead", null, h("tr", null, ...["seq", "time", "type", "step", "detail"].map((c) => h("th", { scope: "col", text: c })))));
    const tb = h("tbody");
    for (const l of shown) {
      const ev = l.ev;
      tb.append(ev
        ? h("tr", { class: ev.type === "guard" ? "guard" : "" },
            h("td", { text: String(ev.seq ?? "") }), h("td", { text: ev.ts ? fmtClock(ev.ts) : "" }),
            h("td", { text: ev.type }), h("td", { text: ev.step === undefined ? "" : String(ev.step) }), h("td", { class: "wrap", text: summary(ev) }))
        : h("tr", null, h("td", { colspan: 5, class: "wrap", text: l.raw })));
    }
    table.append(tb);
    auditBody.replaceChildren(h("div", { class: "ag-tablewrap" }, table));
  }

  /* ---- hooks for app.js ---- */
  window.baroAgent = {
    requestFields() {
      if (!S.on) return {};
      if (!S.profile) return { agent: true };
      return { agent: S.session ? { profile: S.profile, session: S.session } : { profile: S.profile } };
    },
    onChunk(obj) { if (obj && obj.agent) handle(obj.agent); },
  };

  setTab("setup");
  renderSetup();
  updateBadges();
  renderRunHead();
  renderAudit();
})();
