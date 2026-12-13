// Mock of the xfuse routes (docs/design/xfuse.md 2.2, 3.3, 3.5) plus the web shell.
// Dev only, not shipped (serve/src/web.rs embeds a fixed asset table).
// usage: node mock-fuse.mjs PORT [--web DIR] [--proxy URL] [--disabled] [--third] [--delay MS]
//   --web DIR   serve DIR instead of serve/web (old-shell cache upgrade test)
//   --proxy URL serve the shell from disk and forward every other route to a real baro-serve (real-server check)
//   --disabled  every /v1/fuse/* route answers 404 fuse_disabled
//   --third     add a third member that is unavailable
//   --delay MS  pause between SSE chunks (default 35)
import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const args = process.argv.slice(2);
const port = Number(args[0]);
if (!Number.isInteger(port) || port < 1) {
  console.error("FAIL args: usage: node mock-fuse.mjs PORT [--web DIR] [--disabled] [--third] [--delay MS]");
  process.exit(2);
}
const opt = (name) => { const i = args.indexOf(name); return i < 0 ? null : args[i + 1]; };
const webDir = path.resolve(opt("--web") || path.join(here, ".."));
const proxy = opt("--proxy");
const disabled = args.includes("--disabled");
const third = args.includes("--third");
const delay = Number(opt("--delay") || 35);

const NAME_RE = /^[a-z0-9][a-z0-9-]{0,31}$/;
const CHANNELS = ["text", "latent", "both"];
const SHARES = ["all", "answer"];
const PRESET_KEYS = ["name", "description", "speaker", "channel", "share", "max_member_tokens", "max_soft_rows", "prefix_wrap", "members"];
const MEMBER_KEYS = ["id", "weight", "resident", "system", "hidden_layer", "bridge"];

const members = [
  { id: "ornith15-9b", name: "Ornith 1.5 9B", family: "qwen35", engine_kind: "engine", engine: "~/.cache/baro/ornith-1.5-9b/engine",
    pack: "~/.cache/baro/ornith-1.5-9b/packs/kq", tokenizer: "", chat_template_file: "", source: "~/Models/ornith-1.5-9b/Ornith-1.5-9B.gguf",
    hidden: 4096, layers: 32, vocab: 248320, think: "tags", soft_pad_id: 248056, vram_gb: 8.9, env: {}, available: true },
  { id: "llama31-8b", name: "Llama 3.1 8B Instruct", family: "llama", engine_kind: "spark", engine: "~/.cache/baro/xfuse/llama31-8b/engine",
    pack: "~/.cache/baro/xfuse/llama31-8b/pack", tokenizer: "", chat_template_file: "", source: "~/Models/llama-3.1-8b-instruct-gguf/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
    hidden: 4096, layers: 32, vocab: 128256, think: "none", soft_pad_id: -1, vram_gb: 7.0, env: { BARO_SPEC: "0" }, available: true },
];
if (third) {
  members.push({ id: "forge1-e2b", name: "Forge-1 Gemma-4-E2B", family: "gemma4", engine_kind: "gemma4", engine: "~/.cache/baro/xfuse/forge1-e2b/engine",
    pack: "~/.cache/baro/xfuse/forge1-e2b/pack", tokenizer: "", chat_template_file: "", source: "~/Models/forge1-e2b/Forge-1-E2B-f16.gguf",
    hidden: 1536, layers: 35, vocab: 262144, think: "none", soft_pad_id: -1, vram_gb: 10.5, env: {}, available: false });
}

const presets = new Map();
const addPreset = (p) => presets.set(p.name, p);
addPreset({
  name: "qwen-llama", description: "Ornith-1.5-9B writes; Llama-3.1-8B thinks first.", speaker: "ornith15-9b", channel: "text", share: "all",
  max_member_tokens: 16000, max_soft_rows: 2048, prefix_wrap: "bare",
  members: [{ id: "llama31-8b", weight: 1.0, resident: true, system: "", hidden_layer: 30, bridge: "" }],
  source: "shipped", badge: "measured", arm_sha: "0123abcd",
  measured: { arm_sha: "0123abcd", date: "2026-12-03", commit: "e607b7b", receipt: "exchange/receipts/xfuse/x5/mock", n: 200, verdict: "below_text",
    correct: { speaker_alone: 121, text: 139, latent: 118, latent_shuffled: 117, latent_nocontent: 119, latent_random: 116 } },
});
addPreset({
  name: "qwen-llama-latent", description: "Same pair, bridge rows instead of notes.", speaker: "ornith15-9b", channel: "latent", share: "all",
  max_member_tokens: 16000, max_soft_rows: 2048, prefix_wrap: "bare",
  members: [{ id: "llama31-8b", weight: 1.0, resident: true, system: "", hidden_layer: 30, bridge: "/home/mario/.cache/baro/xfuse/llama31-8b-to-ornith15-9b/step-300.xbr" }],
  source: "shipped", badge: "unmeasured", measured: null, arm_sha: "4567ef01",
});

let loaded = null;
const log = [];
const note = (line) => { log.push(line); console.log(line); };

const json = (res, code, body) => {
  const s = JSON.stringify(body);
  res.writeHead(code, { "content-type": "application/json", "content-length": Buffer.byteLength(s) });
  res.end(s);
};
// error shape of the built baro-serve (checked with curl 2026-12-02): type = machine word, code = HTTP number, optional key
const err = (res, code, _type, word, message, extra = {}) => json(res, code, { error: { message, type: word, code, ...extra } });
const readBody = (req) => new Promise((ok) => { const c = []; req.on("data", (d) => c.push(d)); req.on("end", () => ok(Buffer.concat(c).toString("utf8"))); });
const sleep = (ms) => new Promise((ok) => setTimeout(ok, ms));
const memberById = (id) => members.find((m) => m.id === id);

function validate(name, body) {
  if (!NAME_RE.test(name)) return ["name", `name: '${name}' must match [a-z0-9][a-z0-9-]{0,31}`];
  if (typeof body !== "object" || body === null || Array.isArray(body)) return ["form", "body must be a JSON object"];
  for (const k of Object.keys(body)) if (!PRESET_KEYS.includes(k)) return ["form", `unknown key '${k}'`];
  if (body.name !== undefined && body.name !== name) return ["name", "name: body name differs from the path"];
  const sp = memberById(body.speaker);
  if (!sp) return ["speaker", `speaker: unknown member '${body.speaker}'`];
  if (!Array.isArray(body.members) || body.members.length < 1 || body.members.length > 3) return ["members", "members: 1 to 3 members required"];
  const seen = new Set();
  for (const m of body.members) {
    for (const k of Object.keys(m)) if (!MEMBER_KEYS.includes(k)) return ["members", `members: unknown key '${k}'`];
    if (!memberById(m.id)) return ["members", `members: unknown member '${m.id}'`];
    if (m.id === body.speaker) return ["speaker", `speaker: '${m.id}' is also listed under members`];
    if (seen.has(m.id)) return ["members", `members: '${m.id}' listed twice`];
    seen.add(m.id);
    if (typeof m.weight !== "number" || m.weight < 0) return ["members", "weight: a number >= 0 is required"];
  }
  if (!CHANNELS.includes(body.channel)) return ["channel", `channel: must be one of ${CHANNELS.join(", ")}`];
  if (body.channel !== "text" && sp.soft_pad_id < 0) return ["channel", `channel: speaker '${sp.id}' has soft_pad_id -1`];
  if (body.share !== undefined && !SHARES.includes(body.share)) return ["form", "share: must be all or answer"];
  if (body.max_member_tokens !== undefined && !(body.max_member_tokens >= 16000)) return ["form", "max_member_tokens: must be >= 16000"];
  return null;
}

async function fuseRoute(req, res, url) {
  if (disabled) return err(res, 404, "invalid_request_error", "fuse_disabled", "fusion is off on this server");
  const p = url.pathname;
  if (req.method === "GET" && p === "/v1/fuse/members") return json(res, 200, { object: "list", data: members });
  if (req.method === "GET" && p === "/v1/fuse/presets") return json(res, 200, { object: "list", data: [...presets.values()], loaded });
  if (req.method === "GET" && p === "/v1/fuse/status") return json(res, 200, status());
  if (req.method === "POST" && p === "/v1/fuse/unload") { loaded = null; note("POST /v1/fuse/unload"); return json(res, 200, status()); }
  if (req.method === "POST" && p === "/v1/fuse/load") {
    const text = await readBody(req);
    let body; try { body = JSON.parse(text); } catch { return err(res, 400, "invalid_request_error", "bad_json", "body is not JSON"); }
    note(`POST /v1/fuse/load ${text}`);
    const pr = presets.get(body.preset);
    if (!pr) return err(res, 404, "invalid_request_error", "fuse_preset_not_found", `preset '${body.preset}' not found`);
    if (pr.channel !== "text" && pr.members.some((m) => m.weight > 0 && !m.bridge)) return err(res, 409, "invalid_request_error", "fuse_bridge_missing", "bridge: member without a bridge file for channel " + pr.channel);
    await sleep(600);
    loaded = pr.name;
    return json(res, 200, status());
  }
  const m = p.match(/^\/v1\/fuse\/presets\/([^/]+)$/);
  if (m) {
    const name = decodeURIComponent(m[1]);
    if (req.method === "PUT") {
      const text = await readBody(req);
      note(`PUT /v1/fuse/presets/${name} ${text}`);
      let body; try { body = JSON.parse(text); } catch { return err(res, 400, "invalid_request_error", "bad_json", "body is not JSON"); }
      if (body && typeof body === "object" && "measured" in body) return err(res, 400, "invalid_request_error", "fuse_measured_not_writable", "measured is written only by the X5 gate");
      const cur = presets.get(name);
      if (cur && cur.source === "shipped") return err(res, 409, "invalid_request_error", "fuse_preset_readonly", `name: '${name}' is a shipped preset and read-only`);
      const bad = validate(name, body);
      if (bad) return err(res, 400, "invalid_request_error", "fuse_invalid", bad[1], bad[0] === "form" ? {} : { key: bad[0] === "members" ? "member[0].id" : bad[0] });
      const saved = {
        name, description: body.description || "", speaker: body.speaker, channel: body.channel, share: body.share || "all",
        max_member_tokens: body.max_member_tokens || 16000, max_soft_rows: body.max_soft_rows || 2048, prefix_wrap: body.prefix_wrap || "bare",
        members: body.members.map((x) => ({ id: x.id, weight: x.weight, resident: x.resident ?? true, system: x.system || "", hidden_layer: x.hidden_layer ?? (memberById(x.id).layers - 2), bridge: x.bridge || "" })),
        source: "user", badge: "unmeasured", measured: null, arm_sha: Math.random().toString(16).slice(2, 10),
      };
      presets.set(name, saved);
      return json(res, 200, saved);
    }
    if (req.method === "DELETE") {
      note(`DELETE /v1/fuse/presets/${name}`);
      const cur = presets.get(name);
      if (!cur) return err(res, 404, "invalid_request_error", "fuse_preset_not_found", `preset '${name}' not found`);
      if (cur.source === "shipped") return err(res, 409, "invalid_request_error", "fuse_preset_readonly", `name: '${name}' is a shipped preset and read-only`);
      presets.delete(name);
      if (loaded === name) loaded = null;
      return json(res, 200, { deleted: true });
    }
  }
  return err(res, 404, "invalid_request_error", "not_found", `no fuse route ${req.method} ${p}`);
}

function status() {
  const pr = loaded && presets.get(loaded);
  const engines = pr ? [
    { member: pr.speaker, role: "speaker", state: "ready", pid: 41001, tmax: 16384, kv: "int8", vram_mb: 9120, gtt_mb: 12 },
    ...pr.members.filter((m) => m.resident).map((m, i) => ({ member: m.id, role: "member", state: "ready", pid: 41002 + i, tmax: 16384, kv: "int8", vram_mb: 7210, gtt_mb: 4 })),
  ] : [];
  const used = 1900 + engines.reduce((n, e) => n + e.vram_mb, 0);
  return { loaded, engines, vram: { total_mb: 24560, used_mb: used, gtt_used_mb: 310 } };
}

const CHAT_KEYS = ["model", "messages", "stream", "max_tokens", "max_completion_tokens", "temperature", "top_p", "top_k", "min_p", "seed", "stop", "fuse"];

async function chat(req, res) {
  const text = await readBody(req);
  note(`POST /v1/chat/completions ${text.length > 600 ? text.slice(0, 600) + "..." : text}`);
  let body; try { body = JSON.parse(text); } catch { return err(res, 400, "invalid_request_error", "bad_json", "body is not JSON"); }
  const model = typeof body.model === "string" ? body.model : "";
  const isFuse = model.startsWith("fuse:");
  if (isFuse && disabled) return err(res, 404, "invalid_request_error", "fuse_disabled", "fusion is off on this server");
  if (isFuse) {
    for (const k of Object.keys(body)) if (!CHAT_KEYS.includes(k)) return err(res, 400, "invalid_request_error", "fuse_field_refused", `request field '${k}' is not read by a fuse model`);
  }
  const pr = isFuse ? presets.get(model.slice(5)) : null;
  if (isFuse && !pr) return err(res, 404, "invalid_request_error", "fuse_preset_not_found", `preset '${model.slice(5)}' not found`);
  if (isFuse) loaded = pr.name;
  res.writeHead(200, { "content-type": "text/event-stream", "cache-control": "no-cache" });
  let open = true;
  res.on("close", () => { open = false; });
  const id = "chatcmpl-" + Math.floor(Math.random() * 1e6);
  const base = { id, object: "chat.completion.chunk", created: Math.floor(Date.now() / 1000), model: model || "mock" };
  const send = async (o) => { if (open) res.write(`data: ${JSON.stringify({ ...base, ...o })}\n\n`); await sleep(delay); };
  const memberChunk = (member, phase, delta) => send({ choices: [], fuse: { member, phase, ...(delta === undefined ? {} : { delta }) } });
  const pieces = (s, n) => { const w = s.split(/(?<= )/); const out = []; for (let i = 0; i < w.length; i += n) out.push(w.slice(i, i + n).join("")); return out; };

  if (isFuse) {
    const mem = pr.members.filter((m) => m.weight > 0);
    for (const pm of mem) {
      const mm = memberById(pm.id);
      await memberChunk(pm.id, "start");
      for (const t of pieces("Let me work through the request step by step. First restate the question, then list what is known, then check each claim. ", 3)) await memberChunk(pm.id, "think", t);
      for (const t of pieces("Notes from " + mm.name + ": the key point is that 17 times 3 is 51, so the total is 51 plus 4, which is 55. ", 3)) await memberChunk(pm.id, "answer", t);
      if (pr.channel !== "text") await memberChunk(pm.id, "bridge");
      await memberChunk(pm.id, "done");
    }
    await send({ choices: [{ index: 0, delta: { role: "assistant" }, finish_reason: null }] });
    for (const t of pieces("Checking the notes against the question. ", 3)) await send({ choices: [{ index: 0, delta: { reasoning_content: t }, finish_reason: null }] });
    for (const t of pieces("The answer is **55**. The notes agree: 17 times 3 is 51, plus 4 gives 55.", 2)) await send({ choices: [{ index: 0, delta: { content: t }, finish_reason: null }] });
    const latent = pr.channel !== "text";
    await send({
      choices: [{ index: 0, delta: {}, finish_reason: "stop" }],
      fuse: {
        preset: pr.name, arm: pr.channel, channel: pr.channel, badge: pr.badge, arm_sha: pr.arm_sha,
        members: mem.map((pm) => ({
          id: pm.id, role: "member", prompt_tokens: 31, tokens: 96, tok_s: 71.4, tmax: 16384, kv: "int8", vram_mb: 7210,
          ...(latent ? { hidden_layer: pm.hidden_layer, hid_rows: 96, soft_rows: 42, truncated: false, bridge: pm.bridge, bridge_sha: "9f8e7d6c" } : {}),
        })),
        speaker: { id: pr.speaker, tmax: 16384, kv: "int8", vram_mb: 9120, prompt_tokens: 240, tokens: 31, tok_s: 118.2 },
        vram: { total_mb: 24560, used_mb: 18230, gtt_used_mb: 310 },
      },
    });
  } else {
    await send({ choices: [{ index: 0, delta: { role: "assistant" }, finish_reason: null }] });
    for (const t of pieces("Plain server reply: no fuse object anywhere in this stream.", 2)) await send({ choices: [{ index: 0, delta: { content: t }, finish_reason: null }] });
    await send({ choices: [{ index: 0, delta: {}, finish_reason: "stop" }] });
  }
  if (open) res.write("data: [DONE]\n\n");
  res.end();
}

const TYPES = { ".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8", ".webmanifest": "application/manifest+json", ".svg": "image/svg+xml" };
function shell(res, rel) {
  const file = path.join(webDir, rel);
  if (!file.startsWith(webDir + path.sep) || rel.startsWith("test/") || !fs.existsSync(file) || !fs.statSync(file).isFile()) {
    res.writeHead(404, { "content-type": "text/plain" }); res.end("not found"); return;
  }
  const h = { "content-type": TYPES[path.extname(file)] || "application/octet-stream" };
  if (rel === "sw.js") h["service-worker-allowed"] = "/";
  res.writeHead(200, h);
  res.end(fs.readFileSync(file));
}

http.createServer(async (req, res) => {
  const url = new URL(req.url, `http://${req.headers.host}`);
  const p = url.pathname;
  try {
    if (p === "/") return shell(res, "index.html");
    if (p.startsWith("/web/")) return shell(res, p.slice(5));
    if (proxy && p !== "/__mock/log") {
      const body = ["GET", "HEAD"].includes(req.method) ? undefined : await readBody(req);
      const up = await fetch(new URL(req.url, proxy), { method: req.method, headers: { "content-type": req.headers["content-type"] || "application/json" }, body });
      if (req.method !== "GET") note(`${req.method} ${req.url} ${body ? body.slice(0, 600) : ""} -> ${up.status}`);
      res.writeHead(up.status, { "content-type": up.headers.get("content-type") || "application/octet-stream" });
      if (up.body) { for await (const chunk of up.body) res.write(chunk); }
      return res.end();
    }
    if (p === "/health") return json(res, 200, { status: "ok", pack: "/mock/fuse-mock", engine_state: "ready", limits: { tmax: 16384 } });
    if (p === "/v1/models") {
      const data = [{ id: "mock", object: "model", created: 0, owned_by: "mojo-baro" }];
      if (!disabled) for (const n of presets.keys()) data.push({ id: `fuse:${n}`, object: "model", created: 0, owned_by: "mojo-baro-fuse" });
      return json(res, 200, { object: "list", data });
    }
    if (p === "/__mock/log") return json(res, 200, log);
    if (p.startsWith("/v1/fuse/")) return await fuseRoute(req, res, url);
    if (p === "/v1/chat/completions" && req.method === "POST") return await chat(req, res);
    if (p === "/v1/cancel" && req.method === "POST") { note("POST /v1/cancel " + await readBody(req)); return json(res, 200, { cancelled: true }); }
    res.writeHead(404, { "content-type": "text/plain" }); res.end("not found");
  } catch (e) {
    console.error("FAIL handler: " + (e && e.stack || e));
    if (!res.headersSent) err(res, 500, "server_error", "mock_failure", String(e));
    else res.end();
  }
}).listen(port, "127.0.0.1", () => console.log(`mock-fuse on http://127.0.0.1:${port}/ web=${webDir} disabled=${disabled} third=${third}`));
