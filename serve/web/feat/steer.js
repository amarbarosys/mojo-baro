"use strict";
// Item 27: steering presets. A preset is {name, bank, layer, row, scale}. When "send steer" is on, every chat
// request carries steer: {bank, layer, row, scale} (ChatReq.steer in serve/src/main.rs). The engine must run
// with BARO_STEER_SERVE=1; otherwise the server's own error text comes back and is shown as the reply.

const FIELDS = ["bank", "layer", "row", "scale"];
const clean = (p) => ({ name: String(p.name || "").slice(0, 60), bank: String(p.bank || ""), layer: Math.trunc(Number(p.layer) || 0), row: Math.trunc(Number(p.row) || 0), scale: Number(p.scale) || 0 });

export function steerBody(s) {
  return { bank: s.bank, layer: Math.trunc(Number(s.layer)), row: Math.trunc(Number(s.row)), scale: Number(s.scale) };
}

export function onRequest(ctx, body) {
  const s = ctx.state.steer;
  if (!s || !s.on || !s.bank) return;
  body.steer = steerBody(s);
}

export function mount(ctx, sec) {
  const { h, state, save } = ctx;
  state.steer = { on: false, bank: "", layer: 0, row: 0, scale: 1, ...(state.steer || {}) };
  state.presets = Array.isArray(state.presets) ? state.presets : [];
  const st = state.steer;
  const inp = (id, label, type, extra) => {
    const el = h("input", { id: "feat-steer-" + id, type, ...extra });
    el.value = st[id];
    return [h("label", { for: el.id, text: label }), el];
  };
  const [bl, bank] = inp("bank", "Bank (path of the steering bank file)", "text", { placeholder: "/path/to/bank.bin", autocomplete: "off", spellcheck: "false" });
  const [ll, layer] = inp("layer", "Layer", "number", { min: "0", step: "1" });
  const [rl, row] = inp("row", "Row in the bank", "number", { min: "0", step: "1" });
  const [sl, scale] = inp("scale", "Scale", "number", { step: "0.1" });
  const slide = h("input", { type: "range", min: "-8", max: "8", step: "0.1", "aria-label": "Scale slider" });
  slide.value = st.scale;
  const layerSlide = h("input", { type: "range", min: "0", max: "80", step: "1", "aria-label": "Layer slider" });
  layerSlide.value = st.layer;
  const on = h("input", { type: "checkbox", id: "feat-steer-on" });
  on.checked = Boolean(st.on);
  const live = h("code", { class: "feat-live" });
  const refresh = () => {
    live.textContent = st.on && st.bank ? JSON.stringify({ steer: steerBody(st) }) : st.on ? "steer is on but the bank field is empty: nothing is sent" : "steer off: requests carry no steer field";
  };
  const read = () => {
    st.on = on.checked;
    st.bank = bank.value.trim();
    st.layer = Number(layer.value) || 0;
    st.row = Number(row.value) || 0;
    st.scale = Number(scale.value) || 0;
    save();
    refresh();
  };
  slide.addEventListener("input", () => {
    scale.value = slide.value;
    read();
  });
  scale.addEventListener("input", () => {
    slide.value = scale.value;
  });
  layerSlide.addEventListener("input", () => {
    layer.value = layerSlide.value;
    read();
  });
  layer.addEventListener("input", () => {
    layerSlide.value = layer.value;
  });
  for (const el of [on, bank, layer, row, scale]) el.addEventListener("input", read);

  const sel = h("select", { id: "feat-steer-presets", "aria-label": "Saved presets" });
  const name = h("input", { id: "feat-steer-name", type: "text", placeholder: "preset name", autocomplete: "off" });
  const io = h("textarea", { id: "feat-steer-io", rows: "4", spellcheck: "false", placeholder: "preset JSON: export fills this box, paste here and press Import" });
  const msg = h("p", { class: "feat-note", role: "status" });
  const fill = () => {
    sel.replaceChildren(h("option", { value: "", text: state.presets.length ? "Pick a preset" : "No presets yet" }));
    for (const p of state.presets) sel.append(h("option", { value: p.name, text: `${p.name} (L${p.layer} r${p.row} x${p.scale})` }));
  };
  const apply = (p) => {
    Object.assign(st, { bank: p.bank, layer: p.layer, row: p.row, scale: p.scale });
    bank.value = p.bank;
    layer.value = layerSlide.value = p.layer;
    row.value = p.row;
    scale.value = slide.value = p.scale;
    read();
  };
  const btn = (text, fn, cls) => h("button", { type: "button", class: "feat-btn " + (cls || ""), text, onclick: fn });
  sec.append(
    h("h3", { text: "Steering presets" }),
    h("p", { class: "feat-note", text: "Adds a learned direction to the residual stream while the model writes. A preset names a bank file, a layer, a row in the bank and a scale (negative scales push away). The engine must run with BARO_STEER_SERVE=1, otherwise the server refuses the request and its error text is shown as the reply." }),
    h("label", { class: "feat-check", for: "feat-steer-on" }, on, " Send steer with every chat request"),
    h("div", { class: "feat-form" }, bl, bank, ll, layer, layerSlide, rl, row, sl, scale, slide),
    h("div", { class: "feat-sub2", text: "Request field sent" }),
    live,
    h("div", { class: "feat-sub2", text: "Presets (saved in this browser)" }),
    h("div", { class: "feat-row" }, name, btn("Save", () => {
      const nm = name.value.trim();
      if (!nm) {
        msg.textContent = "Give the preset a name first.";
        return;
      }
      const p = clean({ name: nm, ...st });
      const i = state.presets.findIndex((x) => x.name === nm);
      if (i >= 0) state.presets[i] = p;
      else state.presets.push(p);
      save();
      fill();
      sel.value = nm;
      msg.textContent = `Saved "${nm}".`;
    })),
    h("div", { class: "feat-row" }, sel, btn("Load", () => {
      const p = state.presets.find((x) => x.name === sel.value);
      if (p) {
        apply(p);
        name.value = p.name;
        msg.textContent = `Loaded "${p.name}".`;
      }
    }), btn("Delete", () => {
      state.presets = state.presets.filter((x) => x.name !== sel.value);
      save();
      fill();
      msg.textContent = "Deleted.";
    }, "danger")),
    h("div", { class: "feat-row" }, btn("Export", () => {
      io.value = JSON.stringify(state.presets, null, 1);
      msg.textContent = `${state.presets.length} preset(s) in the box below. Copy it.`;
    }), btn("Import", () => {
      try {
        const xs = JSON.parse(io.value);
        if (!Array.isArray(xs)) throw new Error("expected a JSON list of presets");
        let n = 0;
        for (const x of xs) {
          if (!x || typeof x !== "object" || !x.name || !FIELDS.every((f) => f in x)) continue;
          const p = clean(x);
          const i = state.presets.findIndex((y) => y.name === p.name);
          if (i >= 0) state.presets[i] = p;
          else state.presets.push(p);
          n++;
        }
        save();
        fill();
        msg.textContent = `Imported ${n} preset(s).`;
      } catch (e) {
        msg.textContent = "Import failed: " + e.message;
      }
    })),
    io,
    msg,
  );
  fill();
  refresh();
}
