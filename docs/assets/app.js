// ReTone project page: bundled script (all modules of the page in one classic script, so that index.html also
// opens from disk).
(function () {
"use strict";
const __m = {};
// ---- src/js/util.js
__m.util = (function () {
// Small DOM / scale / formatting helpers shared by every figure. No dependencies.

const NS = "http://www.w3.org/2000/svg";

function h(tag, attrs = {}, ...kids) {
  const el = document.createElement(tag);
  setAttrs(el, attrs);
  append(el, kids);
  return el;
}

function s(tag, attrs = {}, ...kids) {
  const el = document.createElementNS(NS, tag);
  setAttrs(el, attrs);
  append(el, kids);
  return el;
}

function setAttrs(el, attrs) {
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k === "class") el.setAttribute("class", v);
    else if (k === "text") el.textContent = v;
    else if (k === "html") el.innerHTML = v;                 // only ever used with literals written in this repo
    else if (k === "style" && typeof v === "object") {
      for (const [p, val] of Object.entries(v)) {
        if (val == null) continue;
        if (p.startsWith("--")) el.style.setProperty(p, val); else el.style[p] = val;
      }
    }
    else if (k.startsWith("on") && typeof v === "function") el.addEventListener(k.slice(2), v);
    else if (k === "dataset") Object.assign(el.dataset, v);
    else el.setAttribute(k, v === true ? "" : v);
  }
}

function append(el, kids) {
  for (const k of kids.flat(Infinity)) {
    if (k == null || k === false) continue;
    el.append(k.nodeType ? k : document.createTextNode(String(k)));
  }
}

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const lerp = (a, b, t) => a + (b - a) * t;

function linear(d0, d1, r0, r1) {
  const f = (x) => r0 + ((x - d0) / (d1 - d0)) * (r1 - r0);
  f.invert = (y) => d0 + ((y - r0) / (r1 - r0)) * (d1 - d0);
  f.domain = [d0, d1];
  f.range = [r0, r1];
  return f;
}

function logScale(d0, d1, r0, r1) {
  const l0 = Math.log(d0), l1 = Math.log(d1);
  const f = (x) => r0 + ((Math.log(Math.max(x, 1e-9)) - l0) / (l1 - l0)) * (r1 - r0);
  f.invert = (y) => Math.exp(l0 + ((y - r0) / (r1 - r0)) * (l1 - l0));
  f.domain = [d0, d1];
  f.range = [r0, r1];
  return f;
}

function fmt(x, nd = 1) {
  if (x == null || Number.isNaN(x)) return "–";
  return Number(x).toLocaleString("en-US", { minimumFractionDigits: nd, maximumFractionDigits: nd });
}
const fx = (x, nd = 2) => (x == null || Number.isNaN(x) ? "–" : `${Number(x).toFixed(nd)}×`);
const signed = (x, nd = 1) => (x == null ? "–" : `${x > 0 ? "+" : x < 0 ? "−" : "±"}${Math.abs(x).toFixed(nd)}`);

/** Path "d" for a polyline; null / NaN values break the line. */
function path(xs, ys, sx, sy) {
  let d = "", pen = false;
  for (let i = 0; i < xs.length; i++) {
    const y = ys[i];
    if (y == null || Number.isNaN(y)) { pen = false; continue; }
    d += `${pen ? "L" : "M"}${sx(xs[i]).toFixed(1)} ${sy(y).toFixed(1)}`;
    pen = true;
  }
  return d;
}

/** Closed band between lo and hi (arrays aligned with xs; nulls end the band). */
function bandPath(xs, lo, hi, sx, sy) {
  let d = "", run = [];
  const flush = () => {
    if (run.length > 1) {
      d += "M" + run.map((i) => `${sx(xs[i]).toFixed(1)} ${sy(hi[i]).toFixed(1)}`).join("L");
      d += "L" + run.slice().reverse().map((i) => `${sx(xs[i]).toFixed(1)} ${sy(lo[i]).toFixed(1)}`).join("L") + "Z";
    }
    run = [];
  };
  for (let i = 0; i < xs.length; i++) {
    if (lo[i] == null || hi[i] == null) flush(); else run.push(i);
  }
  flush();
  return d;
}

// ------------------------------------------------------------------------------------------------ tooltip
const tipEl = () => document.getElementById("tip");
const tip = {
  /** rows: [{c: css color | null, v: "value", k: "label"}]; head: string */
  show(evt, head, rows = []) {
    const el = tipEl();
    el.replaceChildren();
    if (head) el.append(h("div", { class: "th", text: head }));
    for (const r of rows) {
      el.append(h("div", { class: "tr" }, r.c ? h("i", { style: { color: r.c } }) : null, h("b", { text: r.v }), h("span", { text: r.k })));
    }
    el.classList.add("show");
    tip.move(evt);
  },
  move(evt) {
    const el = tipEl();
    const pad = 14, w = el.offsetWidth, hh = el.offsetHeight;
    let x = evt.clientX + pad, y = evt.clientY + pad;
    if (x + w > innerWidth - 6) x = evt.clientX - w - pad;
    if (y + hh > innerHeight - 6) y = evt.clientY - hh - pad;
    el.style.left = `${Math.max(6, x)}px`;
    el.style.top = `${Math.max(6, y)}px`;
  },
  hide() { tipEl().classList.remove("show"); },
};

/** Attach hover + keyboard-focus tooltip to a mark. get() -> [head, rows]. */
function hover(el, get) {
  el.addEventListener("pointerenter", (e) => tip.show(e, ...get()));
  el.addEventListener("pointermove", (e) => tip.move(e));
  el.addEventListener("pointerleave", () => tip.hide());
  el.addEventListener("focus", () => {
    const r = el.getBoundingClientRect();
    tip.show({ clientX: r.left + r.width / 2, clientY: r.top }, ...get());
  });
  el.addEventListener("blur", () => tip.hide());
  return el;
}

// ------------------------------------------------------------------------------------------------ controls
/** Segmented control. items: [{id, label, small?}] ; returns {set(id), el}. */
function segmented(root, items, value, onChange) {
  root.replaceChildren();
  const btns = new Map();
  for (const it of items) {
    const b = h("button", { type: "button", "aria-pressed": String(it.id === value), title: it.title || null,
      onclick: () => { api.set(it.id); onChange(it.id); } }, it.label, it.small ? h("small", { text: it.small }) : null);
    btns.set(it.id, b);
    root.append(b);
  }
  const api = {
    el: root,
    set(id) { for (const [k, b] of btns) b.setAttribute("aria-pressed", String(k === id)); },
  };
  return api;
}

function legend(root, items) {
  root.replaceChildren(...items.map((it) =>
    h("span", { class: "key" }, h("span", { class: `sw ${it.shape || ""}`, style: { color: it.c, background: it.shape === "hollow" ? null : it.c } }), it.label)));
}

function table(root, head, rows, opts = {}) {
  const t = h("table", { class: "data" });
  t.append(h("thead", {}, h("tr", {}, head.map((x) => h("th", { text: x })))));
  const tb = h("tbody");
  for (const r of rows) {
    tb.append(h("tr", {}, r.map((c, i) => {
      const o = c != null && typeof c === "object" ? c : { v: c };
      return h("td", { class: [o.best ? "best" : "", i === 0 && o.sub ? "sub" : ""].join(" ").trim() || null, text: o.v == null ? "–" : String(o.v) });
    })));
  }
  t.append(tb);
  root.replaceChildren(t);
  if (opts.note) root.append(h("p", { class: "muted", style: { margin: "8px 0 0", fontSize: "12px" }, text: opts.note }));
}

/** Run fn the first time el comes near the viewport. */
function whenVisible(el, fn, margin = "600px") {
  if (!("IntersectionObserver" in window) || new URLSearchParams(location.search).has("eager")) { fn(); return; }
  const io = new IntersectionObserver((es) => {
    if (es.some((e) => e.isIntersecting)) { io.disconnect(); fn(); }
  }, { rootMargin: margin });
  io.observe(el);
}

/** Re-run draw(width) when the element's width changes. */
function responsive(el, draw) {
  let last = -1;
  const run = () => {
    const w = Math.round(el.clientWidth);
    if (w >= 120 && w !== last) { last = w; draw(w); }      // below that there is nothing sensible to draw (window being resized or hidden)
  };
  if ("ResizeObserver" in window) new ResizeObserver(run).observe(el);
  else addEventListener("resize", run);
  run();
  return run;
}

// ------------------------------------------------------------------------------------------------ data
// Data files are loaded by <script> injection, not fetch(): a page opened straight from disk (file://) may not
// fetch its neighbours, but it may run them.  tools/bundle.py writes docs/data/**/X.js next to every X.json as
//   __retoneData("data/.../X.json", {...});
// Every data and media URL carries the build id, so a browser never shows a stale copy of a file whose content
// changed under the same name (re-encoded clip, new poster).  tools/bundle.py substitutes the id.
const BUILD = "eabcae0e7e";
const asset = (url) => (BUILD.startsWith("__") ? url : `${url}?v=${BUILD}`);

const waiting = new Map();
window.__retoneData = (key, value) => { waiting.get(key)?.(value); waiting.delete(key); };
function loadData(path) {
  return new Promise((resolve, reject) => {
    waiting.set(path, resolve);
    const el = document.createElement("script");
    el.src = asset(path.replace(/\.json$/, ".js"));
    el.async = true;
    el.onerror = () => { waiting.delete(path); reject(new Error(`could not load ${el.src}`)); };
    el.onload = () => el.remove();
    document.head.append(el);
  });
}

const ICON = {
  ok: '<svg viewBox="0 0 12 12" aria-hidden="true"><path d="M2 6.4l2.6 2.6L10 3.4" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>',
  fail: '<svg viewBox="0 0 12 12" aria-hidden="true"><path d="M2.5 2.5l7 7M9.5 2.5l-7 7" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/></svg>',
  play: '<svg viewBox="0 0 12 12" width="12" height="12" aria-hidden="true"><path d="M3 1.5v9l7.5-4.5z" fill="currentColor"/></svg>',
  pause: '<svg viewBox="0 0 12 12" width="12" height="12" aria-hidden="true"><path d="M2.5 1.5h2.6v9H2.5zM6.9 1.5h2.6v9H6.9z" fill="currentColor"/></svg>',
  replay: '<svg viewBox="0 0 12 12" width="12" height="12" aria-hidden="true"><path d="M6 2a4 4 0 1 1-3.7 2.5" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/><path d="M1.2 1.6v3.2h3.2" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg>',
  bigplay: '<svg viewBox="0 0 24 24" width="22" height="22" aria-hidden="true"><path d="M7 4v16l13-8z" fill="#fff"/></svg>',
};

const COLORS = {
  light: { R: "#6a4690", F: "#bf7d16", TAM: "#16917f", Res: "#3a78c9", O: "#8f8a96", T: "#b9a5d4", ink: "#1f1b24", muted: "#736d7b", rule: "#d6d1da", surface: "#fbfaf8", fail: "#b3382c" },
  dark: { R: "#9a78cc", F: "#c08424", TAM: "#1fa08a", Res: "#5a8ee0", O: "#8a8394", T: "#6d5a8c", ink: "#ece8f0", muted: "#9d95a8", rule: "#372f42", surface: "#1e1925", fail: "#e2695c" },
  rampLight: ["#b9a5d4", "#9a80bd", "#7b5ca3", "#5d3d85", "#40255e"],
  rampDark: ["#5b3f80", "#7a5aa6", "#9a7bc6", "#baa0e0", "#dcc9f5"],
};
const ARM_NAME = { original: "Original gains", fixed: "Tuned fixed table", retone: "ReTone" };
const ARM_KEY = { original: "O", fixed: "F", retone: "R" };
return { NS, h, s, $, $$, clamp, lerp, linear, logScale, fmt, fx, signed, path, bandPath, tip, hover, segmented, legend, table, whenVisible, responsive, asset, loadData, ICON, COLORS, ARM_NAME, ARM_KEY };
})();

// ---- src/js/stage.js
__m.stage = (function () {
// Stage: N video panes locked to one motion clock, with 50 Hz telemetry strips underneath.
//
// Time base. Every clip on this site is cut so that  t_video = t_motion + 1.00 s.  The stage keeps a single
// t_motion; the longest playing clip is the master clock and the others are slaved to it (soft rate nudges, hard
// re-seek beyond 120 ms).  Telemetry is indexed directly:  sample i  <=>  t_motion = t0 + i * dt.

const { h, s, clamp, linear, logScale, path, ICON, asset } = __m.util;

const stages = new Set();
const SPEEDS = [1, 0.5, 0.25];

function sample(tele, key, t) {
  if (!tele) return null;
  const a = tele.series[key];
  if (!a) return null;
  const i = Math.round((t - tele.t0) / tele.dt);
  if (i < 0) return a[0];
  if (i >= a.length) return null;
  return a[i];
}

function createStage(root, cfg) {
  const dark = cfg.theme === "dark";
  const [T0, T1] = cfg.tRange;
  const [V0, V1] = cfg.videoRange;
  const panes = cfg.panes.map((p) => ({ ...p, off: p.videoT0 ?? 1.0, seeking: false, pending: null, ended: false, loaded: false }));
  let t = V0, playing = false, raf = 0, rate = 1, started = false, dragging = false, hoverT = null, lastTs = 0, destroyed = false;
  let W = 0, sx = linear(T0, T1, 0, 1);

  root.replaceChildren();
  const el = h("div", { class: `stage ${dark ? "dark" : ""}` });
  root.append(el);

  // ---------------------------------------------------------------- panes
  const panesEl = h("div", { class: `panes n${panes.length}${cfg.wide ? " wide" : ""}` });
  el.append(panesEl);
  panesEl.style.setProperty("--n", String(panes.length));
  panesEl.style.setProperty("--ar", cfg.aspect || "1 / 1");
  for (const p of panes) {
    p.video = h("video", { muted: true, playsinline: true, preload: "none", "aria-label": `${p.title}: ${p.sub || ""}`, tabindex: "-1" });
    p.video.muted = true;
    p.video.disablePictureInPicture = true;
    p.posterEl = h("img", { class: "poster", src: asset(p.poster), alt: "", decoding: "async" });
    p.gaugeEl = h("b", { text: "" });
    p.verdictEl = h("span", { class: `st ${p.ok ? "ok" : "fail"}`, html: (p.ok ? ICON.ok : ICON.fail) });
    p.verdictEl.append(document.createTextNode(p.verdict || ""));
    p.el = h("div", { class: `pane ${p.sim ? "sim" : ""}`, style: { "--c": p.color }, "data-pane": String(panes.indexOf(p)) },
      h("div", { class: "vid" }, p.posterEl, p.video, h("div", { class: "stopped" })),
      h("div", { class: "cap-top" },
        h("div", {}, h("div", { class: "who" }, h("span", { class: "chip" }), p.title), p.sub ? h("div", { class: "what", text: p.sub }) : null),
        p.gauge ? h("div", { class: "gauge" }, p.gaugeEl, p.gauge.label) : null),
      h("div", { class: "verdict" }, p.verdictEl, p.note ? h("span", { text: p.note, style: { opacity: ".85" } }) : null));
    panesEl.append(p.el);
    p.video.addEventListener("seeked", () => {
      p.seeking = false;
      if (p.pending != null) { const x = p.pending; p.pending = null; seekPane(p, x); }
    });
    p.video.addEventListener("loadeddata", () => { p.loaded = true; p.el.classList.add("ready"); });
    p.video.addEventListener("error", () => { p.failed = true; });
  }
  // one play button over the whole pane row
  const bigplay = h("button", { class: "bigplay", type: "button", "aria-label": "Play", html: `<span>${ICON.bigplay}</span>`, onclick: () => play() });
  panesEl.append(bigplay);

  // ---------------------------------------------------------------- transport
  const playBtn = h("button", { type: "button", "aria-label": "Play", html: ICON.play, onclick: () => (playing ? pause() : play()) });
  const clock = h("div", { class: "clock" });
  const speedBtns = SPEEDS.map((v) => h("button", { type: "button", "aria-pressed": String(v === 1), text: v === 1 ? "1×" : v === 0.5 ? "½×" : "¼×",
    title: "Playback speed", onclick: () => setRate(v) }));
  el.append(h("div", { class: "transport" }, playBtn, clock,
    h("span", { class: "hint", text: cfg.hint || "Drag the strips to scrub · space to play" }), h("div", { class: "sp" }, speedBtns)));

  // which clip a line belongs to: the same short label and colour sit on the clip, in the key and beside each readout;
  // pointing at a clip (or at its readout) brings its lines forward
  const labelled = panes.some((p) => p.short);
  const focus = (i) => { if (i == null) delete el.dataset.focus; else el.dataset.focus = String(i); };
  if (labelled) {
    el.style.setProperty("--gr", `${Math.round(96 + 6.4 * Math.max(...panes.map((p) => (p.short || "").length)))}px`);
    el.append(h("div", { class: "key" }, panes.map((p, i) => h("span", { style: { "--c": p.color }, "data-pane": String(i) }, h("i"), p.short || p.title))));
    panesEl.addEventListener("pointermove", (e) => {
      if (e.pointerType === "touch") return;
      const i = panes.findIndex((p) => { const r = p.el.getBoundingClientRect(); return e.clientX >= r.left && e.clientX < r.right && e.clientY >= r.top && e.clientY < r.bottom; });
      focus(i < 0 ? null : i);
    });
    panesEl.addEventListener("pointerleave", () => focus(null));
  }

  // ---------------------------------------------------------------- strips
  const stripsEl = h("div", { class: "strips", tabindex: "0", role: "slider", "aria-label": "Motion time", "aria-valuemin": V0, "aria-valuemax": V1 });
  const playhead = h("div", { class: "playhead" });
  const hoverline = h("div", { class: "hoverline" });
  el.append(stripsEl);
  const strips = (cfg.strips || []).map((sp) => {
    const svg = s("svg", { preserveAspectRatio: "none" });
    const plot = h("div", { class: "plot", style: { height: `${sp.height || 84}px` } }, svg);
    const read = h("div", { class: "read" });
    const rows = sp.lines.map((ln) => {
      const v = h("span", { text: "–" });
      const short = ln.short || panes[ln.pane]?.short;
      const rowEl = h("div", { style: { "--c": ln.color }, "data-pane": ln.pane != null ? String(ln.pane) : null }, h("i"), short ? h("em", { text: short }) : null, v);
      if (labelled && ln.pane != null) {
        rowEl.addEventListener("pointerenter", (e) => { if (e.pointerType !== "touch") focus(ln.pane); });
        rowEl.addEventListener("pointerleave", () => focus(null));
      }
      read.append(rowEl);
      return v;
    });
    const row = h("div", { class: "strip" },
      h("div", { class: "meta" }, h("div", { class: "nm", text: sp.name }), h("div", { class: "un", text: sp.unit || "" })), plot, read);
    stripsEl.append(row);
    return { ...sp, svg, plot, rows };
  });
  let heat = null;
  if (cfg.heat) {
    const cv = h("canvas");
    const rowsEl = h("div", { class: "rows", style: { height: `${cfg.heat.height || 96}px` } }, cv);
    heat = { ...cfg.heat, cv, rowsEl };
    const heatEl = h("div", { class: "heat" },
      h("div", { class: "meta" }, h("div", { class: "nm", text: cfg.heat.name }), h("div", { class: "un", text: cfg.heat.unit || "" })), rowsEl,
      h("div", { class: "scale" }, h("div", { class: "bar" }), h("div", { class: "lb" }, h("span", { text: "⅓×" }), h("span", { text: "1×" }), h("span", { text: "3×" }))));
    stripsEl.append(heatEl);
    drawHeat();
  }
  const ticksEl = h("div", { class: "ticks" });
  stripsEl.append(h("div", { class: "axis" }, h("div", { class: "lab", text: "motion time (s)" }), ticksEl, h("div")), hoverline, playhead);

  function plotLeft() { return strips.length ? strips[0].plot.offsetLeft : (heat ? heat.rowsEl.offsetLeft : 0); }

  function layout() {
    const ref = strips.length ? strips[0].plot : heat?.rowsEl;
    if (!ref) return;
    W = ref.clientWidth;
    if (!W) return;
    sx = linear(T0, T1, 0, W);
    ticksEl.replaceChildren();
    const step = W < 420 ? 3 : (T1 - T0) > 14 ? 2 : 1;
    for (let k = Math.ceil(T0); k <= T1; k++) {
      if (k % step !== 0) continue;
      ticksEl.append(h("span", { style: { left: `${sx(k)}px` }, text: String(k) }));
    }
    strips.forEach((sp, i) => drawStrip(sp, i === 0));
    renderTime();
  }

  function drawStrip(sp, first) {
    const H = sp.height || 84, svg = sp.svg, pad = 7;
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svg.replaceChildren();
    const [d0, d1] = sp.domain;
    const sy = sp.scale === "log" ? logScale(d0, d1, H - pad, pad) : linear(d0, d1, H - pad, pad);
    sp.sy = sy;
    // hold before the clip starts
    if (V0 > T0) {
      const g = s("g", { class: "g-pre" }, s("rect", { x: 0, y: 0, width: sx(V0), height: H }));
      if (first && sx(V0) > 70) g.append(s("text", { x: 5, y: 11, text: "hold · no video" }));
      svg.append(g);
    }
    const grid = s("g", { class: "g-grid" });
    for (let k = Math.ceil(T0); k <= T1; k += 2) grid.append(s("line", { x1: sx(k), x2: sx(k), y1: 0, y2: H }));
    for (const y of sp.ticks || []) grid.append(s("line", { x1: 0, x2: W, y1: sy(y), y2: sy(y) }));
    svg.append(grid);
    const yt = s("g", { class: "g-ytick" });
    for (const y of sp.ticks || []) yt.append(s("text", { x: W - 3, y: sy(y) - 2.5, "text-anchor": "end", text: (sp.tickFmt || String)(y) }));
    svg.append(yt);
    for (const rf of sp.refs || []) {
      svg.append(s("g", { class: "g-ref" }, s("line", { x1: 0, x2: W, y1: sy(rf.y), y2: sy(rf.y) }),
        rf.label ? s("text", { x: sx(V0) + 5, y: sy(rf.y) - 3, text: rf.label }) : null));
    }
    for (const ev of cfg.events || []) {
      const g = s("g", { class: "g-ev" }, s("line", { x1: sx(ev.t), x2: sx(ev.t), y1: 0, y2: H }));
      if (first && ev.label) {
        const right = sx(ev.t) > W * 0.62;
        g.append(s("text", { x: sx(ev.t) + (right ? -4 : 4), y: H - 5, "text-anchor": right ? "end" : "start", text: ev.label }));
      }
      svg.append(g);
    }
    for (const p of panes) {
      if (p.stopT != null && p.stopT <= T1) svg.append(s("g", { class: "g-stop" }, s("line", { x1: sx(p.stopT), x2: sx(p.stopT), y1: 0, y2: H, stroke: p.color })));
    }
    for (const ln of sp.lines) {
      const tele = ln.tele || panes[ln.pane]?.tele;
      const arr = tele?.series[ln.key];
      if (!arr) continue;
      const n = arr.length, step = Math.max(1, Math.floor(n / Math.max(200, W * 1.5)));
      const xs = [], ys = [];
      for (let i = 0; i < n; i += step) {
        const tt = tele.t0 + i * tele.dt;
        if (tt < T0 || tt > T1) continue;
        xs.push(tt); ys.push(clamp(arr[i], d0, d1));
      }
      svg.append(s("path", { class: `series ${ln.thin ? "thin" : ""}`, d: path(xs, ys, sx, sy), stroke: ln.color,
        "stroke-dasharray": ln.dash || null, "data-pane": ln.pane != null ? String(ln.pane) : null }));
    }
  }

  function drawHeat() {
    const tele = heat.tele, data = heat.data, rows = data.length, cols = Math.round((T1 - T0) / tele.dt);
    const cv = heat.cv;
    cv.width = cols; cv.height = rows;
    const ctx = cv.getContext("2d"), img = ctx.createImageData(cols, rows);
    const off = Math.round((tele.t0 - T0) / tele.dt), L3 = Math.log(3);
    const base = dark ? [38, 32, 48] : [236, 233, 238];
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const i = c - off, k = (r * cols + c) * 4;
        let rgb = base;
        if (i >= 0 && i < data[r].length) {
          const u = clamp(Math.log(Math.max(data[r][i], 1) / 100) / L3, -1, 1);       // -1 .. 1 on a log scale, 0 = nominal
          const mid = dark ? [58, 52, 68] : [217, 214, 220];
          const end = u >= 0 ? [194, 86, 43] : [47, 116, 168];
          const a = Math.pow(Math.abs(u), 0.8);
          rgb = [mid[0] + (end[0] - mid[0]) * a, mid[1] + (end[1] - mid[1]) * a, mid[2] + (end[2] - mid[2]) * a];
        }
        img.data[k] = rgb[0]; img.data[k + 1] = rgb[1]; img.data[k + 2] = rgb[2]; img.data[k + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
    heat.rowsEl.querySelectorAll(".jl").forEach((x) => x.remove());
    const hh = (heat.height || 96) / rows;
    heat.labels.forEach((lb, r) => heat.rowsEl.append(h("span", { class: "jl", style: { top: `${r * hh + hh / 2 - 6}px` }, text: lb })));
  }

  // ---------------------------------------------------------------- time → screen
  function renderTime() {
    const shown = hoverT != null && !dragging && !playing ? hoverT : t;
    playhead.style.transform = `translateX(${plotLeft() + sx(t)}px)`;
    clock.replaceChildren(h("span", { text: "t = " }), h("b", { text: (t >= 0 ? "+" : "−") + Math.abs(t).toFixed(2) }), h("span", { text: " s" }));
    stripsEl.setAttribute("aria-valuenow", t.toFixed(2));
    for (const sp of strips) {
      sp.lines.forEach((ln, i) => {
        const tele = ln.tele || panes[ln.pane]?.tele;
        const v = sample(tele, ln.key, shown);
        sp.rows[i].textContent = v == null ? "–" : (sp.fmt || ((x) => x.toFixed(2)))(v);
        sp.rows[i].className = v == null ? "na" : "";
      });
    }
    for (const p of panes) {
      if (p.gauge) {
        const v = sample(p.tele, p.gauge.key, t);
        p.gaugeEl.textContent = v == null ? "–" : (p.gauge.fmt || ((x) => `${x.toFixed(2)}×`))(v);
      }
      p.el.classList.toggle("is-stopped", p.stopT != null && t >= p.stopT);
    }
  }

  // ---------------------------------------------------------------- video control
  function ensureLoaded() {
    for (const p of panes) {
      if (!p.video.getAttribute("src")) {
        p.video.setAttribute("src", asset(p.src));
        p.video.preload = "auto";
        p.video.load();
      }
    }
  }

  function seekPane(p, vt) {
    const v = p.video;
    const dur = p.videoDur || v.duration || 0;
    const target = clamp(vt, 0, Math.max(0, dur - 0.04));
    if (v.readyState < 1) { v.addEventListener("loadedmetadata", () => seekPane(p, target), { once: true }); return; }
    if (p.seeking) { p.pending = target; return; }
    if (Math.abs(v.currentTime - target) < 0.004) return;
    p.seeking = true;
    try { v.currentTime = target; } catch { p.seeking = false; }
  }

  function seek(tt, { load = true } = {}) {
    t = clamp(tt, V0, V1);
    if (load) ensureLoaded();
    for (const p of panes) {
      if (load) seekPane(p, t + p.off);
      p.ended = t + p.off >= (p.videoDur || 1e9) - 0.04;
    }
    renderTime();
  }

  function master() {
    let best = null;
    for (const p of panes) {
      if (p.failed) continue;
      if (t + p.off < (p.videoDur || 1e9) - 0.06 && (!best || (p.videoDur || 0) > (best.videoDur || 0))) best = p;
    }
    return best;
  }

  function tick(ts) {
    if (!playing || destroyed) return;
    const dtWall = lastTs ? (ts - lastTs) / 1000 : 0;
    lastTs = ts;
    const m = master();
    if (m && m.video.readyState >= 2 && !m.video.paused && !m.seeking) t = m.video.currentTime - m.off;
    else if (!m || m.failed) t += dtWall * rate;                // no clip left to follow (all ended or missing): free-run
    for (const p of panes) {
      const v = p.video, want = t + p.off, dur = p.videoDur || v.duration || 1e9;
      if (want >= dur - 0.05) {
        if (!v.paused) v.pause();
        continue;
      }
      if (v.paused && v.readyState >= 2) v.play().catch(() => {});
      if (p === m || v.readyState < 2) continue;
      const drift = v.currentTime - want;
      if (Math.abs(drift) > 0.12) seekPane(p, want);
      else v.playbackRate = clamp(rate * (1 - drift * 0.8), rate * 0.9, rate * 1.1);
    }
    if (t >= V1 - 0.02) {
      if (cfg.loop) { seek(V0); for (const p of panes) p.video.play().catch(() => {}); }
      else { pause(); t = V1; renderTime(); playBtn.innerHTML = ICON.replay; playBtn.setAttribute("aria-label", "Replay"); return; }
    }
    renderTime();
    raf = requestAnimationFrame(tick);
  }

  function play() {
    if (destroyed) return;
    for (const o of stages) if (o !== api && !o.cfg.ambient) o.pause();
    ensureLoaded();
    if (!started) { started = true; el.classList.add("started"); }
    if (t >= V1 - 0.05) seek(V0);
    else for (const p of panes) seekPane(p, t + p.off);
    playing = true; lastTs = 0;
    for (const p of panes) {
      p.video.playbackRate = rate;
      if (t + p.off < (p.videoDur || 1e9) - 0.05) p.video.play().catch(() => {});
    }
    playBtn.innerHTML = ICON.pause; playBtn.setAttribute("aria-label", "Pause");
    cancelAnimationFrame(raf);
    raf = requestAnimationFrame(tick);
  }

  function pause() {
    playing = false;
    cancelAnimationFrame(raf);
    for (const p of panes) if (!p.video.paused) p.video.pause();
    playBtn.innerHTML = ICON.play; playBtn.setAttribute("aria-label", "Play");
  }

  function setRate(v) {
    rate = v;
    speedBtns.forEach((b, i) => b.setAttribute("aria-pressed", String(SPEEDS[i] === v)));
    for (const p of panes) p.video.playbackRate = v;
  }

  // ---------------------------------------------------------------- pointer + keys
  const tAt = (e) => sx.invert(clamp(e.clientX - stripsEl.getBoundingClientRect().left - plotLeft(), 0, W));
  stripsEl.addEventListener("pointerdown", (e) => {
    if (e.button !== undefined && e.button !== 0) return;
    dragging = true; hoverT = null;
    stripsEl.setPointerCapture?.(e.pointerId);
    if (!started) { started = true; el.classList.add("started"); }
    pause();
    seek(tAt(e));
  });
  stripsEl.addEventListener("pointermove", (e) => {
    const tt = tAt(e);
    hoverline.style.transform = `translateX(${plotLeft() + sx(tt)}px)`;
    if (dragging) seek(tt);
    else if (!playing) { hoverT = clamp(tt, T0, T1); renderTime(); }
  });
  const end = () => { dragging = false; };
  stripsEl.addEventListener("pointerup", end);
  stripsEl.addEventListener("pointercancel", end);
  stripsEl.addEventListener("pointerleave", () => { if (hoverT != null) { hoverT = null; renderTime(); } });
  stripsEl.addEventListener("keydown", (e) => {
    if (e.key === " " || e.key === "k") { e.preventDefault(); playing ? pause() : play(); }
    else if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
      e.preventDefault();
      pause();
      if (!started) { started = true; el.classList.add("started"); }
      seek(t + (e.key === "ArrowRight" ? 1 : -1) * (e.shiftKey ? 0.02 : 0.2));
    } else if (e.key === "Home") { e.preventDefault(); pause(); seek(V0); }
  });

  // pause when scrolled away; (re)layout on resize
  let io = null;
  if ("IntersectionObserver" in window) {
    io = new IntersectionObserver((es) => {
      const vis = es.some((e) => e.isIntersecting);
      if (!vis && playing) { api._auto = cfg.autoplay; pause(); }
      else if (vis && cfg.autoplay && !playing && (api._auto || !started)) play();
    }, { threshold: 0.25 });
    io.observe(el);
  }
  const ro = "ResizeObserver" in window ? new ResizeObserver(() => layout()) : null;
  ro?.observe(stripsEl);
  layout();
  renderTime();

  const api = {
    cfg, play, pause, seek,
    get time() { return t; },
    get playing() { return playing; },
    state() {
      return { t, playing, panes: panes.map((p) => ({ id: p.id, ct: p.video.currentTime, ready: p.video.readyState, paused: p.video.paused, err: !!p.failed })) };
    },
    destroy() {
      destroyed = true; pause(); io?.disconnect(); ro?.disconnect(); stages.delete(api);
      for (const p of panes) { p.video.removeAttribute("src"); p.video.load(); }
      root.replaceChildren();
    },
  };
  stages.add(api);
  return api;
}
return { sample, createStage };
})();

// ---- src/js/hardware.js
__m.hardware = (function () {
// Real-robot section: every clip of both robots, grouped by body shift into sets that play side by side on one
// synchronised stage. Numbers in the captions are computed from the logged 50 Hz series (docs/data/hw, docs/data/x2).

const { $, h, fx, COLORS, loadData } = __m.util;
const { createStage } = __m.stage;

const D = COLORS.dark;
const O_COL = "#b6afc0";
const RAMP = ["#7a5aa6", "#9a7bc6", "#baa0e0", "#dcc9f5"];
const cache = new Map();

async function tele(trial) {
  if (!cache.has(trial.id)) {
    cache.set(trial.id, loadData(trial.data).then((d) => {
      const S = d.series;
      S.kLegs = S.kL.map((v, i) => Math.sqrt(v * S.kR[i]));
      S.dLegs = S.dL.map((v, i) => Math.sqrt(v * S.dR[i]));
      return d;
    }));
  }
  return cache.get(trial.id);
}

function meanOver(d, key, a, b) {
  const arr = d.series[key];
  let sum = 0, n = 0;
  for (let i = 0; i < arr.length; i++) {
    const t = d.t0 + i * d.dt;
    if (t >= a && t < b) { sum += arr[i]; n++; }
  }
  return n ? sum / n : null;
}
function minOver(d, key, a, b) {
  const arr = d.series[key];
  let m = Infinity;
  for (let i = 0; i < arr.length; i++) { const t = d.t0 + i * d.dt; if (t >= a && t < b) m = Math.min(m, arr[i]); }
  return Number.isFinite(m) ? m : null;
}

const verdict = (t) => (t.success ? `completed ${t.windowS || 12} s` : t.status === "aborted" ? `stopped at ${t.failTime.toFixed(2)} s` : `fell at ${t.failTime.toFixed(2)} s`);
const armName = (t) => (t.arm === "original" ? "Original gains" : "ReTone");
const rhoOf = (t) => { const m = t.cond.match(/(?:weak|fault):[a-z_]+:([\d.]+)/); return m ? +m[1] : null; };
const softOf = (t) => { const m = t.cond.match(/soft:[a-z_]+:([\d.]+)/); return m ? +m[1] : null; };
const pct = (x) => `${Math.round(100 * x)}\u00a0%`;

/** Short, readable form of a condition string. */
function condText(t) {
  const parts = [];
  for (const p of t.cond.split("+")) {
    const [k, a, b] = p.split(":");
    const v = b ? b.split("@")[0] : null;
    if ((k === "weak" || k === "fault") && +v < 1) parts.push(`${a === "all" ? "all joints" : a.replace("_", " ")} at ${pct(+v)}`);
    else if (k === "soft") parts.push(`gains\u00a0×\u00a0${v}`);
    else if (k === "lat") parts.push(`${a}\u00a0ms latency`);
    else if (k === "payload") parts.push(`${a}\u00a0kg payload`);
  }
  return parts.join(" + ") + (t.onset >= 0 ? `, from ${t.onset}\u00a0s` : "");
}

// Every recorded clip, grouped by body shift. A set plays side by side on one clock.
// `note` is the small text on the set button: the motion(s), or the tracker where it is not SuperMimic*.
const G1_GROUPS = [
  { id: "weakR", t: "Weak right leg", leg: "R", sets: [
    { label: "Original vs ReTone", ids: ["03", "04"], kind: "mixed" },
    { label: "Original vs ReTone", ids: ["01", "02"], kind: "mixed" },
    { label: "80 → 20 % strength", ids: ["06", "07", "08", "09"], kind: "ladder" } ] },
  { id: "weakAll", t: "Whole-body weakness", leg: "legs", sets: [
    { label: "80 → 40 % strength", ids: ["15", "14", "13"], kind: "ladder" },
    { label: "80 → 40 % strength", ids: ["10", "11", "12"], kind: "ladder" } ] },
  { id: "soft", t: "Softer PD gains", leg: "legs", sets: [
    { label: "Gains × 0.8 → 0.4", ids: ["18", "17", "16"], kind: "ladder" },
    { label: "Gains × 0.8 → 0.4", ids: ["27", "26", "25"], kind: "ladder" } ] },
  { id: "lat", t: "Latency", leg: "legs", sets: [
    { label: "10 / 20 / 30 ms", ids: ["20", "19", "21"], kind: "lat", note: "SuperMimic* tracker" },
    { label: "10 / 20 ms", ids: ["28", "29"], kind: "lat", note: "SONIC tracker" } ] },
  { id: "combo", t: "Combined shifts", leg: "legs", sets: [
    { label: "Fault + latency + soft gains", ids: ["22", "23"], kind: "combo" } ] },
];
const X2_GROUPS = [
  { id: "x-weak", t: "Whole-body weakness", leg: "legs", sets: [
    { label: "80 / 60 % strength", ids: ["x01", "x02"], kind: "ladder" } ] },
  { id: "x-fault", t: "Sudden fault", leg: "legs", sets: [
    { label: "80 / 60 % strength from 6 s", ids: ["x03", "x04"], kind: "fault" } ] },
  { id: "x-legs", t: "Weak legs", leg: "legs", sets: [
    { label: "80 / 60 % strength", ids: ["x05", "x06"], kind: "ladder" } ] },
  { id: "x-load", t: "Soft gains and payload", leg: "legs", sets: [
    { label: "Soft gains · payload", ids: ["x07", "x08"], kind: "each", note: "walking" },
    { label: "Payload with soft gains", ids: ["x09", "x10"], kind: "loaded", note: "deep squat" } ] },
];
const ROBOTS = [
  { id: "g1", t: "Unitree G1", sub: "SuperMimic* and SONIC trackers", groups: G1_GROUPS },
  { id: "x2", t: "AgiBot X2 Ultra", sub: "MorphMimic tracker", groups: X2_GROUPS },
];

function paneLabel(t, kind, full) {
  if (full) return condText(t);
  if (kind === "lat") return `${t.latencyMs} ms`;
  if (kind === "combo") return t.cond.includes("soft") ? "fault + latency + soft gains" : "fault + latency";
  const soft = softOf(t), rho = rhoOf(t);
  const parts = [];
  if (t.payloadKg) parts.push(`${t.payloadKg} kg payload`);
  if (soft != null) parts.push(`gains × ${soft}`);
  else if (rho != null) parts.push(kind === "fault" ? `${pct(rho)} from ${t.onset} s` : pct(rho));
  return parts.join(" + ");
}

/** The few characters that name a clip within its set: on the clip's key and beside its readouts. */
function shortLabel(t, kind, trials) {
  if (trials.some((x) => x.arm === "original")) return t.arm === "original" ? "Original" : "ReTone";
  if (kind === "lat") return `${t.latencyMs} ms`;
  if (kind === "combo") return t.cond.includes("soft") ? "+ soft gains" : "fault + latency";
  const soft = softOf(t), rho = rhoOf(t);
  if (kind === "each" && t.payloadKg) return "payload";
  return soft != null ? `gains × ${soft}` : rho != null ? pct(rho) : "ReTone";
}

function colorsFor(trials) {
  const ret = trials.filter((t) => t.arm === "retone").length;
  const ramp = ret <= 1 ? [D.R] : ret === 2 ? [RAMP[1], RAMP[3]] : ret === 3 ? [RAMP[0], RAMP[2], RAMP[3]] : RAMP;
  let k = 0;
  return trials.map((t) => (t.arm === "original" ? O_COL : ramp[k++]));
}

function buildConfig(trials, teles, opt = {}) {
  const cols = colorsFor(trials);
  const leg = opt.leg || "legs", kind = opt.kind || "ab";
  const kKey = leg === "R" ? "kR" : "kLegs", dKey = leg === "R" ? "dR" : "dLegs";
  const legTxt = leg === "R" ? "right leg" : "legs";
  const onset = Math.max(...trials.map((t) => t.onset));
  const panes = trials.map((t, i) => ({
    id: t.id, short: shortLabel(t, kind, trials), title: `${armName(t)}${paneLabel(t, kind, opt.full) ? ` · ${paneLabel(t, kind, opt.full)}` : ""}`,
    sub: opt.sub ? opt.sub[i] : `${t.trackerLabel} tracker · ${t.motionLabel || `motion ${t.motion}`}`, color: cols[i], src: t.video, poster: t.poster, videoT0: t.videoT0, videoDur: t.videoDur,
    stopT: t.success ? null : t.failTime, ok: t.success, verdict: verdict(t), tele: teles[i],
    gauge: { key: kKey, label: `${leg === "R" ? "R-leg" : "leg"} κ` },
  }));
  const lines = (key) => trials.map((t, i) => ({ pane: i, key, color: cols[i], label: `#${t.id}` }));
  const cmd = { name: "Commanded stiffness", unit: `κ, ${legTxt}`, scale: "log", domain: [0.72, 3.25], ticks: [1, 2, 3], tickFmt: (v) => `${v}×`,
    refs: [{ y: 1, label: "" }], lines: lines(kKey), fmt: (v) => `${v.toFixed(2)}×`, height: 92 };
  const del = { name: "Delivered stiffness", unit: `${legTxt}, after the shift`, scale: "log", domain: [0.3, 2.3], ticks: [0.5, 1, 2], tickFmt: (v) => `${v}×`,
    refs: [{ y: 1, label: "" }], lines: lines(dKey), fmt: (v) => `${v.toFixed(2)}×`, height: 84 };
  const tilt = { name: "Pelvis tilt error", unit: "degrees", scale: "linear", domain: [0, 46], ticks: [0, 20, 40], tickFmt: (v) => `${v}°`,
    lines: lines("tilt"), fmt: (v) => `${v.toFixed(1)}°`, height: 72 };
  const eta = { name: "Commanded damping", unit: "η, legs", scale: "linear", domain: [0.9, 1.6], ticks: [1, 1.25, 1.5], tickFmt: (v) => `${v}×`, refs: [{ y: 1, label: "" }],
    lines: lines("eta"), fmt: (v) => `${v.toFixed(2)}×`, height: 72 };
  const strips = kind === "lat" ? [cmd, eta] : trials.some((t) => t.arm === "original") ? [cmd, del, tilt] : [cmd, del];
  const events = onset >= 0 ? [{ t: onset, label: "shift on" }] : [{ t: -2, label: "shift ramps in" }];
  const end = Math.max(...trials.map((t) => t.windowS || 12)) + 0.5;
  return { theme: "dark", aspect: trials[0].robot === "x2" ? "3 / 2" : "1 / 1", wide: trials[0].robot === "x2", tRange: [-3, end], videoRange: [-1, end], panes, strips, events, loop: !!opt.loop, autoplay: !!opt.autoplay, ambient: !!opt.ambient,
    hint: opt.hint };
}

// ------------------------------------------------------------------------------------------------ hero
async function initHero(HW) {
  const by = Object.fromEntries(HW.trials.map((t) => [t.id, t]));
  const trials = ["03", "04"].map((id) => by[id]);
  const teles = await Promise.all(trials.map(tele));
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const cfg = buildConfig(trials, teles, { leg: "R", kind: "ab", loop: true, autoplay: !still, ambient: true, hint: "Drag to scrub",
    sub: ["released PD table", "same tracker, servo adapted"] });
  cfg.panes.forEach((p, i) => { p.title = armName(trials[i]); });
  cfg.strips = [cfg.strips[0], cfg.strips[2]];
  cfg.strips[0].height = 78; cfg.strips[1].height = 60;
  const stage = createStage($("#hero-stage"), cfg);
  window.__stages = window.__stages || {}; window.__stages.hero = stage;
}

// ------------------------------------------------------------------------------------------------ real-robot section
async function initHardware(HW, X2) {
  const by = Object.fromEntries([...HW.trials, ...X2.trials].map((t) => [t.id, t]));
  const stageEl = $("#hw-stage"), noteEl = $("#hw-note"), tabsEl = $("#hw-tabs"), setsEl = $("#hw-sets"), robotsEl = $("#hw-robots");
  let stage = null, token = 0, tabBtns = [];
  const cur = { r: 0, g: 0, s: 0 };

  const robotBtns = ROBOTS.map((rb, ri) => {
    const b = h("button", { type: "button", "aria-pressed": "false", onclick: () => show(ri, 0, 0) }, h("b", { text: rb.t }), h("small", { text: rb.sub }));
    robotsEl.append(b);
    return b;
  });

  function renderTabs() {
    const groups = ROBOTS[cur.r].groups;
    tabsEl.style.setProperty("--tabs", String(groups.length));
    tabBtns = groups.map((g, gi) => h("button", { type: "button", "aria-pressed": String(gi === cur.g), onclick: () => show(cur.r, gi, 0) }, h("span", { class: "t", text: g.t })));
    tabsEl.replaceChildren(...tabBtns);
  }

  function renderSets() {
    const g = ROBOTS[cur.r].groups[cur.g];
    setsEl.replaceChildren(...g.sets.map((st, si) => {
      const motions = [...new Set(st.ids.map((x) => by[x].motion))];
      return h("button", { type: "button", "aria-pressed": String(si === cur.s), onclick: () => show(cur.r, cur.g, si) },
        st.label, h("small", { text: st.note || motions.join(" · ") }));
    }));
    setsEl.hidden = g.sets.length < 2;
  }

  async function show(ri, gi, si) {
    const my = ++token;
    const g = ROBOTS[ri].groups[gi], st = g.sets[si];
    const trials = st.ids.map((x) => by[x]);
    const teles = await Promise.all(trials.map(tele));
    if (my !== token) return;
    cur.r = ri; cur.g = gi; cur.s = si;
    robotBtns.forEach((b, i) => b.setAttribute("aria-pressed", String(i === ri)));
    renderTabs();
    renderSets();
    stage?.destroy();
    stage = createStage(stageEl, buildConfig(trials, teles, { leg: st.leg || g.leg, kind: st.kind, full: st.full }));
    window.__stages = window.__stages || {}; window.__stages.hw = stage;
    noteEl.textContent = caption(g, st, trials, teles);
  }

  function caption(g, st, trials, teles) {
    const leg = st.leg || g.leg;
    const kKey = leg === "R" ? "kR" : "kLegs", dKey = leg === "R" ? "dR" : "dLegs";
    const win = (i, key) => meanOver(teles[i], key, 0, trials[i].success ? (trials[i].windowS || 12) : trials[i].failTime);
    const list = (arr) => (arr.length > 1 ? arr.slice(0, -1).join(", ") + " and " : "") + arr[arr.length - 1];
    const up = (x) => x.charAt(0).toUpperCase() + x.slice(1);
    const k = trials.map((_, i) => fx(win(i, kKey))), d = trials.map((_, i) => fx(win(i, dKey)));
    const part = leg === "R" ? "right leg" : "legs";
    if (st.kind === "mixed") {
      const O = trials.map((t, i) => i).filter((i) => trials[i].arm === "original"), R = trials.map((t, i) => i).filter((i) => trials[i].arm !== "original");
      const same = trials.every((t) => t.cond === trials[0].cond);
      const o = `delivered stiffness ${d[O[0]]}${leg === "R" && !same ? " on the right leg" : ""}, ${verdict(trials[O[0]])}`, r = `commands ${list(R.map((i) => k[i]))} on the ${part}, delivers ${list(R.map((i) => d[i]))}, completes`;
      return same ? `${up(condText(trials[0]))}. Original gains: ${o}. ReTone: ${r}.`
        : `Original gains, ${condText(trials[O[0]])}: ${o}. ReTone, ${condText(trials[R[0]])}: ${r}.`;
    }
    if (st.kind === "ladder") {
      return `${g.id === "soft" ? "The softer the gains" : "The weaker the actuators"}, the higher the command: ${list(k)}. Delivered stiffness: ${list(d)}.`;
    }
    if (st.kind === "fault") {
      const on = trials[0].onset, end = trials[0].windowS || 12;
      const pre = trials.map((_, i) => fx(meanOver(teles[i], kKey, 0, on))), post = trials.map((_, i) => fx(meanOver(teles[i], kKey, on + 0.5, end)));
      const dpost = trials.map((_, i) => fx(meanOver(teles[i], dKey, on + 0.5, end)));
      return `At ${on} s, mid-stride, every actuator drops to ${list(trials.map((t) => pct(rhoOf(t))))}. The command goes from ${list(pre)} to ${list(post)}; delivered stiffness after the fault: ${list(dpost)}.`;
    }
    if (st.kind === "each") {
      return `Gains × ${softOf(trials[0])}: ReTone commands ${k[0]} and delivers ${d[0]}. A ${trials[1].payloadKg} kg payload on the torso: it commands ${k[1]}.`;
    }
    if (st.kind === "loaded") {
      return `A ${trials[0].payloadKg} kg payload on the torso and softer gains. The softer the gains, the higher the command: ${list(k)}. Delivered stiffness: ${list(d)}.`;
    }
    if (st.kind === "same") {
      return `${up(condText(trials[0]))}, two motions. ReTone commands ${list(k)} on the ${part} and delivers ${list(d)}.`;
    }
    if (st.kind === "lat") {
      const post = trials.map((_, i) => fx(meanOver(teles[i], "kLegs", 3.5, 12)));
      return `Latency switches on at 3 s, mid-motion. The stiffness command stays at ${list(post)}: under delay, ReTone does not stiffen.`;
    }
    const post = trials.map((_, i) => fx(meanOver(teles[i], "kLegs", 4, 12)));
    const dmin = trials.map((_, i) => fx(minOver(teles[i], "dLegs", 3, 3.5))), dpost = trials.map((_, i) => fx(meanOver(teles[i], "dLegs", 4, 12)));
    return `At 3 s every actuator drops to 60 % and 20 ms of latency appears; on the right the gains also soften to 60 %. Delivered stiffness falls to ${list(dmin)}, the command rises to ${list(post)}, and delivered stiffness recovers to ${list(dpost)}.`;
  }

  await show(0, 0, 0);
}
return { initHero, initHardware };
})();

// ---- src/js/simgallery.js
__m.simgallery = (function () {
// Closed-loop simulation rollouts: the three-controller "dilemma" (section 01) and the 3 x 5 gallery (section 05).
// Videos and strips come from the same rollouts (tools/sim_rollouts.py -> tools/sim_render.py).

const { $, h, segmented, legend, fx, COLORS, loadData } = __m.util;
const { createStage } = __m.stage;

const C = COLORS.light;
const ARM = { original: { c: C.O, key: "O" }, fixed: { c: C.F, key: "F" }, retone: { c: C.R, key: "R" } };
const NOM = "#a892c4";
const cache = new Map();

const COND = {
  weak: { label: "Weak legs", third: "delivered" },
  soft: { label: "Soft gains", third: "delivered" },
  payload: { label: "Payload", third: "tilt" },
  latency: { label: "Latency", third: "jerk" },
  weaklat: { label: "Weak leg + latency", third: "jerk", oneSided: true },
};

function describe(cond) {
  return cond.split("+").map((p) => {
    const [k, a, b] = p.split(":");
    if (k === "weak") return `${a === "legs" ? "both legs" : a.replace("_", " ")} at ${Math.round(100 * +b)} % torque`;
    if (k === "soft") return `all PD gains × ${b}`;
    if (k === "lat") return `${a} ms command latency`;
    if (k === "payload") return `${a} kg strapped to the torso`;
    return p;
  }).join(" + ");
}

async function load(sc) {
  if (!cache.has(sc.id)) {
    cache.set(sc.id, loadData(sc.data).then((d) => {
      for (const a of [...Object.values(d.arms), d.nominal].filter(Boolean)) {
        const S = a.series;
        S.kLegs = S.kL.map((v, i) => Math.sqrt(v * S.kR[i]));
        S.dLegs = S.dL.map((v, i) => Math.sqrt(v * S.dR[i]));
        a.t0 = d.t0; a.dt = d.dt;
      }
      return d;
    }));
  }
  return cache.get(sc.id);
}

function verdict(a) {
  if (!a.success) return a.failTime < 0 ? "fell before the motion" : `fell at ${a.failTime.toFixed(2)} s`;
  return "completed 12 s";
}

function config(sc, d) {
  const meta = COND[sc.key];
  const one = !!meta.oneSided;
  const kKey = one ? "kR" : "kLegs", dKey = one ? "dR" : "dLegs";
  const panes = sc.arms.map((a) => ({
    id: a.arm, short: a.arm === "fixed" ? "Fixed" : a.arm === "original" ? "Original" : "ReTone", sim: true, color: ARM[a.arm].c, src: a.video, poster: a.poster, videoT0: a.videoT0, videoDur: a.videoDur,
    title: a.arm === "fixed" ? `Fixed ${sc.kappaFixed.toFixed(1)}× table` : a.arm === "original" ? "Original gains" : "ReTone",
    sub: a.arm === "fixed" ? `κ = ${sc.kappaFixed.toFixed(1)} on every joint` : a.arm === "original" ? "κ = 1" : "κ per joint",
    ok: a.success, verdict: verdict(a), stopT: a.status === "completed" ? null : a.stopTime, tele: d.arms[a.arm],
    gauge: { key: kKey, label: one ? "weak-leg κ" : "leg κ" },
  }));
  const L = (key) => sc.arms.map((a, i) => ({ pane: i, key, color: ARM[a.arm].c, label: a.arm }));
  const kLines = [];
  if (d.nominal) kLines.push({ tele: d.nominal, key: one ? "kLegs" : kKey, color: NOM, thin: true, dash: "2 3", label: "ReTone, no shift", short: "no shift" });
  kLines.push(...L(kKey));
  const second = {
    delivered: { name: "Delivered stiffness", unit: `${one ? "weak leg" : "legs"}, after the shift`, scale: "log", domain: [0.25, 3.25], ticks: [0.5, 1, 2], tickFmt: (v) => `${v}×`, refs: [{ y: 1 }],
      lines: L(dKey), fmt: (v) => `${v.toFixed(2)}×`, height: 84 },
    tilt: { name: "Pelvis tilt error", unit: "degrees", scale: "linear", domain: [0, 46], ticks: [0, 20, 40], tickFmt: (v) => `${v}°`, lines: L("tilt"), fmt: (v) => `${v.toFixed(1)}°`, height: 76 },
    jerk: { name: "Joint jerk", unit: "rad/s³, log scale", scale: "log", domain: [40, 60000], ticks: [100, 1000, 10000], tickFmt: (v) => (v >= 1000 ? `${v / 1000}k` : String(v)),
      lines: L("jerk"), fmt: (v) => (v >= 1000 ? `${(v / 1000).toFixed(1)}k` : v.toFixed(0)), height: 84 },
  }[meta.third];
  const strips = [
    { name: "Commanded stiffness", unit: `${one ? "weak leg" : "legs"} · dotted: no shift`, scale: "log", domain: [0.72, 3.25], ticks: [1, 2, 3], tickFmt: (v) => `${v}×`,
      lines: kLines, fmt: (v) => `${v.toFixed(2)}×`, height: 92 },
    second,
  ];
  const events = /payload/.test(sc.cond) ? [] : [{ t: -2, label: "shift ramps in" }];
  return { theme: "light", aspect: sc.arms.length === 2 ? "1 / 1" : "4 / 5", tRange: [-3, 12.5], videoRange: [-1, 12.5], panes, strips, events };
}

function caption(sc) {
  const by = Object.fromEntries(sc.arms.map((a) => [a.arm, a]));
  const out = (a) => (a.success ? "completes" : a.failTime < 0 ? "falls before the motion starts" : `falls at ${a.failTime.toFixed(2)} s`);
  let txt = `Original gains: ${out(by.original)}. `;
  if (by.fixed) txt += `Fixed ${sc.kappaFixed.toFixed(1)}× table: ${out(by.fixed)}. `;
  txt += `ReTone: ${out(by.retone)}, commanding ${fx(by.retone.kappaLegs)} on the legs.`;
  return [h("b", { text: `${sc.trackerLabel} · ${describe(sc.cond)}. ` }), document.createTextNode(txt)];
}

function mount(P, SIM, opts) {
  const { stageEl, capEl, legendEl } = opts;
  let stage = null, token = 0;
  async function show(id) {
    const my = ++token;
    const sc = SIM.scenarios.find((x) => x.id === id);
    const d = await load(sc);
    if (my !== token) return;
    legend(legendEl, sc.arms.map((a) => ({ c: ARM[a.arm].c, label: a.arm === "fixed" ? "Tuned fixed table" : a.arm === "original" ? "Original gains" : "ReTone" })));
    stage?.destroy();
    stage = createStage(stageEl, config(sc, d));
    window.__stages = window.__stages || {}; window.__stages[opts.name] = stage;
    capEl.replaceChildren(...caption(sc));
  }
  return { show };
}

function initDilemma(P, SIM) {
  const m = mount(P, SIM, { name: "dilemma", stageEl: $("#dilemma-stage"), capEl: $("#dilemma-cap"), legendEl: $("#dilemma-legend") });
  const items = [
    { id: "scalebfm-weak", label: "Weak legs", small: "needs stiffer" },
    { id: "scalebfm-latency", label: "30 ms latency", small: "needs softer" },
    { id: "scalebfm-weaklat", label: "Weak leg + latency", small: "needs both" },
  ];
  segmented($("#dilemma-tabs"), items, items[0].id, (id) => m.show(id));
  return m.show(items[0].id);
}

function initGallery(P, SIM) {
  const m = mount(P, SIM, { name: "gallery", stageEl: $("#gal-stage"), capEl: $("#gal-cap"), legendEl: $("#gal-legend") });
  const G = SIM.scenarios.filter((x) => x.group === "gallery");
  const st = { tracker: G[0].tracker, key: "weaklat" };
  const trackers = [...new Map(G.map((x) => [x.tracker, x.trackerLabel])).entries()];
  const go = () => m.show(G.find((x) => x.tracker === st.tracker && x.key === st.key).id);
  segmented($("#gal-tracker"), trackers.map(([id, label]) => ({ id, label })), st.tracker, (v) => { st.tracker = v; go(); });
  segmented($("#gal-cond"), Object.entries(COND).map(([id, c]) => ({ id, label: c.label })), st.key, (v) => { st.key = v; go(); });
  return go();
}
return { initDilemma, initGallery };
})();

// ---- src/js/charts.js
__m.charts = (function () {
// BodyShift results. All numbers come from docs/data/paper.json, which tools/build_paper_data.py derives from the
// manuscript sources; nothing is typed in here.

const { $, h, s, linear, segmented, legend, responsive, hover, fmt, signed, COLORS } = __m.util;

const C = COLORS.light;
const SERIES = {
  O: { c: C.O, name: "Original gains" }, F: { c: C.F, name: "Tuned fixed table" }, R: { c: C.R, name: "ReTone" },
  Res: { c: C.Res, name: "ResMimic (target residual)" }, TAM: { c: C.TAM, name: "TAM (torque residual)" },
};
const METRIC = {
  success: { label: "Success rate (%)", unit: "%", nd: 1, better: 1 },
  error: { label: "Keypoint error (mm), lower is better", unit: "mm", nd: 1, better: -1 },
  jerk: { label: "Joint jerk (rad/s³), lower is better", unit: "rad/s³", nd: 0, better: -1 },
};
const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;

// ------------------------------------------------------------------------------------------------ overview dot plot
function initOverview(P) {
  const root = $("#ov-fig");
  const st = { cmp: "ofr", metric: "success" };
  segmented($("#ov-compare"), [{ id: "ofr", label: "vs. fixed gains" }, { id: "ext", label: "vs. residual policies" }], st.cmp, (v) => { st.cmp = v; draw(); });
  segmented($("#ov-metric"), [{ id: "success", label: "Success" }, { id: "error", label: "Error" }, { id: "jerk", label: "Jerk" }], st.metric, (v) => { st.metric = v; draw(); });
  function rows() {
    const keys = st.cmp === "ofr" ? ["O", "F", "R"] : ["O", "Res", "TAM", "R"];
    const src = st.cmp === "ofr" ? P.main.overall[st.metric] : P.external[st.metric];
    const out = P.trackers.map((t) => ({ name: t, v: src[t] }));
    const m = st.cmp === "ext" ? src.Mean : Object.fromEntries(keys.map((k) => [k, mean(out.map((r) => r.v[k]))]));
    out.push({ name: "Five-tracker mean", v: m, mean: true });
    return { keys, rows: out };
  }
  let W = 0;
  function draw() {
    if (!W) return;
    const { keys, rows: R } = rows(), M = METRIC[st.metric];
    legend($("#ov-legend"), keys.map((k) => ({ c: SERIES[k].c, label: SERIES[k].name, shape: "dot" })));
    const all = R.flatMap((r) => keys.map((k) => r.v[k]));
    const lo = st.metric === "success" ? 0 : Math.max(0, Math.min(...all) - (Math.max(...all) - Math.min(...all)) * 0.25);
    const hi = st.metric === "success" ? 100 : Math.max(...all) * 1.04;
    const rh = 40, m = { l: W < 560 ? 104 : 150, r: W < 560 ? 62 : 126, t: 8, b: 34 }, H = m.t + m.b + rh * R.length + 8;
    const sx = linear(lo, hi, m.l, W - m.r);
    const svg = s("svg", { class: "chart", viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: "img", "aria-label": `${M.label} by tracker` });
    const grid = s("g", { class: "grid" }), ax = s("g", { class: "ax" });
    const ticks = st.metric === "success" ? [0, 25, 50, 75, 100] : niceTicks(lo, hi, 5);
    for (const v of ticks) {
      grid.append(s("line", { x1: sx(v), x2: sx(v), y1: m.t, y2: H - m.b }));
      ax.append(s("text", { x: sx(v), y: H - m.b + 15, "text-anchor": "middle", text: v >= 1000 ? `${(v / 1000).toFixed(1)}k` : String(v) }));
    }
    svg.append(grid, ax, s("text", { class: "axlab", x: (m.l + W - m.r) / 2, y: H - 4, "text-anchor": "middle", text: M.label }));
    R.forEach((r, i) => {
      const y = m.t + 8 + i * rh + rh / 2 + (r.mean ? 6 : 0);
      if (r.mean) svg.append(s("line", { x1: 0, x2: W, y1: y - rh / 2 - 1, y2: y - rh / 2 - 1, stroke: C.rule, "stroke-width": 1, "shape-rendering": "crispEdges" }));
      svg.append(s("text", { class: `rowlab ${r.mean ? "lt" : ""}`, x: 0, y: y + 4, text: r.name, "font-style": r.mean ? "italic" : null }));
      const vals = keys.map((k) => r.v[k]);
      svg.append(s("line", { x1: sx(Math.min(...vals)), x2: sx(Math.max(...vals)), y1: y, y2: y, stroke: C.rule, "stroke-width": 2 }));
      const rowTip = () => [r.name, keys.map((k) => ({ c: SERIES[k].c, v: `${fmt(r.v[k], M.nd)} ${M.unit}`, k: SERIES[k].name }))];
      for (const k of keys) svg.append(s("circle", { cx: sx(r.v[k]), cy: y, r: k === "R" ? 6.5 : 5.5, fill: SERIES[k].c, stroke: C.surface, "stroke-width": 2 }));
      const hit = s("rect", { class: "hit", x: m.l - 6, y: y - rh / 2, width: W - m.l - m.r + 12, height: rh, tabindex: 0, "aria-label": rowTip()[1].map((x) => `${x.k} ${x.v}`).join(", ") });
      hover(hit, rowTip);
      svg.append(hit);
      const others = keys.filter((k) => k !== "R").map((k) => r.v[k]);
      const best = M.better > 0 ? Math.max(...others) : Math.min(...others);
      const delta = r.v.R - best;
      svg.append(s("text", { class: "val", x: W - m.r + 12, y: y + 4, "font-weight": 600, text: fmt(r.v.R, M.nd) }));
      if (W >= 560) svg.append(s("text", { class: "val dim", x: W, y: y + 4, "text-anchor": "end", text: st.metric === "success" ? `${signed(delta, 1)} pp` : `${signed((100 * delta) / best, 0)} %` }));
    });
    root.replaceChildren(svg);
  }
  responsive(root, (w) => { W = w; draw(); });
}

function niceTicks(lo, hi, n) {
  const span = hi - lo, step0 = span / n, mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map((k) => k * mag).find((x) => x >= step0);
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(6));
  return out;
}

// ------------------------------------------------------------------------------------------------ Table I
function initTable(P) {
  const root = $("#tb-fig");
  legend($("#tb-legend"), [{ c: C.O, label: "O  original gains", shape: "box" }, { c: C.F, label: "F  tuned fixed table", shape: "box" }, { c: C.R, label: "R  ReTone", shape: "box" }]);
  const tb = h("table", { class: "t1" });
  tb.append(h("thead", {},
    h("tr", {}, h("th", { rowspan: 2, text: "Block or class" }), h("th", { rowspan: 2, class: "n", text: "n" }), ...P.trackers.map((t) => h("th", { colspan: 3, class: "grp", text: t }))),
    h("tr", {}, ...P.trackers.flatMap(() => ["O", "F", "R"].map((k) => h("th", { class: `k ${k}`, text: k }))))));
  const body = h("tbody");
  const cells = (vals, nd, better) => P.trackers.flatMap((t) => {
    const v = vals[t], arr = [v.O, v.F, v.R], best = better > 0 ? Math.max(...arr) : Math.min(...arr);
    return ["O", "F", "R"].map((k) => h("td", { class: `num ${k} ${v[k] === best ? "best" : ""}`, text: fmt(v[k], nd) }));
  });
  for (const r of P.main.rows) {
    body.append(h("tr", { class: r.indent ? "sub" : "blk" }, h("th", { scope: "row", text: r.label }), h("td", { class: "n num", text: r.n.toLocaleString("en-US") }), ...cells(r.values, 1, 1)));
  }
  const O = P.main.overall;
  body.append(h("tr", { class: "tot first" }, h("th", { scope: "row", text: "All scenarios: success (%) ↑" }), h("td", { class: "n num", text: "15,238" }), ...cells(O.success, 1, 1)),
    h("tr", { class: "tot" }, h("th", { scope: "row", text: "All scenarios: keypoint error (mm) ↓" }), h("td", { class: "n" }), ...cells(O.error, 1, -1)),
    h("tr", { class: "tot" }, h("th", { scope: "row", text: "All scenarios: joint jerk (rad/s³) ↓" }), h("td", { class: "n" }), ...cells(O.jerk, 0, -1)));
  tb.append(body);
  root.replaceChildren(tb);
}
return { initOverview, initTable };
})();

// ---- src/js/explain.js
__m.explain = (function () {
// Interactive figures for the three design principles: small analytic and toy models of the servo law.

const { $, h, s, clamp, linear, logScale, path, segmented, responsive, hover, tip, fx, fmt, COLORS, ICON } = __m.util;

const C = COLORS.light;

// ------------------------------------------------------------------------------------------------ Fig. A  slope vs intercept
function initSlope() {
  const root = $("#slope-fig"), cap = $("#slope-cap"), rhoIn = $("#slope-rho"), rhoV = $("#slope-rho-v");
  let mode = "residual", rho = 0.4, dev = 0.22;
  const ES = 0.3;                                   // position error at the sample instant (rad, illustrative)
  segmented($("#slope-mode"), [{ id: "none", label: "No adapter" }, { id: "residual", label: "50 Hz residual" }, { id: "gain", label: "Gains" }], mode,
    (v) => { mode = v; draw(); });
  rhoIn.addEventListener("input", () => { rho = +rhoIn.value; rhoV.textContent = rho.toFixed(2); draw(); });
  let W = 0;
  const draw = () => {
    if (!W) return;
    const H = 260, m = { l: 44, r: 14, t: 14, b: 34 };
    const sx = linear(-0.2, 0.8, m.l, W - m.r), sy = linear(-0.25, 1.0, H - m.b, m.t);
    const svg = s("svg", { class: "chart", viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: "img",
      "aria-label": "Torque against position error for one joint within a sample interval" });
    const g = s("g", { class: "grid" });
    for (const x of [0, 0.2, 0.4, 0.6, 0.8]) g.append(s("line", { x1: sx(x), x2: sx(x), y1: m.t, y2: H - m.b }));
    for (const y of [0, 0.5, 1]) g.append(s("line", { x1: m.l, x2: W - m.r, y1: sy(y), y2: sy(y) }));
    svg.append(g);
    const ax = s("g", { class: "ax" });
    for (const x of [0, 0.2, 0.4, 0.6]) ax.append(s("text", { x: sx(x), y: H - m.b + 14, "text-anchor": "middle", text: x.toFixed(1) }));
    for (const y of [0, 0.5, 1]) ax.append(s("text", { x: m.l - 6, y: sy(y) + 3.5, "text-anchor": "end", text: y.toFixed(1) }));
    svg.append(ax, s("text", { class: "axlab", x: (m.l + W - m.r) / 2, y: H - 4, "text-anchor": "middle", text: "joint position error (rad)" }),
      s("text", { class: "axlab", transform: `translate(12 ${(m.t + H - m.b) / 2}) rotate(-90)`, "text-anchor": "middle", text: "restoring torque" }));
    const line = (k, b, col, w, dash) => s("line", { x1: sx(-0.2), y1: sy(k * -0.2 + b), x2: sx(0.8), y2: sy(k * 0.8 + b), stroke: col, "stroke-width": w, "stroke-dasharray": dash || null, "stroke-linecap": "round" });
    // nominal law the tracker was trained against
    svg.append(line(1, 0, C.ink, 1.25, "5 4"));

    svg.append(s("text", { class: "note", x: sx(0.79), y: sy(0.79) - 7, "text-anchor": "end", text: "expected" }));
    // delivered law
    let k = rho, b = 0, col = C.O, name = "weak joint, no adapter";
    if (mode === "residual") { b = ES * (1 - rho); col = COLORS.light.Res; name = "50 Hz residual"; }
    if (mode === "gain") { k = 1; col = C.R; name = "gains scaled by 1/ρ"; }
    if (mode !== "none") svg.append(line(rho, 0, C.O, 1.5), s("text", { class: "note", x: sx(0.79), y: sy(rho * 0.79) + 14, "text-anchor": "end", text: "no adapter" }));
    svg.append(line(k, b, col, 2.5));
    // sample instant
    svg.append(s("line", { x1: sx(ES), x2: sx(ES), y1: sy(-0.25), y2: sy(1), stroke: C.muted, "stroke-width": 1 }),
      s("text", { class: "note", x: sx(ES) + 4, y: m.t + 9, text: "50 Hz sample" }));
    // deviation inside the interval
    const e = ES + dev, want = e, got = k * e + b;
    svg.append(s("line", { x1: sx(e), x2: sx(e), y1: sy(want), y2: sy(got), stroke: C.fail, "stroke-width": Math.abs(want - got) > 0.004 ? 2 : 0 }));
    svg.append(s("circle", { cx: sx(e), cy: sy(want), r: 4, fill: C.surface, stroke: C.ink, "stroke-width": 1.5 }));
    const dot = s("circle", { cx: sx(e), cy: sy(got), r: 6.5, fill: col, stroke: C.surface, "stroke-width": 2, style: "cursor:ew-resize", tabindex: 0, role: "slider",
      "aria-label": "Deviation inside the sample interval", "aria-valuenow": dev.toFixed(2) });
    svg.append(dot);
    svg.append(s("circle", { cx: sx(ES), cy: sy(k * ES + b), r: 3.5, fill: col }));
    // direct labels: the delivered line near the left edge (below it), the gap next to the dragged point
    svg.append(s("text", { x: sx(-0.17), y: sy(k * -0.17 + b) + (mode === "gain" ? -8 : 16), "font-size": 11, "font-weight": 600, fill: col, text: "delivered" }));
    if (Math.abs(want - got) > 0.03) svg.append(s("text", { x: sx(e) + 10, y: sy((want + got) / 2) + 4, "font-size": 11, "font-weight": 600, fill: C.fail, text: "missing" }));
    const hit = s("rect", { class: "hit", x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, style: "cursor:ew-resize" });
    svg.append(hit);
    const drag = (ev) => { dev = clamp(sx.invert(ev.clientX - svg.getBoundingClientRect().left) - ES, -0.45, 0.45); draw(); };
    hit.addEventListener("pointerdown", (ev) => { hit.setPointerCapture(ev.pointerId); drag(ev); hit.onpointermove = drag; });
    hit.addEventListener("pointerup", () => { hit.onpointermove = null; });
    dot.addEventListener("keydown", (ev) => {
      if (ev.key === "ArrowLeft" || ev.key === "ArrowRight") { dev = clamp(dev + (ev.key === "ArrowRight" ? 0.02 : -0.02), -0.45, 0.45); draw(); }
    });
    root.replaceChildren(svg);
    const miss = want - got, pct = Math.abs(want) > 1e-6 ? (100 * miss) / want : 0;
    const slope = fmt(k, 2);
    const txt = mode === "gain"
      ? "Gains scaled by 1/ρ: the expected torque everywhere."
      : mode === "residual"
        ? `Exact at the sample instant only. Here ${fmt(Math.abs(pct), 0)} % of the torque is ${miss >= 0 ? "missing" : "in excess"}.`
        : `${fmt(Math.abs(pct), 0)} % of the expected torque is missing.`;
    cap.textContent = txt + " Drag the point.";
  };
  responsive(root, (w) => { W = w; draw(); });
}

// ------------------------------------------------------------------------------------------------ Fig. B  impedance slide rule
function initRule(paper) {
  const root = $("#rule-fig"), out = $("#rule-out");
  const knots = paper.delayKnots;
  const st = { tracker: "ScaleBFM", rho: 0.4, lat: 30, v: 1.5 };      // the manuscript's ScaleBFM example
  const kf = 2.0;
  const bind = (id, key, show) => {
    const el = $(`#rule-${id}`), v = $(`#rule-${id}-v`);
    const sync = () => { el.value = st[key]; v.textContent = show(st[key]); };
    el.addEventListener("input", () => { st[key] = +el.value; sync(); presets.set(null); draw(); });
    sync();
    return sync;
  };
  const syncs = [bind("rho", "rho", (x) => x.toFixed(2)), bind("lat", "lat", (x) => `${x} ms`)];
  const PRE = { both: { label: "Weak + delayed", rho: 0.4, lat: 30 }, weak: { label: "Weak", rho: 0.4, lat: 0 }, lat: { label: "Delayed", rho: 1, lat: 30 } };
  const presets = segmented($("#rule-presets"), Object.entries(PRE).map(([id, p]) => ({ id, label: p.label })), "both", (id) => {
    st.rho = PRE[id].rho; st.lat = PRE[id].lat; syncs.forEach((f) => f()); draw();
  });

  const box = (x) => clamp(x, 1 / 3, 3);
  function compute() {
    const k = knots[st.tracker];
    // two decimals, as tabulated in the paper (Table S: analytical stiffness caps)
    const cap = st.lat > 0 ? Math.round(100 * k.kappa0 * (k.L0 / (k.L0 + st.lat)) ** 2) / 100 : Infinity;
    const want = Math.min(st.v, cap);
    const arms = [
      { id: "O", name: "Original gains", c: C.O, cmd: [1, 1] },
      { id: "F", name: `Fixed ${kf.toFixed(1)}× table`, c: C.F, cmd: [kf, kf] },
      { id: "R", name: "ReTone", c: C.R, cmd: [box(want / st.rho), box(want)] },
    ];
    for (const a of arms) a.del = [a.cmd[0] * st.rho, a.cmd[1]];
    const wrongCmd = Math.min(box(st.v / st.rho), cap);
    return { cap, want, arms, wrong: { cmd: wrongCmd, del: wrongCmd * st.rho } };
  }

  let W = 0;
  function draw() {
    if (!W) return;
    const r = compute();
    const H = 260, m = { l: 14, r: 14 }, yT = 60, yB = 198;
    const sx = logScale(0.1, 3.4, m.l, W - m.r);
    const svg = s("svg", { class: "chart rule-svg", viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: "img",
      "aria-label": "Commanded stiffness on the top scale mapped to delivered stiffness on the bottom scale" });
    svg.append(s("defs", {}, s("pattern", { id: "hatch", width: 6, height: 6, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)" },
      s("rect", { width: 6, height: 6, fill: "#f6e3df" }), s("line", { x1: 0, y1: 0, x2: 0, y2: 6, stroke: "#d9a39b", "stroke-width": 2 }))));
    // command box and scales
    svg.append(s("rect", { x: sx(1 / 3), y: yT - 12, width: sx(3) - sx(1 / 3), height: 12, fill: "#e6def0" }));
    if (Number.isFinite(r.cap)) {
      svg.append(s("rect", { x: sx(r.cap), y: yB, width: sx(3.4) - sx(r.cap), height: 14, fill: "url(#hatch)" }));
      svg.append(s("text", { x: W - m.r, y: yB + 44, "text-anchor": "end", "font-size": 11, fill: C.fail, text: `hatched: above the delay cap` }));
    }
    for (const [y, dir] of [[yT, -1], [yB, 1]]) {
      svg.append(s("line", { x1: m.l, x2: W - m.r, y1: y, y2: y, stroke: C.ink, "stroke-width": 1, "shape-rendering": "crispEdges" }));
      const g = s("g", { class: "tick" });
      for (const v of [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1, 1.5, 2, 3]) {
        const major = [0.1, 0.2, 0.5, 1, 2, 3].includes(v);
        g.append(s("line", { x1: sx(v), x2: sx(v), y1: y, y2: y + dir * (major ? 6 : 3) }));
        if (major) g.append(s("text", { x: sx(v), y: dir < 0 ? y - 17 : y + 27, "text-anchor": "middle", text: v < 1 ? String(v) : `${v}×` }));
      }
      svg.append(g);
    }
    svg.append(s("text", { x: m.l, y: 13, "font-size": 11.5, "font-weight": 600, fill: C.ink, text: "commanded stiffness" }),
      s("circle", { cx: W - m.r - 118, cy: 9, r: 4, fill: C.ink }), s("text", { x: W - m.r - 110, y: 13, "font-size": 10.5, fill: C.muted, text: "weak" }),
      s("circle", { cx: W - m.r - 70, cy: 9, r: 3.5, fill: C.surface, stroke: C.ink, "stroke-width": 1.5 }), s("text", { x: W - m.r - 62, y: 13, "font-size": 10.5, fill: C.muted, text: "healthy joint" }),
            s("text", { x: m.l, y: yB + 44, "font-size": 11.5, "font-weight": 600, fill: C.ink, text: "delivered stiffness" }));
    // what the motion should receive
    svg.append(s("path", { d: `M${sx(r.want)} ${yB + 2}l-5 9h10z`, fill: C.R }));
    // one line per controller and joint: [weak, healthy]
    r.arms.forEach((a, i) => {
      a.cmd.forEach((cmd, j) => {
        const off = (i - 1) * 3;
        svg.append(s("line", { x1: sx(cmd) + off, y1: yT, x2: sx(a.del[j]) + off, y2: yB, stroke: a.c, "stroke-width": j === 0 ? 2.25 : 1.25, opacity: j === 0 ? 1 : 0.75, "stroke-linecap": "round" }));
        const mk = s("circle", { cx: sx(a.del[j]) + off, cy: yB, r: j === 0 ? 5.5 : 4.5, fill: j === 0 ? a.c : C.surface, stroke: j === 0 ? C.surface : a.c, "stroke-width": 2, tabindex: 0 });
        hover(mk, () => [`${a.name} · ${j === 0 ? `weak joint (ρ = ${st.rho.toFixed(2)})` : "healthy joint"}`,
          [{ c: a.c, v: fx(cmd), k: "commanded" }, { c: a.c, v: fx(a.del[j]), k: "delivered" }]]);
        svg.append(mk, s("circle", { cx: sx(cmd) + off, cy: yT, r: 3.5, fill: a.c, stroke: C.surface, "stroke-width": 1.5 }));
      });
    });
    // the wrong order, for the weak joint
    const wr = r.wrong, rt = r.arms[2];
    if (Math.abs(wr.del - rt.del[0]) > 0.01) {
      svg.append(s("line", { x1: sx(wr.cmd), y1: yT, x2: sx(wr.del), y2: yB, stroke: C.R, "stroke-width": 1.5, "stroke-dasharray": "3 4" }));
      const mk = s("circle", { cx: sx(wr.del), cy: yB, r: 5, fill: C.surface, stroke: C.R, "stroke-width": 1.5, "stroke-dasharray": "2 2", tabindex: 0 });
      hover(mk, () => ["Compensate first, then cap the command", [{ c: C.R, v: fx(wr.cmd), k: "commanded" }, { c: C.R, v: fx(wr.del), k: "delivered to the weak joint" }]]);
      svg.append(mk, s("text", { x: sx(wr.del) - 9, y: yB - 8, "text-anchor": "end", "font-size": 10.5, fill: C.muted, text: `reverse order ${fmt(wr.del, 2)}×` }));
    }
    root.replaceChildren(svg);
    out.replaceChildren(h("div", { class: "hd" }, h("span", { text: "weak joint" }), h("span", { text: "commanded → delivered" })), ...r.arms.map((a) => {
      const over = a.del.map((d) => Number.isFinite(r.cap) && d > r.cap * 1.02);
      const short = 100 * (1 - a.del[0] / r.want);
      const msg = over[0] || over[1] ? ["bad", "above the delay cap"] : short > 2 ? ["bad", `weak joint ${fmt(short, 0)} % short`] : ["good", "on target"];
      return h("div", { style: { "--c": a.c } }, h("div", { class: "h" }, h("i"), a.name),
        h("div", { class: "v" }, h("b", { text: fx(a.cmd[0]) }), " → ", h("b", { text: fx(a.del[0]) })),
        h("div", { class: `s ${msg[0]}`, html: msg[0] === "bad" ? ICON.fail : ICON.ok }, msg[1]));
    }));
  }
  responsive(root, (w) => { W = w; draw(); });
}

// ------------------------------------------------------------------------------------------------ Fig. C  evidence erasure (toy)
function eraseSim(mode) {
  const dt = 0.02, rho = 0.4, tauE = 0.12, n = Math.round(9 / dt);
  const t = [], kap = [], err = [], hist = [];
  let k = 1, e = 0, integ = 1, rhoHat = 1;
  for (let i = 0; i < n; i++) {
    const tt = -1 + i * dt, r = tt >= 0 ? rho : 1;
    e += (dt / tauE) * (Math.max(0, 1 / (r * k) - 1) - e);          // excess tracking error caused by the stiffness deficit
    hist.push(e);
    const win = hist.slice(-50), ebar = win.reduce((a, b) => a + b, 0) / win.length;   // 1 s kinematic window
    let next;
    if (mode === "window") next = 1 + 12 * ebar;                     // a memoryless map from the window to the command
    else if (mode === "memory") { integ += dt * 3 * e; next = integ; }               // the same evidence, accumulated in a state
    else { rhoHat += (dt / 0.15) * (r - rhoHat); next = 1 / rhoHat; }                // commanded vs. reported torque gives ρ directly
    k = clamp(next, 1 / 3, 3);
    t.push(tt); kap.push(k); err.push(e);
  }
  return { t, kap, err };
}

function initErase() {
  const root = $("#erase-fig"), cap = $("#erase-cap");
  let mode = "window", W = 0;
  const MODES = [{ id: "window", label: "Kinematics" }, { id: "memory", label: "+ memory" }, { id: "eff", label: "+ efference copy" }];
  segmented($("#erase-mode"), MODES, mode, (v) => { mode = v; draw(); });
  const sims = Object.fromEntries(MODES.map((m) => [m.id, eraseSim(m.id)]));
  const TEXT = {
    window: "The correction works, the error vanishes, the correction is withdrawn. It never settles.",
    memory: "A state remembers what the motion no longer shows. The command holds.",
    eff: "Commanded versus reported torque reveals the fault directly. Fast, and it holds.",
  };
  function draw() {
    if (!W) return;
    const H = 260, m = { l: 40, r: 50, t: 10, b: 30 }, gap = 16, h1 = 124;
    const sx = linear(-1, 8, m.l, W - m.r);
    const syK = logScale(0.8, 3.2, m.t + h1, m.t), syE = linear(0, 1.6, H - m.b, m.t + h1 + gap);
    const svg = s("svg", { class: "chart", viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: "img", "aria-label": "Toy adapter response to a strength fault at time zero" });
    const grid = s("g", { class: "grid" });
    for (let x = 0; x <= 8; x += 2) grid.append(s("line", { x1: sx(x), x2: sx(x), y1: m.t, y2: H - m.b }));
    for (const y of [1, 2.5]) grid.append(s("line", { x1: m.l, x2: W - m.r, y1: syK(y), y2: syK(y) }));
    grid.append(s("line", { x1: m.l, x2: W - m.r, y1: syE(0), y2: syE(0) }));
    svg.append(grid);
    const ax = s("g", { class: "ax" });
    for (let x = 0; x <= 8; x += 2) ax.append(s("text", { x: sx(x), y: H - m.b + 14, "text-anchor": "middle", text: String(x) }));
    ax.append(s("text", { x: m.l - 6, y: syK(1) + 3.5, "text-anchor": "end", text: "1×" }), s("text", { x: m.l - 6, y: syK(2.5) + 3.5, "text-anchor": "end", text: "2.5×" }),
      s("text", { x: m.l - 6, y: syE(0) + 3.5, "text-anchor": "end", text: "0" }));
    svg.append(ax, s("text", { class: "axlab", x: (m.l + W - m.r) / 2, y: H - 3, "text-anchor": "middle", text: "seconds after the actuator weakens to 40 %" }),
      s("text", { x: m.l + 4, y: m.t + 10, "font-size": 11.5, "font-weight": 600, fill: C.ink, text: "commanded stiffness" }), s("text", { x: sx(0) + 5, y: m.t + h1 + gap + 10, "font-size": 11.5, "font-weight": 600, fill: C.ink, text: "tracking error" }),
      s("text", { x: sx(0) - 4, y: H - m.b - 5, "text-anchor": "end", "font-size": 10.5, "font-weight": 600, fill: C.fail, text: "fault" }),
      s("text", { class: "note", x: W - m.r + 4, y: syK(2.5) + 3.5, text: "needed" }));
    svg.append(s("line", { x1: sx(0), x2: sx(0), y1: m.t, y2: H - m.b, stroke: C.fail, "stroke-width": 1 }), s("text", { x: sx(0) + 4, y: m.t + h1 + gap + 10, "font-size": 10.5, "font-weight": 600, fill: C.fail, text: "" }));
    for (const md of MODES) {
      if (md.id === mode) continue;
      svg.append(s("path", { d: path(sims[md.id].t, sims[md.id].kap, sx, syK), fill: "none", stroke: C.rule, "stroke-width": 1.25 }),
        s("path", { d: path(sims[md.id].t, sims[md.id].err, sx, syE), fill: "none", stroke: C.rule, "stroke-width": 1.25 }));
    }
    const sm = sims[mode];
    svg.append(s("path", { d: path(sm.t, sm.kap, sx, syK), fill: "none", stroke: C.R, "stroke-width": 2, "stroke-linejoin": "round" }),
      s("path", { d: path(sm.t, sm.err, sx, syE), fill: "none", stroke: C.ink, "stroke-width": 1.75, "stroke-linejoin": "round" }));
    const hit = s("rect", { class: "hit", x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b });
    const cross = s("line", { y1: m.t, y2: H - m.b, stroke: C.muted, "stroke-width": 1, opacity: 0 });
    svg.append(cross, hit);
    hit.addEventListener("pointermove", (ev) => {
      const tt = clamp(sx.invert(ev.clientX - svg.getBoundingClientRect().left), -1, 7.98), i = Math.round((tt + 1) / 0.02);
      cross.setAttribute("x1", sx(tt)); cross.setAttribute("x2", sx(tt)); cross.setAttribute("opacity", 1);
      tip.show(ev, `t = ${tt.toFixed(2)} s`, [{ c: C.R, v: fx(sm.kap[i]), k: "commanded stiffness" }, { c: C.ink, v: sm.err[i].toFixed(2), k: "excess error" }]);
    });
    hit.addEventListener("pointerleave", () => { cross.setAttribute("opacity", 0); tip.hide(); });
    root.replaceChildren(svg);
    cap.textContent = TEXT[mode];
  }
  responsive(root, (w) => { W = w; draw(); });
}
return { initSlope, initRule, initErase };
})();

// ---- src/js/main.js
__m.main = (function () {
// Entry point: loads the three data indices and wires each section when it approaches the viewport.
// Sources live in src/js/ as ES modules; tools/bundle.py concatenates them into docs/assets/app.js (a classic script).

const { $, $$, h, whenVisible, loadData } = __m.util;
const { initHero, initHardware } = __m.hardware;
const { initDilemma, initGallery } = __m.simgallery;
const { initOverview, initTable } = __m.charts;
const { initSlope, initRule, initErase } = __m.explain;

const errors = [];
window.__errors = errors;
addEventListener("error", (e) => errors.push(String(e.message || e)));
addEventListener("unhandledrejection", (e) => errors.push(String(e.reason?.message || e.reason)));

const guard = (name, fn) => { try { const p = fn(); if (p?.catch) p.catch((e) => { errors.push(`${name}: ${e.message}`); console.error(name, e); }); } catch (e) { errors.push(`${name}: ${e.message}`); console.error(name, e); } };

function chrome() {
  const links = window.RETONE_LINKS || {};
  for (const a of $$("[data-link]")) {
    const url = links[a.dataset.link];
    if (url) { a.href = url; a.removeAttribute("aria-disabled"); a.target = "_blank"; a.rel = "noopener"; a.querySelector(".tag")?.remove(); }
  }
  $("#bib-copy").addEventListener("click", async (e) => {
    const txt = $("#bibtex").textContent;
    try { await navigator.clipboard.writeText(txt); } catch {
      const ta = h("textarea", { style: { position: "fixed", opacity: 0 } }); ta.value = txt; document.body.append(ta); ta.select(); document.execCommand("copy"); ta.remove();
    }
    e.target.textContent = "Copied"; setTimeout(() => { e.target.textContent = "Copy"; }, 1600);
  });
  // top ruler: appears after the hero, tracks the section in view, shows reading progress
  const bar = $("#topbar"), prog = $("#progress"), navA = $$("#topbar nav a");
  const secs = navA.map((a) => $(a.getAttribute("href")));
  let ticking = false;
  const onScroll = () => {
    if (ticking) return;
    ticking = true;
    requestAnimationFrame(() => {
      ticking = false;
      const y = scrollY, max = document.documentElement.scrollHeight - innerHeight;
      bar.classList.toggle("show", y > innerHeight * 0.55);
      prog.style.transform = `scaleX(${max > 0 ? Math.min(1, y / max) : 0})`;
      let cur = -1;
      secs.forEach((s, i) => { if (s && s.getBoundingClientRect().top < innerHeight * 0.4) cur = i; });
      navA.forEach((a, i) => a.classList.toggle("on", i === cur));
    });
  };
  addEventListener("scroll", onScroll, { passive: true });
  onScroll();
}

async function main() {
  chrome();
  const [P, HW, SIM, X2] = await Promise.all([loadData("data/paper.json"), loadData("data/hardware.json"), loadData("data/sim.json"), loadData("data/x2.json")]);
  window.__data = { P, HW, SIM, X2 };
  guard("hero", () => initHero(HW));
  whenVisible($("#dilemma"), () => guard("dilemma", () => initDilemma(P, SIM)));
  whenVisible($("#p1"), () => {
    guard("slope", () => initSlope());
    guard("rule", () => initRule(P));
    guard("erase", () => initErase());
  });
  whenVisible($("#robot"), () => guard("hardware", () => initHardware(HW, X2)));
  whenVisible($("#bodyshift"), () => {
    guard("overview", () => initOverview(P));
    guard("table", () => initTable(P));
  });
  whenVisible($("#gallery"), () => guard("gallery", () => initGallery(P, SIM)));
  document.documentElement.dataset.ready = "1";
}

main().catch((e) => { errors.push(`main: ${e.message}`); console.error(e); });
return {  };
})();
})();
