/* ImgCull — UI + job orchestration.
 *
 * Two engines can scan photos:
 *   - a pool of Web Workers (js/engine-worker.js), each with its own Pyodide
 *     instance running py/main.py — the default, several photos at a time;
 *   - the main-thread PyScript engine (pyInit/pyBegin/pyStep/... exposed on
 *     window) — the fallback while the pool boots, or if workers are blocked.
 * Finished scans are cached in IndexedDB (js/cache.js) so re-adding the same
 * photos loads their metrics instantly; ⟳ forces a fresh scan.
 */
"use strict";

/* ------------------------------------------------------------------ utils */
const $ = (id) => document.getElementById(id);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));

const ACCEPT = /\.(jpe?g|png|webp|gif|tiff?|nef|raw|arw|cr2|crw|dng|orf|pef|rw2|raf|nrw|sr2|srw|kdc|erf|mrw|x3f)$/i;

/* ------------------------------------------------------------------ state */
const photos = [];               // see newPhoto()
let nextId = 1;
let running = false;
let paused = false;
let engineReady = false;         // main-thread PyScript engine is up
let selectedId = null;
let detailId = null;

const CACHE_VERSION = "1";       // bump to invalidate every saved scan
let mainInfo = null;             // pyInit result of the main-thread engine
let poolInfo = null;             // worker-pool result (null until first try)
let engineFaces = null;          // "haar" | "skin" once an engine reported in
const cacheWait = [];            // photos awaiting engineFaces for cache lookup
let moving = false;              // move dialog busy

const cfg = {
  dark: true, darkVal: 45,
  bright: true, brightVal: 215,
  clip: true, clipVal: 25,
  blur: true, blurVal: 50,
  motion: false,
  noface: false, minFaces: 1,
  hideRejected: false,
  view: "all",
  sort: "name",
  cache: true,
};

function newPhoto(file, path) {
  return {
    id: nextId++,
    name: path || file.webkitRelativePath || file.name,
    file,
    lastModified: file.lastModified || 0,
    size: file.size,
    status: "pending",     // pending | running | done | error
    stage: "",
    progress: 0,
    metrics: null,
    error: null,
    reasons: [],
    autoVerdict: null,
    override: null,        // "keep" | "reject" | "flag" | null
    verdict: "pending",
    selected: false,
    fromCache: false,      // results loaded from IndexedDB
    skipCache: false,      // rescan requested: don't read the cache
    moved: false,          // original removed after a move
    movedTo: null,         // name it got in the destination folder
    srcHandle: null,       // FileSystemFileHandle (when opened as a folder)
    srcRoot: null,         // FileSystemDirectoryHandle of the opened folder
    srcPath: null,         // path relative to srcRoot
  };
}

/* ------------------------------------------------------------------ boot */
function setStatus(cls, text) {
  const el = $("engine-status");
  el.className = "engine " + cls;
  el.textContent = text;
}

/* Combine main-engine + worker-pool state into the status badge. */
function refreshStatus() {
  if (!mainInfo && !poolInfo) return;          // nothing tried yet
  const anyOk = (mainInfo && mainInfo.ok) || (poolInfo && poolInfo.ok);
  const faces = (poolInfo && poolInfo.ok && poolInfo.faces) ||
                (mainInfo && mainInfo.ok && mainInfo.faces);
  const stages = (mainInfo && mainInfo.ok && mainInfo.stages) ||
                 (poolInfo && poolInfo.ok && poolInfo.stages);
  const workers = (poolInfo && poolInfo.ok && poolInfo.n)
    ? `${poolInfo.n} scan worker${poolInfo.n > 1 ? "s" : ""}` : null;

  let cls, text;
  if (!anyOk) {
    cls = "error";
    text = "✗ Python failed to load — check network / run tools/fetch_assets.py";
  } else if (faces === "haar") {
    cls = "ready";
    text = `✓ ready${workers ? " · " + workers : ""} · Haar face detector (${stages} stages)`;
  } else if (faces === "skin") {
    cls = "warn";
    text = `⚠ ready${workers ? " · " + workers : ""} · heuristic face detector (vendor cascade missing)`;
  } else {
    cls = "warn";
    text = `⚠ ready${workers ? " · " + workers : ""} · cascade error: ` +
           ((mainInfo && mainInfo.error) || (poolInfo && poolInfo.error) || "");
  }
  setStatus(cls, text);

  const engine = (mainInfo && mainInfo.engine) || (poolInfo && poolInfo.engine);
  let title = "";
  if (engine) title = `numpy ${engine.numpy} · pillow ${engine.pillow} · faces=${engine.faces}`;
  if (!workers && poolInfo && poolInfo.ok === false && poolInfo.error) {
    title += (title ? " · " : "") + "workers unavailable: " + poolInfo.error;
  }
  $("engine-status").title = title;
}

async function waitForEngine() {
  const t0 = Date.now();
  while (!(window.pyInit && window.pyBegin && window.pyStep && window.pyEngineInfo)) {
    if (Date.now() - t0 > 90000) {
      mainInfo = { ok: false, error: "Python failed to load in 90s" };
      refreshStatus();
      return;
    }
    await sleep(120);
  }

  // Best face detector: the OpenCV Haar cascade bundled in vendor/.
  let cascade = null;
  try {
    const res = await fetch("vendor/haarcascade_frontalface_default.xml");
    if (res.ok) cascade = new Uint8Array(await res.arrayBuffer());
  } catch (_) { /* served without vendor/ -> heuristic */ }

  let out;
  try {
    out = JSON.parse(window.pyInit(cascade));
  } catch (e) {
    mainInfo = { ok: false, error: String(e) };
    refreshStatus();
    return;
  }

  engineReady = true;
  mainInfo = out;
  if (out.ok) engineFaces = out.faces;
  refreshStatus();
  cacheFlushWait();
  try {
    const info = JSON.parse(window.pyEngineInfo());
    mainInfo.engine = info;
  } catch (_) {}
  updateButtons();
}

/* ------------------------------------------------------------------ files */
function addFiles(items) {
  const seen = new Set(photos.map((p) => p.name + "|" + p.size));
  let added = 0;
  for (const it of items || []) {
    const f = it instanceof File ? it : (it && it.file);
    if (!f || !ACCEPT.test(f.name)) continue;
    const path = (it && it.path) || f.webkitRelativePath || f.name;
    const key = path + "|" + f.size;
    if (seen.has(key)) continue;
    seen.add(key);
    const p = newPhoto(f, path);
    if (it && it.handle) {
      p.srcHandle = it.handle;
      p.srcRoot = it.root || null;
      p.srcPath = it.path || f.name;
    }
    photos.push(p);
    added++;
    cacheGet(p);                 // instant results if this file was scanned before
  }
  if (added) {
    render();
    updateAll();
  }
  return added;
}

function walkEntry(entry, out) {
  return new Promise((resolve) => {
    if (!entry) return resolve();
    if (entry.isFile) {
      entry.file((f) => { out.push(f); resolve(); }, () => resolve());
    } else if (entry.isDirectory) {
      const reader = entry.createReader();
      const readBatch = () => reader.readEntries(async (ents) => {
        if (!ents.length) return resolve();
        for (const en of ents) await walkEntry(en, out);
        readBatch();
      }, () => resolve());
      readBatch();
    } else resolve();
  });
}

async function filesFromDrop(e) {
  const items = e.dataTransfer && e.dataTransfer.items;
  if (items && items.length && items[0].webkitGetAsEntry) {
    const entries = [];
    for (let i = 0; i < items.length; i++) {
      const en = items[i].webkitGetAsEntry && items[i].webkitGetAsEntry();
      if (en) entries.push(en);
    }
    if (entries.length) {
      const files = [];
      for (const en of entries) await walkEntry(en, files);
      return files;
    }
  }
  return Array.from((e.dataTransfer && e.dataTransfer.files) || []);
}

/* ------------------------------------------------------------------ verdicts */
function applyVerdict(p) {
  if (p.status === "error") { p.verdict = "error"; return; }
  const m = p.metrics;
  if (!m || !m.ok) { p.verdict = "pending"; return; }

  const b = m.brightness, s = m.sharpness, f = m.faces;
  const reasons = [];

  if (cfg.dark && b.mean < cfg.darkVal) reasons.push(`too dark (${b.mean})`);
  if (cfg.bright && b.mean > cfg.brightVal) reasons.push(`too bright (${b.mean})`);
  if (cfg.clip && (b.shadowPct > cfg.clipVal || b.highlightPct > cfg.clipVal)) {
    reasons.push(`clipped (${b.shadowPct}% / ${b.highlightPct}%)`);
  }
  if (cfg.blur && s.lapVar < cfg.blurVal) {
    reasons.push(s.blur === "motion" ? "motion blur" : "blurry / soft");
  } else if (cfg.motion && s.blur === "motion") {
    reasons.push("motion blur");
  }
  if (cfg.noface && f.count < cfg.minFaces) reasons.push("no faces");

  p.reasons = reasons;
  p.autoVerdict = reasons.length ? "reject" : "keep";
  p.verdict = p.override || p.autoVerdict;
}

function reapplyAll() {
  photos.forEach(applyVerdict);
  render();
  updateAll();
}

/* ------------------------------------------------------------------ processing */
async function runQueue() {
  if (running || !engineReady) return;
  running = true;
  paused = false;
  updateButtons();
  $("progress-wrap").hidden = false;

  while (true) {
    if (paused) break;
    const p = photos.find((x) => x.status === "pending");
    if (!p) break;
    await processOne(p);
  }

  running = false;
  paused = false;
  updateButtons();
  updateProgress();
}

async function processOne(p) {
  p.status = "running";
  p.stage = "decode";
  p.progress = 0;
  renderCard(p);
  updateProgress();

  try {
    const buf = await p.file.arrayBuffer();
    const begin = JSON.parse(window.pyBegin(p.name, new Uint8Array(buf)));
    if (!begin || !begin.ok) {
      p.status = "error";
      p.error = (begin && begin.error) || "decode failed";
      renderCard(p);
      updateAll();
      return;
    }
    p.info = begin;

    while (true) {
      const st = JSON.parse(window.pyStep(24));
      if (!st || st.error) {
        p.status = "error";
        p.error = (st && st.error) || "engine error";
        break;
      }
      p.stage = st.stage;
      p.progress = st.progress || 0;
      renderCard(p);
      updateProgress();

      if (st.done) {
        if (st.metrics && st.metrics.ok) {
          p.metrics = st.metrics;
          p.status = "done";
          applyVerdict(p);
        } else {
          p.status = "error";
          p.error = (st.metrics && st.metrics.error) || st.error || "analysis failed";
        }
        break;
      }
      await sleep(0);          // let the browser paint
    }
  } catch (e) {
    p.status = "error";
    p.error = String(e && e.message ? e.message : e);
  }

  renderCard(p);
  updateAll();
}

/* ------------------------------------------------------------------ rendering */
function statCls(el, bad, warn) {
  el.classList.remove("bad", "warn");
  if (bad) el.classList.add("bad");
  else if (warn) el.classList.add("warn");
}

function cardHTML(p) {
  const m = p.metrics;
  const badge = p.status === "done"
    ? (p.verdict === "keep" ? '<span class="badge keep">✓</span>'
      : p.verdict === "reject" ? '<span class="badge reject">✗</span>'
      : p.verdict === "flag" ? '<span class="badge flag">⚑</span>'
      : p.verdict === "error" ? '<span class="badge reject">!</span>' : "")
    : "";
  const spinner = p.status === "running"
    ? `<div class="spinner"><span class="pct">${Math.round(p.progress * 100)}%</span><span>${p.stage}</span></div>
       <div class="stagebar"><i style="width:${Math.round(p.progress * 100)}%"></i></div>`
    : "";
  const img = m && m.thumb
    ? `<img src="${m.thumb}" alt="">`
    : `<span class="placeholder">${p.status === "error" ? "⚠" : "…"}</span>`;
  const stats = m ? `
      <i class="stat br" title="mean brightness">☀ <b>${m.brightness.mean}</b></i>
      <i class="stat sh" title="sharpness (higher = sharper)">▦ <b>${m.sharpness.lapVar}</b></i>
      <i class="stat fa" title="faces">☺ <b>${m.faces.count}</b></i>` : "";
  const reasons = (p.status === "error")
    ? `<span title="${p.error || ""}">error</span>`
    : p.reasons.map((r) => `<span>${r}</span>`).join("");
  return `
    <div class="thumb">${img}${badge}${spinner}</div>
    <div class="meta">
      <span class="fname" title="${escapeAttr(p.name)}">${escapeHtml(p.name)}</span>
      <span class="stats">${stats}</span>
    </div>
    <div class="reasons">${reasons}</div>`;
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"]/g, (c) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
}
const escapeAttr = escapeHtml;

function visiblePhotos() {
  let list = photos.filter((p) => {
    if (cfg.hideRejected && p.verdict === "reject") return false;
    if (cfg.view === "keep") return p.verdict === "keep";
    if (cfg.view === "reject") return p.verdict === "reject";
    if (cfg.view === "flag") return p.verdict === "flag";
    return true;
  });
  const lap = (p) => (p.metrics ? p.metrics.sharpness.lapVar : -1);
  const brt = (p) => (p.metrics ? p.metrics.brightness.mean : -1);
  const fac = (p) => (p.metrics ? p.metrics.faces.count : -1);
  const cmp = {
    name: (a, b) => a.name.localeCompare(b.name),
    "sharp-desc": (a, b) => lap(b) - lap(a),
    "sharp-asc": (a, b) => lap(a) - lap(b),
    dark: (a, b) => brt(a) - brt(b),
    bright: (a, b) => brt(b) - brt(a),
    faces: (a, b) => fac(b) - fac(a),
  }[cfg.sort];
  return list.sort(cmp);
}

function cardClass(p) {
  const v = ["card"];
  if (p.status === "done") {
    if (p.verdict === "keep") v.push("v-keep");
    else if (p.verdict === "reject") v.push("v-reject");
    else if (p.verdict === "flag") v.push("v-flag");
  }
  if (p.selected || p.id === selectedId) v.push("selected");
  return v.join(" ");
}

function render() {
  const grid = $("grid");
  grid.innerHTML = "";
  const list = visiblePhotos();
  for (const p of list) {
    const el = document.createElement("article");
    el.className = cardClass(p);
    el.dataset.id = p.id;
    el.innerHTML = cardHTML(p);
    grid.appendChild(el);
  }
  $("empty-state").hidden = photos.length > 0;
}

function renderCard(p) {
  const el = document.querySelector(`.card[data-id="${p.id}"]`);
  if (!el) return;                 // filtered out of the current view
  el.className = cardClass(p);
  el.innerHTML = cardHTML(p);
}

/* ------------------------------------------------------------------ counters/buttons/progress */
function counts() {
  const c = { all: photos.length, keep: 0, reject: 0, flag: 0, done: 0, error: 0, pending: 0 };
  for (const p of photos) {
    if (p.status === "done") c.done++;
    if (p.status === "error") c.error++;
    if (p.status === "pending") c.pending++;
    if (p.verdict === "keep") c.keep++;
    else if (p.verdict === "reject") c.reject++;
    else if (p.verdict === "flag") c.flag++;
  }
  return c;
}

function updateButtons() {
  const c = counts();
  $("btn-start").disabled = !engineReady || running || c.pending === 0;
  $("btn-pause").hidden = !running;
  $("btn-start").hidden = running;
  $("btn-reset").disabled = photos.length === 0;
  $("btn-export").disabled = c.done === 0;
}

function updateAll() {
  const c = counts();
  $("cnt-all").textContent = c.all;
  $("cnt-keep").textContent = c.keep;
  $("cnt-reject").textContent = c.reject;
  $("cnt-flag").textContent = c.flag;
  updateButtons();
  updateProgress();
  if (detailId != null) renderDetail();
}

function updateProgress() {
  const c = counts();
  if (photos.length === 0) { $("progress-wrap").hidden = true; return; }
  $("progress-wrap").hidden = false;
  const processed = c.done + c.error;
  const pct = photos.length ? (processed / photos.length) * 100 : 0;
  $("progress-fill").style.width = pct.toFixed(1) + "%";
  const run = photos.find((p) => p.status === "running");
  $("progress-text").textContent = run
    ? `${processed}/${photos.length} · ${run.stage} ${Math.round(run.progress * 100)}% · ${run.name}`
    : `${processed}/${photos.length} processed` +
      (c.error ? ` · ${c.error} failed` : "") +
      (c.pending && !running ? " · press Start" : "");
}

/* ------------------------------------------------------------------ detail inspector */
function openDetail(id) {
  detailId = id;
  $("detail").hidden = false;
  renderDetail();
}
function closeDetail() {
  detailId = null;
  $("detail").hidden = true;
}
function stepDetail(dir) {
  const list = visiblePhotos();
  const i = list.findIndex((p) => p.id === detailId);
  if (i < 0) return;
  const n = (i + dir + list.length) % list.length;
  detailId = list[n].id;
  renderDetail();
}

function renderDetail() {
  const p = photos.find((x) => x.id === detailId);
  if (!p) return closeDetail();

  $("detail-name").textContent = p.name;

  const v = p.status === "done" ? p.verdict : (p.status === "error" ? "error" : "pending");
  const chip = $("detail-verdict");
  chip.className = "detail-verdict " + (v === "error" ? "reject" : v);
  chip.textContent = v.toUpperCase() +
    (p.status === "done" && !p.override ? " (auto)" : p.override ? " (manual)" : "");

  $("detail-reasons").innerHTML = p.status === "error"
    ? `<span>${escapeHtml(p.error || "error")}</span>`
    : p.reasons.map((r) => `<span>${r}</span>`).join("");

  const m = p.metrics;
  const img = $("detail-img");
  const boxes = $("face-boxes");
  const frame = $("detail-frame");
  if (m && m.width && m.height) {
    const ar = (m.width / m.height).toFixed(5);
    frame.style.aspectRatio = `${m.width} / ${m.height}`;
    frame.style.width = `min(100%, calc(58vh * ${ar}))`;
    frame.style.minHeight = "0";
  } else {
    frame.style.aspectRatio = "";
    frame.style.width = "";
    frame.style.minHeight = "";
  }
  if (m && m.thumb) {
    img.src = m.thumb;
    const bw = (m.faces.boxes || []).map(([x, y, w, h]) => {
      const L = (x / m.width) * 100, T = (y / m.height) * 100;
      const W = (w / m.width) * 100, H = (h / m.height) * 100;
      return `<i style="left:${L}%;top:${T}%;width:${W}%;height:${H}%"></i>`;
    }).join("");
    boxes.innerHTML = bw;
  } else {
    img.removeAttribute("src");
    boxes.innerHTML = "";
  }

  // table
  const rows = [];
  const add = (k, val) => rows.push(`<tr><td>${k}</td><td>${val}</td></tr>`);
  if (p.status === "error") {
    add("error", escapeHtml(p.error || "?"));
  }
  if (m) {
    add("size", `${m.width} × ${m.height} px`);
    add("file", `${(p.size / 1024 / 1024).toFixed(2)} MB`);
    add("decoded from", escapeHtml(m.source + (m.note ? " — " + m.note : "")));
    add("brightness",
      `${m.brightness.mean} mean · median ${m.brightness.median} · ` +
      `p05 ${m.brightness.p05} · p95 ${m.brightness.p95}`);
    add("clipped pixels",
      `${m.brightness.shadowPct}% shadow · ${m.brightness.highlightPct}% highlight`);
    add("sharpness",
      `${m.sharpness.lapVar} lap-var · ${m.sharpness.tenengrad} tenengrad`);
    add("blur analysis",
      `${m.sharpness.blur} · anisotropy ${m.sharpness.anisotropy}`);
    add("faces",
      `${m.faces.count} found <span class="hint">(${m.faces.method})</span>`);
    add("analysis time", `${m.ms} ms`);
  } else if (p.status === "pending") {
    add("status", "waiting in queue");
  } else if (p.status === "running") {
    add("status", `${p.stage} ${Math.round(p.progress * 100)}%`);
  }
  $("detail-table").innerHTML = rows.join("");
  $("detail-note").textContent = "";

  for (const [id, val] of [["d-keep", "keep"], ["d-reject", "reject"], ["d-flag", "flag"]]) {
    $(id).classList.toggle("active", p.override === val);
  }

  drawHistogram(m);
}

function drawHistogram(m) {
  const cv = $("detail-hist");
  const ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H);
  if (!m || !m.brightness) return;
  const hist = m.brightness.hist || [];
  const max = Math.max(1, ...hist);
  const bw = W / hist.length;
  hist.forEach((v, i) => {
    const h = (v / max) * (H - 4);
    const t = i / (hist.length - 1);
    ctx.fillStyle = `hsl(${(1 - t) * 240}, 70%, 55%)`;
    ctx.fillRect(i * bw, H - h, Math.max(1, bw - 1), h);
  });
}

/* ------------------------------------------------------------------ actions */
function setOverride(val) {
  const p = photos.find((x) => x.id === (detailId != null ? detailId : selectedId));
  if (!p || p.status !== "done") return;
  p.override = (p.override === val) ? null : val;
  applyVerdict(p);
  renderCard(p);
  updateAll();
}

function batchOverride(val) {
  let n = 0;
  for (const p of photos) {
    if (p.selected && p.status === "done") {
      p.override = val;
      applyVerdict(p);
      renderCard(p);
      n++;
    }
  }
  if (n) updateAll();
}

function exportCsv() {
  const head = [
    "file", "verdict", "override", "reasons", "width", "height", "bytes",
    "source", "brightness_mean", "shadow_pct", "highlight_pct",
    "lap_var", "tenengrad", "blur_type", "anisotropy",
    "faces", "face_method", "analysis_ms",
  ];
  const esc = (v) => {
    const s = v == null ? "" : String(v);
    return /[",\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
  };
  const lines = [head.join(",")];
  for (const p of photos) {
    const m = p.metrics;
    if (!m) continue;
    lines.push([
      p.name, p.verdict, p.override || "", p.reasons.join("; "),
      m.width, m.height, p.size, m.source,
      m.brightness.mean, m.brightness.shadowPct, m.brightness.highlightPct,
      m.sharpness.lapVar, m.sharpness.tenengrad, m.sharpness.blur,
      m.sharpness.anisotropy, m.faces.count, m.faces.method, m.ms,
    ].map(esc).join(","));
  }
  const blob = new Blob([lines.join("\n")], { type: "text/csv" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "imgcull-report.csv";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}

function resetAll() {
  if (running) return;
  try { window.pyCancel && window.pyCancel(); } catch (_) {}
  photos.length = 0;
  selectedId = null;
  closeDetail();
  render();
  updateAll();
}

/* ------------------------------------------------------------------ events */
function bind() {
  $("btn-files").onclick = () => $("input-files").click();
  $("btn-folder").onclick = () => $("input-folder").click();
  $("input-files").onchange = (e) => { addFiles(e.target.files); e.target.value = ""; };
  $("input-folder").onchange = (e) => { addFiles(e.target.files); e.target.value = ""; };

  $("btn-start").onclick = runQueue;
  $("btn-pause").onclick = () => { paused = true; $("btn-pause").disabled = true; };
  $("btn-reset").onclick = resetAll;
  $("btn-export").onclick = exportCsv;

  $("btn-keep-sel").onclick = () => batchOverride("keep");
  $("btn-reject-sel").onclick = () => batchOverride("reject");
  $("btn-clear-over").onclick = () => {
    for (const p of photos) {
      if (p.override != null) { p.override = null; applyVerdict(p); renderCard(p); }
    }
    updateAll();
  };

  // view tabs
  $("view-tabs").onclick = (e) => {
    const b = e.target.closest("button[data-view]");
    if (!b) return;
    cfg.view = b.dataset.view;
    for (const x of $("view-tabs").children) x.classList.toggle("active", x === b);
    render();
    updateAll();
  };

  // rule toggles + sliders
  const bindRule = (checkId, rangeId, valId, key, valKey) => {
    const c = $(checkId), r = $(rangeId), v = $(valId);
    if (c) c.onchange = () => { cfg[key] = c.checked; if (r) r.disabled = !c.checked; reapplyAll(); };
    if (r) r.oninput = () => {
      cfg[valKey] = Number(r.value);
      if (v) v.textContent = r.value;
      reapplyAll();
    };
  };
  bindRule("rule-dark", "rng-dark", "val-dark", "dark", "darkVal");
  bindRule("rule-bright", "rng-bright", "val-bright", "bright", "brightVal");
  bindRule("rule-clip", "rng-clip", "val-clip", "clip", "clipVal");
  bindRule("rule-blur", "rng-blur", "val-blur", "blur", "blurVal");
  bindRule("rule-noface", "rng-faces", "val-faces", "noface", "minFaces");
  $("rule-motion").onchange = (e) => { cfg.motion = e.target.checked; reapplyAll(); };
  $("hide-rejected").onchange = (e) => { cfg.hideRejected = e.target.checked; render(); updateAll(); };
  $("sort-by").onchange = (e) => { cfg.sort = e.target.value; render(); };

  // grid interactions (delegated)
  $("grid").addEventListener("click", (e) => {
    const card = e.target.closest(".card");
    if (!card) return;
    const id = Number(card.dataset.id);
    const p = photos.find((x) => x.id === id);
    if (!p) return;
    selectedId = (selectedId === id) ? null : id;
    photos.forEach((x) => { x.selected = x.id === selectedId; });
    render();
    updateAll();
  });
  $("grid").addEventListener("dblclick", (e) => {
    const card = e.target.closest(".card");
    if (card) openDetail(Number(card.dataset.id));
  });

  // inspector
  $("detail-close").onclick = closeDetail;
  $("detail").onclick = (e) => { if (e.target.id === "detail") closeDetail(); };
  $("d-keep").onclick = () => setOverride("keep");
  $("d-reject").onclick = () => setOverride("reject");
  $("d-flag").onclick = () => setOverride("flag");
  $("d-prev").onclick = () => stepDetail(-1);
  $("d-next").onclick = () => stepDetail(1);

  // keyboard
  document.addEventListener("keydown", (e) => {
    if (e.target.matches("input, select, textarea")) return;
    const open = detailId != null;
    switch (e.key) {
      case "Escape": if (open) { closeDetail(); e.preventDefault(); } break;
      case "ArrowLeft": if (open) { stepDetail(-1); e.preventDefault(); } break;
      case "ArrowRight": if (open) { stepDetail(1); e.preventDefault(); } break;
      case "k": case "K": setOverride("keep"); break;
      case "r": case "R": setOverride("reject"); break;
      case "f": case "F": setOverride("flag"); break;
      case " ": {
        const id = open ? detailId : selectedId;
        if (id != null) {
          const p = photos.find((x) => x.id === id);
          if (p) {
            p.selected = !p.selected;
            selectedId = p.selected ? p.id : null;
            render(); updateAll(); e.preventDefault();
          }
        }
        break;
      }
    }
  });

  // drag & drop (files and folders)
  let dragDepth = 0;
  window.addEventListener("dragenter", (e) => {
    if (!e.dataTransfer || !Array.from(e.dataTransfer.types).includes("Files")) return;
    e.preventDefault();
    dragDepth++;
    $("drop-overlay").hidden = false;
  });
  window.addEventListener("dragover", (e) => {
    if (e.dataTransfer && Array.from(e.dataTransfer.types).includes("Files")) e.preventDefault();
  });
  window.addEventListener("dragleave", () => {
    dragDepth = Math.max(0, dragDepth - 1);
    if (!dragDepth) $("drop-overlay").hidden = true;
  });
  window.addEventListener("drop", async (e) => {
    if (!e.dataTransfer) return;
    e.preventDefault();
    dragDepth = 0;
    $("drop-overlay").hidden = true;
    const files = await filesFromDrop(e);
    addFiles(files);
  });
}

/* ------------------------------------------------------------------ go */
function init() {
  if (location.protocol === "file:") $("file-warning").hidden = false;
  bind();
  render();
  updateAll();
  waitForEngine();
}

document.addEventListener("DOMContentLoaded", init);
