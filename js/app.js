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
    copied: false,         // copy placed in the destination, original kept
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
    refreshStatus();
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

/* ------------------------------------------------------------------ cache */
function cacheKey(p) {
  const det = engineFaces || "?";
  const base = p.name.split(/[\\/]/).pop();     // survive moves between folders
  return `v${CACHE_VERSION}|${det}|${base}|${p.size}|${p.lastModified}`;
}

async function cacheGet(p) {
  if (!cfg.cache || p.skipCache || !window.ImgCache) return;
  if (!engineFaces) { cacheWait.push(p); return; }   // retry once the engine reports in
  let rec = null;
  try { rec = await ImgCache.get(cacheKey(p)); } catch (_) { return; }
  if (!rec || !rec.metrics || !rec.metrics.ok) return;
  if (p.status !== "pending" || !photos.includes(p)) return;
  p.metrics = rec.metrics;
  p.fromCache = true;
  p.status = "done";
  applyVerdict(p);
  renderCard(p);
  updateAll();
}

function cacheFlushWait() {
  const list = cacheWait.splice(0);
  for (const p of list) cacheGet(p);
}

function cachePut(p) {
  if (!cfg.cache || !window.ImgCache) return;
  if (!p.metrics || !p.metrics.ok || !engineFaces) return;
  const rec = {
    key: cacheKey(p),
    version: CACHE_VERSION,
    detector: engineFaces,
    at: Date.now(),
    metrics: p.metrics,
  };
  ImgCache.put(rec).then(refreshCacheCount).catch(() => {});
}

function refreshCacheCount() {
  if (!window.ImgCache) return;
  ImgCache.count()
    .then((n) => { const el = $("cache-count"); if (el) el.textContent = n; })
    .catch(() => {});
}

/* ------------------------------------------------------------ rescan ----- */
function rescanPhotos(list) {
  let n = 0;
  for (const p of list) {
    if (!p.file) continue;                       // original was moved away
    if (p.status !== "done" && p.status !== "error") continue;
    p.status = "pending";
    p.skipCache = true;                          // ignore saved results this time
    p.fromCache = false;
    p.error = null;
    p.stage = "";
    p.progress = 0;
    n++;                                         // old metrics stay for the thumbnail
  }
  if (!n) return;
  render();
  updateAll();
  if (!running) runQueue();
}

/* --------------------------------------------------------- worker pool --- */
/* A set of Web Workers, each running its own Pyodide + py/main.py, so several
 * photos are analysed at the same time.  Falls back to the main-thread engine
 * whenever the pool is not available (see runQueue). */
const pool = {
  workers: [],      // {worker, ready, busy, jobId, dead, replied}
  n: 0,             // requested size of the current pool
  replies: 0,       // workers that answered init
  starting: false,
  failed: false,    // last attempt failed for this size — don't retry it
  slotWaiters: [],
};

function desiredWorkers() {
  const v = ($("workers") && $("workers").value) || "auto";
  if (v === "auto") {
    return Math.max(1, Math.min(4, (navigator.hardwareConcurrency || 4) - 1));
  }
  return Math.max(1, Math.min(8, parseInt(v, 10) || 1));
}

const poolBusy = () => pool.workers.filter((w) => w.busy).length;
const poolLive = () => pool.workers.filter((w) => w.ready && !w.dead);
const poolReady = () => poolLive().length > 0;

function wakeWaiters() {
  const waiters = pool.slotWaiters.splice(0);
  for (const fn of waiters) fn();
}

function poolStop() {
  for (const w of pool.workers) {
    try { w.worker.postMessage({ type: "shutdown" }); w.worker.terminate(); } catch (_) {}
  }
  pool.workers = [];
  pool.n = 0;
  wakeWaiters();
}

function poolStart() {
  const want = desiredWorkers();
  if (pool.starting) return;
  if (poolBusy() > 0) return;                    // never yank a running pool
  if (poolReady() && pool.n === want) return;    // already the right size
  if (pool.failed && pool.n === want) return;    // don't hammer a broken setup
  poolStop();

  pool.n = want;
  pool.replies = 0;
  pool.starting = true;
  pool.failed = false;

  const base = document.baseURI;
  const initMsg = {
    type: "init",
    configUrl: new URL("pyscript.json", base).href,
    engineUrl: new URL("py/main.py", base).href,
    cascadeUrl: new URL("vendor/haarcascade_frontalface_default.xml", base).href,
  };

  try {
    for (let i = 0; i < want; i++) {
      const w = {
        worker: new Worker(new URL("js/engine-worker.js", base), { type: "module" }),
        ready: false, busy: false, jobId: null, dead: false, replied: false,
      };
      pool.workers.push(w);
      w.worker.onmessage = (ev) => onWorkerMessage(w, ev.data || {});
      w.worker.onerror = (ev) => onWorkerDead(w, ev.message || "worker crashed");
      w.worker.onmessageerror = () => onWorkerDead(w, "worker message could not be deserialised");
      w.worker.postMessage(initMsg);
    }
  } catch (err) {
    pool.failed = true;
    pool.starting = false;
    poolInfo = { ok: false, error: String(err && err.message ? err.message : err) };
    refreshStatus();
    updateButtons();
  }
}

function markReplied(w) {
  if (w.replied) return;
  w.replied = true;
  pool.replies++;
  if (pool.replies >= pool.n) pool.starting = false;
}

function workerReady(w, info) {
  w.ready = true;
  markReplied(w);
  if (!engineFaces) engineFaces = info.faces;
  poolInfo = {
    ok: true,
    n: poolLive().length,
    faces: info.faces,
    stages: info.stages,
    engine: info.engine,
  };
  refreshStatus();
  updateButtons();
  cacheFlushWait();
}

function workerInitError(w, error) {
  w.dead = true;
  markReplied(w);
  if (!poolReady()) {
    pool.failed = true;
    poolInfo = { ok: false, error };
  }
  refreshStatus();
  updateButtons();
}

function onWorkerDead(w, why) {
  const wasReplied = w.replied;
  w.dead = true;
  w.busy = false;
  const id = w.jobId;
  w.jobId = null;
  if (!wasReplied) markReplied(w);
  if (id != null) {
    const p = photos.find((x) => x.id === id);
    if (p && p.status === "running") {           // requeue — another engine can take it
      p.status = "pending";
      p.stage = "";
      p.progress = 0;
      renderCard(p);
    }
  }
  if (!poolReady()) {
    pool.failed = true;
    if (!poolInfo || poolInfo.ok) {
      poolInfo = { ok: false, error: why || "worker crashed" };
      refreshStatus();
    }
  }
  wakeWaiters();
  updateButtons();
  updateProgress();
}

function releaseWorker(w) {
  if (!w.busy) return;
  w.busy = false;
  w.jobId = null;
  wakeWaiters();
}

function waitFreeWorker() {
  return new Promise((resolve) => {
    const attempt = () => {
      if (!poolReady()) return resolve(null);
      const w = poolLive().find((x) => !x.busy);
      if (w) return resolve(w);
      pool.slotWaiters.push(attempt);
    };
    attempt();
  });
}

async function dispatchPhoto(p, w) {
  w.busy = true;
  w.jobId = p.id;
  p.status = "running";
  p.stage = "read";
  p.progress = 0;
  renderCard(p);
  updateProgress();
  try {
    if (!p.file) throw new Error("file is no longer available");
    const buf = await p.file.arrayBuffer();
    w.worker.postMessage({ type: "scan", id: p.id, name: p.name, bytes: buf }, [buf]);
  } catch (err) {
    releaseWorker(w);
    p.status = "error";
    p.error = String(err && err.message ? err.message : err);
    renderCard(p);
    updateAll();
  }
}

function finishJob(p, w, metrics, info) {
  releaseWorker(w);
  if (!p || p.status !== "running") return;
  if (info) p.info = info;
  if (metrics && metrics.ok) {
    p.metrics = metrics;
    p.status = "done";
    p.fromCache = false;
    applyVerdict(p);
    cachePut(p);
  } else {
    p.status = "error";
    p.error = (metrics && metrics.error) || "analysis failed";
  }
  renderCard(p);
  updateAll();
}

function onWorkerMessage(w, m) {
  switch (m.type) {
    case "ready":
      workerReady(w, m);
      break;
    case "init-error":
      workerInitError(w, m.error || "init failed");
      break;
    case "progress": {
      const p = photos.find((x) => x.id === m.id);
      if (!p || p.status !== "running") break;
      p.stage = m.stage;
      p.progress = m.progress || 0;
      renderCard(p);
      updateProgress();
      break;
    }
    case "done":
      finishJob(photos.find((x) => x.id === m.id), w, m.metrics, m.info);
      break;
    case "error": {
      releaseWorker(w);
      const p = photos.find((x) => x.id === m.id);
      if (!p || p.status !== "running") break;
      p.status = "error";
      p.error = m.error || "engine error";
      renderCard(p);
      updateAll();
      break;
    }
    case "cancelled":
      releaseWorker(w);
      break;
  }
}

async function drainPool() {
  while (poolBusy() > 0) await sleep(60);
}

function poolCancelAll() {
  for (const w of pool.workers) {
    if (w.busy && w.jobId != null) {
      try { w.worker.postMessage({ type: "cancel", id: w.jobId }); } catch (_) {}
    }
  }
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
  if (running) return;
  if (!poolReady() && !engineReady) return;
  running = true;
  paused = false;
  $("btn-pause").disabled = false;
  updateButtons();
  $("progress-wrap").hidden = false;
  poolStart();                       // (re)size the pool for this run if idle

  try {
    for (;;) {
      while (!paused) {
        const p = photos.find((x) => x.status === "pending");
        if (!p) break;
        if (poolReady()) {
          const w = await waitFreeWorker();
          if (!w) continue;          // pool went away — re-evaluate the branch
          if (paused) break;
          dispatchPhoto(p, w);       // runs in the background; we loop for the next one
        } else {
          await processOne(p);       // main-thread fallback
        }
      }
      await drainPool();
      // A rescan may have queued photos while we were draining.
      if (paused || !photos.some((x) => x.status === "pending")) break;
    }
  } finally {
    running = false;
    paused = false;
    $("btn-pause").disabled = false;
    updateButtons();
    updateProgress();
  }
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
          p.fromCache = false;
          applyVerdict(p);
          cachePut(p);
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
    ? `<img src="${m.thumb}" alt="" draggable="false">`
    : `<span class="placeholder">${p.status === "error" ? "⚠" : "…"}</span>`;
  const stats = m ? `
      <i class="stat br" title="mean brightness">☀ <b>${m.brightness.mean}</b></i>
      <i class="stat sh" title="sharpness (higher = sharper)">▦ <b>${m.sharpness.lapVar}</b></i>
      <i class="stat fa" title="faces">☺ <b>${m.faces.count}</b></i>` : "";
  const chips = [];
  if (p.fromCache && p.status === "done") {
    chips.push('<i class="chip" title="results loaded from the saved scan">cached</i>');
  }
  if (p.moved) {
    chips.push(`<i class="chip moved" title="moved to ${escapeAttr(p.movedTo || "another folder")}">moved</i>`);
  } else if (p.copied) {
    chips.push(`<i class="chip moved" title="copied to ${escapeAttr(p.movedTo || "another folder")}">copied</i>`);
  }
  const rescanBtn = p.file && (p.status === "done" || p.status === "error")
    ? `<button class="card-rescan" data-rescan="${p.id}" title="re-scan this photo">⟳</button>` : "";
  const reasons = (p.status === "error")
    ? `<span title="${escapeAttr(p.error || "")}">error</span>`
    : p.reasons.map((r) => `<span>${r}</span>`).join("");
  return `
    <div class="thumb">${rescanBtn}${img}${badge}${spinner}</div>
    <div class="meta">
      <span class="fname" title="${escapeAttr(p.name)}">${escapeHtml(p.name)}</span>
      <span class="stats">${stats}${chips.join("")}</span>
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
  const canScan = engineReady || poolReady();
  $("btn-start").disabled = !canScan || running || c.pending === 0;
  $("btn-pause").hidden = !running;
  $("btn-start").hidden = running;
  $("btn-reset").disabled = photos.length === 0;
  $("btn-export").disabled = c.done === 0;
  const scannable = photos.some((p) =>
    p.file && (p.status === "done" || p.status === "error"));
  $("btn-rescan").disabled = !canScan || !scannable;
  $("btn-move").disabled = c.done === 0 || moving;
  const sel = $("workers");
  if (sel) sel.disabled = running || poolBusy() > 0;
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
  const runs = photos.filter((p) => p.status === "running");
  const cached = photos.filter((p) => p.fromCache).length;
  let text;
  if (runs.length) {
    text = `${processed}/${photos.length} · ${runs.length} scanning` +
      (runs.length === 1
        ? ` · ${runs[0].stage} ${Math.round(runs[0].progress * 100)}% · ${runs[0].name}`
        : "");
  } else {
    text = `${processed}/${photos.length} processed` +
      (c.error ? ` · ${c.error} failed` : "") +
      (cached ? ` · ${cached} from cache` : "") +
      (c.pending && !running ? " · press Start" : "");
  }
  $("progress-text").textContent = text;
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
  const vp = $("detail-viewport");
  if (m && m.width && m.height) {
    const ar = (m.width / m.height).toFixed(5);
    vp.style.aspectRatio = `${m.width} / ${m.height}`;
    vp.style.width = `min(100%, calc(58vh * ${ar}))`;
    vp.style.minHeight = "0";
  } else {
    vp.style.aspectRatio = "";
    vp.style.width = "";
    vp.style.minHeight = "";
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
    if (p.fromCache) {
      add("results", "loaded from saved scan — ⟳ to re-run");
    }
    if (p.moved) {
      add("moved to", escapeHtml(p.movedTo || "another folder"));
    } else if (p.copied) {
      add("copied to", escapeHtml(p.movedTo || "another folder"));
    }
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
  $("d-rescan").disabled = !p.file ||
    (p.status !== "done" && p.status !== "error") || moving;

  resetView();
  showFullRes(p, m && m.thumb ? m.thumb : null);
  drawHistogram(m);
}

/* ---------------------------------------------------- full-res preview --- */
/* The card/inspector thumbnail comes from the scan (small data-URL); the
 * inspector additionally swaps in the full-resolution image as soon as it can
 * be produced:  the original bytes for formats the browser decodes itself,
 * or pyPreview() (fresh decode, no session state) for RAW/TIFF.  Results are
 * cached per photo (LRU of 8) so stepping back and forth is instant. */
let fullToken = 0;
const fullCache = new Map();          // photo id -> {url, blob}

function cacheFull(id, rec) {
  fullCache.delete(id);
  fullCache.set(id, rec);
  while (fullCache.size > 8) {
    const oldest = fullCache.keys().next().value;
    const stale = fullCache.get(oldest);
    if (stale && stale.blob) URL.revokeObjectURL(stale.url);
    fullCache.delete(oldest);
  }
}

async function makeFullRes(p) {
  const hit = fullCache.get(p.id);
  if (hit) { cacheFull(p.id, hit); return hit.url; }
  if (!p.file) return null;                      // original was moved away
  const ext = (p.name.split(".").pop() || "").toLowerCase();
  if (["jpg", "jpeg", "png", "webp", "gif", "bmp", "avif"].includes(ext)) {
    const rec = { url: URL.createObjectURL(p.file), blob: true };
    cacheFull(p.id, rec);
    return rec.url;
  }
  if (!window.pyPreview || !engineReady) return null;   // RAW/TIFF need Python
  try {
    const buf = await p.file.arrayBuffer();
    const out = JSON.parse(window.pyPreview(p.name, new Uint8Array(buf), 0));
    if (!out || !out.ok || !out.dataURL) return null;
    const rec = { url: out.dataURL, blob: false };
    cacheFull(p.id, rec);
    return rec.url;
  } catch (_) {
    return null;
  }
}

/* Show the thumb first, then swap to full resolution when it is ready; the
 * token keeps a slow load from landing on a photo the user has left. */
function showFullRes(p, fallback) {
  const token = ++fullToken;
  const img = $("detail-img");
  makeFullRes(p).then((url) => {
    if (!url || token !== fullToken || detailId !== p.id) return;
    img.onerror = () => {                        // broken data: keep the thumb
      img.onerror = null;
      if (fallback) img.src = fallback;
    };
    img.src = url;
  });
}

/* ------------------------------------------------------------- zoom/pan --- */
/* transform on .detail-frame (origin 0 0): the image and the face boxes move
 * together.  s = 1 is "fit", which snaps tx/ty to 0. */
const view = { s: 1, tx: 0, ty: 0 };
const ZOOM_MIN = 1;
const ZOOM_MAX = 8;

function applyView() {
  const vp = $("detail-viewport");
  if (!vp) return;
  if (view.s <= 1.0001) { view.s = 1; view.tx = 0; view.ty = 0; }
  $("detail-frame").style.transform = view.s === 1
    ? ""
    : `translate(${view.tx}px, ${view.ty}px) scale(${view.s})`;
  vp.classList.toggle("zoomed", view.s > 1);
  $("d-zoom-label").textContent =
    view.s === 1 ? "fit" : Math.round(view.s * 100) + "%";
}

/* keep the zoomed image covering the viewport (no blank edges) */
function clampView() {
  const vp = $("detail-viewport");
  view.tx = Math.min(0, Math.max(vp.clientWidth * (1 - view.s), view.tx));
  view.ty = Math.min(0, Math.max(vp.clientHeight * (1 - view.s), view.ty));
}

/* zoom to ns, keeping the point (client x/y, or the centre) stationary */
function zoomAt(ns, cx, cy) {
  ns = Math.min(ZOOM_MAX, Math.max(ZOOM_MIN, ns));
  const r = $("detail-viewport").getBoundingClientRect();
  const x = cx == null ? r.width / 2 : cx - r.left;
  const y = cy == null ? r.height / 2 : cy - r.top;
  const px = (x - view.tx) / view.s;
  const py = (y - view.ty) / view.s;
  view.s = ns;
  view.tx = x - px * ns;
  view.ty = y - py * ns;
  clampView();
  applyView();
}

function resetView() {
  view.s = 1;
  view.tx = 0;
  view.ty = 0;
  applyView();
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

/* ------------------------------------------------------- move to folder -- */
const canPickDir = typeof window.showDirectoryPicker === "function";
let moveDest = null;                  // FileSystemDirectoryHandle of the target

/* Recursively collect {file, path, handle, root} from a picked directory. */
async function itemsFromDir(dir, prefix, out, depth, root) {
  out = out || [];
  depth = depth || 0;
  root = root || dir;
  if (depth > 8) return out;
  for await (const entry of dir.values()) {
    if (entry.kind === "file") {
      try {
        const f = await entry.getFile();
        out.push({
          file: f,
          path: prefix + entry.name,
          handle: entry,
          root,
          // kept for symmetry with newPhoto's src* fields
        });
      } catch (_) { /* file vanished mid-walk */ }
    } else if (entry.kind === "directory") {
      await itemsFromDir(entry, prefix + entry.name + "/", out, depth + 1, root);
    }
  }
  return out;
}

function moveSet(kind) {
  return photos.filter((p) =>
    p.status === "done" && p.file && !p.moved &&
    (kind === "all" || p.verdict === kind));
}

function fmtMB(bytes) {
  if (bytes >= 1073741824) return (bytes / 1073741824).toFixed(2) + " GB";
  return (bytes / 1048576).toFixed(1) + " MB";
}

function currentMoveSet() {
  const checked = document.querySelector('input[name="move-set"]:checked');
  const kind = checked ? checked.value : "reject";
  return { kind, list: moveSet(kind) };
}

function sanitizeSubfolder(s) {
  return String(s || "").trim()
    .replace(/[\\:*?"<>|]+/g, "-")
    .replace(/^\.+/, "")
    .replace(/^\/+|\/+$/g, "");
}

function showMoveError(text) {
  const el = $("mv-error");
  el.hidden = false;
  el.className = "move-error";
  el.textContent = text;
}

function showMoveOk(text) {
  const el = $("mv-error");
  el.hidden = false;
  el.className = "move-ok";
  el.textContent = text;
}

function refreshMoveDialog() {
  for (const kind of ["reject", "keep", "flag", "all"]) {
    const el = $("mv-cnt-" + kind);
    if (el) el.textContent = moveSet(kind).length;
  }
  const { list } = currentMoveSet();
  const bytes = list.reduce((n, p) => n + p.size, 0);
  const movable = list.filter((p) => p.srcRoot).length;
  const del = $("mv-delete");
  const delRow = $("mv-delete-row");

  delRow.hidden = !(canPickDir && movable > 0);
  del.disabled = movable === 0;
  if (canPickDir && movable > 0) {
    $("mv-delete-label").textContent = movable === list.length
      ? `Also remove originals (true move · ${movable})`
      : `Also remove originals where possible (${movable} of ${list.length})`;
  }

  const parts = [];
  if (list.length) {
    parts.push(`${list.length} photo${list.length > 1 ? "s" : ""} · ${fmtMB(bytes)}`);
  } else {
    parts.push("no photos in this set yet");
  }
  if (list.length && canPickDir && movable > 0 && del.checked) {
    parts.push(movable === list.length
      ? "originals will be removed from the source folder"
      : `${movable} original(s) will be removed, the rest copied`);
  } else if (list.length) {
    parts.push("originals will be kept (copy only)");
  }
  $("mv-note").textContent = parts.join(" — ");

  $("mv-go").disabled = !canPickDir || !moveDest || !list.length || moving;
  $("mv-zip").disabled = !list.length || moving;
}

function openMoveDialog() {
  $("mv-error").hidden = true;
  $("mv-progress").hidden = true;
  $("mv-choose").hidden = !canPickDir;
  $("mv-dest-name").textContent = moveDest
    ? moveDest.name
    : (canPickDir ? "no folder chosen" : "folder picking not supported by this browser");
  refreshMoveDialog();
  $("move-modal").hidden = false;
}

function closeMoveDialog() {
  if (moving) return;
  $("move-modal").hidden = true;
}

async function ensureWritePermission(handle) {
  if (!handle || !handle.queryPermission) return false;
  try {
    if ((await handle.queryPermission({ mode: "readwrite" })) === "granted") return true;
    return (await handle.requestPermission({ mode: "readwrite" })) === "granted";
  } catch (_) {
    return false;
  }
}

async function removeEntryPath(root, relPath) {
  const parts = String(relPath).split("/").filter(Boolean);
  const fname = parts.pop();
  if (!fname) throw new Error("empty path");
  let dir = root;
  for (const part of parts) dir = await dir.getDirectoryHandle(part);
  await dir.removeEntry(fname);
}

/* Write one file into destDir; returns the final name it got.
 * Same size  -> treated as already there (skip).  Different size -> "name (1).ext". */
async function writeInto(destDir, name, file) {
  let target = name;
  try {
    const existing = await destDir.getFileHandle(target);
    const ef = await existing.getFile();
    if (ef.size === file.size) return { name: target, skipped: true };
    const dot = target.lastIndexOf(".");
    const base = dot > 0 ? target.slice(0, dot) : target;
    const ext = dot > 0 ? target.slice(dot) : "";
    for (let i = 1; i < 1000; i++) {
      const cand = `${base} (${i})${ext}`;
      try { await destDir.getFileHandle(cand); } catch (_) { target = cand; break; }
    }
  } catch (_) { /* does not exist yet — perfect */ }
  const fh = await destDir.getFileHandle(target, { create: true });
  const writable = await fh.createWritable();
  await writable.write(file);
  await writable.close();
  const written = await fh.getFile();
  if (written.size !== file.size) {
    throw new Error(`verification failed for ${target} (${written.size} != ${file.size})`);
  }
  return { name: target };
}

async function doMove() {
  const { list } = currentMoveSet();
  if (!moveDest || !list.length || moving) return;
  moving = true;
  refreshMoveDialog();
  $("mv-error").hidden = true;
  $("mv-progress").hidden = false;
  $("mv-fill").style.width = "0%";
  $("mv-text").textContent = `0/${list.length}`;

  const errors = [];
  let movedN = 0, copiedN = 0, bytes = 0;
  let sub = "";
  try {
    let destDir = moveDest;
    sub = sanitizeSubfolder($("mv-subfolder").value);
    if (sub) destDir = await moveDest.getDirectoryHandle(sub, { create: true });

    // Write permission on each source root we may delete from.
    const rootOk = new Map();
    if ($("mv-delete").checked) {
      for (const p of list) {
        if (p.srcRoot && !rootOk.has(p.srcRoot)) {
          rootOk.set(p.srcRoot, await ensureWritePermission(p.srcRoot));
        }
      }
    }

    for (let i = 0; i < list.length; i++) {
      const p = list[i];
      $("mv-fill").style.width = ((i / list.length) * 100).toFixed(1) + "%";
      $("mv-text").textContent = `${i}/${list.length} · ${p.name}`;
      try {
        const fileName = p.name.split(/[\\/]/).pop();
        const res = await writeInto(destDir, fileName, p.file);
        bytes += p.size;
        p.movedTo = (sub ? sub + "/" : "") + res.name;
        const canDelete = $("mv-delete").checked && p.srcRoot && rootOk.get(p.srcRoot);
        if (canDelete) {
          await removeEntryPath(p.srcRoot, p.srcPath || fileName);
          p.file = null;              // original is gone — no re-reading it
          p.moved = true;
          movedN++;
        } else {
          p.copied = true;
          copiedN++;
        }
        renderCard(p);
      } catch (err) {
        errors.push(`${p.name}: ${err && err.message ? err.message : err}`);
      }
    }
  } catch (err) {
    errors.push(String(err && err.message ? err.message : err));
  }

  $("mv-fill").style.width = "100%";
  $("mv-text").textContent = `done · ${fmtMB(bytes)}`;
  moving = false;

  const bits = [];
  if (movedN) bits.push(`${movedN} moved`);
  if (copiedN) bits.push(`${copiedN} copied`);
  if (errors.length) {
    showMoveError((bits.length ? bits.join(", ") + " — " : "") +
      "errors:\n" + errors.join("\n"));
  } else {
    showMoveOk(`✓ ${bits.join(", ") || "nothing to do"} → ` +
      `${moveDest.name}${sub ? "/" + sub : ""}`);
  }
  refreshMoveDialog();
  updateAll();
  render();
}

async function doZip() {
  const { kind, list } = currentMoveSet();
  if (!list.length || moving) return;
  moving = true;
  refreshMoveDialog();
  $("mv-error").hidden = true;
  $("mv-progress").hidden = false;
  $("mv-fill").style.width = "0%";
  $("mv-text").textContent = `packing 0/${list.length}`;
  try {
    const sub = sanitizeSubfolder($("mv-subfolder").value);
    const used = new Set();
    const entries = list.map((p) => {
      let name = (sub ? sub + "/" : "") + p.name.split(/[\\/]/).pop();
      if (used.has(name.toLowerCase())) {
        const dot = name.lastIndexOf(".");
        let i = 1, cand;
        do {
          cand = name.slice(0, dot) + ` (${i++})` + name.slice(dot);
        } while (used.has(cand.toLowerCase()));
        name = cand;
      }
      used.add(name.toLowerCase());
      return { name, file: p.file, lastModified: p.lastModified };
    });
    const blob = await makeZip(entries, (done, total) => {
      $("mv-fill").style.width = ((done / total) * 100).toFixed(1) + "%";
      $("mv-text").textContent = `packing ${done}/${total}`;
    });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `imgcull-${kind}-${list.length}.zip`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 30000);
    $("mv-text").textContent = `zip ready · ${fmtMB(blob.size)}`;
    showMoveOk(`✓ packed ${list.length} photos into ${a.download} (${fmtMB(blob.size)})`);
  } catch (err) {
    showMoveError(String(err && err.message ? err.message : err));
    $("mv-progress").hidden = true;
  }
  moving = false;
  refreshMoveDialog();
}

function resetAll() {
  if (running) return;
  try { window.pyCancel && window.pyCancel(); } catch (_) {}
  poolCancelAll();
  photos.length = 0;
  selectedId = null;
  closeDetail();
  render();
  updateAll();
}

/* ------------------------------------------------------------------ events */
function bind() {
  $("btn-files").onclick = () => $("input-files").click();
  $("btn-folder").onclick = async () => {
    // Preferred: the File System Access picker — it hands us directory
    // handles, which is what makes true moves (delete originals) possible.
    if (window.showDirectoryPicker) {
      try {
        const root = await window.showDirectoryPicker({ mode: "readwrite" });
        const items = await itemsFromDir(root, "", [], 0, root);
        if (items.length) addFiles(items);
        return;
      } catch (err) {
        if (err && err.name === "AbortError") return;
        console.warn("showDirectoryPicker failed, using folder input instead:", err);
      }
    }
    $("input-folder").click();
  };
  $("input-files").onchange = (e) => { addFiles(e.target.files); e.target.value = ""; };
  $("input-folder").onchange = (e) => { addFiles(e.target.files); e.target.value = ""; };

  $("btn-start").onclick = runQueue;
  $("btn-pause").onclick = () => { paused = true; $("btn-pause").disabled = true; };
  $("btn-reset").onclick = resetAll;
  $("btn-export").onclick = exportCsv;
  $("btn-rescan").onclick = () => rescanPhotos(photos.slice());
  $("btn-move").onclick = openMoveDialog;

  // move dialog
  $("move-close").onclick = closeMoveDialog;
  $("mv-cancel").onclick = closeMoveDialog;
  $("move-modal").onclick = (e) => { if (e.target.id === "move-modal") closeMoveDialog(); };
  $("mv-choose").onclick = async () => {
    try {
      moveDest = await window.showDirectoryPicker({ mode: "readwrite" });
      $("mv-dest-name").textContent = moveDest.name;
      refreshMoveDialog();
    } catch (err) {
      if (err && err.name !== "AbortError") {
        showMoveError("Could not open folder: " + (err && err.message ? err.message : err));
      }
    }
  };
  $("mv-go").onclick = doMove;
  $("mv-zip").onclick = doZip;
  for (const r of document.querySelectorAll('input[name="move-set"]')) {
    r.onchange = refreshMoveDialog;
  }
  $("mv-delete").onchange = refreshMoveDialog;
  $("mv-subfolder").oninput = refreshMoveDialog;

  // scan pool + cache
  $("workers").onchange = () => { if (!running) poolStart(); };
  $("cache-on").onchange = (e) => { cfg.cache = e.target.checked; };
  $("btn-clear-cache").onclick = () => {
    if (window.ImgCache) ImgCache.clear().then(refreshCacheCount).catch(() => {});
  };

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
    const rb = e.target.closest(".card-rescan");
    if (rb) {
      const p = photos.find((x) => x.id === Number(rb.dataset.rescan));
      if (p) rescanPhotos([p]);
      return;
    }
    const card = e.target.closest(".card");
    if (!card) return;
    const id = Number(card.dataset.id);
    const p = photos.find((x) => x.id === id);
    if (!p) return;
    if (e.ctrlKey || e.metaKey) {
      // Ctrl/Cmd+click: toggle the batch selection without opening the inspector
      p.selected = !p.selected;
      const first = photos.find((x) => x.selected);
      selectedId = first ? first.id : null;
      render();
      updateAll();
      return;
    }
    // plain click: select this photo and open the inspector
    selectedId = id;
    photos.forEach((x) => { x.selected = x.id === id; });
    render();
    updateAll();
    openDetail(id);
  });

  // inspector
  $("detail-close").onclick = closeDetail;
  $("detail").onclick = (e) => { if (e.target.id === "detail") closeDetail(); };
  $("d-keep").onclick = () => setOverride("keep");
  $("d-reject").onclick = () => setOverride("reject");
  $("d-flag").onclick = () => setOverride("flag");
  $("d-rescan").onclick = () => {
    const p = photos.find((x) => x.id === (detailId != null ? detailId : selectedId));
    if (p) rescanPhotos([p]);
  };
  $("d-prev").onclick = () => stepDetail(-1);
  $("d-next").onclick = () => stepDetail(1);

  // inspector zoom / pan
  $("d-zoom-in").onclick = () => zoomAt(view.s * 1.5);
  $("d-zoom-out").onclick = () => zoomAt(view.s / 1.5);
  $("d-zoom-fit").onclick = resetView;
  $("detail-viewport").addEventListener("wheel", (e) => {
    if ($("detail").hidden) return;
    e.preventDefault();                       // don't scroll the modal behind
    zoomAt(view.s * Math.exp(-e.deltaY * 0.002), e.clientX, e.clientY);
  }, { passive: false });
  $("detail-viewport").addEventListener("pointerdown", (e) => {
    if ($("detail").hidden || e.button !== 0) return;
    const vp = $("detail-viewport");
    const sx = e.clientX, sy = e.clientY;
    const ox = view.tx, oy = view.ty;
    vp.classList.add("grabbing");
    const move = (ev) => {
      view.tx = ox + (ev.clientX - sx);
      view.ty = oy + (ev.clientY - sy);
      clampView();
      applyView();
    };
    const up = () => {
      vp.classList.remove("grabbing");
      vp.removeEventListener("pointermove", move);
      vp.removeEventListener("pointerup", up);
      vp.removeEventListener("pointercancel", up);
    };
    vp.setPointerCapture(e.pointerId);
    vp.addEventListener("pointermove", move);
    vp.addEventListener("pointerup", up);
    vp.addEventListener("pointercancel", up);
  });

  // keyboard
  document.addEventListener("keydown", (e) => {
    const t = e.target;
    if (t && typeof t.matches === "function" &&
        t.matches("input, select, textarea")) return;
    const open = detailId != null;
    switch (e.key) {
      case "Escape":
        if (open) { closeDetail(); e.preventDefault(); }
        else if (!$("move-modal").hidden) { closeMoveDialog(); e.preventDefault(); }
        break;
      case "ArrowLeft": if (open) { stepDetail(-1); e.preventDefault(); } break;
      case "ArrowRight": if (open) { stepDetail(1); e.preventDefault(); } break;
      case "k": case "K": setOverride("keep"); break;
      case "r": case "R": setOverride("reject"); break;
      case "f": case "F": setOverride("flag"); break;
      case "+": case "=":
        if (open) { zoomAt(view.s * 1.5); e.preventDefault(); }
        break;
      case "-": case "_":
        if (open) { zoomAt(view.s / 1.5); e.preventDefault(); }
        break;
      case "0":
        if (open) { resetView(); e.preventDefault(); }
        break;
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
  refreshCacheCount();
  waitForEngine();
  poolStart();               // boot the parallel scan pool alongside PyScript
}

document.addEventListener("DOMContentLoaded", init);
