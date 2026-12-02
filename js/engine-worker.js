/* ImgCull scan worker — runs the Python analysis engine (py/main.py) inside
 * its own Pyodide instance, off the main thread, so several photos can be
 * scanned at once.  One worker handles one photo at a time; the main thread
 * (js/app.js) keeps a pool of these and feeds them from the queue.
 *
 * Messages in  (structured clone):
 *   {type:"init", configUrl, engineUrl, cascadeUrl, fallbackInterpreter}
 *   {type:"scan", id, name, bytes}          — bytes are transferred
 *   {type:"cancel", id}
 *   {type:"shutdown"}
 * Messages out:
 *   {type:"ready", faces, stages, features, engine}
 *   {type:"init-error", error}
 *   {type:"progress", id, stage, progress}
 *   {type:"done", id, info, metrics}
 *   {type:"error", id, error}
 *   {type:"cancelled", id}
 */
"use strict";

const FALLBACK_INTERPRETER =
  "https://cdn.jsdelivr.net/pyodide/v314.0.3/full/pyodide.mjs";

let py = null;              // Pyodide instance
let fns = {};               // Python bridge functions (pyInit/pyBegin/...)
let currentId = null;       // id of the scan in flight, null when idle
let scanning = false;
const scanQueue = [];

function post(msg) {
  self.postMessage(msg);
}

/* ------------------------------------------------------------ boot ------- */
async function boot(msg) {
  const cfg = await (await fetch(msg.configUrl)).json();
  const interp = cfg.interpreter || FALLBACK_INTERPRETER;
  const interpUrl = new URL(interp, msg.configUrl).href;

  const mod = await import(interpUrl);
  const loadPyodide = mod.loadPyodide || (mod.default && mod.default.loadPyodide);
  if (typeof loadPyodide !== "function") {
    throw new Error("interpreter module has no loadPyodide export: " + interpUrl);
  }
  const indexURL = new URL(".", interpUrl).href;
  py = await loadPyodide({ indexURL });

  // pyscript.json lists the engine's packages — either as wheel URLs
  // (offline install) or bare names (online install).
  const pkgs = (cfg.packages || []).map((p) =>
    /(\.whl$|^https?:|^\.\/|^\.\.\/|^\/)/i.test(p) ? new URL(p, msg.configUrl).href : p);
  if (pkgs.length) {
    try {
      await py.loadPackage(pkgs);
    } catch (err1) {
      // Some builds only resolve bare names in loadPackage — install the
      // wheels through micropip instead (its own wheel is vendored locally).
      await py.loadPackage("micropip");
      await py.runPythonAsync(
        "import micropip\nawait micropip.install(" + JSON.stringify(pkgs) + ")");
    }
  }

  // The engine module registers the py* bridge functions in its globals.
  const code = await (await fetch(msg.engineUrl)).text();
  py.runPython(code);
  for (const name of ["pyInit", "pyBegin", "pyStep", "pyCancel", "pyEngineInfo"]) {
    fns[name] = py.globals.get(name);
    if (typeof fns[name] !== "function") {
      throw new Error("engine did not define " + name + "()");
    }
  }

  // Face cascade: same file the main-thread engine uses.
  let cascade = null;
  try {
    const res = await fetch(msg.cascadeUrl);
    if (res.ok) cascade = new Uint8Array(await res.arrayBuffer());
  } catch (_) { /* heuristic detector */ }

  const init = JSON.parse(fns.pyInit(cascade));
  const engine = JSON.parse(fns.pyEngineInfo());
  return {
    faces: init.faces || "skin",
    stages: init.stages || 0,
    features: init.features || 0,
    engine,
  };
}

/* ------------------------------------------------------------ scan ------- */
async function runScan(msg) {
  const id = msg.id;
  currentId = id;

  let info;
  try {
    const begin = JSON.parse(fns.pyBegin(msg.name, new Uint8Array(msg.bytes), "{}"));
    if (!begin.ok) {
      post({ type: "error", id, error: begin.error || "decode failed" });
      currentId = null;
      return;
    }
    info = begin;
  } catch (err) {
    post({ type: "error", id, error: String(err && err.message ? err.message : err) });
    currentId = null;
    return;
  }

  while (currentId === id) {
    let st;
    try {
      st = JSON.parse(fns.pyStep(120));
    } catch (err) {
      post({ type: "error", id, error: String(err && err.message ? err.message : err) });
      break;
    }
    if (st.error) {
      post({ type: "error", id, error: st.error });
      break;
    }
    post({ type: "progress", id, stage: st.stage, progress: st.progress || 0 });
    if (st.done) {
      if (st.metrics && st.metrics.ok) {
        post({ type: "done", id, info, metrics: st.metrics });
      } else {
        post({
          type: "error", id,
          error: (st.metrics && st.metrics.error) || st.error || "analysis failed",
        });
      }
      break;
    }
    // Yield so cancel/shutdown messages get processed between chunks.
    await new Promise((r) => setTimeout(r, 0));
  }
  currentId = null;
}

function pump() {
  if (scanning) return;
  const msg = scanQueue.shift();
  if (!msg) return;
  scanning = true;
  runScan(msg)
    .catch((err) => post({ type: "error", id: msg.id, error: String(err) }))
    .finally(() => {
      scanning = false;
      currentId = null;
      pump();
    });
}

/* ------------------------------------------------------------ routing ---- */
self.onmessage = (event) => {
  const msg = event.data || {};
  switch (msg.type) {
    case "init":
      boot(msg)
        .then((info) => post(Object.assign({ type: "ready" }, info)))
        .catch((err) =>
          post({ type: "init-error", error: String(err && err.message ? err.message : err) }));
      break;

    case "scan":
      scanQueue.push(msg);
      pump();
      break;

    case "cancel": {
      const queued = scanQueue.findIndex((q) => q.id === msg.id);
      if (queued >= 0) {
        scanQueue.splice(queued, 1);
        post({ type: "cancelled", id: msg.id });
      } else if (currentId === msg.id) {
        currentId = null;          // runScan exits at its next loop check
        try { fns.pyCancel && fns.pyCancel(); } catch (_) { /* already gone */ }
        post({ type: "cancelled", id: msg.id });
      }
      break;
    }

    case "shutdown":
      scanQueue.length = 0;
      currentId = null;
      try { fns.pyCancel && fns.pyCancel(); } catch (_) { /* ignore */ }
      break;
  }
};
