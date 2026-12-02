# ImgCull

An offline photo culling bench that runs entirely in your browser. Drop in a
folder of shots, and it scores every frame on **exposure**, **sharpness**
(out-of-focus *and* motion blur) and **faces**, then auto-rejects the ones that
trip a rule so you only review the keepers.

Nothing is uploaded anywhere. There is no backend: the analysis engine is a
Python module running inside [Pyodide](https://pyodide.org) via
[PyScript](https://pyscript.net), and the whole site works with the network
cable pulled out.

---

## Quick start

```bash
python -m http.server
```

Then open <http://localhost:8000> and either **Open folder…**, **Add files…**,
or drag & drop photos straight onto the page. Press **▶ Start**.

> The page must be served over HTTP. Opening `index.html` as a `file://` URL
> stops the browser from loading Python, so the page shows a warning banner
> telling you to run the command above.

### Run it with no internet at all

```bash
python tools/fetch_assets.py --offline
```

This vendors the PyScript runtime, Pyodide and the Python wheels this app needs
into `vendor/pyscript/` (~22 MB, one-time download) and rewrites `index.html`
plus `pyscript.json` to point at the local copies. From then on the site makes
**zero** requests to the internet — verified by loading it with the network
blocked. Use `--online` to switch back to the CDN, `--online --purge` to delete
the vendored copy as well.

If the browser complains about a missing `SharedArrayBuffer`, re-run with
`--coi` to include the cross-origin-isolation service worker from the official
offline bundle.

---

## Scan cache

Every finished scan is saved in the browser's IndexedDB, keyed by
`version | detector | file name | size | modified time`. Re-adding the same
folder later — or just reloading the page — shows the saved results instantly:
cards get a `cached` chip, the queue is empty and **Start** stays greyed out.

* **⟳ Rescan** (toolbar) re-runs everything, ignoring the cache; the ⟳ button on
  a card and in the inspector re-run just that photo.
* The **Scan** section in the sidebar shows how many entries are stored and
  offers **Clear cache**; untick *save scan results* to disable caching for the
  session.
* Switching the face detector (Haar ↔ heuristic) or bumping `CACHE_VERSION`
  invalidates old entries automatically; failed scans are never cached.

## Parallel scanning

Each photo is analysed in its own Web Worker with its own copy of the Python
engine (`js/engine-worker.js`), so several frames are number-crushed at once.
The **Workers** selector picks the pool size — *auto* = `min(cores − 1, 4)` —
and the status badge shows the live count (`✓ ready · 4 scan workers`).

Measured on 50 × ~21 MB NEFs (embedded-JPEG-preview analysis, 16-core machine):

| Workers | Time |
| --- | --- |
| 1 | 85 s |
| 4 (auto) | **30 s** |

Reloading that folder afterwards loads all 50 from the cache with zero scanning.
If the pool cannot start (strict browser settings, out of memory) the app falls
back to the main-thread engine — slower, but scanning keeps working.

## Move rejects to another folder

**⇲ Move…** (enabled once photos are done) opens the move dialog:

* choose the set — **rejected / kept / flagged / all** — and the destination
  folder, optionally inside a new subfolder
* **Also remove originals** performs a true move (write, then delete the
  source). It requires the photos to have been opened with **Open folder…**
  (File System Access API, Chrome/Edge) and shows how many of the selected
  photos can actually be moved — the rest are copied.
* name conflicts: same name *and* size in the destination counts as already
  moved (skipped); a different file with the same name becomes
  `name (1).ext`
* browsers without directory writing (Firefox/Safari) offer a **ZIP** button
  instead — a dependency-free, store-only archive of the selected set

Cards show a `moved` / `copied` chip afterwards. Moved photos lose the reference
to their original file, so they can't be re-scanned (everything else still
works).

---

## The rules

Rules live in the left sidebar and are evaluated **in JavaScript**, so dragging
a slider re-judges every photo instantly — no reprocessing.

| Rule | Rejects when |
| --- | --- |
| Too dark | mean luminance below the threshold |
| Too bright | mean luminance above the threshold |
| Clipped exposure | more than *n* % of pixels are crushed black or blown white |
| Blurry / out of focus | Laplacian variance below the threshold |
| Motion blur | blur classifier says `motion` (streaky gradients) |
| Require faces | fewer than *n* faces detected |

Anything that trips a rule is auto-rejected; everything else is auto-kept.
Per-photo overrides (**keep / reject / flag**) always win over the rules, and
**Clear overrides** puts you back on the automatic verdicts.

Sorting, view tabs (all / keep / reject / flag) and **Export CSV** work off the
same verdicts. The CSV carries every raw metric, so you can re-tune the
thresholds later in a spreadsheet.

### Keyboard

| Key | Action |
| --- | --- |
| `k` / `r` / `f` | keep / reject / flag |
| `←` `→` | previous / next photo (inside the inspector) |
| `+` / `-` | zoom the inspector image in / out |
| `0` | reset the inspector zoom to fit |
| `space` | select photo |
| `click` | open the inspector |
| `Ctrl+click` | select photo for batch actions (no inspector) |
| `esc` | close the inspector / move dialog |

The inspector shows the luminance histogram, the detected face boxes drawn over
the photo, and the full metric table. The image itself is the **full-resolution
original** — JPEG/PNG/WebP load straight from the picked file, RAW/TIFF are
re-decoded by `pyPreview()` — and it is zoomable: mouse wheel zooms about the
cursor, dragging pans, and the `− % + fit` buttons under the photo do the same
(100–800 %, `0` or **fit** returns to the fitted view). Face boxes zoom and pan
with the image.

---

## Supported formats

JPEG · PNG · WebP · GIF · TIFF and the usual camera RAW extensions —
`nef raw arw cr2 crw dng orf pef rw2 raf nrw sr2 srw kdc erf mrw x3f`.

**RAW caveat:** there is no demosaicer in the browser. For `.nef` and friends
the engine parses the TIFF/IFD structure and pulls out the **embedded JPEG
preview** that every camera writes, then analyses that. It is plenty for
judging exposure, blur and faces, but the numbers come from the preview, not
from a full raw development, and very old bodies that store no JPEG preview
will report a decode error.

---

## How it works

```
index.html
 ├─ js/app.js        UI, drag & drop, queue, verdicts, CSV      (JS)
 ├─ js/cache.js      IndexedDB scan cache                       (JS)
 ├─ js/zip.js        dependency-free store-only ZIP writer      (JS)
 ├─ js/engine-worker.js  per-photo Web Worker: Pyodide + engine (JS)
 └─ py/main.py       decode + metrics + face detection          (Python, via PyScript)
      └─ vendor/haarcascade_frontalface_default.xml             (OpenCV cascade)
```

`py/main.py` registers six synchronous functions on `window` that return JSON
strings:

| Function | Job |
| --- | --- |
| `pyInit(bytes)` | load the Haar cascade, report engine info |
| `pyBegin(name, bytes)` | decode one photo, return its dimensions |
| `pyStep(ms)` | advance the analysis by ~*ms* of work, return metrics |
| `pyCancel()` | abandon the current photo |
| `pyEngineInfo()` | numpy / pillow / detector versions |
| `pyPreview(name, bytes, maxDim)` | full-resolution JPEG data-URL for the inspector |

One photo runs per `pyBegin`, and `app.js` calls `pyStep(24)` in a loop,
`await`ing a macrotask between calls so the page never freezes — thumbnails,
spinners and the progress bar keep painting while a 20 MP frame is number-
crunched. Face detection is chunked per scale inside Python for the same
reason.

The same bridge runs inside the parallel worker pool: each
`js/engine-worker.js` boots its own Pyodide, imports `py/main.py`, and processes
one photo per message (`init` / `scan` / `cancel` / `shutdown`). The main-thread
engine stays booted as a fallback, and a photo whose worker dies mid-scan is
re-queued for another engine.

Metrics produced per photo:

* **brightness** — mean / median / p05 / p95, shadow & highlight clipping %,
  32-bin luminance histogram
* **sharpness** — Laplacian variance, Tenengrad, and structure-tensor
  anisotropy, which is what separates *out of focus* (soft in all directions)
  from *motion blur* (soft along one axis)
* **faces** — Viola-Jones scanning with an OpenCV Haar cascade ported to
  numpy, clustered with min-neighbour voting. If `vendor/haarcascade_*.xml`
  is missing the engine falls back to a skin-chroma heuristic and the status
  badge says so.

Verdicts are computed from the metrics on every slider change, so the cost of
tuning is zero.

---

## Project layout

```
index.html              page shell + the pyscript-assets block
css/style.css           dark theme
js/app.js               UI, queue orchestration, verdicts, CSV export
js/cache.js             IndexedDB scan cache
js/zip.js               store-only ZIP writer (move-dialog fallback)
js/engine-worker.js     Web Worker that boots Pyodide + py/main.py
py/main.py              the analysis engine (pure Python + numpy/Pillow)
pyscript.json           PyScript config: packages / interpreter
vendor/
  haarcascade_frontalface_default.xml   face cascade (required at runtime)
  pyscript/                             vendored runtime (only after --offline)
  cascadedetect.*                       OpenCV reference source for the port
tools/
  fetch_assets.py       vendor / restore the PyScript runtime
  test_local.py         45 tests for the engine, run without a browser
  make_testdata.py      regenerates the synthetic photos in testdata/
  testdata/             sample images used by the browser smoke test
```

## Tests

```bash
python tools/test_local.py
```

Exercises the TIFF/RAW-preview parser, brightness and sharpness metrics, the
Haar port against real OpenCV output, the skin-tone fallback, the
`pyBegin`/`pyStep`/`pyCancel` state machine, and `pyPreview` (native
resolution, downscaling, session safety) — 45 checks, no browser needed.

```bash
python tools/make_testdata.py
```

Regenerates the five sample photos (dark / bright / blurry / sharp / portrait)
used to smoke-test the pipeline end to end.

## Troubleshooting

* **`✗ Python failed to load`** — you are probably on `file://`, or offline
  mode was not installed. Run `python -m http.server`, or
  `python tools/fetch_assets.py --offline`.
* **Badge says *heuristic face detector*** — `vendor/haarcascade_*.xml` is
  missing or failed to fetch; re-download it. Faces are still counted, just
  less accurately.
* **A RAW file reports a decode error** — the body stored no embedded JPEG
  preview. Convert it to DNG/JPEG first.
* **Start is greyed out** — press **Start** only after photos are queued and
  the badge shows `✓ ready`. If every photo already shows a `cached` chip there
  is nothing to scan: use **⟳ Rescan** to force a fresh run.
* **Move… stays disabled** — pick a set with at least one done photo; the
  destination must be chosen before **Move** unlocks. *Also remove originals*
  only appears for photos opened via **Open folder…** in a Chromium browser —
  everything else is copied (or use the ZIP button).
* **Status says `worker pool failed`** — the workers could not boot; scanning
  still runs on the main thread. Reload the page, or lower the **Workers**
  count.

## Credits

[PyScript](https://pyscript.net) · [Pyodide](https://pyodide.org) ·
[OpenCV](https://opencv.org) Haar cascades (BSD-3) ·
[coi-serviceworker / mini-coi](https://github.com/gzuidhof/coi-serviceworker)
(MIT, only used with `--coi`).
