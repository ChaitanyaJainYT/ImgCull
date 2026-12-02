"""
ImgCull analysis engine.

Runs inside the browser under PyScript / Pyodide.  The UI talks to this module
through five synchronous JavaScript functions that all return JSON strings:

    pyInit(cascadeBytes)              -> {"ok":..., "faces": "haar"|"skin", ...}
    pyBegin(name, uint8Array, opts)   -> {"ok":..., "width":..., "source":...}
    pyStep(budgetMs)                  -> {"done":..., "stage":..., "progress":...,
                                          "metrics": {...}}   (when done)
    pyCancel()                        -> "ok"
    pyEngineInfo()                    -> {"numpy":..., "pillow":..., ...}

Everything above the bridge is plain Python + numpy + Pillow so the very same
code can be exercised under CPython by ``tools/test_local.py``.

Supported inputs: JPEG, PNG, WebP, GIF, plain TIFF, and TIFF-structured RAW
files (NEF / ARW / CR2 / DNG / ORF / PEF / RW2 / generic .raw ...) by way of
the JPEG preview that such cameras embed in the file.
"""

from __future__ import annotations

import base64
import io
import json
import struct
import time
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageOps

try:  # only available inside Pyodide
    import js
except ImportError:  # plain CPython (tests)
    js = None


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------

def _json(obj) -> str:
    return json.dumps(obj, separators=(",", ":"))


def _to_bytes(data):
    """Accept anything the JS boundary may hand us and return ``bytes``."""
    if data is None:
        return None
    if isinstance(data, (bytes, bytearray)):
        return bytes(data)
    if isinstance(data, memoryview):
        return data.tobytes()
    try:  # JsProxy of a typed array supports the buffer protocol
        return bytes(memoryview(data))
    except Exception:
        pass
    try:  # worst case: a list of ints
        return bytes(data.to_py())
    except Exception as exc:
        raise TypeError("cannot convert %r to bytes" % type(data)) from exc


def _resample(name):
    return getattr(Image, "Resampling", Image).BILINEAR if name == "bilinear" else \
           getattr(Image, "Resampling", Image).LANCZOS


def _fit_long_side(img: Image.Image, long_side: int, resample) -> Image.Image:
    w, h = img.size
    longest = max(w, h)
    if longest <= long_side:
        return img
    scale = long_side / float(longest)
    return img.resize((max(1, int(round(w * scale))),
                       max(1, int(round(h * scale)))), resample)


# --------------------------------------------------------------------------
# TIFF / RAW container parsing -- we only want the embedded JPEG preview
# --------------------------------------------------------------------------

_RAW_EXTS = {
    "nef", "nrw", "arw", "srf", "sr2", "cr2", "crw", "dng", "orf", "rw2",
    "raf", "pef", "raw", "rwl", "srw", "kdc", "dcr", "mos", "3fr", "fff",
    "iiq", "erf", "mdc", "mrw", "x3f",
}

_TIFF_TYPE_SIZE = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2,
                   9: 4, 10: 8, 11: 4, 12: 8}

TAG_IMAGE_WIDTH = 0x0100
TAG_IMAGE_LENGTH = 0x0101
TAG_COMPRESSION = 0x0103
TAG_STRIP_OFFSETS = 0x0111
TAG_STRIP_BYTE_COUNTS = 0x0117
TAG_JPEG_INTERCHANGE_FORMAT = 0x0201
TAG_JPEG_INTERCHANGE_FORMAT_LENGTH = 0x0202
TAG_SUB_IFDS = 0x014A


def _sniff(data: bytes) -> str:
    if data[:3] == b"\xff\xd8\xff":
        return "jpeg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    if data[:4] in (b"II*\x00", b"MM\x00*"):
        return "tiff"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    return "unknown"


def _tiff_numbers(raw: bytes, endian: str, typ: int, count: int):
    fmt = {3: "H", 4: "I", 8: "I", 9: "I"}.get(typ)
    if fmt is None or count > 1_000_000:
        return []
    need = struct.calcsize(fmt) * count
    if len(raw) < need:
        return []
    return list(struct.unpack(endian + fmt * count, raw[:need]))


def _tiff_ifds(data: bytes, max_ifds: int = 96):
    """Walk every IFD (incl. SubIFDs) and return their parsed entries."""
    endian = "<" if data[:2] == b"II" else ">"
    if struct.unpack(endian + "H", data[2:4])[0] != 42:
        raise ValueError("not a TIFF container")
    out = []
    seen = set()

    def walk(offset: int, depth: int):
        if depth > 4 or offset in seen or offset <= 0 or offset + 2 > len(data):
            return
        seen.add(offset)
        try:
            n = struct.unpack(endian + "H", data[offset:offset + 2])[0]
        except struct.error:
            return
        pos = offset + 2
        entries = {}
        for _ in range(min(n, 4096)):
            if pos + 12 > len(data):
                break
            tag, typ, count = struct.unpack(endian + "HHI", data[pos:pos + 8])
            size = _TIFF_TYPE_SIZE.get(typ, 1) * count
            if size <= 4:
                raw = data[pos + 8:pos + 8 + size]
            else:
                off = struct.unpack(endian + "I", data[pos + 8:pos + 12])[0]
                raw = data[off:off + size] if 0 <= off and off + size <= len(data) else b""
            entries[tag] = (typ, count, raw)
            pos += 12
        out.append(entries)
        # SubIFDs (raw files keep the big preview there)
        sub = entries.get(TAG_SUB_IFDS)
        if sub:
            for off in _tiff_numbers(sub[2], endian, sub[0], sub[1]):
                walk(off, depth + 1)
        # next IFD in the chain (IFD0 -> IFD1 ...)
        if pos + 4 <= len(data):
            nxt = struct.unpack(endian + "I", data[pos:pos + 4])[0]
            walk(nxt, depth + 1)

    walk(struct.unpack(endian + "I", data[4:8])[0], 0)
    return out, endian


def _find_jpeg_blobs(data: bytes):
    """Return [(offset, length, tag)] for every JPEG blob inside a TIFF/RAW."""
    ifds, endian = _tiff_ifds(data)
    blobs = []
    for entries in ifds:
        jif = entries.get(TAG_JPEG_INTERCHANGE_FORMAT)
        jlen = entries.get(TAG_JPEG_INTERCHANGE_FORMAT_LENGTH)
        if jif and jlen:
            off = _tiff_numbers(jif[2], endian, jif[0], jif[1])
            ln = _tiff_numbers(jlen[2], endian, jlen[0], jlen[1])
            if off and ln and 0 <= off[0] and off[0] + ln[0] <= len(data):
                blobs.append((off[0], ln[0], "preview"))
        # old-style JPEG strips (compression 6/7)
        comp = entries.get(TAG_COMPRESSION)
        offs = entries.get(TAG_STRIP_OFFSETS)
        cnts = entries.get(TAG_STRIP_BYTE_COUNTS)
        if comp and offs and cnts:
            c = _tiff_numbers(comp[2], endian, comp[0], comp[1])
            if c and c[0] in (6, 7):
                for o, n in zip(_tiff_numbers(offs[2], endian, offs[0], offs[1]),
                                _tiff_numbers(cnts[2], endian, cnts[0], cnts[1])):
                    if 0 <= o and o + n <= len(data) and n > 64:
                        # some writers prepend table data; hunt for SOI marker
                        window = data[o:o + min(n, 4096)]
                        soi = window.find(b"\xff\xd8\xff")
                        if soi >= 0:
                            blobs.append((o + soi, n - soi, "old-jpeg"))
    return blobs


def decode_image(name: str, data: bytes):
    """Return (PIL.Image RGB, source, note).  Raises ValueError on failure."""
    ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    kind = _sniff(data)

    if kind in ("jpeg", "png", "gif", "webp"):
        img = Image.open(io.BytesIO(data))
        img.load()
        return img, kind, ""

    if kind == "tiff":
        if ext in ("tif", "tiff"):
            img = Image.open(io.BytesIO(data))
            img.load()
            return img, "tiff", ""
        # RAW-ish: use the embedded JPEG preview
        try:
            blobs = _find_jpeg_blobs(data)
        except Exception:
            blobs = []
        if blobs:
            off, length, tag = max(blobs, key=lambda b: b[1])
            img = Image.open(io.BytesIO(data[off:off + length]))
            img.load()
            note = "embedded-%s" % tag
            # warn when the preview is a small thumbnail
            try:
                full_w = full_h = None
                ifds, endian = _tiff_ifds(data)
                for entries in ifds:
                    w = entries.get(TAG_IMAGE_WIDTH)
                    h = entries.get(TAG_IMAGE_LENGTH)
                    if w and h:
                        wv = _tiff_numbers(w[2], endian, w[0], w[1])
                        hv = _tiff_numbers(h[2], endian, h[0], h[1])
                        if wv and hv and (wv[0] * hv[0] > (full_w or 0) * (full_h or 1)):
                            full_w, full_h = wv[0], hv[0]
                if full_w and max(img.size) < min(full_w, full_h) * 0.5:
                    note += "; small-preview(%dx%d of %dx%d)" % (*img.size, full_w, full_h)
            except Exception:
                pass
            return img, "raw-preview", note
        # no preview: some ".raw" files are plain TIFF
        try:
            img = Image.open(io.BytesIO(data))
            img.load()
            return img, "raw-tiff", ""
        except Exception as exc:
            raise ValueError(
                "cannot decode .%s: no embedded JPEG preview (%s)" % (ext or "?", exc)
            ) from exc

    # unknown container -- let Pillow have a go
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
        return img, kind or "image", ""
    except Exception as exc:
        raise ValueError("unsupported or corrupt file: %s" % (exc,)) from exc


# --------------------------------------------------------------------------
# image metrics
# --------------------------------------------------------------------------

def brightness_metrics(gray: np.ndarray) -> dict:
    g = gray.reshape(-1)
    hist, _ = np.histogram(g, bins=32, range=(0, 256))
    return {
        "mean": round(float(g.mean()), 1),
        "median": round(float(np.median(g)), 1),
        "p05": int(np.percentile(g, 5)),
        "p95": int(np.percentile(g, 95)),
        "shadowPct": round(float((g < 8).mean() * 100.0), 2),
        "highlightPct": round(float((g > 247).mean() * 100.0), 2),
        "hist": [int(v) for v in hist],
    }


SHARP_HARD = 60.0      # below this a photo counts as blurry (on an 800px analysis copy)
MOTION_ANISO = 6.0     # gradient anisotropy above this while blurry => motion blur
MOTION_MIN_GRAD = 20.0 # mean squared gradient needed before anisotropy means anything


def sharpness_metrics(gray: np.ndarray) -> dict:
    g = gray.astype(np.float32)
    if min(g.shape) < 5:
        return {"lapVar": 0.0, "tenengrad": 0.0, "anisotropy": 1.0, "blur": "defocus"}

    lap = (g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
           - 4.0 * g[1:-1, 1:-1])
    lap_var = float(lap.var())

    gx = (g[:-2, 2:] + 2.0 * g[1:-1, 2:] + g[2:, 2:]
          - g[:-2, :-2] - 2.0 * g[1:-1, :-2] - g[2:, :-2])
    gy = (g[2:, :-2] + 2.0 * g[2:, 1:-1] + g[2:, 2:]
          - g[:-2, :-2] - 2.0 * g[:-2, 1:-1] - g[:-2, 2:])
    tenengrad = float((gx * gx + gy * gy).mean())

    jxx = float((gx * gx).sum())
    jyy = float((gy * gy).sum())
    jxy = float((gx * gy).sum())
    tr = jxx + jyy
    det = max(jxx * jyy - jxy * jxy, 0.0)
    root = max((tr * tr) / 4.0 - det, 0.0) ** 0.5
    l_max = tr / 2.0 + root
    # Floor l_min relative to l_max so the ratio stays finite, and only trust
    # the ratio when there is real gradient energy: on a nearly flat frame the
    # structure tensor collapses onto one direction and the raw ratio explodes
    # to ~1e15, which would mislabel a flat photo as motion blurred.
    l_min = max(tr / 2.0 - root, l_max * 1e-6)
    anisotropy = float(l_max / l_min) if (l_max > 0 and tenengrad >= MOTION_MIN_GRAD) else 1.0

    if lap_var >= SHARP_HARD:
        blur = "sharp"
    elif anisotropy >= MOTION_ANISO:
        blur = "motion"
    else:
        blur = "defocus"

    return {
        "lapVar": round(lap_var, 1),
        "tenengrad": round(tenengrad, 1),
        "anisotropy": round(anisotropy, 1),
        "blur": blur,
    }


# --------------------------------------------------------------------------
# Viola-Jones face detection (OpenCV Haar cascade XML, stump based)
# --------------------------------------------------------------------------

def _integral(a: np.ndarray) -> np.ndarray:
    ii = np.zeros((a.shape[0] + 1, a.shape[1] + 1), dtype=np.int64)
    np.cumsum(np.cumsum(a, axis=0), axis=1, out=ii[1:, 1:])
    return ii


def _rect_sum(ii: np.ndarray, x0, y0, x1, y1) -> np.ndarray:
    return ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0]


class HaarCascade:
    """Minimal, numpy-vectorised reader/detector for OpenCV's old-format
    Haar cascade XML files (the ones shipped as haarcascade_*.xml)."""

    def __init__(self, xml_bytes: bytes):
        root = ET.fromstring(xml_bytes)
        cas = root.find("cascade")
        if cas is None:
            cas = root.find(".//cascade")
        if cas is None:
            raise ValueError("not an OpenCV cascade file")
        self.width = int(float(cas.findtext("width") or 24))
        self.height = int(float(cas.findtext("height") or 24))

        feats_el = cas.find("features")
        if feats_el is None:
            raise ValueError("cascade has no features")
        self.rects = []
        for f in feats_el.findall("_"):
            r_el = f.find("rects")
            rects = []
            for r in (r_el.findall("_") if r_el is not None else []):
                parts = [float(v) for v in (r.text or "").split()]
                if len(parts) == 5:
                    rects.append(parts)
            if not rects:
                raise ValueError("feature without rects")
            for (rx, ry, rw, rh, _w) in rects:
                if rx < 0 or ry < 0 or rx + rw > self.width or ry + rh > self.height:
                    raise ValueError("feature rect outside the window")
            self.rects.append(rects)

        self.stages = []          # [(threshold, [(fidx, thr, leafL, leafR), ...]), ...]
        stages_el = cas.find("stages")
        if stages_el is None:
            raise ValueError("cascade has no stages")
        for s in stages_el.findall("_"):
            thr = float(s.findtext("stageThreshold")) - 1e-5
            trees = []
            wc = s.find("weakClassifiers")
            for t in (wc.findall("_") if wc is not None else []):
                inodes = [float(v) for v in (t.findtext("internalNodes") or "").split()]
                leaves = [float(v) for v in (t.findtext("leafValues") or "").split()]
                if len(inodes) != 4 or len(leaves) != 2:
                    raise ValueError("only stump cascades are supported")
                left, right, fidx, nthr = inodes
                # child encoding: leaf index inside the tree = -child value
                trees.append((int(fidx), nthr, leaves[-int(left)], leaves[-int(right)]))
            if not trees:
                raise ValueError("stage without weak classifiers")
            self.stages.append((thr, trees))

    # -- detection --------------------------------------------------------
    def detect(self, gray: np.ndarray, min_size: int = 36, step: int = 4,
               scale_factor: float = 1.25, max_scales: int = 40,
               progress=None):
        """Detect faces in a uint8 grayscale image (blocking convenience).

        Returns boxes as (x, y, w, h) in image coordinates.
        """
        sweep = self.sweep(gray, min_size, step, scale_factor, max_scales, progress)
        while not sweep.step():
            pass
        return sweep.result()

    def sweep(self, gray: np.ndarray, min_size: int = 36, step: int = 4,
              scale_factor: float = 1.25, max_scales: int = 40,
              progress=None) -> "_ScaleSweep":
        """Stateful, chunkable scale-pyramid sweep (one scale per step())."""
        return _ScaleSweep(self, gray, min_size, step, scale_factor,
                           max_scales, progress)

    def _detect_scale(self, ii, ii_sq, w_img, h_img, s, step):
        w = int(round(self.width * s))
        h = int(round(self.height * s))
        if w < 8 or h < 8 or w >= w_img or h >= h_img:
            return []
        # coarser grid for large windows -- a big face is covered by many
        # windows anyway, this keeps the pyramid affordable
        step_eff = max(int(step), w // 16)
        # candidates stop 1px short of the edge so that scaled feature rects
        # can never index past the integral image (no per-gather clipping)
        ys = np.arange(0, h_img - h, step_eff, dtype=np.int64)
        xs = np.arange(0, w_img - w, step_eff, dtype=np.int64)
        if len(ys) == 0 or len(xs) == 0:
            return []
        Y, X = np.meshgrid(ys, xs, indexing="ij")
        X = X.ravel()
        Y = Y.ravel()

        # normalisation window: the window shrunk by ~1px per side (OpenCV)
        ins = max(1, int(round(s)))
        nx0, ny0 = X + ins, Y + ins
        nx1, ny1 = X + w - ins, Y + h - ins
        rs = _rect_sum(ii, nx0, ny0, nx1, ny1)
        rq = _rect_sum(ii_sq, nx0, ny0, nx1, ny1)
        area = (nx1 - nx0).astype(np.float64) * (ny1 - ny0)
        nf = area * rq - rs.astype(np.float64) ** 2
        ok = nf > 0
        # OpenCV skips windows whose grey-level std <= 10 (variance gate)
        std_ok = np.zeros(len(X), dtype=bool)
        std_ok[ok] = np.sqrt(nf[ok]) > 10.0 * area[ok]
        alive = np.nonzero(std_ok)[0]
        if len(alive) == 0:
            return []
        vnf = np.empty(len(X), dtype=np.float64)
        vnf[ok] = 1.0 / np.sqrt(nf[ok])

        # feature rectangles scaled once per scale level
        srects = [
            [(int(round(r[0] * s)), int(round(r[1] * s)),
              int(round(r[2] * s)), int(round(r[3] * s)), r[4])
             for r in feat]
            for feat in self.rects
        ]

        vnf_a = vnf[alive]
        xa, ya = X[alive], Y[alive]

        for stage_thr, trees in self.stages:
            if len(alive) == 0:
                break
            total = np.zeros(len(alive), dtype=np.float64)
            for fidx, nthr, leaf_l, leaf_r in trees:
                val = np.zeros(len(alive), dtype=np.float64)
                for rx, ry, rw, rh, weight in srects[fidx]:
                    x0 = xa + rx
                    y0 = ya + ry
                    x1 = x0 + rw
                    y1 = y0 + rh
                    val += weight * _rect_sum(ii, x0, y0, x1, y1)
                val *= vnf_a
                total += np.where(val < nthr, leaf_l, leaf_r)
            keep = total >= stage_thr
            alive = alive[keep]
            if len(alive) == 0:
                break
            xa, ya = X[alive], Y[alive]
            vnf_a = vnf[alive]

        if len(alive) == 0:
            return []
        return [(int(X[i]), int(Y[i]), w, h) for i in alive]


class _ScaleSweep:
    """Runs HaarCascade._detect_scale() one pyramid level at a time so the
    browser can keep painting between chunks."""

    def __init__(self, cascade: "HaarCascade", gray, min_size, step,
                 scale_factor, max_scales, progress):
        self.cascade = cascade
        self.h_img, self.w_img = gray.shape
        big = gray.astype(np.int64)
        self.ii = _integral(big)
        self.ii_sq = _integral(big * big)
        self.step_px = max(1, int(step))
        self.scale_factor = scale_factor
        self.progress_cb = progress
        self.win = cascade.width
        shortest = max(min(self.h_img, self.w_img), 1)
        if shortest <= min_size:
            self.n = 0
        else:
            self.n = min(max_scales,
                         max(1, int(np.ceil(np.log(shortest / float(min_size)) /
                                            np.log(scale_factor)))))
        self.s = min_size / float(self.win)
        self.k = 0
        self.boxes = []

    def step(self) -> bool:
        """Process one scale level; returns True when the sweep is finished."""
        if self.k >= self.n or self.s * self.win > min(self.h_img, self.w_img):
            return True
        self.boxes.extend(self.cascade._detect_scale(
            self.ii, self.ii_sq, self.w_img, self.h_img, self.s, self.step_px))
        self.k += 1
        self.s *= self.scale_factor
        if self.progress_cb is not None:
            self.progress_cb(min(self.k / float(max(self.n, 1)), 1.0))
        return self.k >= self.n

    def result(self):
        return _cluster_boxes(self.boxes)


def _overlap(a, b, iou_thr, contain_thr) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    if inter <= 0:
        return False
    small = min(aw * ah, bw * bh)
    if inter / float(small) >= contain_thr:   # one box nested in the other
        return True
    union = aw * ah + bw * bh - inter
    return inter / float(union) >= iou_thr


def _cluster_boxes(raw, min_votes=3, iou_thr=0.20, contain_thr=0.50):
    """Group overlapping detection windows the way OpenCV's minNeighbors
    does: only clusters with enough supporting windows survive."""
    if not raw:
        return []
    ordered = sorted(raw, key=lambda b: b[2] * b[3], reverse=True)
    clusters = []
    for b in ordered:
        for members in clusters:
            if _overlap(b, members[0], iou_thr, contain_thr):
                members.append(b)
                break
        else:
            clusters.append([b])
    out = []
    for members in clusters:
        if len(members) < min_votes:
            continue
        n = len(members)
        med = lambda i: sorted(m[i] for m in members)[n // 2]
        out.append((med(0), med(1), med(2), med(3)))
    return out


def _nms(boxes, iou=0.0):
    if not boxes:
        return []
    boxes = sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)
    kept = []
    for b in boxes:
        if all(_iou(b, k) <= iou for k in kept):
            kept.append(b)
    return kept


def _iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    if inter <= 0:
        return 0.0
    return inter / float(aw * ah + bw * bh - inter)


# --------------------------------------------------------------------------
# fallback "face-ish region" detector (skin chroma blobs) when no cascade
# --------------------------------------------------------------------------

def _label_components(dense: np.ndarray):
    """4-connected labelling on a small boolean grid (pure python BFS)."""
    h, w = dense.shape
    labels = np.zeros((h, w), dtype=np.int32)
    cur = 0
    out = []
    for sy in range(h):
        for sx in range(w):
            if dense[sy, sx] and labels[sy, sx] == 0:
                cur += 1
                stack = [(sy, sx)]
                labels[sy, sx] = cur
                cells = []
                while stack:
                    y, x = stack.pop()
                    cells.append((y, x))
                    for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                        if 0 <= ny < h and 0 <= nx < w and dense[ny, nx] and labels[ny, nx] == 0:
                            labels[ny, nx] = cur
                            stack.append((ny, nx))
                out.append(cells)
    return out


def skin_face_boxes(rgb: np.ndarray):
    """Approximate face detector: skin-chroma blobs with shape filtering.

    This is a heuristic -- it exists so the app still works without the
    OpenCV Haar cascade file (see tools/fetch_assets.py).
    """
    r = rgb[..., 0].astype(np.float32)
    g = rgb[..., 1].astype(np.float32)
    b = rgb[..., 2].astype(np.float32)
    cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
    y = 0.299 * r + 0.587 * g + 0.114 * b
    grayish = (float(cb.std()) + float(cr.std())) * 0.5 < 3.0
    if grayish:
        # monochrome photo: chroma is meaningless, fall back to a generous
        # luminance window (the shape filters below still apply)
        mask = (y > 50) & (y < 245)
    else:
        mask = (cb >= 77) & (cb <= 129) & (cr >= 133) & (cr <= 177) & (y > 60)

    h, w = mask.shape
    bs = 8
    hb, wb = h // bs, w // bs
    if hb < 4 or wb < 4:
        return []
    grid = mask[:hb * bs, :wb * bs].reshape(hb, bs, wb, bs).sum(axis=(1, 3))
    dense = grid >= (0.55 * bs * bs)

    total_px = float(h * w)
    boxes = []
    for cells in _label_components(dense):
        if len(cells) < 3:
            continue
        ys = [c[0] for c in cells]
        xs = [c[1] for c in cells]
        y0, y1 = min(ys), max(ys)
        x0, x1 = min(xs), max(xs)
        bw = (x1 - x0 + 1) * bs
        bh = (y1 - y0 + 1) * bs
        area_frac = len(cells) * bs * bs / total_px
        skin = sum(int(grid[c]) for c in cells)
        fill = skin / float(len(cells) * bs * bs)
        aspect = bw / float(bh)
        if (area_frac < 0.004 or fill < 0.40 or not (0.40 <= aspect <= 2.2)
                or bh < 0.07 * h or (grayish and area_frac > 0.85)):
            continue
        boxes.append((x0 * bs, y0 * bs, bw, bh))
    return boxes


# --------------------------------------------------------------------------
# per-image job (the state machine stepped by pyStep)
# --------------------------------------------------------------------------

STAGES = ["prep", "brightness", "sharpness", "faces", "finish"]
STAGE_WEIGHT = {"prep": 0.15, "brightness": 0.05, "sharpness": 0.10,
                "faces": 0.60, "finish": 0.10}

ANALYSIS_LONG_SIDE = 800     # brightness + sharpness work on this
FACE_LONG_SIDE = 640         # face detection works on this
THUMB_LONG_SIDE = 512


def _to_gray_long(img: Image.Image, long_side: int) -> np.ndarray:
    gray = img.convert("L")
    gray = _fit_long_side(gray, long_side, _resample("bilinear"))
    return np.asarray(gray, dtype=np.uint8)


class Job:
    def __init__(self, name: str, data: bytes):
        self.name = name
        self.data = data
        self.idx = 0
        self.done = False
        self.error = None
        self.metrics = None
        self._faces = None
        self._faces_gen = None
        self._face_progress = 0.0
        self._stage_ms = {}
        self._t0 = time.perf_counter()

    # -- stages -----------------------------------------------------------
    def begin(self):
        """Decode + EXIF handling (runs inside pyBegin, before stepping)."""
        img, source, note = decode_image(self.name, self.data)
        del self.data
        img = ImageOps.exif_transpose(img)
        if img.mode != "RGB":
            img = img.convert("RGB")
        self.img = img
        self.source = source
        self.note = note
        self.w, self.h = img.size
        return {"width": self.w, "height": self.h, "source": source, "note": note}

    def _stage_prep(self):
        img = self.img
        thumb = _fit_long_side(img, THUMB_LONG_SIDE, _resample("bilinear"))
        buf = io.BytesIO()
        thumb.save(buf, "JPEG", quality=80, optimize=True)
        self.thumb_url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

        self.gray = _to_gray_long(img, ANALYSIS_LONG_SIDE)
        self.face_gray = _to_gray_long(img, FACE_LONG_SIDE)
        face_rgb = _fit_long_side(img, FACE_LONG_SIDE, _resample("bilinear"))
        self.face_rgb = np.asarray(face_rgb, dtype=np.uint8)
        del self.img          # release the full-size image, we no longer need it

    def _stage_brightness(self):
        self.brightness = brightness_metrics(self.gray)

    def _stage_sharpness(self):
        self.sharpness = sharpness_metrics(self.gray)

    def _faces_iter(self):
        boxes_small = []
        if min(self.face_gray.shape) < 40:
            method = "too-small"
        elif CASCADE is not None:
            method = "haar"
            sweep = CASCADE.sweep(
                self.face_gray, min_size=36, step=4, scale_factor=1.25,
                progress=lambda p: setattr(self, "_face_progress", p * 0.95),
            )
            while not sweep.step():
                yield                      # one scale level per pyStep() chunk
            boxes_small = sweep.result()
        else:
            method = "skin"
            boxes_small = skin_face_boxes(self.face_rgb)
            self._face_progress = 0.9
        # scale boxes back to original coordinates (per axis, in case the
        # analysis copy was not resized at all)
        fh, fw = self.face_gray.shape[:2]
        sx = fw / float(self.w) or 1.0
        sy = fh / float(self.h) or 1.0
        boxes = [[int(round(x / sx)), int(round(y / sy)),
                  int(round(w / sx)), int(round(h / sy))]
                 for (x, y, w, h) in boxes_small]
        self._faces = {"count": len(boxes), "method": method, "boxes": boxes}
        self._face_progress = 1.0
        yield  # generator protocol: one final yield, then StopIteration

    def _stage_finish(self):
        self.metrics = {
            "ok": True,
            "file": self.name,
            "width": self.w,
            "height": self.h,
            "source": self.source,
            "note": self.note,
            "brightness": self.brightness,
            "sharpness": self.sharpness,
            "faces": self._faces,
            "thumb": self.thumb_url,
            "ms": int((time.perf_counter() - self._t0) * 1000),
        }
        for attr in ("gray", "face_gray", "face_rgb", "_faces_gen"):
            if hasattr(self, attr):
                setattr(self, attr, None)

    # -- stepping ---------------------------------------------------------
    def step(self, budget_ms: float) -> dict:
        budget = max(1.0, float(budget_ms)) / 1000.0
        t0 = time.perf_counter()
        while not self.done and self.error is None:
            stage = STAGES[self.idx]
            t_stage = time.perf_counter()
            try:
                if stage == "faces":
                    if self._faces_gen is None:
                        self._faces_gen = self._faces_iter()
                    try:
                        next(self._faces_gen)
                        finished = False      # more scale levels remain
                    except StopIteration:
                        finished = True
                else:
                    getattr(self, "_stage_" + stage)()
                    finished = True
            except Exception as exc:
                self.error = "%s: %s" % (type(exc).__name__, exc)
                break
            self._stage_ms[stage] = self._stage_ms.get(stage, 0.0) + \
                (time.perf_counter() - t_stage) * 1000.0
            if finished:
                self.idx += 1
                if self.idx >= len(STAGES):
                    self.done = True
            if time.perf_counter() - t0 >= budget:
                break

        progress = 0.0
        for i, name in enumerate(STAGES):
            if i < self.idx:
                progress += STAGE_WEIGHT[name]
            elif i == self.idx and name == "faces":
                progress += STAGE_WEIGHT[name] * self._face_progress
                break
            else:
                break
        status = {
            "done": self.done or self.error is not None,
            "stage": STAGES[min(self.idx, len(STAGES) - 1)],
            "progress": round(min(progress, 1.0), 3),
        }
        if self.error:
            status["error"] = self.error
        elif self.done:
            status["metrics"] = self.metrics
        return status


# --------------------------------------------------------------------------
# global engine state + JS bridge
# --------------------------------------------------------------------------

CASCADE: HaarCascade | None = None
JOB: Job | None = None


def pyInit(cascade_data=None) -> str:
    """Parse the OpenCV Haar cascade (fetched by JS); None clears it."""
    global CASCADE
    try:
        if cascade_data is not None:
            CASCADE = HaarCascade(_to_bytes(cascade_data))
        else:
            CASCADE = None
        return _json({
            "ok": True,
            "faces": "haar" if CASCADE is not None else "skin",
            "features": len(CASCADE.rects) if CASCADE else 0,
            "stages": len(CASCADE.stages) if CASCADE else 0,
        })
    except Exception as exc:
        CASCADE = None
        return _json({"ok": False, "faces": "skin",
                      "error": "%s: %s" % (type(exc).__name__, exc)})


def pyBegin(name, data, opts="{}") -> str:
    global JOB
    try:
        raw = _to_bytes(data)
        if raw is None or len(raw) == 0:
            return _json({"ok": False, "error": "empty file"})
        job = Job(str(name), raw)
        info = job.begin()
        JOB = job
        return _json({"ok": True, **info})
    except Exception as exc:
        JOB = None
        return _json({"ok": False, "error": "%s: %s" % (type(exc).__name__, exc)})


def pyStep(budget_ms=20) -> str:
    if JOB is None:
        return _json({"done": True, "error": "no active job"})
    try:
        return _json(JOB.step(budget_ms))
    except Exception as exc:
        return _json({"done": True, "error": "%s: %s" % (type(exc).__name__, exc)})


def pyCancel() -> str:
    global JOB
    JOB = None
    return "ok"


def pyEngineInfo() -> str:
    import PIL
    return _json({
        "numpy": np.__version__,
        "pillow": PIL.__version__,
        "faces": "haar" if CASCADE is not None else "skin",
        "js": js is not None,
    })


def pyPreview(name, data, max_dim=0) -> str:
    """Full-resolution JPEG of one photo, for the inspector.

    Decodes through the same path as a scan (TIFF/IFD -> embedded JPEG
    preview for RAW) but touches no session state, so it can be called at
    any time -- even while a pyBegin/pyStep job is running.
    """
    try:
        raw = _to_bytes(data)
        if raw is None or len(raw) == 0:
            return _json({"ok": False, "error": "empty file"})
        try:
            max_dim = int(max_dim or 0)
        except (TypeError, ValueError):
            max_dim = 0
        img, source, note = decode_image(str(name), raw)
        if img.mode != "RGB":
            img = img.convert("RGB")
        if max_dim > 0 and max(img.size) > max_dim:
            img = _fit_long_side(img, max_dim, _resample("lanczos"))
        w, h = img.size
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=90)
        import base64
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return _json({
            "ok": True, "width": w, "height": h,
            "source": source, "note": note,
            "dataURL": "data:image/jpeg;base64," + b64,
        })
    except Exception as exc:
        return _json({"ok": False, "error": "%s: %s" % (type(exc).__name__, exc)})


if js is not None:  # expose the API to JavaScript
    # Main thread: js.window.  Web Worker (parallel scan pool): there is no
    # `window`, the worker global scope is the `js` module itself.
    _scope = getattr(js, "window", None)
    if _scope is None:
        _scope = js
    _scope.pyInit = pyInit
    _scope.pyBegin = pyBegin
    _scope.pyStep = pyStep
    _scope.pyCancel = pyCancel
    _scope.pyEngineInfo = pyEngineInfo
    _scope.pyPreview = pyPreview
