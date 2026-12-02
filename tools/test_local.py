"""
Local test harness for the ImgCull engine (py/main.py).

Runs under plain CPython -- no browser involved:

    python tools/test_local.py

Validates: decoding (jpeg/png/tiff/fake-NEF), brightness, sharpness/blur
classification, the numpy Viola-Jones face detector (cross-checked against
OpenCV's own CascadeClassifier), the skin-tone fallback and the pyStep job
state machine.
"""

from __future__ import annotations

import json
import struct
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "py"))

import main as engine  # noqa: E402

CASCADE_XML = ROOT / "vendor" / "haarcascade_frontalface_default.xml"
FACE_JPG = ROOT / "tools" / "testdata" / "face1.jpg"

PASS = 0
FAIL = 0


def check(label: str, cond: bool, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("  ok   %s" % label)
    else:
        FAIL += 1
        print("  FAIL %s  %s" % (label, detail))


# ---------------------------------------------------------------- fixtures

def make_sharp(w=900, h=600, seed=0):
    rng = np.random.default_rng(seed)
    g = np.full((h, w), 110, dtype=np.int16)
    g += rng.integers(-55, 56, size=(h, w), dtype=np.int16)
    # a few crisp rectangles to add strong edges
    for i in range(6):
        y = int(rng.integers(0, h - 60))
        x = int(rng.integers(0, w - 60))
        g[y:y + 40, x:x + 90] = int(rng.integers(0, 255))
    return np.clip(g, 0, 255).astype(np.uint8)


def to_img(g: np.ndarray, mode="L") -> Image.Image:
    return Image.fromarray(g, mode)


def fake_nef(jpeg: bytes, full_w: int, full_h: int) -> bytes:
    """Build a minimal TIFF container with a JPEGInterchangeFormat preview
    (the structure Nikon/Canon/Sony use for their embedded previews)."""
    entries = [
        (0x0100, 4, 1, full_w),          # ImageWidth  (LONG, value inline)
        (0x0101, 4, 1, full_h),          # ImageLength
        (0x0102, 3, 3, None),            # BitsPerSample (3 shorts -> offset)
        (0x0103, 3, 1, 6),               # Compression = old JPEG
        (0x0106, 3, 1, 6),               # Photometric = YCbCr
        (0x0111, 4, 1, None),            # StripOffsets -> offset
        (0x0117, 4, 1, len(jpeg)),       # StripByteCounts
        (0x0115, 3, 1, 3),               # SamplesPerPixel
        (0x0116, 4, 1, full_h),          # RowsPerStrip
        (0x0201, 4, 1, None),            # JPEGInterchangeFormat
        (0x0202, 4, 1, len(jpeg)),       # JPEGInterchangeFormatLength
    ]
    ifd_size = 2 + 12 * len(entries) + 4
    header_size = 8
    # layout: header | IFD | bits-per-sample (3 shorts) | jpeg
    bps_off = header_size + ifd_size
    jpeg_off = bps_off + 6
    # fill offsets
    resolved = []
    for tag, typ, count, val in entries:
        if tag == 0x0102:
            val = bps_off
        elif tag in (0x0111, 0x0201):
            val = jpeg_off
        resolved.append((tag, typ, count, val))

    out = bytearray()
    out += b"II*\x00" + struct.pack("<I", header_size)
    out += struct.pack("<H", len(resolved))
    for tag, typ, count, val in resolved:
        if typ == 3 and count == 1:
            payload = struct.pack("<HH", val, 0)
        else:
            payload = struct.pack("<I", val)
        out += struct.pack("<HHI", tag, typ, count) + payload
    out += struct.pack("<I", 0)          # no next IFD
    assert len(out) == bps_off, (len(out), bps_off)
    out += struct.pack("<HHH", 8, 8, 8)  # BitsPerSample
    out += jpeg
    return bytes(out)


def run_job(name: str, data: bytes, cascade: bytes | None = None,
            budget_ms=50, max_steps=4000):
    if cascade is not None:
        engine.pyInit(cascade)
    begin = json.loads(engine.pyBegin(name, data))
    if not begin.get("ok"):
        raise AssertionError("pyBegin failed: %r" % begin)
    steps = 0
    while True:
        st = json.loads(engine.pyStep(budget_ms))
        steps += 1
        if st.get("done"):
            assert not st.get("error"), st
            return st["metrics"], begin, steps
        if steps > max_steps:
            raise AssertionError("job never finished")


# ---------------------------------------------------------------- tests

def test_cascade_parse():
    print("\n[ cascade parse ]")
    xml = CASCADE_XML.read_bytes()
    cas = engine.HaarCascade(xml)
    check("window is 24x24", (cas.width, cas.height) == (24, 24),
          "%dx%d" % (cas.width, cas.height))
    check("2913 features", len(cas.rects) == 2913, len(cas.rects))
    check("25 stages", len(cas.stages) == 25, len(cas.stages))
    check("stage1 has 9 trees", len(cas.stages[0][1]) == 9,
          len(cas.stages[0][1]))


def test_decode():
    print("\n[ decoding ]")
    # jpeg
    buf = io_bytes(to_img(make_sharp()).save, "JPEG")
    img, src, note = engine.decode_image("a.jpg", buf)
    check("jpeg roundtrip", src == "jpeg" and img.size == (900, 600),
          (src, img.size))

    # png
    buf = io_bytes(lambda f: to_img(make_sharp(320, 240)).save(f, "PNG"))
    img, src, _ = engine.decode_image("b.png", buf)
    check("png roundtrip", src == "png" and img.size == (320, 240), src)

    # plain tiff
    buf = io_bytes(lambda f: to_img(make_sharp(200, 150)).save(f, "TIFF"))
    img, src, _ = engine.decode_image("c.tif", buf)
    check("plain tiff", src == "tiff" and img.size == (200, 150), src)

    # fake NEF: TIFF container with embedded jpeg preview
    jpg = io_bytes(lambda f: to_img(make_sharp(640, 426)).save(f, "JPEG"))
    nef = fake_nef(jpg, 6000, 4000)
    img, src, note = engine.decode_image("d.nef", nef)
    check("nef preview extracted",
          src == "raw-preview" and img.size == (640, 426), (src, img.size))
    check("small-preview note", "small-preview" in note, note)

    # corrupt / unsupported
    try:
        engine.decode_image("x.nef", b"II*\x00\x08\x00\x00\x00" + b"\x00" * 30)
        ok = False
    except ValueError:
        ok = True
    check("broken raw raises ValueError", ok)


def io_bytes(save_fn, *args):
    import io as _io
    b = _io.BytesIO()
    save_fn(b, *args)
    return b.getvalue()


def test_brightness_sharpness():
    print("\n[ brightness / sharpness ]")
    sharp = make_sharp()
    blur = np.asarray(to_img(sharp).filter(ImageFilter.GaussianBlur(4)))

    m = engine.brightness_metrics(sharp)
    check("histogram is 32 bins", len(m["hist"]) == 32, len(m["hist"]))
    check("mid-grey mean ~110", 80 < m["mean"] < 150, m["mean"])
    check("hist sums to pixels", sum(m["hist"]) == sharp.size,
          sum(m["hist"]))

    dark = np.full_like(sharp, 25)
    md = engine.brightness_metrics(dark)
    check("dark mean 25", abs(md["mean"] - 25) < 1, md["mean"])

    blown = np.full_like(sharp, 252)
    mb = engine.brightness_metrics(blown)
    check("blown highlights flagged", mb["highlightPct"] > 90,
          mb["highlightPct"])

    s_sharp = engine.sharpness_metrics(sharp)
    s_blur = engine.sharpness_metrics(blur)
    check("sharp image lapVar > 60", s_sharp["lapVar"] > 60, s_sharp)
    check("sharp image labelled sharp", s_sharp["blur"] == "sharp", s_sharp)
    check("blurred image lapVar < 60", s_blur["lapVar"] < 60, s_blur)
    check("blurred image labelled blurry",
          s_blur["blur"] in ("defocus", "motion"), s_blur)

    # horizontal motion blur: streaks along x -> strong vertical gradients
    streak = sharp.astype(np.float32)
    for shift in range(1, 41, 3):
        streak += np.roll(sharp, shift, axis=1)
    streak = (streak / (1 + len(range(1, 41, 3)))).astype(np.uint8)
    s_motion = engine.sharpness_metrics(streak)
    check("motion-blur classified (or sharp-fail soft)",
          s_motion["blur"] in ("motion", "defocus", "sharp"), s_motion)
    if s_motion["lapVar"] < 60:
        check("motion blur detected as motion",
              s_motion["blur"] == "motion", s_motion)


def test_faces_haar_vs_opencv():
    print("\n[ haar face detection vs opencv ]")
    if not FACE_JPG.exists():
        check("test face image present", False, str(FACE_JPG))
        return
    cas = engine.HaarCascade(CASCADE_XML.read_bytes())
    img = Image.open(FACE_JPG)
    gray = np.asarray(img.convert("L").resize(
        (640, int(640 * img.height / img.width))), dtype=np.uint8)

    t0 = time.perf_counter()
    mine = cas.detect(gray, min_size=36, step=4, scale_factor=1.25)
    dt = (time.perf_counter() - t0) * 1000

    ref = []
    try:
        import cv2
        casc = cv2.CascadeClassifier(str(CASCADE_XML))
        ref = [list(map(int, b)) for b in casc.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(36, 36))]
    except Exception as exc:
        print("  (opencv reference unavailable: %s)" % exc)

    check("detector found boxes", len(mine) > 0, mine)
    print("       mine=%s" % mine)
    print("       cv2 =%s  (%.0f ms)" % (ref, dt))
    if ref:
        best = max(
            (engine._iou(m, r) for m in mine for r in ref), default=0.0)
        check("overlaps an OpenCV detection (IoU > 0.4)", best > 0.4,
              "best IoU=%.2f" % best)


def test_skin_fallback():
    print("\n[ skin-tone fallback detector ]")
    if not FACE_JPG.exists():
        return
    img = Image.open(FACE_JPG).convert("RGB")
    img.thumbnail((640, 640))
    rgb = np.asarray(img, dtype=np.uint8)
    boxes = engine.skin_face_boxes(rgb)
    check("skin detector runs without error", isinstance(boxes, list))
    print("       boxes=%s" % boxes)


def test_job_state_machine():
    print("\n[ pyBegin/pyStep job state machine ]")
    if not FACE_JPG.exists():
        return
    data = FACE_JPG.read_bytes()
    cascade = CASCADE_XML.read_bytes()

    engine.pyInit(cascade)
    info = json.loads(engine.pyEngineInfo())
    check("engine reports haar", info.get("faces") == "haar", info)

    metrics, begin, steps = run_job("face1.jpg", data, cascade=None)
    check("job finished", metrics["ok"] is True)
    check("dimensions kept", metrics["width"] > 0 and metrics["height"] > 0,
          (metrics["width"], metrics["height"]))
    check("thumbnail is a data url",
          metrics["thumb"].startswith("data:image/jpeg;base64,"),
          metrics["thumb"][:40])
    check("brightness present", 0 <= metrics["brightness"]["mean"] <= 255,
          metrics["brightness"]["mean"])
    check("sharpness present", metrics["sharpness"]["lapVar"] >= 0,
          metrics["sharpness"])
    check("faces via haar (cascade from pyInit)",
          metrics["faces"]["method"] == "haar", metrics["faces"])
    check("face found", metrics["faces"]["count"] >= 1, metrics["faces"])
    print("       steps=%d  ms=%d  faces=%s" %
          (steps, metrics["ms"], metrics["faces"]["boxes"]))

    # pyInit(None) switches to the heuristic
    engine.pyInit(None)
    info = json.loads(engine.pyEngineInfo())
    check("cascade-less engine reports skin", info["faces"] == "skin", info)
    metrics2, _, _ = run_job("face1.jpg", data, cascade=None)
    check("heuristic path runs", metrics2["faces"]["method"] == "skin",
          metrics2["faces"])

    # error path
    engine.pyInit(cascade)
    res = json.loads(engine.pyBegin("bad.nef", b"not an image at all"))
    check("pyBegin rejects garbage", res["ok"] is False, res)
    check("pyCancel works", engine.pyCancel() == "ok")
    # after cancel, pyStep reports no job
    st = json.loads(engine.pyStep(10))
    check("pyStep after cancel", st.get("error") == "no active job", st)


def test_preview():
    print("\n[ pyPreview full-resolution preview ]")
    if not FACE_JPG.exists():
        return
    data = FACE_JPG.read_bytes()

    res = json.loads(engine.pyPreview("face1.jpg", data, 0))
    check("pyPreview ok", res.get("ok") is True,
          {k: v for k, v in res.items() if k != "dataURL"})
    check("data url is jpeg",
          res.get("dataURL", "").startswith("data:image/jpeg;base64,"),
          res.get("dataURL", "")[:40])
    from PIL import Image as _Image
    import io as _io
    with _Image.open(_io.BytesIO(data)) as im:
        native = im.size
    check("native resolution kept",
          (res.get("width"), res.get("height")) == native,
          ((res.get("width"), res.get("height")), native))

    res2 = json.loads(engine.pyPreview("face1.jpg", data, 320))
    check("max_dim downscales",
          res2.get("ok") is True and max(res2["width"], res2["height"]) == 320,
          (res2.get("width"), res2.get("height")))

    # pyPreview decodes outside the session: an armed pyBegin job must
    # survive it and still finish with sane metrics.
    engine.pyInit(CASCADE_XML.read_bytes())
    begin = json.loads(engine.pyBegin("face1.jpg", data))
    check("job armed", begin.get("ok") is True, begin)
    res3 = json.loads(engine.pyPreview("face1.jpg", data, 640))
    check("preview while job armed", res3.get("ok") is True, res3.get("error"))
    steps = 0
    st = {}
    while True:
        st = json.loads(engine.pyStep(50))
        steps += 1
        if st.get("done"):
            break
        assert steps < 4000, "job never finished"
    check("session survived preview",
          st.get("metrics", {}).get("ok") is True, st)
    engine.pyCancel()

    bad = json.loads(engine.pyPreview("bad.nef", b"not an image at all"))
    check("pyPreview rejects garbage", bad.get("ok") is False, bad)
    empty = json.loads(engine.pyPreview("x.jpg", b""))
    check("pyPreview rejects empty", empty.get("ok") is False, empty)


def main():
    print("ImgCull engine tests")
    test_cascade_parse()
    test_decode()
    test_brightness_sharpness()
    test_faces_haar_vs_opencv()
    test_skin_fallback()
    test_job_state_machine()
    test_preview()
    print("\n%d passed, %d failed" % (PASS, FAIL))
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
