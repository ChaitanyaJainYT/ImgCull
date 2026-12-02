"""Generate a handful of synthetic photos that exercise every cull rule.

    python tools/make_testdata.py

Writes into tools/testdata/:
    dark.jpg     -> should trip "too dark"
    bright.jpg   -> should trip "too bright" / clipping
    blurry.jpg   -> should trip the blur rule
    sharp.jpg    -> high detail, should be kept
    face1.jpg    -> portrait, should report >= 1 face (downloaded separately)
"""

from __future__ import annotations

import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

OUT = Path(__file__).resolve().parent / "testdata"
OUT.mkdir(parents=True, exist_ok=True)

SIZE = (640, 480)


def save(img: Image.Image, name: str) -> None:
    path = OUT / name
    img.save(path, quality=92)
    print(f"  {name}  {path.stat().st_size:,} bytes")


def dark() -> None:
    rnd = random.Random(1)
    img = Image.new("RGB", SIZE)
    img.putdata([(rnd.randrange(0, 26), rnd.randrange(0, 26), rnd.randrange(0, 26))
                 for _ in range(SIZE[0] * SIZE[1])])
    save(img, "dark.jpg")


def bright() -> None:
    img = Image.new("RGB", SIZE, (246, 244, 240))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, SIZE[0], SIZE[1] // 3], fill=(255, 255, 255))
    save(img, "bright.jpg")


def blurry() -> None:
    rnd = random.Random(7)
    img = Image.new("RGB", SIZE)
    img.putdata([(rnd.randrange(60, 200), rnd.randrange(60, 200), rnd.randrange(60, 200))
                 for _ in range(SIZE[0] * SIZE[1])])
    save(img.filter(ImageFilter.GaussianBlur(radius=9)), "blurry.jpg")


def sharp() -> None:
    rnd = random.Random(11)
    img = Image.new("RGB", SIZE)
    # fine checkerboard + noise = plenty of high-frequency energy
    px = img.load()
    for y in range(SIZE[1]):
        for x in range(SIZE[0]):
            base = 210 if ((x // 3) + (y // 3)) % 2 else 40
            n = rnd.randrange(-12, 13)
            px[x, y] = (max(0, min(255, base + n)),
                        max(0, min(255, base + n)),
                        max(0, min(255, base + n)))
    save(img, "sharp.jpg")


if __name__ == "__main__":
    print("writing tools/testdata/")
    dark()
    bright()
    blurry()
    sharp()
