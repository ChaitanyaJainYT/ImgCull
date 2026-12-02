#!/usr/bin/env python3
"""Vendor (or restore) the PyScript runtime so ImgCull runs with no internet.

    python tools/fetch_assets.py --offline   # download + vendor everything
    python tools/fetch_assets.py --online    # point index.html back at the CDN

What ``--offline`` does
-----------------------
1. downloads the official PyScript offline bundle for this release
   (``https://pyscript.net/releases/<RELEASE>/offline_<RELEASE>.zip``)
2. extracts its ``pyscript/`` folder into ``vendor/pyscript/``
3. downloads the Pyodide wheels that ``pyscript.json`` needs (numpy, pillow,
   plus micropip/packaging which PyScript loads first) right next to
   ``pyodide.mjs`` -- Pyodide and micropip then resolve them from the same
   directory instead of the network
4. rewrites the ``pyscript-assets`` block in ``index.html`` to the local
   ``core.js`` / ``core.css``
5. rewrites ``pyscript.json`` with a local ``interpreter`` and local wheel URLs

After that ``python -m http.server`` is enough: no CDN, no PyPI, no telemetry.
``--online`` reverses steps 4 and 5 (add ``--purge`` to delete vendor/pyscript).
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / "vendor"
PYSDIR = VENDOR / "pyscript"
WHEELDIR = PYSDIR / "pyodide"
INDEX = ROOT / "index.html"
CONFIG = ROOT / "pyscript.json"
CASCADE = VENDOR / "haarcascade_frontalface_default.xml"

RELEASE = "2026.7.3"
BUNDLE_URL = f"https://pyscript.net/releases/{RELEASE}/offline_{RELEASE}.zip"
PYODIDE_CDN = "https://cdn.jsdelivr.net/pyodide/v{version}/full/{file}"

# Python packages the engine imports (see py/main.py).
PACKAGES = ["numpy", "pillow"]
# Wheels PyScript/Pyodide pull in before PACKAGES can be installed.  They are
# not listed in pyscript.json -- they are only copied next to pyodide.mjs so
# ``loadPackage("micropip")`` finds them locally.
SUPPORT_WHEELS = ["micropip", "packaging"]

MARK_BEGIN = "<!-- pyscript-assets:begin -->"
MARK_END = "<!-- pyscript-assets:end -->"

# Sanity check: files that must exist once vendored.
MUST_EXIST = [
    PYSDIR / "core.js",
    PYSDIR / "core.css",
    WHEELDIR / "pyodide.mjs",
    WHEELDIR / "pyodide.asm.wasm",
    WHEELDIR / "python_stdlib.zip",
    WHEELDIR / "pyodide-lock.json",
]


def _cache_dir() -> Path:
    return Path(tempfile.gettempdir()) / "imgcull_offline_cache"


def fetch(url: str, dest: Path, *, timeout: int = 180) -> Path:
    """Download ``url`` to ``dest`` unless it is already there."""
    if dest.exists() and dest.stat().st_size:
        print(f"  cached  {dest.name} ({dest.stat().st_size:,} bytes)")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    print(f"  get     {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "imgcull-fetch-assets/1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(part, "wb") as out:
        shutil.copyfileobj(resp, out)
    part.replace(dest)
    print(f"  saved   {dest.name} ({dest.stat().st_size:,} bytes)")
    return dest


def build_block(mode: str, coi: bool = False) -> str:
    """The literal text that lives between the pyscript-assets markers."""
    lines = [MARK_BEGIN]
    if mode == "online":
        lines.append(f'  <link rel="stylesheet" href="https://pyscript.net/releases/{RELEASE}/core.css">')
        lines.append(f'  <script type="module" src="https://pyscript.net/releases/{RELEASE}/core.js"></script>')
    else:
        if coi:
            # cross-origin-isolation helper shipped with the offline bundle
            lines.append('  <script src="vendor/mini-coi-fd.js"></script>')
        lines.append('  <link rel="stylesheet" href="vendor/pyscript/core.css">')
        lines.append('  <script type="module" src="vendor/pyscript/core.js" offline></script>')
    lines.append("  " + MARK_END)
    return "\n".join(lines)


def rewrite_index(mode: str, coi: bool = False) -> None:
    text = INDEX.read_text(encoding="utf-8")
    begin = text.find(MARK_BEGIN)
    end = text.find(MARK_END)
    if begin < 0 or end < 0 or end < begin:
        sys.exit(f"error: {MARK_BEGIN} / {MARK_END} markers not found in {INDEX}")
    head = text[:begin]
    tail = text[end + len(MARK_END):]
    INDEX.write_text(head + build_block(mode, coi) + tail, encoding="utf-8")
    print(f"  wrote   index.html -> {mode} runtime URLs")


def write_config(mode: str, wheels: list[str]) -> None:
    if mode == "online":
        data = {"packages": list(PACKAGES)}
    else:
        data = {
            "interpreter": "./vendor/pyscript/pyodide/pyodide.mjs",
            "packages": [f"./vendor/pyscript/pyodide/{w}" for w in wheels],
        }
    CONFIG.write_text(json.dumps(data, indent=4) + "\n", encoding="utf-8")
    print(f"  wrote   pyscript.json -> {mode}")


def pyodide_version() -> str:
    """Read the default Pyodide version out of the vendored core bundle."""
    for js in sorted(PYSDIR.glob("core-*.js")):
        text = js.read_text(encoding="utf-8")
        m = re.search(r'type:"pyodide",module:\(e="([^"]+)"\)', text)
        if m:
            return m.group(1)
    return "314.0.3"


def extract_bundle(zip_path: Path) -> None:
    if PYSDIR.exists():
        shutil.rmtree(PYSDIR)
    coi_src = None
    with zipfile.ZipFile(zip_path) as zf:
        for name in zf.namelist():
            if name.startswith("offline/pyscript/") and not name.endswith("/"):
                target = PYSDIR / name[len("offline/pyscript/"):]
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(name) as src, open(target, "wb") as out:
                    shutil.copyfileobj(src, out)
            elif name == "offline/mini-coi-fd.js":
                coi_src = name
        if coi_src:
            VENDOR.mkdir(parents=True, exist_ok=True)
            with zf.open(coi_src) as src, open(VENDOR / "mini-coi-fd.js", "wb") as out:
                shutil.copyfileobj(src, out)
    count = sum(1 for p in PYSDIR.rglob("*") if p.is_file())
    print(f"  extracted {count} files -> vendor/pyscript/")


def wheel_names() -> tuple[str, list[str]]:
    """(pyodide version, wheel file names) for PACKAGES + SUPPORT_WHEELS."""
    lock = json.loads((WHEELDIR / "pyodide-lock.json").read_text(encoding="utf-8"))
    packages = lock.get("packages", {})
    wanted = list(PACKAGES) + [w for w in SUPPORT_WHEELS if w not in PACKAGES]
    files: list[str] = []
    missing: list[str] = []
    for name in wanted:
        entry = packages.get(name) or packages.get(name.capitalize())
        if entry and entry.get("file_name"):
            files.append(entry["file_name"])
        else:
            missing.append(name)
    if missing:
        sys.exit(f"error: {missing} not found in pyodide-lock.json")
    return pyodide_version(), files


def download_wheels(version: str, files: list[str]) -> None:
    """Download into the shared cache, then copy next to pyodide.mjs.

    ``extract_bundle`` wipes vendor/pyscript/ on every run, so the cache is
    what keeps re-runs from re-downloading ~4 MB of wheels.
    """
    cache = _cache_dir()
    for file in files:
        src = fetch(PYODIDE_CDN.format(version=version, file=file), cache / file)
        dest = WHEELDIR / file
        if not dest.exists() or dest.stat().st_size != src.stat().st_size:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)
            print(f"  copied  {file} -> vendor/pyscript/pyodide/")


def verify(extra: list[Path]) -> None:
    missing = [p for p in MUST_EXIST + extra if not p.exists()]
    if missing:
        print("error: missing vendored files:", file=sys.stderr)
        for p in missing:
            print(f"  {p.relative_to(ROOT)}", file=sys.stderr)
        sys.exit(1)


def cmd_offline(coi: bool) -> None:
    print(f"== offline mode (PyScript {RELEASE}) ==")
    cache = _cache_dir()
    zip_path = fetch(BUNDLE_URL, cache / f"offline_{RELEASE}.zip")

    print("-- extracting runtime")
    extract_bundle(zip_path)

    print("-- fetching Pyodide wheels")
    version, files = wheel_names()
    print(f"  pyodide {version}")
    download_wheels(version, files)

    print("-- rewriting page config")
    rewrite_index("offline", coi)
    # only PACKAGES go into pyscript.json; support wheels just sit on disk
    package_names = {p.lower() for p in PACKAGES}
    package_files = [f for f in files if f.split("-")[0].lower() in package_names]
    write_config("offline", package_files)

    print("-- verifying")
    verify([WHEELDIR / f for f in files] + [CASCADE])

    total = sum(p.stat().st_size for p in PYSDIR.rglob("*") if p.is_file())
    print(f"\nOK  vendored {total / 1_048_576:.1f} MB into vendor/pyscript/")
    print("    start the site with:   python -m http.server")
    print("    then open             http://localhost:8000")
    if not coi:
        print("    (add --coi if the browser reports missing SharedArrayBuffer)")


def cmd_online(purge: bool) -> None:
    print("== online mode (CDN) ==")
    rewrite_index("online")
    write_config("online", [])
    if purge:
        for path in (PYSDIR, VENDOR / "mini-coi-fd.js"):
            if path.is_dir():
                shutil.rmtree(path)
                print(f"  removed {path.relative_to(ROOT)}/")
            elif path.is_file():
                path.unlink()
                print(f"  removed {path.relative_to(ROOT)}")
    print("OK  index.html points at https://pyscript.net/releases/" + RELEASE + "/")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="vendor the PyScript runtime for offline use")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--offline", action="store_true", help="download + vendor everything (default)")
    group.add_argument("--online", action="store_true", help="restore the CDN URLs")
    ap.add_argument("--coi", action="store_true",
                    help="also include mini-coi-fd.js (cross-origin isolation service worker)")
    ap.add_argument("--purge", action="store_true",
                    help="with --online: delete vendor/pyscript afterwards")
    args = ap.parse_args(argv)

    if args.offline:
        cmd_offline(args.coi)
    else:
        cmd_online(args.purge)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
