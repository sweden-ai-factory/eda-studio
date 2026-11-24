"""Packs the built app into the release zip and writes its SHA-256 checksums.

    .venv\\Scripts\\python tools\\make_release.py              # zip package_build\\dist\\EDA Studio, then hash
    .venv\\Scripts\\python tools\\make_release.py --hash-only  # only (re)write the checksums of the existing zip

Writes release\\SHA256SUMS.txt with the hash of the zip (what users download) and of EDA Studio.exe inside it,
and prints a ready-to-paste notice for the download page. Publish the hash next to the download link: users can
then check that the file they got is exactly the one that was built.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "package_build" / "dist" / "EDA Studio"
RELEASE = ROOT / "release"
EXTRAS = [ROOT / "LICENSE.txt", ROOT / "NOTICE.txt", ROOT / "THIRD-PARTY-NOTICES.txt", ROOT / "packaging" / "READ ME FIRST.txt", ROOT / "packaging" / "Create shortcuts.cmd"]


def version() -> str:
    text = (ROOT / "backend" / "edastudio" / "__init__.py").read_text(encoding="utf-8")
    return re.search(r'__version__\s*=\s*"([^"]+)"', text).group(1)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def make_zip(out: Path) -> None:
    if not (APP / "EDA Studio.exe").exists():
        raise SystemExit(f"No build found in {APP} - run PyInstaller first (with --clean).")
    for f in EXTRAS:
        shutil.copy2(f, APP / f.name)
    tmp = out.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(APP.rglob("*")):
            if p.is_file():
                z.write(p, Path("EDA Studio") / p.relative_to(APP))
    tmp.replace(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--hash-only", action="store_true", help="do not rebuild the zip, only write its checksums")
    args = ap.parse_args()

    RELEASE.mkdir(exist_ok=True)
    zip_path = RELEASE / f"EDA Studio {version()} (Windows 64-bit).zip"
    if not args.hash_only:
        make_zip(zip_path)
    if not zip_path.exists():
        raise SystemExit(f"{zip_path} not found.")

    zip_hash = sha256_file(zip_path)
    with zipfile.ZipFile(zip_path) as z:  # the exe exactly as users get it after unzipping
        exe_hash = hashlib.sha256(z.read("EDA Studio/EDA Studio.exe")).hexdigest()
    # standard "sha256sum" format: <hash><two spaces><file name>
    (RELEASE / "SHA256SUMS.txt").write_text(
        f"{zip_hash}  {zip_path.name}\n{exe_hash}  EDA Studio/EDA Studio.exe\n", encoding="utf-8")

    print(f"{zip_path.name}  ({zip_path.stat().st_size / 1e6:.0f} MB)")
    print(f"  SHA-256 zip: {zip_hash}")
    print(f"  SHA-256 exe: {exe_hash}")
    print(f"wrote {RELEASE / 'SHA256SUMS.txt'}")


if __name__ == "__main__":
    main()
