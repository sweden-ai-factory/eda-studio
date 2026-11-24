"""Collects the licenses of the open-source packages bundled with EDA Studio.

Writes THIRD-PARTY-NOTICES.txt (full license texts, shipped next to the app) and
backend/edastudio/assets/third_party.json (name / version / license, shown in the app's About dialog).

    .venv\\Scripts\\python tools\\third_party_notices.py
"""

from __future__ import annotations

import json
import re
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# build / test tooling that is not shipped with the app
EXCLUDE = {
    "pyinstaller", "pyinstaller-hooks-contrib", "altgraph", "pefile", "pywin32-ctypes", "pip", "setuptools", "wheel",
    "pytest", "pluggy", "iniconfig", "packaging-legacy", "pygments", "colorama", "httpx", "httpcore", "certifi",
    "pyflakes", "mypy", "black",
}
LICENSE_FILE = re.compile(r"(^|/)(LICEN[CS]E|COPYING|NOTICE|AUTHORS)[^/]*$", re.IGNORECASE)


def _license_name(dist: metadata.Distribution) -> str:
    md = dist.metadata
    expr = md.get("License-Expression")
    if expr:
        return expr.strip()
    classifiers = [c.split("::")[-1].strip() for c in md.get_all("Classifier") or [] if c.startswith("License ::")]
    lic = (md.get("License") or "").strip()
    if classifiers:
        return "; ".join(dict.fromkeys(classifiers))
    if lic and len(lic) < 80 and "\n" not in lic:
        return lic
    return "see license text"


def _license_texts(dist: metadata.Distribution) -> list[tuple[str, str]]:
    out = []
    for f in dist.files or []:
        if LICENSE_FILE.search(str(f)):
            try:
                txt = Path(f.locate()).read_text(encoding="utf-8", errors="replace").strip()
            except (OSError, ValueError):
                continue
            if txt:
                out.append((str(f).split("/")[-1], txt))
    return out


def main() -> None:
    dists = {}
    for d in metadata.distributions():
        name = (d.metadata.get("Name") or "").strip()
        if not name or name.lower() in EXCLUDE:
            continue
        dists[name.lower()] = d
    rows, blocks = [], []
    for key in sorted(dists):
        d = dists[key]
        name, version, lic = d.metadata["Name"], d.version, _license_name(d)
        home = d.metadata.get("Home-page") or next((u.split(",", 1)[-1].strip() for u in d.metadata.get_all("Project-URL") or []), "")
        rows.append({"name": name, "version": version, "license": lic, "url": home})
        texts = _license_texts(d)
        body = "\n\n".join(f"--- {fn} ---\n{t}" for fn, t in texts) if texts else f"License: {lic}"
        blocks.append(f"{'=' * 78}\n{name} {version}  ({lic})\n{home}\n{'=' * 78}\n{body}\n")
    # the user interface: runtime dependencies of the frontend (bundled into the app's web assets)
    fe = ROOT / "frontend"
    deps = json.loads((fe / "package.json").read_text(encoding="utf-8")).get("dependencies", {})
    for dep in sorted(deps, key=str.lower):
        pdir = fe / "node_modules" / dep
        try:
            pkg = json.loads((pdir / "package.json").read_text(encoding="utf-8"))
        except OSError:
            continue
        lic = pkg.get("license") or "see license text"
        if isinstance(lic, dict):
            lic = lic.get("type", "see license text")
        repo = pkg.get("repository")
        url = pkg.get("homepage") or (repo.get("url", "") if isinstance(repo, dict) else repo or "")
        rows.append({"name": dep, "version": pkg.get("version", ""), "license": lic, "url": url})
        texts = [(f.name, f.read_text(encoding="utf-8", errors="replace").strip())
                 for f in sorted(pdir.iterdir()) if f.is_file() and LICENSE_FILE.search(f.name)]
        body = "\n\n".join(f"--- {fn} ---\n{t}" for fn, t in texts) if texts else f"License: {lic}"
        blocks.append(f"{'=' * 78}\n{dep} {pkg.get('version', '')}  ({lic})  [user interface]\n{url}\n{'=' * 78}\n{body}\n")
    # pre-trained model weights: not part of the package, downloaded by the app on first use (pinned revisions)
    import sys

    sys.path.insert(0, str(ROOT / "backend"))
    from edastudio.core.foundation import SPECS

    seen = set()
    for spec in SPECS.values():
        files = ", ".join(f for f, _ in spec.files)
        url = f"https://huggingface.co/{spec.repo}"
        rows.append({"name": f"{spec.label} model weights (downloaded on first use)", "version": spec.revision[:10], "license": spec.license, "url": url})
        if spec.repo in seen:
            continue
        seen.add(spec.repo)
        blocks.append(f"{'=' * 78}\n{spec.repo} model weights  ({spec.license})  [downloaded on first use]\n{url}\n{'=' * 78}\n"
                      f"Downloaded by EDA Studio from {url} at revision {spec.revision} ({files}).\n"
                      f"Licensed under {spec.license}; the licence text is in the model repository.\n")
    head = ("EDA Studio - third-party software notices\n\n"
            "EDA Studio bundles the open-source components listed below. Each is licensed under its own terms,\n"
            "reproduced here; those terms apply to the component and are not limited by the EDA Studio license.\n"
            "The Python runtime is licensed under the Python Software Foundation License.\n\n")
    (ROOT / "THIRD-PARTY-NOTICES.txt").write_text(head + "\n".join(blocks), encoding="utf-8")
    (ROOT / "backend" / "edastudio" / "assets" / "third_party.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(f"{len(rows)} components -> THIRD-PARTY-NOTICES.txt ({(ROOT / 'THIRD-PARTY-NOTICES.txt').stat().st_size // 1024} KB) and assets/third_party.json")


if __name__ == "__main__":
    main()
