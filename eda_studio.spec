# PyInstaller spec for EDA Studio (one-folder build: fast start-up, no temp extraction).
# Build with:  build.ps1   (or: .venv\Scripts\pyinstaller eda_studio.spec --noconfirm)
import os
import sys

from PyInstaller.utils.hooks import collect_all, collect_submodules, copy_metadata

# make the app package importable while the spec is evaluated (for collect_submodules)
sys.path.insert(0, os.path.join(SPECPATH, "backend"))

block_cipher = None

datas = [
    ("frontend/dist", "frontend/dist"),
    ("backend/edastudio/assets", "edastudio/assets"),
    ("LICENSE.txt", "edastudio/assets"),
    ("NOTICE.txt", "edastudio/assets"),
]
binaries = []
app_modules = collect_submodules("edastudio")
for _required in ("edastudio.desktop", "edastudio.server", "edastudio.modules.pca", "edastudio.modules.report"):
    assert _required in app_modules, f"{_required} could not be collected (syntax error?) - build aborted"
hiddenimports = app_modules + collect_submodules("uvicorn") + [
    "sklearn.cluster", "sklearn.manifold", "sklearn.cross_decomposition", "sklearn.neighbors", "scipy.cluster.hierarchy",
    "openpyxl", "multipart", "python_multipart", "orjson",
    # browser launcher: tray icon (pystray + Pillow) and the Windows file dialogs (tkinter)
    "pystray._win32", "PIL.Image", "PIL.IcoImagePlugin", "tkinter", "tkinter.filedialog",
]
# pre-trained models: TabICLv2 (only its inference part) and Chronos-2; transformers checks its dependencies' metadata
hiddenimports += collect_submodules("chronos") + collect_submodules(
    "tabicl", filter=lambda n: n == "tabicl" or n.startswith(("tabicl._model", "tabicl._sklearn", "tabicl._torch")))
for _dist in ("transformers", "tokenizers", "huggingface_hub", "safetensors", "accelerate", "tqdm", "regex", "packaging", "filelock",
              "pyyaml", "numpy", "torch", "tabicl", "chronos-forecasting", "einops", "psutil"):
    try:
        datas += copy_metadata(_dist)
    except Exception:
        pass
for pkg in ("openTSNE",):
    try:
        d, b, h = collect_all(pkg)
        datas += d
        binaries += b
        hiddenimports += h
    except Exception:
        pass

a = Analysis(
    ["run_eda.py"],
    pathex=["backend"],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    runtime_hooks=[],
    excludes=["matplotlib", "IPython", "torchvision", "torchaudio", "tensorboard", "pytest", "PyQt5", "PyQt6", "PySide6"],
    noarchive=True,  # plain .pyc files import faster than the compressed archive
)


def _runtime_only(entries):
    """Drop library test suites/test data and link-time files: smaller package, shorter paths."""
    keep = []
    for entry in entries:
        dest = entry[0].replace("\\", "/").lower()
        if "tests" in dest.split("/")[:-1]:
            continue
        if dest.endswith((".lib", ".pyi", ".h", ".a")):
            continue
        keep.append(entry)
    return keep


a.datas = _runtime_only(a.datas)
a.binaries = _runtime_only(a.binaries)
pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="EDA Studio",
    debug=False,
    strip=False,
    upx=False,
    console=False,
    icon="frontend/dist/icon.ico",  # the icon of the theme the UI was built with (frontend/src/theme/<theme>/public)
    version=None,
)
coll = COLLECT(exe, a.binaries, a.zipfiles, a.datas, strip=False, upx=False, name="EDA Studio")
