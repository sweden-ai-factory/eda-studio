# EDA Studio

Explore and model tabular data without programming. Load a CSV or Excel table, check the suggested column roles, pick the methods you need, and EDA Studio builds the analysis for you. EDA Studio offers data cleaning, typical univariate analysis methods and visualisations, descriptive statistics, multivariate analysis, clustering, predictive modelling, and even foundation models for tabular and time series data.

EDA Studio runs on your own Windows computer and opens in your web browser. Nothing is uploaded: the analysis engine runs locally and the browser only shows it.

![The PCA page of EDA Studio](docs/screenshots/pca.png)

## Run it

1. Download `EDA-Studio-<version>-Windows-x64.zip` from the [latest release](https://github.com/sweden-ai-factory/eda-studio/releases/latest).
2. Extract it to a permanent folder and start `EDA Studio.exe`. No Python or other software is needed.
3. The app opens in your default browser. Its icon in the notification area opens another tab or quits; it also stops a couple of minutes after you close its last tab.

`READ ME FIRST.txt` in the zip covers shortcuts, updates and what to do if Windows warns about an unsigned program. Not sure where to start? Click **Try the demo dataset** on the start page. The release package carries Sweden AI Factory and RISE branding; to change the app or build an unbranded copy, see [Build from source](#build-from-source).

## Features

- **Data setup:** import with automatic detection of delimiters, decimals and dates; column roles; transforms, scaling and missing values; row filters, outlier rules and data-health checks. A project can hold several datasets.
- **Exploration:** statistics, distributions, time series, correlation, scatter and pair plots, categories and missing values.
- **Multivariate analysis:** PCA with lasso groups and contributions, clustering (k-means, DBSCAN, HDBSCAN), t-SNE and PLS regression.
- **Prediction:** predict a target with the pre-trained TabICLv2, a neural network (TabM) or gradient boosting, compared with PLS on the same folds.
- **Time series:** forecasts and soft sensors with the pre-trained Chronos-2 or TimeXer, scored against simple baselines.
- **Reporting:** a detailed analysis report to hand to an LLM, and PNG or SVG export of every chart.

| | |
|---|---|
| ![Overview](docs/screenshots/overview.png) | ![Dataset setup](docs/screenshots/setup.png) |

## Pre-trained models

The weights of the pre-trained models are not part of the package. Each model is downloaded once from Hugging Face the first time you use it, at a fixed revision, into `%APPDATA%\EDA Studio\models`; after that it works offline.

| Model | Used for | Download |
|---|---|---|
| TabICLv2 ([soda-inria/tabicl](https://github.com/soda-inria/tabicl), BSD 3-Clause) | Predict a target | 110 MB (classification), 114 MB (regression) |
| Chronos-2-small ([amazon-science/chronos-forecasting](https://github.com/amazon-science/chronos-forecasting), Apache 2.0) | Time series, Quick | 112 MB |
| Chronos-2 (same source) | Time series, Thorough | 478 MB |

## Build from source

You need Windows, Python 3.12 or newer and Node.js 20 or newer.

```
powershell -ExecutionPolicy Bypass -File build.ps1
```

This creates the Python environment (`.venv`, with the CPU build of PyTorch), builds the user interface with the open theme and packages the app with PyInstaller into `dist\EDA Studio\EDA Studio.exe`. The open theme in `frontend/src/theme/open/` uses system fonts, a neutral palette and the EDA Studio mark; it contains no RISE material.

Step by step, or to develop:

* **Run from source:** `.venv\Scripts\python run_eda.py` (engine, browser tab and tray icon) or `--serve` (API and UI on http://127.0.0.1:8765, without access key or native dialogs).
* **UI development:** run `python run_eda.py --serve` and `npm run dev` in `frontend/` (Vite proxies `/api`).
* **User interface only:** `npm run build` in `frontend/` writes `frontend/dist/`.
* **Tests:** `.venv\Scripts\python -m pytest backend/tests`. The tests of the pre-trained models run only when their weights are available (`EDA_TEST_MODEL_DIR`).
* **Release package:**
  1. `.venv\Scripts\pyinstaller eda_studio.spec --noconfirm --clean --distpath package_build/dist --workpath package_build/work`. Always use `--clean`, otherwise a changed icon is not embedded.
  2. `.venv\Scripts\python tools\make_release.py` writes `release\EDA-Studio-<version>-Windows-x64.zip` and `release\SHA256SUMS.txt`.
* **Licences of the bundled components:** `.venv\Scripts\python tools\third_party_notices.py` regenerates `THIRD-PARTY-NOTICES.txt` and the list in the app's About dialog.
* **App icon:** `.venv\Scripts\python tools\make_icon.py --theme <name> --color <hex>` draws `icon.ico` and `favicon.png` into the theme.

The zip in the releases is the branded version. It uses the RISE design system, which is not part of this repository, so only people who have that design system can build it.

**Themes.** The look comes from a folder in `frontend/src/theme/`: `theme.css` (the design tokens), `fonts.css`, `Brand.tsx` (the identity mark) and `public/` (`icon.ico`, `favicon.png`). Every component only uses the tokens. `THEME=<folder>` selects another theme for the build (default: `open`).

Logs are written to `%APPDATA%\EDA Studio\eda_studio.log`.

## Repository layout

```
run_eda.py                  entry point (browser launcher with tray icon, or --serve for development)
backend/edastudio/
  server.py                 FastAPI app: mounts every module under /api/<id>, serves the UI, access guard
  desktop.py                launcher: start-up page, default browser, tray icon, single instance, stops after the last tab
  native.py                 Windows open/save dialogs, file writes and Explorer for the browser UI (launcher only)
  core/
    session.py              the dataset + column config (kind/role/one-hot/transform), filters, groups
    prep.py                 builds the analysis matrix (transforms, one-hot, missing values, scaling,
                            passive targets); cached per config version and shared by all models
    io.py / infer.py        robust import, type inference, role suggestions
    mv.py                   PCA with Q2/T2/DModX, generic "Embedding" (lasso, colour, contributions)
    foundation.py           download and cache of the pre-trained models (TabICLv2, Chronos-2)
    colorby.py, stats.py, sampling.py, project.py, registry.py, report.py, ...
  modules/                  one file per analysis module (auto-discovered)
backend/tests/              API tests
frontend/src/
  theme/open/               the open theme (tokens, fonts, mark, icons)
  styles/                   base, components and layout (use the theme tokens only)
  modules/registry.tsx      page registry (sidebar, routing, method chooser)
  lib/build.ts              what "Build analysis" runs for each method
  modules/<area>/...        pages; components/ holds the UI kit and the Plot wrapper
packaging/                  READ ME FIRST and the shortcut script shipped with the package
tools/                      release zip, third-party notices, app icon
docs/screenshots/           the pictures in this README
```

### Adding a module

1. **Backend:** create `backend/edastudio/modules/mymethod.py`:

   ```python
   from fastapi import APIRouter
   from ..core.prep import model_matrix
   from ..core.registry import ModuleSpec
   from ..core.session import current

   router = APIRouter()

   @router.post("/run")
   def run(req: dict):
       mv = model_matrix(current())          # scaled X, variable roles, rows, passive targets
       ...
       return {...}

   MODULE = ModuleSpec(id="mymethod", title="My method", router=router, order=70)
   ```

   It is served at `/api/mymethod/run` automatically. To get lasso selection, colour-by and contributions for an observation map, call `store_embedding(...)` from `core/mv.py`.
2. **Frontend:** add a page component under `frontend/src/modules/` and one `PageDef` entry in `modules/registry.tsx` (title, icon, hint). It then appears in the sidebar and the method chooser.
3. **Optional:** add a `BuildTask` in `lib/build.ts` so "Build analysis" runs it automatically.

## Credits

EDA Studio was created by Benedikt Neyses (Sweden AI Factory), with help from Claude (Anthropic).

The pre-trained models are TabICLv2 by Soda/Inria ([soda-inria/tabicl](https://github.com/soda-inria/tabicl), BSD 3-Clause) and Chronos-2 by Amazon ([amazon-science/chronos-forecasting](https://github.com/amazon-science/chronos-forecasting), Apache 2.0). Their weights are downloaded on first use and are not part of this repository or the package.

If you publish results obtained with EDA Studio, please cite it, for example: *"Data analysis was performed with EDA Studio (Benedikt Neyses, Sweden AI Factory; https://github.com/sweden-ai-factory/eda-studio)."*

## Licence

The code in this repository is released under the [Apache License 2.0](LICENSE.txt). See [`NOTICE.txt`](NOTICE.txt) for the parts that are not covered by it: the Sweden AI Factory and RISE logos, the RISE design system that is built into the branded release package, the bundled open-source components (listed with their licences in [`THIRD-PARTY-NOTICES.txt`](THIRD-PARTY-NOTICES.txt)), the pre-trained model weights, and the names of products and companies, which belong to their owners. The open theme in `frontend/src/theme/open/` is part of this repository and released under the Apache License 2.0; the default build contains no RISE material.
