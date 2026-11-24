# EDA Studio

Explore and model tabular data without programming: statistics, plots, PCA, clustering, PLS, pre-trained AI models for prediction and forecasting, and a report you can hand to an LLM.

EDA Studio runs on your own Windows computer and opens in your web browser. Nothing is uploaded: the analysis engine runs locally and the browser only shows it. Start a project from any CSV or Excel table (observations as rows, variables as columns), check the suggested column roles, pick the methods you need, and EDA Studio builds the analysis for you.

![The PCA page of EDA Studio](docs/screenshots/pca.png)

## Download

To use the app, download `EDA Studio <version> (Windows 64-bit).zip` from the [latest release](https://github.com/sweden-ai-factory/eda-studio/releases/latest), extract it and start `EDA Studio.exe` (the included `READ ME FIRST.txt` explains the details). No Python or other software is needed. The release package carries Sweden AI Factory and RISE branding.

The repository holds the source. To change the app or build an unbranded copy, see [Build from source](#build-from-source).

**How it runs.** `EDA Studio.exe` starts the analysis engine on `127.0.0.1` and opens the app in the default browser. An icon in the notification area opens more tabs or quits; the engine also stops about two minutes after the last tab is closed. Open and Save use the normal Windows dialogs. Only the browser tab the app opened itself can use the engine (a one-time key is exchanged for a same-site cookie), so other web pages cannot reach your data.

| | |
|---|---|
| ![Overview](docs/screenshots/overview.png) | ![Dataset setup](docs/screenshots/setup.png) |

## Using it

| Step | What happens |
|---|---|
| **New project** | Choose a CSV, TSV, TXT or Excel file (or drag it onto the page). The delimiter, decimal comma, encoding, header and dates are detected automatically, and you can adjust them in the import preview. |
| **Roles** | Every column gets a suggested role: **Feature** (model input), **Target** (Y), **ID** (labels), **Group** (colour/stratify), **Time**, **Excluded**. Categorical columns can be one-hot encoded to become model inputs. |
| **Methods** | Choose a preset or individual views/models. Only the chosen ones appear in the sidebar. You can change them later with the **Methods** button. |
| **Build** | PCA, clustering, t-SNE and PLS are fitted with sensible defaults, and you land on the **Overview** dashboard. |

### Projects and datasets

A project holds one or more **datasets** (sub-projects). Each dataset keeps its own roles, pre-processing, outlier rules, groups, chosen methods, page settings and analyses.
* **Opening a project** shows its start screen: one card per dataset with its size, features, targets, groups and exclusions. Pick one to work on. Cards can be renamed (double-click or the pencil), duplicated (same data and settings, e.g. to compare pre-processing variants) or removed.
* **Adding data:** use *Add dataset* on the start screen or in the sidebar, or drag a file onto the window. The import dialog asks for the dataset name and whether to add it to the open project or start a new one. New datasets go through the same guided setup: roles → methods → build.
* **Switching:** use the sidebar list or the dataset chip in the top bar. Switching is instant and restores the page, settings and results of that dataset.
* **Saving:** `.edaproj` files store all datasets. Projects from earlier versions (one dataset) still open.

### Modules

* **Dataset setup**: roles, types, one-hot encoding, transforms (log, √, 1/x…), scaling (unit variance, Pareto, centre), missing-value handling, row filters ("Keep / Remove rows where …", with the rows each filter removes and how many of them only because the value is missing) and automatic data-health checks. Row filters and manual exclusions define the observations of every analysis: plots, statistics, outlier-rule limits, data health, models, the LLM report and the processed-data export.
* **Outliers:** per variable, choose a rule (*robust z*: distance from the median in robust SDs; *IQR fences*; *percentiles*; or a physically *valid range*) and an action (*remove* the value, which then counts as missing, or *clip* it to the limit), with a live preview. **Scan** checks all variables at once and sorts them into real outliers, cases to check, and *multi-modal* variables (e.g. on/off states), which are never suggested for removal. Whole observations can be excluded from every analysis: PCA T²/DModX outliers or a lasso group, with **Undo** and **Restore**. Original data is never changed; rules and exclusions are saved in the project.
* **Univariate & bivariate EDA**:
  * Statistics table.
  * Histogram with KDE, violin, box, ECDF and Q-Q plots, all stratifiable by any group or ID, with Kruskal–Wallis/ANOVA tests.
  * Time series with rolling mean/median/min/max/std and a ±1σ band, including per-group trajectories.
  * Clustered correlation heat map (Pearson, Spearman or Kendall).
  * Scatter with linear/LOWESS fits and a density mode.
  * Pair plot, categorical frequencies (χ²) and a missing-value map.
* **PCA**:
  * Score and loading plots. Targets are passive by default and shown as diamonds in their own colour; a toggle includes them in the fit.
  * Biplot, R²X plus cross-validated Q² and a scree plot.
  * Hotelling T² / DModX influence plot, and per-variable loadings and R².
  * **Lasso or box select observations into groups**, then see which variables make a group different (score contribution, scaled difference, or Cohen's d with p-values).
* **Clustering:** k-means (elbow and silhouette scan), DBSCAN (k-distance ε helper) and HDBSCAN. Clustering runs either on the first *n* PCA scores or on all preprocessed variables (the same centring and scaling as PCA). Results, including k-means centroids, are always shown in the PCA score plot and saved as columns, so every plot can colour or stratify by them.
* **t-SNE** (openTSNE, FFT-accelerated) on PCA scores or scaled variables.
* **PLS regression** (and PLS-DA for categorical targets):
  * Components chosen by cross-validation.
  * R²/Q² and RMSECV.
  * Observed vs predicted, coefficients, VIP, scores and the w*c weights plot.
* **Predict a target** (*Prediction → Predict a target*): predict a target from the same row, as a number (regression) or a category (classification). Numeric targets can also be treated as categories.
  * **Models:**
    * Pre-trained AI: TabICLv2 ([soda-inria/tabicl](https://github.com/soda-inria/tabicl), BSD-3). It needs no training: it reads example rows of the data (in-context learning) and predicts, and is usually the most accurate choice up to tens of thousands of rows.
      * The number of example rows per fold follows the preset and the free memory (Quick: up to 3,000 rows with 4 views, Thorough: up to 10,000 with 8).
      * On large data, a random sample of the held-out rows is scored.
      * Measured on a laptop-class CPU: about 1.4 GB of RAM at 3,000 example rows, and 1–4 minutes per Quick run.
    * TabM ([Gorishniy et al., ICLR 2025](https://arxiv.org/abs/2410.24210)): an MLP trained as a parameter-efficient ensemble of 16–32 members (TabM-mini).
    * Histogram gradient boosting as a strong tree-based benchmark; it is recommended above 50,000 rows.
  * **Validation:** cross-validation on contiguous time blocks when the data has a time axis, so neighbouring rows don't inflate the scores. PLS is fitted on the same folds for a fair comparison.
  * **Outputs:**
    * Observed vs predicted, over time.
    * A confusion matrix for classes.
    * Permutation importance.
    * Response curves (partial dependence), showing how each important variable moves the prediction.
    * Live training curves.
  * **Presets:** *Quick* takes about 1 minute; *Thorough* takes several minutes.
* **Time-series forecast** (*Prediction → Time-series forecast*): a target with exogenous sensors, with two models:
  * **Pre-trained Chronos-2** ([amazon-science/chronos-forecasting](https://github.com/amazon-science/chronos-forecasting), Apache-2.0). It needs no training and returns 80% prediction intervals.
    * *Quick* uses Chronos-2-small (28 M parameters, 112 MB); *Thorough* uses Chronos-2 (120 M parameters, 478 MB).
    * The sensors enter as covariates: past-only for a forecast, and known at the same time for the soft sensor. At most the 20–30 sensors most correlated with the target are used.
    * Gaps in the target are handled natively.
  * **TimeXer** ([Wang et al., NeurIPS 2024](https://github.com/thuml/TimeXer)): a small Transformer (about 0.1 M parameters) trained on the data.
  * **Modes:**
    * *Forecast*: the next H steps of the target, from its own history plus the sensors.
    * *Soft sensor* with TimeXer: the target now, from the sensors' recent history only. It also fills periods without target measurements.
    * *Soft sensor* with Chronos-2: the target over the steps after its last measured value (e.g. between lab samples), from its history and the sensors measured at the same time.
  * **Evaluation:**
    * Chronological split: 70% training, 15% validation, 15% unseen test.
    * Baselines are always shown alongside: persistence, same time yesterday, and a ridge model on the same windows.
    * Windows never cross gaps in the time axis.
    * Outputs: error by horizon, a forecast beyond the data, and which sensors the model relies on (permutation importance and cross-attention).
* **Pre-trained model weights** are not part of the installation. Each model is downloaded once on first use from Hugging Face, at a pinned revision, into `%APPDATA%\EDA Studio\models`, with progress and Cancel; from then on it works offline. Sizes: TabICLv2 110 / 114 MB (classification / regression), Chronos-2-small 112 MB, Chronos-2 478 MB.
* **Background training:** training runs in the background with progress and Cancel, so you can keep working. Trained models are saved in the project file and described in the LLM report.
* **LLM analysis report** (*Report* button in the top bar or on the Overview): a detailed Markdown export of all methods and results, written for ChatGPT, Claude or Copilot to turn into a written report. It covers:
  * Pre-processing, including outlier rules and excluded rows.
  * Data quality: missing values, outage periods, constants and duplicates.
  * Statistics and distribution shapes for every variable, and group differences.
  * Correlated blocks and feature–target links.
  * Trends, level shifts, daily and weekly cycles, and lead–lag.
  * PCA interpretation and multivariate outliers with the variables that drive them.
  * Cluster profiles and PLS models (VIP, coefficients).
  * TabICLv2, neural network, boosting, Chronos-2 and TimeXer models versus their baselines.
  * Interpretation caveats.

  Choose the sections and the detail level (standard or detailed), optionally append all numbers as JSON, then copy the report or save it as `.md`. Everything is computed locally. The export contains statistics and variable names, not the raw data table. New modules add their own section with the `@report_section` decorator (`core/report.py`).

Every scatter-type plot has **Colour by** for any identifier, group, variable, target, cluster or lasso group. **Right-click any chart** to save it as PNG (2× resolution, for slides and Word) or SVG (vector, for publications and editing), or copy it to the clipboard. By default exports use a white background with document-friendly colours, whatever the app theme; untick “White background” to keep the on-screen look. Projects (`.edaproj`) store the data, roles, groups, chosen methods and UI settings. Large data works too: plots are aggregated on the server and use WebGL, time series are down-sampled to keep spikes, and lasso selections apply to all rows, not just the displayed sample.

Every scatter-type plot has **Colour by** for any identifier, group, variable, target, cluster or lasso group. **Right-click any chart** to save it as PNG (2x resolution, for slides and Word) or SVG (vector, for publications and editing), or copy it to the clipboard. Projects (`.edaproj`) store the data, roles, groups, chosen methods and UI settings. Large data works too: plots are aggregated on the server and use WebGL, time series are down-sampled to keep spikes, and lasso selections apply to all rows, not just the displayed sample.

Shortcuts: `Ctrl+O` new/open, `Ctrl+S` save project, `Ctrl+1...9` jump between pages, `?` for help.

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
  2. `.venv\Scripts\python tools\make_release.py` writes `release\EDA Studio <version> (Windows 64-bit).zip` and `release\SHA256SUMS.txt`.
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
