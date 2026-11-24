"""End-to-end API tests on awkward, real-world style data files."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from edastudio.core.session import STORE
from edastudio.server import create_app


@pytest.fixture(scope="module")
def client():
    return TestClient(create_app())


def load(client, path, **opts):
    info = client.post("/api/dataset/sniff", json={"path": str(path)}).json()
    options = {**info["options"], **opts}
    r = client.post("/api/dataset/load", json={"path": str(path), "options": options})
    assert r.status_code == 200, r.text
    return info, r.json()


def cols(summary):
    return {c["name"]: c for c in summary["columns"]}


def set_roles(client, summary, **roles):
    cfg = {c["name"]: dict(c["config"]) for c in summary["columns"]}
    for name, role in roles.items():
        cfg[name]["role"] = role
    r = client.put("/api/dataset/config", json={"config": {**summary["config"], "columns": cfg}})
    assert r.status_code == 200, r.text
    return r.json()


# ----------------------------------------------------------------------------- import
def test_german_csv(client, tmp_path):
    p = tmp_path / "werte.csv"
    rows = ["Datum;Probe;Temperatur;Druck;Qualität;Kommentar"]
    rng = np.random.default_rng(1)
    for i in range(300):
        rows.append(f"{(i % 28) + 1:02d}.03.2026;P{i:04d};{20 + rng.normal():.3f}".replace(".", ",", 0) + f";{1 + rng.random():.4f};{'gut' if i % 3 else 'schlecht'};Bemerkung {i % 7}")
    text = "\n".join(r.replace(".", ",") if False else r for r in rows)
    # decimal comma for the numeric fields
    fixed = [rows[0]]
    for r in rows[1:]:
        parts = r.split(";")
        parts[2] = parts[2].replace(".", ",")
        parts[3] = parts[3].replace(".", ",")
        fixed.append(";".join(parts))
    p.write_bytes("\n".join(fixed).encode("cp1252"))
    info, s = load(client, p)
    assert info["options"]["sep"] == ";"
    assert info["options"]["decimal"] == ","
    c = cols(s)
    assert c["Temperatur"]["config"]["kind"] == "numeric"
    assert c["Druck"]["config"]["kind"] == "numeric"
    assert c["Datum"]["config"]["kind"] == "datetime"
    assert c["Datum"]["config"]["role"] == "time"
    assert c["Qualität"]["config"]["role"] == "group"
    assert c["Probe"]["config"]["role"] == "id"
    assert abs(c["Temperatur"]["mean"] - 20) < 1


def test_messy_csv(client, tmp_path):
    p = tmp_path / "messy.csv"
    p.write_text(
        "a,a,,const,b,txt\n" + "\n".join(f"{i},{i * 2},,5,{'' if i % 10 == 0 else i * 0.5},{'x' if i % 2 else 'y'}" for i in range(50)) + "\n,,,,,\n",
        encoding="utf-8",
    )
    _, s = load(client, p)
    names = [c["name"] for c in s["columns"]]
    assert names[0] == "a" and names[1] != "a"  # duplicate names made unique
    assert "Column 3" not in names  # empty column dropped
    c = cols(s)
    assert c["const"]["config"]["role"] == "excluded"
    assert s["n_rows"] == 50  # empty trailing row dropped
    r = client.post("/api/pca/run", json={})
    assert r.status_code == 200, r.text


def test_excel(client, tmp_path):
    p = tmp_path / "book.xlsx"
    df = pd.DataFrame({"x": np.arange(40.0), "y": np.arange(40.0) ** 0.5, "g": ["a", "b"] * 20})
    with pd.ExcelWriter(p) as w:
        pd.DataFrame({"z": [1]}).to_excel(w, sheet_name="notes", index=False)
        df.to_excel(w, sheet_name="data", index=False)
    info = client.post("/api/dataset/sniff", json={"path": str(p)}).json()
    assert info["sheets"] == ["notes", "data"]
    r = client.post("/api/dataset/load", json={"path": str(p), "options": {**info["options"], "sheet": "data"}})
    assert r.status_code == 200
    assert r.json()["n_rows"] == 40


def test_not_a_csv(client, tmp_path):
    p = tmp_path / "bin.csv"
    p.write_bytes(b"\x00\x01\x02" * 100)
    r = client.post("/api/dataset/sniff", json={"path": str(p)})
    assert r.status_code == 400 and "error" in r.json()


# ----------------------------------------------------------------------------- friendly errors
def test_single_numeric_column_errors_are_friendly(client, tmp_path):
    p = tmp_path / "one.csv"
    p.write_text("id,v,g\n" + "\n".join(f"{i},{i * 1.5},{'ab'[i % 2]}" for i in range(30)), encoding="utf-8")
    _, s = load(client, p)
    r = client.post("/api/pca/run", json={})
    assert r.status_code == 400
    body = r.json()
    assert "variables" in body["error"] and body["hint"]
    r = client.post("/api/pls/run", json={})
    assert r.status_code == 400 and "target" in r.json()["error"].lower()


def test_all_categorical_with_onehot(client, tmp_path):
    p = tmp_path / "cats.csv"
    rng = np.random.default_rng(3)
    p.write_text("c1,c2,c3\n" + "\n".join(f"{rng.choice(['a', 'b', 'c'])},{rng.choice(['x', 'y'])},{rng.choice(['p', 'q', 'r', 's'])}" for _ in range(200)), encoding="utf-8")
    _, s = load(client, p)
    assert client.post("/api/pca/run", json={}).status_code == 400
    cfg = {c["name"]: {**c["config"], "onehot": True, "role": "feature"} for c in s["columns"]}
    s = client.put("/api/dataset/config", json={"config": {**s["config"], "columns": cfg}}).json()
    assert s["matrix"]["n_onehot"] == 9
    r = client.post("/api/pca/run", json={})
    assert r.status_code == 200
    roles = {v["role"] for v in r.json()["variables"]}
    assert roles == {"onehot"}


def test_filters_to_empty(client):
    s = client.post("/api/dataset/demo").json()
    cfg = {c["name"]: c["config"] for c in s["columns"]}
    s2 = client.put("/api/dataset/config", json={"config": {**s["config"], "columns": cfg, "filters": [{"column": "Temperature", "op": ">", "value": 1e9, "enabled": True}]}}).json()
    assert s2["n_active_rows"] == 0
    assert s2["matrix"]["ok"] is False
    r = client.post("/api/pca/run", json={})
    assert r.status_code == 400 and "filtered" in r.json()["error"]
    # univariate endpoints must not crash either
    r = client.post("/api/univariate/histogram", json={"column": "Temperature"})
    assert r.status_code == 400
    assert client.get("/api/univariate/stats").status_code == 200


# ----------------------------------------------------------------------------- analyses on the demo
def test_demo_all_endpoints(client):
    s = client.post("/api/dataset/demo").json()
    assert s["matrix"]["ok"]
    for path, body in [
        ("/api/univariate/histogram", {"column": "Titer", "by": "Reactor", "norm": "density"}),
        ("/api/univariate/distribution", {"column": "Titer", "by": "Batch"}),
        ("/api/univariate/ecdf", {"column": "pH"}),
        ("/api/univariate/timeseries", {"columns": ["OD600"], "x": "Hour", "by": "Batch", "window": 5, "band": True}),
        ("/api/univariate/correlation", {"method": "kendall"}),
        ("/api/univariate/scatter", {"x": "OD600", "y": "Titer", "color": "Titer", "mode": "density"}),
        ("/api/univariate/pairs", {"columns": ["OD600", "Titer"], "color": "Supplier"}),
        ("/api/univariate/categorical", {"column": "Supplier", "by": "Reactor", "norm": "percent"}),
    ]:
        r = client.post(path, json=body)
        assert r.status_code == 200, (path, r.text)
    assert client.get("/api/univariate/missing").status_code == 200
    pca = client.post("/api/pca/run", json={"n_comp": 4}).json()
    assert pca["summary"]["n_comp"] == 4
    passive = [v for v in pca["variables"] if v["passive"]]
    assert {v["name"] for v in passive} == {"Titer", "Purity"}
    # targets included in the fit
    cfg = {c["name"]: c["config"] for c in s["columns"]}
    client.put("/api/dataset/config", json={"config": {**s["config"], "include_targets": True, "columns": cfg}})
    pca2 = client.post("/api/pca/run", json={}).json()
    assert not any(v["passive"] for v in pca2["variables"])
    assert any(v["role"] == "target" for v in pca2["variables"])


def test_pls_da_categorical_target(client):
    s = client.post("/api/dataset/demo").json()
    s = set_roles(client, s, Titer="feature", Purity="feature", Reactor="target")
    r = client.post("/api/pls/run", json={})
    assert r.status_code == 200, r.text
    names = [y["name"] for y in r.json()["y_vars"]]
    assert names == ["Reactor=R1", "Reactor=R2", "Reactor=R3"]


def test_selection_contribution_and_color(client):
    client.post("/api/dataset/demo")
    client.post("/api/pca/run", json={})
    sel = client.post("/api/embed/select", json={"model": "pca", "axes": [0, 1], "range": {"x": [0, 10], "y": [-10, 10]}}).json()
    sid = sel["selection"]["id"]
    sel2 = client.post("/api/embed/select", json={"model": "pca", "axes": [0, 1], "range": {"x": [-10, 0], "y": [-10, 10]}}).json()
    r = client.post("/api/embed/contribution", json={"group": sid, "reference": sel2["selection"]["id"], "method": "effect"}).json()
    assert len(r["values"]) == len(r["names"]) and r["p"][0] is not None
    col = client.post("/api/embed/color", json={"model": "pca", "column": "Lasso groups"}).json()["color"]
    assert set(col["levels"]) >= {"Group 1", "Group 2"}
    # the PCA model must stay valid after creating groups (derived column does not invalidate models)
    assert client.post("/api/embed/color", json={"model": "pca", "column": "Reactor"}).status_code == 200
    # stale model after a config change -> 409 with a hint
    s = client.get("/api/dataset/summary").json()
    cfg = {c["name"]: c["config"] for c in s["columns"]}
    client.put("/api/dataset/config", json={"config": {**s["config"], "scaling": "pareto", "columns": cfg}})
    r = client.post("/api/embed/color", json={"model": "pca", "column": "Reactor"})
    assert r.status_code == 409


def test_project_roundtrip(client, tmp_path):
    s = client.post("/api/dataset/demo").json()
    client.post("/api/pca/run", json={})
    client.post("/api/embed/select", json={"model": "pca", "axes": [0, 1], "range": {"x": [0, 10], "y": [-10, 10]}})
    client.post("/api/cluster/kmeans", json={"k": 3, "scan": False})
    client.put("/api/dataset/workspace", json={"name": "Test"})
    path = tmp_path / "p.edaproj"
    r = client.post("/api/dataset/project/save", json={"path": str(path), "ui": {"enabled": ["setup", "pca"], "page": "pca"}})
    assert r.status_code == 200
    STORE.set(None)
    o = client.post("/api/dataset/project/open", json={"path": str(path)}).json()
    assert o["n_rows"] == s["n_rows"]
    assert o["workspace"]["name"] == "Test" and o["ui"]["enabled"] == ["setup", "pca"] and o["ui"]["page"] == "pca"
    assert len(o["selections"]) == 1
    c = cols(o)
    assert c["Timestamp"]["config"]["kind"] == "datetime"
    assert c["k-means cluster"]["derived"]
    assert c["Titer"]["config"]["role"] == "target"
    assert client.post("/api/pca/run", json={}).status_code == 200


# ----------------------------------------------------------------------------- scale
def test_large_dataset_performance(client, tmp_path):
    n, m = 200_000, 25
    rng = np.random.default_rng(0)
    lat = rng.normal(size=(n, 3))
    X = lat @ rng.normal(size=(3, m)) + rng.normal(scale=0.5, size=(n, m))
    df = pd.DataFrame(X, columns=[f"v{i}" for i in range(m)])
    df["group"] = rng.choice(["A", "B", "C", "D"], n)
    df["t"] = pd.date_range("2024-01-01", periods=n, freq="min")
    p = tmp_path / "big.csv"
    df.to_csv(p, index=False)
    t0 = time.time()
    load(client, p)
    t_load = time.time() - t0
    timings = {"load": t_load}
    for name, path, body in [
        ("stats", None, None),
        ("hist", "/api/univariate/histogram", {"column": "v1", "by": "group"}),
        ("violin", "/api/univariate/distribution", {"column": "v1", "by": "group"}),
        ("ts", "/api/univariate/timeseries", {"columns": ["v1", "v2"], "x": "t", "window": 60, "band": True}),
        ("corr", "/api/univariate/correlation", {"method": "spearman"}),
        ("scatter", "/api/univariate/scatter", {"x": "v1", "y": "v2", "color": "group"}),
        ("pca", "/api/pca/run", {}),
        ("kmeans", "/api/cluster/kmeans", {"k": 4}),
        ("dbscan", "/api/cluster/density", {"n_pcs": 3}),
    ]:
        t0 = time.time()
        r = client.get("/api/univariate/stats") if path is None else client.post(path, json=body)
        assert r.status_code == 200, (name, r.text[:300])
        timings[name] = time.time() - t0
    sel = client.post("/api/embed/select", json={"model": "pca", "axes": [0, 1], "polygon": {"x": [0, 5, 5, 0], "y": [-5, -5, 5, 5]}}).json()
    assert sel["selection"]["n"] > 10000  # lasso selects from all rows, not just the displayed sample
    print("\nTIMINGS", {k: round(v, 2) for k, v in timings.items()})
    assert timings["pca"] < 30 and timings["load"] < 30


def test_clustering_spaces(client):
    client.post("/api/dataset/demo")
    for space in ("pcs", "variables"):
        k = client.post("/api/cluster/kmeans", json={"space": space, "k": 3, "scan": True}).json()
        assert k["space"] == space and len(k["centers"]) == 3 and len(k["centers"][0]) == len(k["axes"])
        assert ("preprocessed variables" in k["space_desc"]) == (space == "variables")
        d = client.post("/api/cluster/density", json={"space": space, "method": "dbscan"})
        h = client.post("/api/cluster/density", json={"space": space, "method": "hdbscan"})
        assert d.status_code == 200 and h.status_code == 200, (d.text, h.text)
    # display coordinates are PCA scores in both cases
    pca = client.post("/api/pca/run", json={}).json()
    assert np.allclose(np.array(k["coords"])[:, :2], np.array(pca["scores"]["coords"])[:, :2], atol=1e-4)


def test_outlier_rules_and_exclusion(client, tmp_path):
    from edastudio.core.outliers import OutlierRule, apply, limits

    v = np.r_[np.random.default_rng(0).normal(10, 1, 1000), 60.0, -40.0, np.nan]
    lo, hi = limits(v, OutlierRule(method="mad", k=3.5))
    assert 5 < lo < 7 and 13 < hi < 15
    removed, n, _, _ = apply(v, OutlierRule(method="mad", k=3.5, action="remove"))
    assert n >= 2 and np.isnan(removed[1000]) and np.isnan(removed[1001])
    clipped, _, lo2, hi2 = apply(v, OutlierRule(method="mad", k=3.5, action="clip"))
    assert clipped[1000] == hi2 and clipped[1001] == lo2
    assert limits(v, OutlierRule(method="range", lo=0, hi=20)) == (0, 20)

    s = client.post("/api/dataset/demo").json()
    # preview + scan
    p = client.post("/api/dataset/outliers/preview", json={"column": "Foam_Level", "rule": {"method": "mad", "k": 3}}).json()
    assert p["n_flagged"] > 0 and len(p["counts"]) == 60 and p["extremes"]
    scan = client.get("/api/dataset/outliers/scan").json()
    assert any(v["name"] == "Foam_Level" for v in scan["variables"])
    # apply a rule -> PCA sees the cleaned values, raw data untouched
    cfg = {c["name"]: c["config"] for c in s["columns"]}
    cfg["Foam_Level"] = {**cfg["Foam_Level"], "outliers": {"method": "range", "lo": 0, "hi": 30, "action": "clip"}}
    s = client.put("/api/dataset/config", json={"config": {**s["config"], "columns": cfg}}).json()
    assert s["n_outlier_rules"] == 1
    st = client.post("/api/univariate/describe", json={"column": "Foam_Level"}).json()
    assert st["all"]["max"] <= 30
    rows = client.get("/api/dataset/rows?limit=5&sort=Foam_Level&desc=true").json()
    foam_idx = rows["columns"].index("Foam_Level")
    assert rows["rows"][0]["v"][foam_idx] > 30  # data table shows the recorded value
    # exclude PCA outliers, then a group, then restore
    client.post("/api/pca/run", json={})
    ex = client.post("/api/dataset/rows/exclude", json={"pca": "either", "alpha": 0.99}).json()
    assert ex["n_excluded"] > 0 and ex["n_active_rows"] == ex["n_rows"] - ex["n_excluded"]
    assert "excluded" in ex["message"]
    pca2 = client.post("/api/pca/run", json={}).json()
    assert pca2["summary"]["n_obs"] == ex["n_active_rows"]
    sel = client.post("/api/embed/select", json={"model": "pca", "axes": [0, 1], "range": {"x": [0, 100], "y": [-100, 100]}}).json()
    ex2 = client.post("/api/dataset/rows/exclude", json={"selection": sel["selection"]["id"]}).json()
    assert ex2["n_excluded"] > ex["n_excluded"]
    # project keeps rules and exclusions
    path = tmp_path / "o.edaproj"
    client.post("/api/dataset/project/save", json={"path": str(path)})
    o = client.post("/api/dataset/project/open", json={"path": str(path)}).json()
    assert o["n_excluded"] == ex2["n_excluded"] and o["n_outlier_rules"] == 1
    r = client.post("/api/dataset/rows/restore").json()
    assert r["n_excluded"] == 0 and r["n_active_rows"] == r["n_rows"]


def test_llm_report(client):
    client.post("/api/dataset/demo", json={})
    ids = [s["id"] for s in client.get("/api/report/sections").json()]
    assert {"overview", "quality", "univariate", "pca", "pls", "caveats"} <= set(ids)
    r = client.post("/api/report/build", json={"detail": "detailed", "include_json": True})
    assert r.status_code == 200
    d = r.json()
    md = d["markdown"]
    assert "could not be computed" not in md
    assert {"overview", "univariate", "pca", "clustering", "pls", "caveats"} <= set(d["sections"])
    assert "## Appendix: machine-readable results (JSON)" in md
    import json as _json
    appendix = md.split("```json", 1)[1].split("```", 1)[0]
    assert isinstance(_json.loads(appendix), dict)  # valid JSON (no NaN)
    # section selection and detail level
    small = client.post("/api/report/build", json={"detail": "standard", "sections": ["overview"], "include_json": False}).json()
    assert small["sections"] == ["overview", "caveats"]
    assert "```json" not in small["markdown"] and small["n_chars"] < d["n_chars"] / 3



def test_multiple_datasets(client, tmp_path):
    """Datasets of a project are independent; the X-EDA-Dataset header selects one; projects keep all of them."""
    a = client.post("/api/dataset/demo").json()
    b = client.post("/api/dataset/demo", json={"add": True}).json()
    ws = b["workspace"]
    assert [d["title"] for d in ws["datasets"]] == ["Fermentation demo", "Fermentation demo (2)"] and ws["active"] == b["id"]
    assert a["version"] != b["version"]  # versions are unique across datasets (frontend caches key on them)
    ha = {"X-EDA-Dataset": a["id"]}
    sa = client.get("/api/dataset/summary", headers=ha).json()
    cfg = {**sa["config"], "columns": {x["name"]: x["config"] for x in sa["columns"]}}
    cfg["columns"]["Temperature"]["role"] = "excluded"
    assert client.put("/api/dataset/config", json={"config": cfg}, headers=ha).status_code == 200
    assert cols(client.get("/api/dataset/summary", headers=ha).json())["Temperature"]["config"]["role"] == "excluded"
    assert cols(client.get("/api/dataset/summary").json())["Temperature"]["config"]["role"] == "feature"  # active = B, untouched
    n_a = client.post("/api/pca/run", json={}, headers=ha).json()["summary"]
    n_b = client.post("/api/pca/run", json={}).json()["summary"]
    assert n_a != n_b
    # duplicate inherits settings, names stay unique, rename clashes are refused
    d = client.post(f"/api/dataset/workspace/datasets/{a['id']}/duplicate", json={}).json()
    assert [x["title"] for x in d["datasets"]] == ["Fermentation demo", "Fermentation demo (copy)", "Fermentation demo (2)"]
    assert cols(client.get("/api/dataset/summary", headers={"X-EDA-Dataset": d["new_id"]}).json())["Temperature"]["config"]["role"] == "excluded"
    assert client.put(f"/api/dataset/workspace/datasets/{a['id']}", json={"title": "Fermentation demo (2)"}).status_code == 400
    assert client.put(f"/api/dataset/workspace/datasets/{a['id']}", json={"title": "Baseline"}).status_code == 200
    client.put("/api/dataset/ui", json={"ui": {"page": "pca", "enabled": ["pca"]}}, headers=ha)
    client.put("/api/dataset/workspace", json={"name": "Multi"})
    path = tmp_path / "multi.edaproj"
    assert client.post("/api/dataset/project/save", json={"path": str(path), "ui": {"page": "overview"}}).status_code == 200
    client.post("/api/dataset/close")
    o = client.post("/api/dataset/project/open", json={"path": str(path)}).json()
    assert o["workspace"]["name"] == "Multi" and o["id"] == b["id"]
    assert [x["title"] for x in o["workspace"]["datasets"]] == ["Baseline", "Fermentation demo (copy)", "Fermentation demo (2)"]
    act = client.post("/api/dataset/workspace/activate", json={"id": a["id"]}).json()
    assert act["title"] == "Baseline" and act["ui"]["page"] == "pca" and cols(act)["Temperature"]["config"]["role"] == "excluded"
    rm = client.delete(f"/api/dataset/workspace/datasets/{a['id']}").json()
    assert len(rm["datasets"]) == 2 and rm["active"] in {x["id"] for x in rm["datasets"]}
    assert client.get("/api/dataset/summary", headers=ha).status_code == 409


def test_open_format1_project(client, tmp_path):
    """Projects saved before multi-dataset support (one dataset at the zip root) still open."""
    import json
    import zipfile

    s = client.post("/api/dataset/demo").json()
    sess = STORE.get()
    from edastudio.core import project

    manifest = project._manifest(sess, {"enabled": ["pca"], "projectName": "Old project", "page": "pca"})
    manifest["format"] = 1
    path = tmp_path / "old.edaproj"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("manifest.json", json.dumps(manifest, default=str))
        z.writestr("data.csv", project._csv(sess))
    o = client.post("/api/dataset/project/open", json={"path": str(path)}).json()
    assert o["workspace"]["name"] == "Old project" and len(o["workspace"]["datasets"]) == 1
    assert o["n_rows"] == s["n_rows"] and o["ui"]["enabled"] == ["pca"]


def test_launcher_start_page_and_single_instance():
    """The launcher is not exercised by the API tests - its start-up page and instance check must work (the build needs it)."""
    import asyncio
    import importlib

    desktop = importlib.import_module("edastudio.desktop")
    assert callable(desktop.main)
    assert desktop._running_instance() is None  # nothing running in the test's app-data folder

    shell = desktop.Starting()
    sent = []

    async def send(msg):
        sent.append(msg)

    async def receive():
        return {"type": "http.request"}

    asyncio.run(shell({"type": "http", "path": "/?key=x"}, receive, send))
    assert sent[0]["status"] == 200 and b"Starting the analysis engine" in sent[1]["body"]
    sent.clear()
    asyncio.run(shell({"type": "http", "path": "/api/health"}, receive, send))
    assert sent[0]["status"] == 503  # the API answers only once the engine is loaded


def test_import_column_choice(client, tmp_path):
    """Emptiness is judged on the whole file (late-starting sensors are kept); a column selection is honoured."""
    n = 300
    df = pd.DataFrame({
        "t": pd.date_range("2026-01-01", periods=n, freq="5min").astype(str),
        "a": np.arange(n, dtype=float),
        "late": [np.nan] * 200 + list(np.arange(100, dtype=float)),  # empty in the first rows only
        "empty": [np.nan] * n,
        "b": np.random.default_rng(1).normal(size=n),
    })
    p = tmp_path / "late.csv"
    df.to_csv(p, index=False)
    opts = client.post("/api/dataset/sniff", json={"path": str(p)}).json()["options"]
    prev = client.post("/api/dataset/preview", json={"path": str(p), "options": opts}).json()
    assert "late" in prev["columns"] and not any("empty column" in x for x in prev["notes"])
    prof = {c["name"]: c for c in client.post("/api/dataset/profile", json={"path": str(p), "options": opts}).json()["columns"]}
    assert prof["empty"]["empty"] and not prof["late"]["empty"] and prof["late"]["first_row"] == 200
    s = client.post("/api/dataset/load", json={"path": str(p), "options": opts}).json()
    assert [c["name"] for c in s["columns"]] == ["t", "a", "late", "b"]
    s = client.post("/api/dataset/load", json={"path": str(p), "options": {**opts, "columns": ["t", "b", "late"]}}).json()
    assert [c["name"] for c in s["columns"]] == ["t", "late", "b"]  # file order kept
    assert client.post("/api/dataset/load", json={"path": str(p), "options": {**opts, "columns": []}}).status_code == 400



# ----------------------------------------------------------------------------- prediction models
def _wait_job(client, job_id, timeout=240):
    t0 = time.time()
    while time.time() - t0 < timeout:
        st = client.get(f"/api/jobs/{job_id}").json()
        if st["status"] not in ("queued", "running"):
            return st
        time.sleep(0.2)
    raise AssertionError("job did not finish")


@pytest.fixture
def tiny_presets(monkeypatch):
    """Tiny model settings so the tests run in seconds."""
    from dataclasses import replace

    from edastudio.modules import forecast, predict

    monkeypatch.setitem(predict.PRESETS, "quick", replace(predict.PRESETS["quick"], folds=3, max_fit_rows=1500, gbm_iter=60,
                                                          tabm=replace(predict.PRESETS["quick"].tabm, k=4, width=32, max_epochs=4, patience=2)))
    monkeypatch.setitem(forecast.PRESETS, "quick", replace(forecast.PRESETS["quick"], max_train=800, max_val=200, max_test=300,
                                                           cfg=replace(forecast.PRESETS["quick"].cfg, d_model=16, d_ff=32, n_heads=2, max_epochs=2, patience=1)))


def test_prediction_models(client, tiny_presets):
    client.post("/api/dataset/demo")
    info = client.get("/api/predict/info").json()
    assert {t["name"] for t in info["targets"]} == {"Titer", "Purity"} and info["torch"]
    for model in ("nn", "gbm"):
        job = client.post("/api/predict/train", json={"target": "Titer", "model": model}).json()["job"]
        st = _wait_job(client, job["id"])
        assert st["status"] == "done", st
        r = st["result"]
        assert r["task"] == "regression" and r["cv"]["desc"].startswith("Auto: 3 contiguous time blocks")
        assert r["metrics"]["model"]["r2"] > 0.5 and r["metrics"]["pls"]["r2"] > 0.5
        assert r["importance"][0]["value"] > 0 and len(r["pred"]["observed"]) == len(r["pred"]["predicted"])
    assert client.get("/api/predict/result", params={"model": "gbm", "target": "Titer"}).json()["result"]["model"] == "gbm"
    # classification on a categorical target
    s = client.get("/api/dataset/summary").json()
    cfg = {**s["config"], "columns": {x["name"]: x["config"] for x in s["columns"]}}
    cfg["columns"]["Reactor"]["role"] = "target"
    client.put("/api/dataset/config", json={"config": cfg})
    st = _wait_job(client, client.post("/api/predict/train", json={"target": "Reactor", "model": "nn"}).json()["job"]["id"])
    r = st["result"]
    assert st["status"] == "done" and r["task"] == "classification" and r["classes"] == ["R1", "R2", "R3"]
    assert np.array(r["metrics"]["model"]["confusion"]).sum() == r["n_obs"]
    # the report describes the trained models
    md = client.post("/api/report/build", json={"sections": ["models"], "include_json": False}).json()["markdown"]
    assert "Neural network (TabM)" in md and "PLS (same folds)" in md


def test_time_series_models(client, tiny_presets, tmp_path):
    n = 3000
    t = pd.date_range("2026-01-01", periods=n, freq="5min")
    rng = np.random.default_rng(0)
    hour = t.hour.to_numpy() + t.minute.to_numpy() / 60
    x1 = np.sin(2 * np.pi * hour / 24) + 0.1 * rng.normal(size=n)
    x2 = rng.normal(size=n).cumsum() * 0.05
    y = 2 * np.roll(x1, 3) + x2 + 0.1 * rng.normal(size=n)
    y[1200:1300] = np.nan  # an outage of the target
    p = tmp_path / "ts.csv"
    pd.DataFrame({"time": t.astype(str), "x1": x1, "x2": x2, "y": y}).to_csv(p, index=False)
    client.post("/api/dataset/load", json={"path": str(p)})
    s = client.get("/api/dataset/summary").json()
    cfg = {**s["config"], "columns": {x["name"]: x["config"] for x in s["columns"]}}
    cfg["columns"]["y"]["role"] = "target"
    cfg["columns"]["time"]["role"] = "time"
    client.put("/api/dataset/config", json={"config": cfg})
    info = client.get("/api/forecast/info").json()
    assert info["time_col"] == "time" and info["step"] == 300 and info["targets"] == ["y"]
    for mode in ("forecast", "softsensor"):
        st = _wait_job(client, client.post("/api/forecast/train", json={"target": "y", "mode": mode, "horizon": 6, "lookback": 48}).json()["job"]["id"])
        assert st["status"] == "done", st
        r = st["result"]
        assert r["lookback"] == 48 and r["horizon"] == (6 if mode == "forecast" else 1)
        assert r["periods"]["train"][1] < r["periods"]["test"][0]  # chronological split
        assert "linear" in r["metrics"] and r["metrics"]["model"]["rmse"] is not None
        if mode == "forecast":
            assert "persistence" in r["metrics"] and len(r["metrics"]["model"]["rmse_h"]) == 6 and len(r["ahead"]["y"]) == 6
        else:
            assert len(r["timeline"]["t"]) > 100
        assert {i["name"] for i in r["importance"]} >= {"x1", "x2"}
    md = client.post("/api/report/build", json={"sections": ["forecasting"], "include_json": False}).json()["markdown"]
    assert "Soft sensor" in md and "Persistence" in md
    # no time column -> a clear error
    client.post("/api/dataset/demo")
    s = client.get("/api/dataset/summary").json()
    cfg = {**s["config"], "columns": {x["name"]: x["config"] for x in s["columns"]}}
    cfg["columns"]["Timestamp"]["role"] = "excluded"
    client.put("/api/dataset/config", json={"config": cfg})
    assert client.post("/api/forecast/train", json={"target": "Titer"}).status_code == 400


def test_trained_models_saved_in_project(client, tiny_presets, tmp_path):
    client.post("/api/dataset/demo")
    st = _wait_job(client, client.post("/api/predict/train", json={"target": "Titer", "model": "gbm"}).json()["job"]["id"])
    assert st["status"] == "done"
    path = tmp_path / "models.edaproj"
    assert client.post("/api/dataset/project/save", json={"path": str(path)}).status_code == 200
    client.post("/api/dataset/close")
    o = client.post("/api/dataset/project/open", json={"path": str(path)}).json()
    r = client.get("/api/predict/result", params={"model": "gbm", "target": "Titer"}).json()["result"]
    assert r is not None and r["version"] == o["version"]  # restored and not marked as outdated
    md = client.post("/api/report/build", json={"sections": ["models"], "include_json": False}).json()["markdown"]
    assert "Gradient boosting" in md


def test_cv_schemes_keep_groups_together(client, tiny_presets):
    from edastudio.core.cv import make_plan

    client.post("/api/dataset/demo")
    s = STORE.get()
    rows = s.active_rows()
    batch = s.df["Batch"].astype(str).to_numpy()[rows]
    plan = make_plan(s, rows, 5, "group", "Batch")
    assert plan.scheme == "group" and len(plan.folds) == 5
    for tr, te in plan.folds:
        assert not set(batch[tr]) & set(batch[te])  # no batch in both parts -> no leakage
    assert make_plan(s, rows, 5, "auto").scheme == "time"  # the demo has a time axis
    info = client.get("/api/predict/info").json()["cv"]
    by_name = {g["name"]: g for g in info["groups"]}
    assert by_name["Batch"]["suggested"] and by_name["Batch"]["rows_per_group"] == 60
    assert "@time:day" in by_name and "Temperature" in by_name and "Titer" in by_name  # every column is offered, plus time periods
    assert all(g["kind"] == "time" for g in info["groups"][:1])  # time periods first, then likely grouping columns
    # any column works, including numeric codes and time periods
    for col in ("Reactor", "@time:week"):
        plan = make_plan(s, rows, 5, "group", col)
        vals = plan.groups
        for tr, te in plan.folds:
            assert not set(vals[tr]) & set(vals[te])
    r = _wait_job(client, client.post("/api/predict/train", json={"target": "Titer", "model": "gbm", "cv": "group", "cv_group": "Batch"}).json()["job"]["id"])["result"]
    assert r["cv"]["scheme"] == "group" and "grouped by Batch" in r["cv"]["desc"]
    pls = client.post("/api/pls/run", json={"cv": "group", "cv_group": "Batch"}).json()["summary"]
    assert pls["cv_scheme"] == "group"
    # without a time axis, Auto keeps the rows of an ID with repeated values together
    summ = client.get("/api/dataset/summary").json()
    cfg = {**summ["config"], "columns": {x["name"]: x["config"] for x in summ["columns"]}}
    cfg["columns"]["Timestamp"]["role"] = "excluded"
    client.put("/api/dataset/config", json={"config": cfg})
    assert make_plan(STORE.get(), STORE.get().active_rows(), 5, "auto").scheme == "group"
    assert client.post("/api/predict/train", json={"target": "Titer", "model": "gbm", "cv": "time"}).status_code == 200  # job starts...
    assert client.post("/api/pls/run", json={"cv": "time"}).status_code == 400  # ...but time blocks need a time axis


def test_numeric_time_axis(client, tiny_presets, tmp_path):
    from edastudio.core.timeaxis import numeric_time_unit

    assert numeric_time_unit("time_elapsed_s") == (1.0, "s") and numeric_time_unit("t_min")[0] == 60 and numeric_time_unit("sample_no") is None
    n = 2000
    rng = np.random.default_rng(3)
    x1 = np.sin(np.arange(n) / 20) + 0.1 * rng.normal(size=n)
    y = 2 * x1 + 0.1 * rng.normal(size=n)
    p = tmp_path / "elapsed.csv"
    pd.DataFrame({"time_elapsed_s": np.arange(n) * 300, "x1": x1, "x2": rng.normal(size=n), "y": y}).to_csv(p, index=False)
    client.post("/api/dataset/load", json={"path": str(p)})
    s = client.get("/api/dataset/summary").json()
    cfg = {**s["config"], "columns": {x["name"]: x["config"] for x in s["columns"]}}
    cfg["columns"]["time_elapsed_s"]["role"] = "time"
    cfg["columns"]["y"]["role"] = "target"
    client.put("/api/dataset/config", json={"config": cfg})
    info = client.get("/api/forecast/info").json()
    assert info["time_col"] == "time_elapsed_s" and info["time_kind"] == "numeric" and info["step_text"] == "5 min" and info["calendar_possible"] is False
    st = _wait_job(client, client.post("/api/forecast/train", json={"target": "y", "mode": "softsensor", "lookback": 32}).json()["job"]["id"])
    assert st["status"] == "done", st
    assert st["result"]["time_kind"] == "numeric" and st["result"]["time_scale"] == 1.0
    assert not any(e.startswith("time of day") for e in st["result"]["exo"])  # no clock -> no calendar inputs
    # a Time role on a column that is neither date nor number is explained
    cfg["columns"]["time_elapsed_s"]["role"] = "feature"
    client.put("/api/dataset/config", json={"config": cfg})
    assert client.get("/api/forecast/info").json()["time_col"] is None


def test_scatter_bubble_size(client):
    client.post("/api/dataset/demo")
    r = client.post("/api/univariate/scatter", json={"x": "OD600", "y": "Titer", "color": "Reactor", "size": "Glucose"}).json()
    sz = r["size"]
    assert sz["name"] == "Glucose" and len(sz["values"]) == len(r["points"]["x"])
    assert sz["p02"] < sz["p50"] < sz["p98"] and sz["min"] <= sz["p02"] and sz["max"] >= sz["p98"]
    assert "size" not in client.post("/api/univariate/scatter", json={"x": "OD600", "y": "Titer"}).json()
    assert client.post("/api/univariate/scatter", json={"x": "OD600", "y": "Titer", "size": "Reactor"}).status_code == 400


def test_prediction_with_missing_time_stamp(client, tiny_presets, tmp_path):
    """A row without a time stamp must not break training (it sorts last in the time view)."""
    n = 120
    rng = np.random.default_rng(5)
    t = pd.date_range("2026-01-01", periods=n, freq="h").astype(str).to_numpy(dtype=object)
    t[17] = None
    x = rng.normal(size=n)
    p = tmp_path / "gap.csv"
    pd.DataFrame({"produced_at": t, "x": x, "x2": rng.normal(size=n), "y": 2 * x + 0.1 * rng.normal(size=n)}).to_csv(p, index=False)
    client.post("/api/dataset/load", json={"path": str(p)})
    s = client.get("/api/dataset/summary").json()
    cfg = {**s["config"], "columns": {c["name"]: c["config"] for c in s["columns"]}}
    cfg["columns"]["y"]["role"] = "target"
    cfg["columns"]["produced_at"]["role"] = "time"
    client.put("/api/dataset/config", json={"config": cfg})
    st = _wait_job(client, client.post("/api/predict/train", json={"target": "y", "model": "gbm"}).json()["job"]["id"])
    assert st["status"] == "done", st
    ts = st["result"]["pred"]["t"]
    assert ts[-1] is None and all(a <= b for a, b in zip(ts[:-1], ts[1:-1]))


def test_time_series_small_irregular_data(client, tiny_presets, tmp_path):
    """Few rows produced at irregular times (many short stretches between gaps) must still train."""
    rng = np.random.default_rng(11)
    n = 150
    steps = rng.choice([45, 50, 55, 60, 600], size=n, p=[0.2, 0.25, 0.2, 0.2, 0.15])  # minutes; every ~7th step is a gap
    t = pd.Timestamp("2026-03-02 06:00") + pd.to_timedelta(np.cumsum(steps), unit="min")
    x = rng.normal(size=n)
    p = tmp_path / "parts.csv"
    pd.DataFrame({"produced_at": t.astype(str), "x": x, "x2": rng.normal(size=n), "y": 1.5 * x + 0.3 * rng.normal(size=n)}).to_csv(p, index=False)
    client.post("/api/dataset/load", json={"path": str(p)})
    s = client.get("/api/dataset/summary").json()
    cfg = {**s["config"], "columns": {c["name"]: c["config"] for c in s["columns"]}}
    cfg["columns"]["y"]["role"] = "target"
    cfg["columns"]["produced_at"]["role"] = "time"
    client.put("/api/dataset/config", json={"config": cfg})
    info = client.get("/api/forecast/info").json()
    assert info["auto_gaps"] == "sequence" and info["n_segments"] > 10
    for mode in ("softsensor", "forecast"):
        st = _wait_job(client, client.post("/api/forecast/train", json={"target": "y", "mode": mode, "horizon": 2}).json()["job"]["id"])
        assert st["status"] == "done", st
        r = st["result"]
        assert r["lookback"] <= 12 and any("treated as one ordered sequence" in nt for nt in r["notes"])
        assert any("scores are uncertain" in nt for nt in r["notes"])
    # splitting at the gaps explicitly leaves too few windows -> a clear message that names the remedy
    bad = _wait_job(client, client.post("/api/forecast/train", json={"target": "y", "mode": "softsensor", "gaps": "split", "lookback": 16}).json()["job"]["id"])
    assert bad["status"] == "error" and "one sequence" in (bad.get("hint") or "")


def test_about_and_license(client):
    a = client.get("/api/about").json()
    assert "Apache License" in a["license"] and "Version 2.0" in a["license"]
    assert a["author"] == "Benedikt Neyses" and "Benedikt Neyses" in a["copyright"] and "Benedikt Neyses" in a["citation"]
    assert "RISE" not in a["copyright"] + a["citation"]
    assert len(a["third_party"]) > 20 and any(c["name"] == "torch" for c in a["third_party"])
    client.post("/api/dataset/demo")
    md = client.post("/api/report/build", json={"sections": ["overview"], "include_json": False}).json()["markdown"]
    assert a["citation"] in md  # the LLM report asks for the acknowledgement


def test_row_filters_propagate(client, tmp_path):
    """Keep / remove filters, missing values, and that filters reach outlier limits, health, plots, models and export."""
    rng = np.random.default_rng(5)
    n = 2000
    running = (np.arange(n) // 100) % 5 == 4  # mostly idle, with stretches of 100 running rows (20 %)
    power = np.where(running, rng.normal(0.5, 0.02, n), rng.normal(0.01, 0.001, n))
    power[rng.choice(n, 200, replace=False)] = np.nan  # a sensor with gaps
    temp = np.where(running, rng.normal(80, 1, n), rng.normal(20, 1, n))
    spikes = np.flatnonzero(running)[::47][:8]
    temp[spikes] = 95.0  # outliers only relative to the running state
    df = pd.DataFrame({"t": pd.date_range("2026-01-01", periods=n, freq="min").astype(str), "power": power, "temp": temp,
                       "x": rng.normal(size=n), "x2": rng.normal(size=n)})
    p = tmp_path / "states.csv"
    df.to_csv(p, index=False)
    s = load(client, p)[1]
    base = {**s["config"], "columns": {c["name"]: c["config"] for c in s["columns"]}}

    def put(**kw):
        r = client.put("/api/dataset/config", json={"config": {**base, **kw}})
        assert r.status_code == 200, r.text
        return r.json()

    miss = np.isnan(power)
    # keep rows where power >= 0.1 (the running state): rows without a power value are dropped, and reported as such
    keep = put(filters=[{"column": "power", "op": ">=", "value": 0.1, "enabled": True}])
    assert keep["n_active_rows"] == int((running & ~miss).sum())
    eff = keep["filter_effects"][0]
    assert eff["n_removed"] == n - keep["n_active_rows"] and eff["n_missing"] == int(miss.sum())
    # the same condition as "remove rows where power < 0.1" keeps the rows without a value
    rem = put(filters=[{"column": "power", "op": "<", "value": 0.1, "enabled": True, "mode": "remove"}])
    assert rem["n_active_rows"] == int((running | miss).sum()) and rem["filter_effects"][0]["n_missing"] == 0

    # outlier limits are estimated on the analysed rows: over all rows (mostly idle, 20 degrees) the rule would
    # wipe out the whole running state; with only the running rows kept it removes just the 95 degree spikes
    rule = {"method": "mad", "k": 3.5, "action": "remove"}
    cols_rule = {**base["columns"], "temp": {**base["columns"]["temp"], "outliers": rule}}
    put(columns=cols_rule)
    assert client.post("/api/univariate/describe", json={"column": "temp"}).json()["all"]["max"] < 30
    flt = [{"column": "power", "op": ">=", "value": 0.1, "enabled": True}]
    s_run = put(columns=cols_rule, filters=flt)
    prev = client.post("/api/dataset/outliers/preview", json={"column": "temp", "rule": rule}).json()
    n_spikes = int(np.isin(spikes, np.flatnonzero(~miss)).sum())
    assert prev["n"] == s_run["n_active_rows"] and n_spikes <= prev["n_flagged"] <= n_spikes + 3
    d = client.post("/api/univariate/describe", json={"column": "temp"}).json()["all"]
    assert 75 < d["min"] and d["max"] < 90 and d["n"] == s_run["n_active_rows"] - prev["n_flagged"]
    # distribution and PCA use the kept rows only
    dist = client.post("/api/univariate/distribution", json={"column": "power"}).json()
    assert min(dist["groups"][0]["points"]) >= 0.1 and len(dist["groups"][0]["points"]) == s_run["n_active_rows"]
    pca = client.post("/api/pca/run", json={}).json()
    assert pca["summary"]["n_obs"] == s_run["n_active_rows"]
    # health judges the kept rows: temperature is no longer two-moded once only the running state is kept
    put(columns=base["columns"])
    assert any("multi-modal" in f["title"] and "temp" in f["detail"] for f in client.get("/api/dataset/health").json()["findings"])
    put(columns=base["columns"], filters=flt)
    assert not any("multi-modal" in f["title"] and "temp" in f["detail"] for f in client.get("/api/dataset/health").json()["findings"])
    # the time series is broken where rows were filtered out instead of drawing a line across them
    ts = client.post("/api/univariate/timeseries", json={"columns": ["temp"], "x": "t"}).json()
    ys = ts["series"][0]["raw"]["y"]
    assert ys.count(None) >= 3 and ys[0] is not None
    sm = client.post("/api/univariate/timeseries", json={"columns": ["temp"], "x": "t", "window": 5, "band": True}).json()["series"][0]
    assert sm["smooth"]["y"].count(None) >= 3 and len(sm["band"]["lo"]) == len(sm["band"]["x"])
    # export: kept rows, outlier rule applied
    put(columns=cols_rule, filters=flt)
    out = tmp_path / "processed.csv"
    e = client.post("/api/dataset/export", json={"path": str(out)}).json()
    back = pd.read_csv(out)
    assert e["rows"] == len(back) == s_run["n_active_rows"] and e["n_outlier_rules"] == 1
    assert back["temp"].max() < 90 and back["power"].min() >= 0.1
    md = client.post("/api/report/build", json={"sections": ["preprocessing"], "include_json": False}).json()["markdown"]
    assert "Keep rows where `power` >= 0.1" in md


# ----------------------------------------------------------------------------- pre-trained models (TabICLv2, Chronos-2)
def _need_models(*names):
    from edastudio.core import foundation

    if not all(foundation.is_ready(n) for n in names):
        pytest.skip("pre-trained model weights not available offline - set EDA_TEST_MODEL_DIR to a folder with them")


def test_pretrained_download_failure_is_explained(monkeypatch, tmp_path):
    import huggingface_hub

    from edastudio.core import foundation
    from edastudio.core.errors import UserError

    monkeypatch.setenv("EDA_MODEL_DIR", str(tmp_path))
    assert not foundation.is_ready("tabicl-reg") and foundation.status()["tabicl-reg"]["size_mb"] == 114

    def offline(*a, **k):
        raise OSError("no network")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", offline)
    with pytest.raises(UserError) as e:
        foundation.ensure("tabicl-reg")
    assert "download" in e.value.message and "offline" in (e.value.hint or "")


def _wait_job_done(client, job, timeout=600):
    t = time.time()
    while time.time() - t < timeout:
        st = client.get(f"/api/jobs/{job['id']}").json()
        if st["status"] in ("done", "error", "cancelled"):
            return st
        time.sleep(0.5)
    raise AssertionError("job did not finish")


def test_tabicl_regression_and_classification(client, tmp_path):
    _need_models("tabicl-reg", "tabicl-clf")
    rng = np.random.default_rng(3)
    n = 400
    X = rng.normal(size=(n, 5))
    y = 2 * X[:, 0] + X[:, 1] ** 2 + 0.1 * rng.normal(size=n)
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(5)])
    df["yield_"] = y
    df["grade"] = np.where(y < 0, "low", np.where(y < 2, "mid", "high"))
    p = tmp_path / "icl.csv"
    df.to_csv(p, index=False)
    s = load(client, p)[1]
    info = client.get("/api/predict/info").json()
    assert info["pretrained"]["regression"]["ready"] and info["n_rows"] == n
    for target, other, check in (("yield_", "grade", lambda m: m["r2"] > 0.8), ("grade", "yield_", lambda m: m["accuracy"] > 0.8)):
        cfg = {c["name"]: dict(c["config"]) for c in s["columns"]}
        cfg[target]["role"], cfg[other]["role"] = "target", "excluded"
        client.put("/api/dataset/config", json={"config": {**s["config"], "columns": cfg}})
        st = _wait_job_done(client, client.post("/api/predict/train", json={"target": target, "model": "icl", "preset": "quick", "cv": "random"}).json()["job"])
        assert st["status"] == "done", st
        r = st["result"]
        assert check(r["metrics"]["model"]), r["metrics"]["model"]
        assert r["n_scored"] == r["n_obs"] == n and r["model_info"]["context_rows"] > 0 and "TabICLv2" in r["model_info"]["architecture"]
        assert r["importance"][0]["name"] in ("x0", "x1") and r["curves"]
        assert client.get("/api/predict/result", params={"model": "icl", "target": target}).json()["result"]["task"] == r["task"]
    md = client.post("/api/report/build", json={"sections": ["models"], "include_json": False}).json()["markdown"]
    assert "Pre-trained TabICLv2" in md


def test_chronos_forecast_and_soft_sensor(client):
    _need_models("chronos-2-small")
    client.post("/api/dataset/demo")
    info = client.get("/api/forecast/info").json()
    assert info["pretrained"]["quick"]["label"] == "Chronos-2-small" and info["pretrained"]["quick"]["ready"]
    for mode, H in (("forecast", 6), ("softsensor", 4)):
        st = _wait_job_done(client, client.post("/api/forecast/train", json={"target": "Titer", "model": "chronos", "mode": mode, "horizon": H, "preset": "quick"}).json()["job"])
        assert st["status"] == "done", st
        r = st["result"]
        mm = r["metrics"]["model"]
        assert r["horizon"] == H and mm["rmse"] is not None and 0 <= mm["interval80"] <= 1 and len(mm["rmse_h"]) == H
        assert "persistence" in r["metrics"] and "linear" in r["metrics"]  # baselines on the same windows
        assert r["model_info"]["trained"] is False and r["history"] == [] and "lo" in r["test"] and "hi" in r["test"]
        assert r["importance"] and any(i.get("own") for i in r["importance"])
        assert ("ahead" in r and "lo" in r["ahead"]) == (mode == "forecast")
        got = client.get("/api/forecast/result", params={"mode": mode, "target": "Titer", "model": "chronos"}).json()["result"]
        assert got["model"] == "chronos"
        assert client.get("/api/forecast/result", params={"mode": mode, "target": "Titer"}).json()["result"] is None  # TimeXer key untouched
    md = client.post("/api/report/build", json={"sections": ["forecasting"], "include_json": False}).json()["markdown"]
    assert "Chronos-2-small" in md and "used without training" in md and "80% prediction intervals contained" in md


def test_launcher_access_guard_and_native_write(tmp_path):
    """Only the tab opened by the launcher (one-time key -> cookie) may use the API; writes need a save dialog."""
    c = TestClient(create_app(key="secret-key", port=47821, native=True), base_url="http://127.0.0.1:47821")
    assert c.get("/api/health").status_code == 200
    assert c.get("/api/dataset/state").status_code == 403
    assert c.get("/").status_code == 403
    assert c.get("/?key=wrong").status_code == 403
    r = c.get("/?key=secret-key", follow_redirects=False)
    assert r.status_code == 303 and "eda_key" in r.headers.get("set-cookie", "") and "samesite=strict" in r.headers["set-cookie"].lower()
    c.cookies.set("eda_key", "secret-key")
    assert c.get("/api/dataset/state").status_code == 200
    assert c.get("/api/native/info").json() == {"native": True}
    target = tmp_path / "out.csv"
    assert c.post("/api/native/write", json={"path": str(target), "payload": "a,b"}).status_code == 403
    assert not target.exists()
    # other host names (DNS rebinding) are refused even with the cookie
    other = TestClient(create_app(key="secret-key", port=47821), base_url="http://evil.example:47821")
    other.cookies.set("eda_key", "secret-key")
    assert other.get("/api/dataset/state").status_code == 400
