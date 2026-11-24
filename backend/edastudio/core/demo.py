"""A realistic synthetic demo dataset (fermentation process) to explore the app."""

from __future__ import annotations

import numpy as np
import pandas as pd


def fermentation_demo(n_batches: int = 48, points_per_batch: int = 60, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    start = pd.Timestamp("2026-01-05 06:00")
    reactors = np.array(["R1", "R2", "R3"])
    suppliers = np.array(["Alpha Media", "BioSource", "CellNutri"])
    t0 = start
    for b in range(n_batches):
        reactor = reactors[b % 3]
        supplier = suppliers[rng.choice(3, p=[0.45, 0.35, 0.2])]
        shift = rng.choice(["Early", "Late", "Night"])
        # batch-level latent factors
        vigor = rng.normal(0, 1)  # growth vigor
        stress = rng.normal(0, 1) + (1.4 if reactor == "R3" else 0) + (0.8 if supplier == "CellNutri" else 0)
        anomaly = b in (17, 36)
        for k in range(points_per_batch):
            phase = k / (points_per_batch - 1)
            growth = 1 / (1 + np.exp(-10 * (phase - 0.45 + 0.05 * vigor)))
            temp = 36.8 + 0.35 * stress + 0.15 * np.sin(6 * phase) + rng.normal(0, 0.08)
            ph = 7.05 - 0.25 * growth - 0.05 * stress + rng.normal(0, 0.02)
            do = 60 - 38 * growth + 4 * vigor - 3 * stress + rng.normal(0, 2.0)
            agit = 180 + 90 * growth + rng.normal(0, 4)
            feed = 0.0 if phase < 0.25 else 1.2 + 0.6 * growth + 0.1 * vigor + rng.normal(0, 0.05)
            press = 1.10 + 0.04 * growth + rng.normal(0, 0.008)
            glucose = max(0.2, 22 - 18 * growth + 3 * feed / 2 + rng.normal(0, 0.6))
            lactate = max(0.0, 0.4 + 2.2 * growth + 0.9 * stress + rng.normal(0, 0.15))
            od = max(0.05, 0.3 + 11 * growth * (1 + 0.12 * vigor) - 0.6 * stress * growth + rng.normal(0, 0.2))
            visc = 1.0 + 0.09 * od + rng.normal(0, 0.03)
            co2 = 0.5 + 3.4 * growth + 0.3 * vigor + rng.normal(0, 0.12)
            foam = max(0.0, 5 + 12 * growth + 5 * stress + rng.normal(0, 2))
            titer = max(0.0, 0.1 + 4.2 * growth ** 2 * (1 + 0.15 * vigor - 0.12 * stress) + rng.normal(0, 0.08))
            purity = 97.5 - 1.1 * stress - 2.0 * growth * (stress > 1) + rng.normal(0, 0.25)
            if anomaly and 0.5 < phase < 0.7:
                temp += 1.6
                do -= 15
                foam += 20
            rows.append({
                "Timestamp": t0 + pd.Timedelta(hours=k * 2),
                "Batch": f"B{b + 1:03d}",
                "Reactor": reactor,
                "Supplier": supplier,
                "Shift": shift,
                "Hour": k * 2,
                "Temperature": round(temp, 3),
                "pH": round(ph, 3),
                "Dissolved_O2": round(do, 2),
                "Agitation": round(agit, 1),
                "Feed_Rate": round(feed, 3),
                "Pressure": round(press, 4),
                "Glucose": round(glucose, 2),
                "Lactate": round(lactate, 3),
                "OD600": round(od, 3),
                "Viscosity": round(visc, 3),
                "CO2_Offgas": round(co2, 3),
                "Foam_Level": round(foam, 2),
                "Titer": round(titer, 3),
                "Purity": round(purity, 2),
            })
        t0 = t0 + pd.Timedelta(hours=points_per_batch * 2 + 10)
    df = pd.DataFrame(rows)
    # sprinkle some realistic missing values
    for col, frac in (("Lactate", 0.02), ("OD600", 0.01), ("Viscosity", 0.015), ("Purity", 0.03)):
        m = rng.random(len(df)) < frac
        df.loc[m, col] = np.nan
    return df
