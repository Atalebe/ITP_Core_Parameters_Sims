#!/usr/bin/env python3
"""
hz_memory_horizon_null_shuffle_v2.py

Permutation null test: shuffle H values relative to z (keeping sigmaH) and
re-run the same Δ grid scan. Records max loglike per trial.

This is a scaffold sanity check, not a definitive statistical statement.
"""

from __future__ import annotations

import os
import sys
import numpy as np
import pandas as pd
import yaml

from common_v1 import safe_makedirs
from hz_memory_horizon_fit_v3 import z_to_t_gyr_lcdm_fiducial, fit_delta_grid


def load_cfg(cfg_path: str) -> dict:
    with open(cfg_path, "r") as f:
        return yaml.safe_load(f)


def main(cfg_path: str) -> None:
    cfg = load_cfg(cfg_path)

    hz_csv = cfg["input"]["hz_csv"]
    kind_filter = cfg.get("input", {}).get("kind_filter", None)

    delta_min, delta_max = map(float, cfg["model"]["delta_prior_gyr"])
    n_grid = int(cfg["model"].get("n_grid", 400))
    n_trials = int(cfg["model"].get("null_trials", 400))

    allow_small_n = bool(cfg["model"].get("allow_small_n", False))
    min_points = int(cfg["model"].get("min_points", 10))

    out_path = cfg["output"].get("out_null_csv", "outputs/hz_delta_grid_null_v2.csv")
    safe_makedirs(os.path.dirname(out_path))

    df = pd.read_csv(hz_csv)

    for c in ["z", "H", "sigmaH"]:
        if c not in df.columns:
            raise ValueError(f"Missing required column '{c}' in {hz_csv}. Found: {list(df.columns)}")

    if kind_filter is not None:
        if "kind" not in df.columns:
            raise ValueError("kind_filter is set in config, but CSV has no 'kind' column.")
        df = df[df["kind"].isin(list(kind_filter))].copy()

    df = df.dropna(subset=["z", "H", "sigmaH"])
    df = df[df["sigmaH"] > 0].copy()

    n = len(df)
    if n < min_points and not allow_small_n:
        raise ValueError(f"Only {n} points found after filtering; null test not meaningful under current thresholds.")

    z = df["z"].to_numpy(dtype=float)
    H = df["H"].to_numpy(dtype=float)
    sigmaH = df["sigmaH"].to_numpy(dtype=float)

    t = z_to_t_gyr_lcdm_fiducial(z)

    rng = np.random.default_rng(int(cfg["model"].get("null_seed", 12345)))

    rows = []
    for trial in range(n_trials):
        Hp = H.copy()
        rng.shuffle(Hp)
        g = fit_delta_grid(t=t, H=Hp, sigmaH=sigmaH, delta_min=delta_min, delta_max=delta_max, n_grid=n_grid)
        llmax = float(g["loglike"].max())
        rows.append((trial, llmax))

    out = pd.DataFrame(rows, columns=["trial", "null_max_loglike"])
    out.to_csv(out_path, index=False)
    print(f"Null grid written to {out_path} (n_trials={n_trials})")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python src/hz_memory_horizon_null_shuffle_v2.py <config.yaml>", file=sys.stderr)
        sys.exit(2)
    main(sys.argv[1])
