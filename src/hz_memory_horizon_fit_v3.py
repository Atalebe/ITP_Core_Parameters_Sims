#!/usr/bin/env python3
"""
hz_memory_horizon_fit_v3.py

Scaffold inference of a "memory horizon" Δ by fitting a simple baseline + saturating
memory template to H(z) data after mapping z -> lookback time t(z).

Features:
- reads config YAML
- optional kind_filter on input.kind column
- grid search over Δ in [delta_prior_gyr[0], delta_prior_gyr[1]]
- writes:
  - outputs grid CSV (delta_gyr, loglike)
  - outputs JSON summary (includes edge check)
- SAFE: does not claim physical inference; this is a hardened scaffold.

Config schema (minimal):
input:
  hz_csv: path/to/clean.csv
  kind_filter: ["CC","BAO"]   # optional

model:
  kernel: exp
  z_to_t_approx: lcdm_fiducial
  delta_prior_gyr: [0.2, 20.0]
  n_grid: 400
  allow_toy: false
  min_points: 10             # recommended default
  allow_small_n: false       # set true for CC-only/BAO-only until you ingest real data

output:
  out_json: outputs/hz_delta_fit_v3.json
  out_csv:  outputs/hz_delta_grid_v3.csv
"""

import json
import os
import sys
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import yaml

from common_v1 import safe_makedirs, try_git_describe


@dataclass
class GridFit:
    grid: pd.DataFrame
    delta_map: float
    loglike_map: float
    edge_max: bool


def _read_yaml(path: str) -> Dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def _z_to_t_lcdm_fiducial(z: np.ndarray) -> np.ndarray:
    """
    Very rough z->lookback time mapping in Gyr (scaffold).
    Replace with astropy.cosmology for journal-grade inference.
    """
    # crude approximation: t_lb(z) ~ (1/H0) * z/(1+0.5z) scaled to ~14 Gyr at high z
    z = np.asarray(z, dtype=float)
    t = 14.0 * (z / (1.0 + 0.5 * z))
    return t


def _build_design(t: np.ndarray, delta: float) -> np.ndarray:
    """
    Design matrix for weighted linear solve:
      H(t) ~ a + b*t + c*m(t;delta)
    where m is a saturating "memory template".

    Memory template: m = 1 - exp(-t/delta)
    """
    t = np.asarray(t, dtype=float)
    m = 1.0 - np.exp(-t / max(delta, 1e-9))
    A = np.vstack([np.ones_like(t), t, m]).T
    return A


def fit_delta_grid(
    t: np.ndarray,
    H: np.ndarray,
    sigmaH: np.ndarray,
    delta_min: float,
    delta_max: float,
    n_grid: int = 400,
) -> GridFit:
    t = np.asarray(t, dtype=float)
    H = np.asarray(H, dtype=float)
    sigmaH = np.asarray(sigmaH, dtype=float)

    # grid in Δ (linear spacing, scaffold)
    grid = np.linspace(delta_min, delta_max, int(n_grid))
    rows = []

    w = 1.0 / (sigmaH ** 2)

    for d in grid:
        A = _build_design(t, d)  # (N,3)
        # weighted normal equations
        Aw = A * np.sqrt(w)[:, None]
        Bw = H * np.sqrt(w)

        ATA = Aw.T @ Aw
        ATB = Aw.T @ Bw

        try:
            theta = np.linalg.solve(ATA, ATB)  # a,b,c
        except np.linalg.LinAlgError:
            rows.append((float(d), -np.inf))
            continue

        model = A @ theta
        resid = (H - model) / sigmaH
        loglike = -0.5 * float(np.sum(resid ** 2))
        rows.append((float(d), loglike))

    out = pd.DataFrame(rows, columns=["delta_gyr", "loglike"])
    idx = int(out["loglike"].idxmax())
    best = out.loc[idx]
    d_map = float(best["delta_gyr"])
    ll_map = float(best["loglike"])

    edge_max = np.isclose(d_map, float(out["delta_gyr"].max()))
    return GridFit(grid=out, delta_map=d_map, loglike_map=ll_map, edge_max=edge_max)


def main(cfg_path: str) -> None:
    cfg_path = os.path.abspath(cfg_path)
    cfg = _read_yaml(cfg_path)

    hz_csv = cfg["input"]["hz_csv"]
    kind_filter = cfg.get("input", {}).get("kind_filter", None)

    delta_min, delta_max = cfg["model"]["delta_prior_gyr"]
    n_grid = int(cfg["model"].get("n_grid", 400))
    allow_toy = bool(cfg["model"].get("allow_toy", False))

    min_points = int(cfg["model"].get("min_points", 10))
    allow_small_n = bool(cfg["model"].get("allow_small_n", False))

    out_json = cfg["output"]["out_json"]
    out_csv = cfg["output"]["out_csv"]

    safe_makedirs(os.path.dirname(out_json))
    safe_makedirs(os.path.dirname(out_csv))

    hz_csv_abs = os.path.abspath(hz_csv)
    if not os.path.exists(hz_csv_abs):
        raise FileNotFoundError(f"Missing input CSV: {hz_csv_abs}")

    df = pd.read_csv(hz_csv_abs)

    # optional kind filtering
    if kind_filter is not None:
        if "kind" not in df.columns:
            raise ValueError("kind_filter provided but CSV has no 'kind' column.")
        df = df[df["kind"].isin(kind_filter)].copy()

    # required columns
    for col in ["z", "H", "sigmaH"]:
        if col not in df.columns:
            raise ValueError(f"Missing required column '{col}' in {hz_csv_abs}")

    # clean + coerce numeric
    df["z"] = pd.to_numeric(df["z"], errors="coerce")
    df["H"] = pd.to_numeric(df["H"], errors="coerce")
    df["sigmaH"] = pd.to_numeric(df["sigmaH"], errors="coerce")
    df = df.dropna(subset=["z", "H", "sigmaH"]).copy()
    df = df[df["sigmaH"] > 0].copy()
    df = df.sort_values("z")

    n_points = len(df)
    if (n_points < min_points) and (not allow_toy) and (not allow_small_n):
        raise ValueError(
            f"Only {n_points} points found after filtering. "
            f"Set model.allow_small_n: true for CC-only/BAO-only scaffolds, "
            f"or provide a real compilation (>= {min_points} recommended)."
        )

    z = df["z"].to_numpy(dtype=float)
    H = df["H"].to_numpy(dtype=float)
    sigmaH = df["sigmaH"].to_numpy(dtype=float)

    z_to_t_approx = cfg["model"].get("z_to_t_approx", "lcdm_fiducial")
    if z_to_t_approx != "lcdm_fiducial":
        raise ValueError("Only z_to_t_approx: lcdm_fiducial supported in v3 scaffold.")
    t = _z_to_t_lcdm_fiducial(z)

    fit = fit_delta_grid(
        t=t,
        H=H,
        sigmaH=sigmaH,
        delta_min=float(delta_min),
        delta_max=float(delta_max),
        n_grid=n_grid,
    )

    # write grid
    fit.grid.to_csv(out_csv, index=False)

    summary = {
        "config": cfg_path,
        "data": hz_csv_abs,
        "kind_filter": kind_filter,
        "kernel": cfg["model"].get("kernel", "exp"),
        "z_to_t_approx": z_to_t_approx,
        "delta_prior_gyr": [float(delta_min), float(delta_max)],
        "n_grid": int(n_grid),
        "n_points": int(n_points),
        "delta_map_gyr": float(fit.delta_map),
        "loglike_map": float(fit.loglike_map),
        "edge_max_delta": bool(fit.edge_max),
        "notes": cfg["model"].get(
            "notes",
            "Grid MAP on linear baseline + saturating memory template (scaffold; not final inference).",
        ),
        "git": try_git_describe(),  # <-- FIX: no args
    }

    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2, sort_keys=True)

    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python src/hz_memory_horizon_fit_v3.py <config.yaml>", file=sys.stderr)
        sys.exit(2)
    main(sys.argv[1])
