#!/usr/bin/env python3
"""
hz_memory_horizon_fit_v2.py

Goal:
- Load an H(z) compilation and fit a simple "memory horizon" delta parameter
  under a configurable kernel and z->t mapping.
- This is a *scaffold* for hardened inference; v2 focuses on config robustness,
  sanity checks, and reproducible outputs.

Config schemas supported:
A) New (preferred)
input:
  hz_csv: path
model:
  kernel: exp
  z_to_t_approx: lcdm_fiducial | eds | linear
  delta_prior_gyr: [min,max]
  allow_toy: false
output:
  out_json: path
  out_csv: path

B) Legacy
paths:
  hz_data_csv: path
output:
  out_json: path
  out_csv: path
model:
  ...
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from typing import Dict, Tuple, List

import numpy as np
import pandas as pd
import yaml

from common_v1 import safe_makedirs, try_git_describe


@dataclass
class FitResult:
    delta_map_gyr: float
    delta_grid_gyr: np.ndarray
    loglike_grid: np.ndarray
    n_points: int
    notes: str


def _get_cfg_path(cfg: Dict, keys: List[Tuple[str, str]]) -> str:
    """
    Try multiple nested key paths. keys = [(k1,k2), ...]
    Returns first found.
    """
    for a, b in keys:
        if a in cfg and isinstance(cfg[a], dict) and b in cfg[a]:
            return cfg[a][b]
    raise KeyError(f"Could not find any of keys: {keys} in config.")


def _z_to_t_gyr(z: np.ndarray, approx: str) -> np.ndarray:
    """
    Simple z->t lookback-ish mapping in Gyr for scaffolding.

    NOTE:
    This is not precision cosmology. For hardened results we will replace with:
    - astropy.cosmology (Planck18 or user-specified)
    - explicit propagation of cosmological parameter uncertainty
    """
    z = np.asarray(z, dtype=float)
    if approx == "linear":
        # crude: t ~ z / (1+z) scaled to 13.8 Gyr
        return 13.8 * (z / (1.0 + z))
    if approx == "eds":
        # Einstein-de Sitter-ish toy mapping
        return 9.3 * (1.0 - (1.0 + z) ** (-1.5))
    if approx == "lcdm_fiducial":
        # a common smooth approximation for scaffolding
        # tuned to roughly match lookback curve shape
        return 13.8 * (1.0 - (1.0 + z) ** (-0.85))
    raise ValueError(f"Unknown z_to_t_approx='{approx}'")


def _memory_template(t: np.ndarray, delta_gyr: float, kernel: str) -> np.ndarray:
    """
    Minimal memory template used only as a proxy to detect time-scale preference.
    We model an exponentially decaying influence from past, producing a
    characteristic oscillation scale ~ 2*pi*delta (heuristic).
    """
    t = np.asarray(t, dtype=float)
    if kernel == "exp":
        # proxy feature: a damped oscillation whose period is tied to delta
        return np.exp(-t / max(delta_gyr, 1e-6)) * np.cos(2.0 * np.pi * t / max(2.0 * np.pi * delta_gyr, 1e-6))
    if kernel == "exp_nocos":
        # strictly monotone decay proxy
        return np.exp(-t / max(delta_gyr, 1e-6))
    raise ValueError(f"Unknown kernel='{kernel}'")


def fit_delta_grid(t: np.ndarray, H: np.ndarray, sH: np.ndarray,
                   delta_min: float, delta_max: float, kernel: str) -> FitResult:
    """
    Grid-search MAP for delta in a simple linear model:
      H(t) = a + b * T_delta(t) + noise
    where T_delta is a memory template depending on delta.

    This is intentionally minimal. Later versions add:
    - Gaussian process baseline
    - marginalization over smooth trend
    - robust likelihoods
    """
    # grid
    delta_grid = np.linspace(delta_min, delta_max, 400)
    loglike = np.zeros_like(delta_grid)

    # weights
    w = 1.0 / np.maximum(sH, 1e-12) ** 2

    for i, d in enumerate(delta_grid):
        T = _memory_template(t, d, kernel)
        # weighted linear regression for a,b
        X = np.vstack([np.ones_like(t), T]).T
        # Solve (X^T W X) theta = X^T W y
        W = np.diag(w)
        XtW = X.T @ W
        A = XtW @ X
        B = XtW @ H
        try:
            theta = np.linalg.solve(A, B)
        except np.linalg.LinAlgError:
            loglike[i] = -np.inf
            continue
        resid = H - X @ theta
        chi2 = np.sum(w * resid**2)
        loglike[i] = -0.5 * chi2

    idx = int(np.argmax(loglike))
    delta_map = float(delta_grid[idx])

    notes = "Grid MAP on linear baseline + memory template (scaffold; not final inference)."
    return FitResult(
        delta_map_gyr=delta_map,
        delta_grid_gyr=delta_grid,
        loglike_grid=loglike,
        n_points=int(len(t)),
        notes=notes
    )


def main(cfg_path: str) -> None:
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)

    hz_path = _get_cfg_path(cfg, keys=[("input", "hz_csv"), ("paths", "hz_data_csv")])

    kernel = cfg.get("model", {}).get("kernel", "exp")
    z_to_t = cfg.get("model", {}).get("z_to_t_approx", "lcdm_fiducial")
    delta_prior = cfg.get("model", {}).get("delta_prior_gyr", [0.1, 10.0])
    allow_toy = bool(cfg.get("model", {}).get("allow_toy", False))

    out_json = _get_cfg_path(cfg, keys=[("output", "out_json"), ("output", "out_json_path"), ("paths", "out_json")])
    out_csv = _get_cfg_path(cfg, keys=[("output", "out_csv"), ("output", "out_csv_path"), ("paths", "out_csv")])

    safe_makedirs(os.path.dirname(out_json))
    safe_makedirs(os.path.dirname(out_csv))

    df = pd.read_csv(hz_path)
    req_cols = {"z", "H", "sigmaH"}
    if not req_cols.issubset(df.columns):
        raise ValueError(f"{hz_path} must contain columns {sorted(req_cols)}; got {list(df.columns)}")

    z = df["z"].to_numpy(float)
    H = df["H"].to_numpy(float)
    sH = df["sigmaH"].to_numpy(float)
    # --------------------------------------------------
# Optional filter by measurement kind (CC / BAO / SN)
# --------------------------------------------------
kind_filter = cfg.get("input", {}).get("kind_filter", None)
if kind_filter is not None:
    if "kind" not in df.columns:
        raise KeyError(
            "Config requested input.kind_filter, but data has no 'kind' column."
        )
    df = df[df["kind"].astype(str).isin([str(k) for k in kind_filter])].copy()

    # Basic safety checks
    if len(df) < 10 and not allow_toy:
        raise ValueError(
            f"Only {len(df)} points found. Set model.allow_toy: true for toy runs, "
            f"or provide a real H(z) compilation (>=10 recommended for even a scaffold fit)."
        )

    t = _z_to_t_gyr(z, z_to_t)

    dmin, dmax = float(delta_prior[0]), float(delta_prior[1])
    if dmin <= 0 or dmax <= dmin:
        raise ValueError("model.delta_prior_gyr must be [positive_min, larger_max].")

    fit = fit_delta_grid(t=t, H=H, sH=sH, delta_min=dmin, delta_max=dmax, kernel=kernel)

    # Save posterior-ish grid
    out_df = pd.DataFrame({
        "delta_gyr": fit.delta_grid_gyr,
        "loglike": fit.loglike_grid
    })
    out_df.to_csv(out_csv, index=False)

    meta = {
        "git": try_git_describe(),
        "config": os.path.abspath(cfg_path),
        "data": os.path.abspath(hz_path),
        "n_points": fit.n_points,
        "kernel": kernel,
        "z_to_t_approx": z_to_t,
        "delta_prior_gyr": [dmin, dmax],
        "delta_map_gyr": fit.delta_map_gyr,
        "notes": fit.notes
    }
    with open(out_json, "w") as f:
        json.dump(meta, f, indent=2)

    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python src/hz_memory_horizon_fit_v2.py <config.yaml>", file=sys.stderr)
        sys.exit(2)
    main(sys.argv[1])
