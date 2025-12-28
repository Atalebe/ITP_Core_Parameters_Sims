#!/usr/bin/env python3
"""
hz_memory_horizon_null_shuffle_v1.py

Creates a shuffled-null likelihood grid for Delta
by permuting H(z) values while keeping z fixed.
"""

import sys
import numpy as np
import pandas as pd
import yaml

from hz_memory_horizon_fit_v2 import fit_delta_grid, _z_to_t_gyr


def main(cfg_path):
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    df = pd.read_csv(cfg["input"]["hz_csv"])
    z = df["z"].values
    H = df["H"].values
    sH = df["sigmaH"].values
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

    rng = np.random.default_rng(42)
    H_shuffled = rng.permutation(H)

    t = _z_to_t_gyr(z, cfg["model"]["z_to_t_approx"])
    dmin, dmax = cfg["model"]["delta_prior_gyr"]

    fit = fit_delta_grid(
        t=t,
        H=H_shuffled,
        sH=sH,
        delta_min=dmin,
        delta_max=dmax,
        kernel=cfg["model"]["kernel"]
    )

    out = pd.DataFrame({
        "delta_gyr": fit.delta_grid_gyr,
        "loglike": fit.loglike_grid
    })


if __name__ == "__main__":
    main(sys.argv[1])
