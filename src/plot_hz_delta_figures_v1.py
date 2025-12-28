#!/usr/bin/env python3
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

OBS_GRID = "outputs/hz_delta_grid_v3.csv"
NULL_GRID = "outputs/hz_delta_grid_null_v1.csv"
OUTDIR = "results/figures"

def load_grid(path: str):
    g = pd.read_csv(path).copy()
    if "delta_gyr" not in g.columns:
        raise ValueError(f"{path}: missing delta_gyr column")
    # accept either loglike or score-like columns
    if "loglike" in g.columns:
        y = g["loglike"].astype(float).to_numpy()
    elif "score" in g.columns:
        y = g["score"].astype(float).to_numpy()
    else:
        raise ValueError(f"{path}: missing loglike/score column")
    x = g["delta_gyr"].astype(float).to_numpy()
    s = np.argsort(x)
    return x[s], y[s], g

def to_posterior(loglike: np.ndarray):
    # normalized exp(loglike - max) as a grid posterior proxy
    ll = loglike - np.max(loglike)
    w = np.exp(ll)
    w = w / np.trapezoid(w, dx=1.0) if np.all(np.isfinite(w)) else w
    return w

def weighted_quantile(x, w, qs=(0.16, 0.50, 0.84)):
    s = np.argsort(x)
    x = x[s]; w = w[s]
    cdf = np.cumsum(w)
    cdf = cdf / cdf[-1]
    return [float(np.interp(q, cdf, x)) for q in qs]

def main():
    os.makedirs(OUTDIR, exist_ok=True)

    d, ll, gobs = load_grid(OBS_GRID)
    w = to_posterior(ll)

    # -------- Figure 1: Likelihood / posterior curve --------
    plt.figure()
    plt.plot(d, ll, lw=2)
    plt.xlabel(r"$\Delta$ [Gyr]")
    plt.ylabel("log-likelihood (grid)")
    plt.tight_layout()
    plt.savefig(f"{OUTDIR}/hz_delta_loglike_v3.pdf")
    plt.close()

    plt.figure()
    plt.plot(d, w, lw=2)
    plt.xlabel(r"$\Delta$ [Gyr]")
    plt.ylabel("posterior proxy (normalized)")
    plt.tight_layout()
    plt.savefig(f"{OUTDIR}/hz_delta_posterior_v3.pdf")
    plt.close()

    # -------- Figure 2: Edge diagnostic --------
    best_i = int(np.argmax(ll))
    at_left = (best_i == 0)
    at_right = (best_i == len(d)-1)

    plt.figure()
    plt.plot(d, ll, lw=2)
    plt.axvline(d[best_i], linestyle="--")
    plt.title(f"BEST at edge? left={at_left} right={at_right}")
    plt.xlabel(r"$\Delta$ [Gyr]")
    plt.ylabel("log-likelihood (grid)")
    plt.tight_layout()
    plt.savefig(f"{OUTDIR}/hz_delta_edge_check_v1.pdf")
    plt.close()

    # -------- Figure 3: Zoom near best (top 10% posterior mass) --------
    q16, q50, q84 = weighted_quantile(d, w, (0.16, 0.50, 0.84))
    plt.figure()
    plt.plot(d, ll, lw=2)
    plt.axvline(q16, linestyle="--")
    plt.axvline(q50, linestyle="--")
    plt.axvline(q84, linestyle="--")
    plt.xlim(max(d.min(), q16 - 1.0), min(d.max(), q84 + 1.0))
    plt.xlabel(r"$\Delta$ [Gyr]")
    plt.ylabel("log-likelihood (grid)")
    plt.tight_layout()
    plt.savefig(f"{OUTDIR}/hz_delta_zoom_v1.pdf")
    plt.close()

    # -------- Figure 4: Null-test overlay + null max distribution --------
    if os.path.exists(NULL_GRID):
        d0, ll0, gnul = load_grid(NULL_GRID)

        # overlay (if NULL_GRID is single long table, show its envelope)
        plt.figure()
        plt.plot(d, ll, lw=2, label="Observed")
        if "trial" in gnul.columns:
            # compute mean curve across trials
            tmp = gnul.copy()
            tmp["delta_gyr"] = tmp["delta_gyr"].astype(float)
            tmp["loglike"] = tmp["loglike"].astype(float)
            m = tmp.groupby("delta_gyr")["loglike"].mean().reset_index()
            m = m.sort_values("delta_gyr")
            plt.plot(m["delta_gyr"], m["loglike"], lw=2, linestyle="--", label="Null mean (shuffled)")
        else:
            plt.plot(d0, ll0, lw=2, linestyle="--", label="Null (shuffled)")
        plt.xlabel(r"$\Delta$ [Gyr]")
        plt.ylabel("log-likelihood (grid)")
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"{OUTDIR}/hz_delta_null_overlay_v1.pdf")
        plt.close()

        # null max distribution for a p-value picture
        plt.figure()
        obs_max = float(np.max(ll))
        if "trial" in gnul.columns:
            null_max = gnul.groupby("trial")["loglike"].max().astype(float).to_numpy()
        else:
            null_max = gnul["loglike"].astype(float).to_numpy()
        plt.hist(null_max, bins=30)
        plt.axvline(obs_max, linestyle="--")
        plt.xlabel("max loglike per null trial")
        plt.ylabel("count")
        plt.tight_layout()
        plt.savefig(f"{OUTDIR}/hz_delta_null_max_hist_v1.pdf")
        plt.close()

    print(f"[plot] wrote figures into {OUTDIR}")

if __name__ == "__main__":
    main()
