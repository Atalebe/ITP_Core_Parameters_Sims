from __future__ import annotations
import json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any
from common_v1 import write_run_metadata

def main(config_path: str) -> None:
    import yaml
    cfg = yaml.safe_load(open(config_path, "r", encoding="utf-8"))

    hz_path = cfg["paths"]["hz_data_csv"]
    out_dir = Path(cfg["paths"]["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load H(z) compilation: expect columns: z, H, sigmaH
    df = pd.read_csv(hz_path)
    for col in ["z", "H", "sigmaH"]:
        if col not in df.columns:
            raise ValueError(f"Missing column '{col}' in {hz_path}. Found: {list(df.columns)}")

    # Placeholder: basic sanity stats (v1 scaffold)
    z = df["z"].to_numpy()
    H = df["H"].to_numpy()
    sH = df["sigmaH"].to_numpy()

    summary = {
        "n_points": int(len(df)),
        "z_min": float(np.min(z)),
        "z_max": float(np.max(z)),
        "H_mean": float(np.mean(H)),
        "H_std": float(np.std(H)),
    }

    # TODO(v2): GP reconstruction
    # TODO(v3): oscillatory residual model and delta inference

    out_json = out_dir / "hz_memory_horizon_fit_v1.summary.json"
    write_run_metadata(str(out_json), {
        "script": "hz_memory_horizon_fit_v1.py",
        "config_path": config_path,
        "inputs": {"hz_data_csv": hz_path},
        "summary": summary,
        "status": "SCAFFOLD_ONLY"
    })

    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python src/hz_memory_horizon_fit_v1.py configs/itp_core_params_config_v1.yaml")
    main(sys.argv[1])
