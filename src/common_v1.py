from __future__ import annotations
import hashlib, json, os, subprocess, time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def git_commit_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()
    except Exception:
        return "UNKNOWN"

def write_run_metadata(out_json: str, payload: Dict[str, Any]) -> None:
    payload = dict(payload)
    payload["timestamp_unix"] = time.time()
    payload["git_commit"] = git_commit_hash()
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
