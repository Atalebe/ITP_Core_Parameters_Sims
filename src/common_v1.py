"""
common_v1.py

Shared utilities for ITP_Core_Parameters_Sims.

This file is intentionally small and stable.
If behavior changes, create common_v2.py instead.
"""

from __future__ import annotations

import os
import subprocess
from typing import Dict


def safe_makedirs(path: str) -> None:
    """
    Create directory path if it does not exist.
    No-op if path is empty or already exists.
    """
    if path is None:
        return
    path = str(path)
    if path.strip() == "":
        return
    os.makedirs(path, exist_ok=True)


def try_git_describe() -> Dict[str, str]:
    """
    Best-effort git metadata capture.
    Never raises. Safe to call outside a git repo.

    Returns a dict so it can be JSON-serialized cleanly.
    """
    info = {
        "commit": "unknown",
        "branch": "unknown",
        "dirty": "unknown"
    }

    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
        ).decode().strip()
        info["commit"] = commit
    except Exception:
        pass

    try:
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            stderr=subprocess.DEVNULL,
        ).decode().strip()
        info["branch"] = branch
    except Exception:
        pass

    try:
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain"],
            stderr=subprocess.DEVNULL,
        ).decode().strip()
        info["dirty"] = "yes" if dirty else "no"
    except Exception:
        pass

    return info
