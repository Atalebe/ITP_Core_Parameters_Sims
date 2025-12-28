#!/usr/bin/env python3
import csv, sys, os, json
from pathlib import Path
from common_v1 import safe_makedirs, try_git_describe

REQUIRED = ["z","H","sigmaH","ref","bibkey","kind"]

def die(msg):
    print(f"[ingest_hz_compilation_v1] ERROR: {msg}", file=sys.stderr)
    sys.exit(2)

def main(in_csv: str, out_csv: str, out_meta: str):
    in_path = Path(in_csv)
    if not in_path.exists():
        die(f"Input not found: {in_path}")

    safe_makedirs(Path(out_csv).parent)
    safe_makedirs(Path(out_meta).parent)

    rows = []
    with in_path.open(newline="") as f:
        reader = csv.DictReader(filter(lambda r: r.strip() and not r.lstrip().startswith("#"), f))
        if reader.fieldnames is None:
            die("No header found.")
        missing = [c for c in REQUIRED if c not in reader.fieldnames]
        if missing:
            die(f"Missing required columns: {missing}. Found: {reader.fieldnames}")

        for i, r in enumerate(reader, start=2):
            try:
                z = float(r["z"]); H = float(r["H"]); sH = float(r["sigmaH"])
            except Exception:
                die(f"Non-numeric z/H/sigmaH at line {i}: {r}")

            if z < 0: die(f"z<0 at line {i}")
            if H <= 0: die(f"H<=0 at line {i}")
            if sH <= 0: die(f"sigmaH<=0 at line {i}")

            # normalize kind
            kind = (r["kind"] or "").strip().upper()
            if kind not in {"CC","BAO","SN","OTHER"}:
                kind = "OTHER"

            rows.append({
                "z": z,
                "H": H,
                "sigmaH": sH,
                "ref": (r["ref"] or "").strip(),
                "bibkey": (r["bibkey"] or "").strip(),
                "kind": kind
            })

    # sort by z for determinism
    rows.sort(key=lambda x: x["z"])

    with Path(out_csv).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=REQUIRED)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    meta = {
        "git": try_git_describe(),
        "input": str(in_path.resolve()),
        "output": str(Path(out_csv).resolve()),
        "n_points": len(rows),
        "kinds": {k: sum(1 for r in rows if r["kind"]==k) for k in ["CC","BAO","SN","OTHER"]},
        "notes": "Cleaned + schema-validated H(z) compilation. Use this derived CSV in inference configs."
    }
    Path(out_meta).write_text(json.dumps(meta, indent=2))
    print(f"[ingest_hz_compilation_v1] Wrote {len(rows)} rows -> {out_csv}")
    print(f"[ingest_hz_compilation_v1] Meta -> {out_meta}")

if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Usage: python src/ingest_hz_compilation_v1.py <in_csv> <out_csv> <out_meta_json>", file=sys.stderr)
        sys.exit(2)
    main(sys.argv[1], sys.argv[2], sys.argv[3])
