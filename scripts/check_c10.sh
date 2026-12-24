#!/usr/bin/env bash
# Run from the ThermoTrust repository root. Keep all evidence local.
set -euo pipefail
py="${PYTHON:-.venv/bin/python}"
bank="${1:-artifacts/c08_real_01}"
base="${2:-artifacts/c09_review_JW3Jt6}"
for path in "$bank/model_bank_manifest.json" "$base/run1/rules_manifest.json" "$base/run2/rules_manifest.json"; do
  if [[ ! -f "$path" ]]; then
    echo "Missing $path. Supply the C08 bank and C09 parent directory as arguments." >&2
    exit 1
  fi
done
out=$(mktemp -d artifacts/c10_review_XXXXXXXX)
echo "Local output $out"
"$py" -m pytest -q tests/test_c10.py
"$py" -m experiments.c10_calibrate --synthetic --out "$out/demo"
for run in one two; do
  "$py" -m experiments.c10_calibrate --bank "$bank" --c09 "$base/run1" "$base/run2" --out "$out/$run"
done
cmp "$out/one/calibration_manifest.json" "$out/two/calibration_manifest.json"
"$py" - "$out/one/calibration_manifest.json" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    m = json.load(f)
if not (m["evidence"] == "EXPLORATORY_REAL_DEV_PREFLIGHT"
        and m["policy"] == "ABSTAIN" and m["empirical_coverage"] is None
        and len(m["groups"]) == 16 and all(g["quantile"] is None for g in m["groups"].values())
        and m["development"]["calibration_contribution"] == 0):
    raise SystemExit("Unexpected evidence or calibration status")
print("Exact repeat match. Tune diagnostics only.")
for name, group in m["development"]["per_member"].items():
    print(name, group["eligible"], "eligible origins in", group["windows"], "windows")
print("All eight matched", m["development"]["all_eight_matched"])
print("Calibration", m["calibration_status"], "Policy", m["policy"])
PY
