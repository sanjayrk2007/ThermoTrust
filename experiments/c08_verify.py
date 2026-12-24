"""Independent C08 exported-target, aggregate and repeatability checks."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from experiments.c05_split import checked, digest
from experiments.c08_train import inputs, check_reference
from experiments.c08_metrics import aligned
from models.subsets import config, load_bank, SUBSETS, TARGETS


def _parse_float(value):
    text = value.strip()
    return np.nan if text == "" or text.lower() == "nan" else float(text)


def _read_exported_predictions(path):
    """Read exported predictions with exact Python float parsing for key/truth columns.

    Pandas 2.x default CSV float parsing can introduce ~1 ULP rounding drift
    relative to Python's correctly-rounded float() parser, while
    float_precision="round_trip" is deprecated in Pandas 3.x/4.x.
    """
    columns = pd.read_csv(path, nrows=0).columns
    exact_cols = {
        c
        for c in columns
        if c in ("origin_s", "target_s", "logged_action_k") or c.endswith("_truth")
    }
    converters = {c: _parse_float for c in exact_cols}
    return pd.read_csv(path, converters=converters)


def verify(out, frames, specs, cfg, synthetic):
    def read(name):
        return json.loads((out / (name + ".json")).read_text())

    required = [
        "runtime.json",
        "common.csv",
        "per_window_metrics.csv",
        "robustness_report.json",
        "support_report.json",
        "prediction_disagreement.json",
    ]
    if (
        not all((out / f).is_file() for f in required)
        or len(list((out / "figures").glob("*.svg"))) != 8
    ):
        raise ValueError("incomplete C08 artifact set")
    bank = load_bank(out)
    manifest = read("model_bank_manifest")
    expected = "SYNTHETIC_ONLY" if synthetic else "PASS"
    if manifest["predecessor_check"] != expected:
        raise ValueError("evidence tier mismatch")
    exported = _read_exported_predictions(out / "predictions_tune.csv")
    metrics = read("metrics")
    if not synthetic:
        check_reference(metrics, read("support_report"), cfg)
    if set(exported.subset) != set(SUBSETS) or len(exported) != 8 * 4560:
        raise ValueError("incomplete bank export")
    raw = []
    for eid, s in specs.items():
        if s["split"] != "tune":
            continue
        obs = frames[eid]
        part = obs.iloc[3:][list(TARGETS)].copy()
        part["episode_id"] = eid
        part["source_window_id"] = s["source_window_id"]
        part["origin_s"] = obs.obs_time_s.iloc[2:-1].to_numpy(float)
        part["target_s"] = obs.obs_time_s.iloc[3:].to_numpy(float)
        part["action"] = obs.Tchws_set_CHI_commanded.iloc[3:].to_numpy()
        raw.append(part)
    raw = aligned(pd.concat(raw))
    largest = 0.0
    for h in bank:
        df = aligned(exported[exported.subset == h], raw)
        np.testing.assert_array_equal(df.logged_action_k, raw.action)
        for t in TARGETS:
            np.testing.assert_array_equal(df[t + "_truth"], raw[t])
            residual = df[t].values - raw[t].values
            v = residual[np.isfinite(residual)]
            m = metrics[h][t]
            if m["valid"] != len(v) or m["total"] != len(raw):
                raise ValueError("availability mismatch")
            measured = np.array([np.mean(abs(v)), np.sqrt(np.dot(v, v) / len(v)), np.mean(v)])
            saved = np.array([m[k] for k in ("mae", "rmse", "bias")])
            np.testing.assert_allclose(measured, saved, rtol=0, atol=cfg["numeric_atol_k"])
            largest = max(largest, float(np.max(abs(measured - saved))))
    return largest


def compare(a, b, synthetic=False):
    if a.resolve() == b.resolve():
        raise ValueError("two independent directories required")
    contract, specs, _ = checked()
    cfg = config(contract)
    frames, _ = inputs(specs, cfg, synthetic)
    deltas = [verify(folder, frames, specs, cfg, synthetic) for folder in (a, b)]

    def hashes(folder):
        return {
            str(p.relative_to(folder)): digest(p)
            for p in sorted(folder.rglob("*"))
            if p.is_file() and p != folder / "runtime.json"
        }

    first, second = hashes(a), hashes(b)
    differences = sorted(k for k in first.keys() | second.keys() if first.get(k) != second.get(k))
    print(
        json.dumps(
            dict(
                max_abs_metric_diff_k=deltas,
                sha256=first,
                differences=differences,
                excluded=["runtime.json"],
                synthetic=synthetic,
            ),
            indent=2,
        )
    )
    if differences:
        raise ValueError("replay mismatch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()
    compare(args.first, args.second, args.synthetic)
