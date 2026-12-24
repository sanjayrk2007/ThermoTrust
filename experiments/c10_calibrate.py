"""C10 read-only feasibility audit plus isolated synthetic interval demonstration."""
import argparse
import json
from pathlib import Path

import yaml
import pandas as pd
import numpy as np
from experiments.c08_verify import verify, _read_exported_predictions
from models.subsets import config

from experiments.c05_split import checked, digest
from experiments.c08_train import inputs
from experiments.c09_verify import compare_runs
from models.calibration import (MIN_WINDOWS, Group, Observation, evaluate, fit,
                                rank, training_scales)
from models.features import SUBSETS, TARGETS
from models.subsets import load_bank
from models.monitor import load_c09_config


def preflight():
    split, _, _ = checked()
    _, config_hash = load_c09_config(contract=split)
    if (split["coverage"] != .95 or split["minimum_independent_per_group"] != MIN_WINDOWS
            or split["independence_verified"] is not False):
        raise ValueError("Review changed C05 calibration contract")
    windows = split["source_window_ids"]["calibration"]
    if len(set(windows)) != len(windows):
        raise ValueError("Duplicate window")
    groups = {}
    for h in SUBSETS:
        for quality in ("clean", "degraded"):
            # Upper bound from metadata alone. No assumption of action eligibility.
            n = len(windows) if quality == "clean" else 0
            groups[h + "/" + quality + "/supported"] = dict(
                max_windows=n, minimum_shortfall=max(0, MIN_WINDOWS-n),
                rank_at_max=rank(n), verified_independent=0, quantile=None)
    return dict(checkpoint="C10", split_sha256=split["sha256"], c09_config_sha256=config_hash,
                split_file_sha256=digest(Path("data/splits.yaml")),
                evidence="METADATA_ONLY", production_intervals=False,
                calibration_csvs_opened=0, reserved_csvs_opened=0, groups=groups,
                calibration_status="BLOCKED", gate_a="BLOCKED", gate_b_signoff="PENDING",
                pooled_quantile=None, empirical_coverage=None, policy="ABSTAIN",
                targets=list(TARGETS), horizon_s=300, coverage_target=.95,
                minimum_independent_per_group=MIN_WINDOWS)


def demo(scales):
    """Artificial residuals exercise arithmetic only. No C04 observations as scores."""
    def rows(prefix, size):
        for i in range(size):
            w = f"{prefix}_{i}"
            for j, quality in enumerate(("clean", "degraded")):
                for h in SUBSETS:
                    u = (285.95, 286.15)[i % 2]
                    error = (1+j)*(i+1)/size
                    yield Observation(w, w, 300*j, 300*(j+1), Group(h, quality, "supported"),
                                      (300., 295., 286.), (300.+error, 295., 286.), u, u, 285.95)
    bank = fit(rows("mock_fit", 40), scales,
               allowed_windows={f"mock_fit_{i}" for i in range(40)}, independent=True)
    return dict(evidence="SYNTHETIC_ARITHMETIC_ONLY", pooled=bank.pooled,
                grouped={"/".join(g): q for g, q in bank.grouped.items()},
                counts={"/".join(g): n for g, n in bank.counts.items()},
                audit=bank.audit,
                scores={mode+"_"+kind: evaluate(
                    bank, rows("mock_eval", 10), evaluation_windows={f"mock_eval_{i}" for i in range(10)},
                    mode=mode, selected=kind=="selected")
                    for mode in ("pooled", "grouped") for kind in ("ordinary", "selected")})


def development_scores(pred, reasons, scales):
    """Score only matched tune observations. Never fit quantiles on these rows."""
    keys = ["episode_id", "source_window_id", "origin_s", "target_s", "hypothesis"]
    left = pred.rename(columns={"subset": "hypothesis"})
    flags = ["low_supported", "high_supported", "retained"]
    for df, cols in ((left, ["history_all_valid"]), (reasons, flags)):
        if df[keys].isna().any().any() or df.duplicated(keys).any():
            raise ValueError("Invalid development keys")
        if any(df[c].dtype != bool for c in cols):
            raise ValueError("Expected strict support flags")
    joined = left.merge(reasons[keys+flags], on=keys, how="outer", validate="1:1",
                        suffixes=("_bank", ""), indicator=True)
    if not joined["_merge"].eq("both").all() or not (joined.target_s-joined.origin_s).eq(300).all():
        raise ValueError("Inconsistent C08/C09 origin sets or horizons")
    if not joined.groupby(keys[:-1]).size().eq(len(SUBSETS)).all() or set(joined.hypothesis) != set(SUBSETS):
        raise ValueError("Incomplete hypothesis bank")
    for flag in flags[:2]:
        if not joined[flag].eq(joined[flag+"_bank"]).all():
            raise ValueError("C08/C09 candidate support disagreement")
    joined["eligible"] = (joined.retained & joined.history_all_valid &
        ((joined.logged_action_k.eq(285.95) & joined.low_supported) |
         (joined.logged_action_k.eq(286.15) & joined.high_supported)))
    report = {}
    for h, part in joined.groupby("hypothesis", sort=True):
        valid = part.loc[part.eligible]
        truth = valid[[t+"_truth" for t in TARGETS]].to_numpy(float)
        pred_k = valid[list(TARGETS)].to_numpy(float)
        z = np.abs(truth-pred_k) / scales
        if not np.isfinite(z).all():
            raise ValueError("Invalid matched development residual")
        maxima = valid.assign(score=z.max(axis=1)).groupby("source_window_id").score.max()
        report[h] = dict(origins=len(part), eligible=len(valid), windows=len(maxima),
                         window_maxima=maxima.to_dict(),
                         matched_action_counts={str(a):int(valid.logged_action_k.eq(a).sum())
                                                for a in (285.95, 286.15)})
    return dict(scope="TUNE_DIAGNOSTIC_ONLY", calibration_contribution=0,
                per_member=report, all_eight_matched=int(joined.groupby(keys[:-1]).eligible.all().sum()))


def run(out, *, c09=None, bank=None, synthetic=False):
    report = preflight()
    if bool(bank) != bool(c09):
        raise ValueError("Supply both --bank and two --c09 directories")
    scales = (1., 1., 1.)
    if c09:
        report["predecessor"] = compare_runs(*c09)
        rules = json.loads((c09[0]/"rules_manifest.json").read_text())
        predecessor = json.loads((bank/"model_bank_manifest.json").read_text())
        tier = "SYNTHETIC_ONLY" if synthetic else "EXPLORATORY_REAL_DEV"
        if rules["evidence_tier"] != tier or predecessor["predecessor_check"] != (
                "SYNTHETIC_ONLY" if synthetic else "PASS"):
            raise ValueError("Evidence tier mismatch")
        load_bank(bank)
        for folder in c09:
            run_info = json.loads((folder/"runtime.json").read_text())
            if (rules["bank_manifest_sha256"] != digest(bank/"model_bank_manifest.json")
                    or predecessor["provenance"] != run_info["provenance"]):
                raise ValueError("Incorrect C08 bank for C09")
        if not synthetic and rules["rules_sha256"] != yaml.safe_load(
                Path("handoffs/C09A.yaml").read_text())["c09_rules_sha256"]:
            raise ValueError("C09 rules mismatch against C09A")
        contract, specs, _ = checked()
        frames, provenance = inputs(specs, config(contract), synthetic)
        if provenance != predecessor["provenance"]:
            raise ValueError("Input mismatch")
        scales = training_scales({k:v for k,v in frames.items() if specs[k]["split"]=="train"}, specs)
        report["c08_metric_max_error"] = verify(bank, frames, specs, config(contract), synthetic)
        report["development"] = development_scores(
            _read_exported_predictions(bank/"predictions_tune.csv"),
            pd.read_csv(c09[0]/"per_origin_reason_log.csv"), scales)
        report.update(evidence=tier+"_PREFLIGHT", c09_rules_sha256=rules["rules_sha256"],
                      bank_sha256=digest(bank/"model_bank_manifest.json"),
                      train_only_scale_k=dict(zip(TARGETS, scales)))
    if synthetic:
        report["software_demo"] = demo(scales)
    out.mkdir(parents=True, exist_ok=False)
    (out/"calibration_manifest.json").write_text(
        json.dumps(report, sort_keys=True, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--bank", type=Path)
    parser.add_argument("--c09", type=Path, nargs=2)
    args = parser.parse_args()
    result = run(**vars(args))
    print(result["evidence"], result["calibration_status"], result["policy"])
