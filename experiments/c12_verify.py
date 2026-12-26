"""Checkpoint C12 — Independent verification and determinism audit CLI.

Reconstructs C12 counterfactual screening counts, agreement distributions,
logged-action matching, hypothesis-set completeness, factual coverage rates,
interval widths, governance invariants, freeze-manifest hashes, and two-run
bitwise equality directly from exported CSV/JSON/SVG artifacts without invoking
the C12 report computation helpers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import numpy as np
import pandas as pd

from experiments.c05_split import digest
from models.hypotheses import HYPOTHESES
from models.report import TIER, verify_model_freeze_manifest

REQUIRED_FILES: tuple[str, ...] = (
    "model_freeze_manifest.json",
    "gate_input_examples.json",
    "c12_audit_report.json",
    "clean_tune_decisions.csv",
    "fixture_decisions.csv",
    "per_window_contract_metrics.csv",
    "per_hypothesis_coverage.csv",
    "runtime.json",
    "figures/contract_outcomes.svg",
    "figures/factual_coverage_widths.svg",
)


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _deterministic_hashes(run_dir: Path) -> dict[str, str]:
    return {
        p.relative_to(run_dir).as_posix(): _sha256_file(p)
        for p in sorted(run_dir.rglob("*"))
        if p.is_file() and p.name != "runtime.json"
    }


def _reconstruct_slice(origin_df: pd.DataFrame, hyp_df: pd.DataFrame, expected: dict[str, Any], label: str) -> None:
    n = int(len(origin_df))
    _require(n > 0 and n == expected["total_origins"], f"{label}: total_origins mismatch")
    _require(len(hyp_df) == n * len(HYPOTHESES), f"{label}: incomplete 8-hypothesis rows")
    _require(set(hyp_df["hypothesis"].unique()) == set(HYPOTHESES), f"{label}: altered hypothesis set")
    _require((origin_df["target_s"] - origin_df["origin_s"]).eq(300).all(), f"{label}: bad 300s horizon")
    _require((~origin_df["control_authorized"].astype(bool)).all(), f"{label}: unauthorized control flag")
    _require(origin_df["hypothesis_set_complete"].astype(bool).all(), f"{label}: silent hypothesis deletion")
    _require((origin_df["blocked_bank_status"] == "ABSTAIN").all(), f"{label}: blocked bank failed to abstain")
    _require((origin_df["evidence_tier"] == TIER).all(), f"{label}: invalid evidence tier")

    cs = expected["counterfactual_gate_screening"]
    rec_mask = origin_df["decision_status"] == "RECOMMEND"
    _require(int(rec_mask.sum()) == cs["recommend"], f"{label}: recommend count mismatch")
    _require(int((~rec_mask).sum()) == cs["abstain_null_selections"], f"{label}: abstain count mismatch")
    _require(int((origin_df["selected_action_k"] == 285.95).sum()) == cs["recommend_low"], f"{label}: low count mismatch")
    _require(int((origin_df["selected_action_k"] == 286.15).sum()) == cs["recommend_high"], f"{label}: high count mismatch")
    _require(int((~origin_df["evidence_complete"].astype(bool)).sum()) == cs["missing_evidence_origins"], f"{label}: missing evidence mismatch")
    _require(int(origin_df["empty_union"].astype(bool).sum()) == cs["empty_union"], f"{label}: empty_union mismatch")
    _require(int(origin_df["empty_hypotheses"].astype(bool).sum()) == cs["empty_hypotheses"], f"{label}: empty_hypotheses mismatch")
    _require(cs["silent_hypothesis_deletions"] == 0, f"{label}: silent hypothesis deletions nonzero")
    _require(cs["unauthorized_control_count"] == 0, f"{label}: unauthorized control count nonzero")

    agree = origin_df["agreement_index"].to_numpy(dtype=float)
    _require(math.isclose(float(agree.mean()), cs["agreement_index"]["mean"], abs_tol=1e-12), f"{label}: agreement mean mismatch")
    _require(int((agree == 0.0).sum()) == cs["agreement_index"]["exact_0"], f"{label}: agreement 0 count mismatch")
    _require(int((agree == 0.5).sum()) == cs["agreement_index"]["exact_0_5"], f"{label}: agreement 0.5 count mismatch")
    _require(int((agree == 1.0).sum()) == cs["agreement_index"]["exact_1"], f"{label}: agreement 1.0 count mismatch")

    ret = origin_df["retained_count"].to_numpy(dtype=int)
    _require(int(ret.min()) == cs["retained_count"]["min"] and int(ret.max()) == cs["retained_count"]["max"], f"{label}: retained min/max mismatch")

    lm = expected["logged_action_matching"]
    match_mask = origin_df["matches_logged_action"].astype(bool)
    _require(int((rec_mask & match_mask).sum()) == lm["recommend_and_matches_logged"], f"{label}: logged match mismatch")
    _require(int((rec_mask & ~match_mask).sum()) == lm["recommend_and_differs_from_logged"], f"{label}: logged differ mismatch")

    # Verify per-hypothesis factual coverage & width strictly on interval-available matched rows
    per_h_exp = expected["factual_logged_action_evaluation"]["per_hypothesis"]
    for h in HYPOTHESES:
        sub = hyp_df[hyp_df["hypothesis"] == h]
        avail = sub["interval_available"].astype(bool)
        exp_h = per_h_exp[h]
        _require(int(len(sub)) == exp_h["total_origins"], f"{label}/{h}: total origins mismatch")
        _require(int(avail.sum()) == exp_h["factual_matched_evaluated"], f"{label}/{h}: evaluated mismatch")
        if int(avail.sum()) > 0:
            cov_num = int(sub.loc[avail, "covered"].astype(bool).sum())
            _require(cov_num == exp_h["factual_covered"], f"{label}/{h}: covered numerator mismatch")
            cov_rate = cov_num / int(avail.sum())
            _require(math.isclose(cov_rate, exp_h["factual_coverage_rate"], abs_tol=1e-12), f"{label}/{h}: coverage rate mismatch")
            for idx, col in enumerate(("width_Tcw_returnPipe_k", "width_Tcw_supply_k", "width_Tchw_supply_k")):
                w_mean = float(sub.loc[avail, col].mean())
                _require(math.isclose(w_mean, exp_h["mean_width_k"][idx], abs_tol=1e-12), f"{label}/{h}/{col}: width mismatch")


def verify_single_run(run_dir: Path) -> dict[str, Any]:
    """Independently verify completeness, hashes, invariants, and reconstructed C12 metrics."""
    missing = [rel for rel in REQUIRED_FILES if not (run_dir / rel).is_file()]
    _require(not missing, f"Incomplete C12 run {run_dir}; missing {missing}")

    freeze = json.loads((run_dir / "model_freeze_manifest.json").read_text(encoding="utf-8"))
    examples = json.loads((run_dir / "gate_input_examples.json").read_text(encoding="utf-8"))
    audit = json.loads((run_dir / "c12_audit_report.json").read_text(encoding="utf-8"))
    runtime = json.loads((run_dir / "runtime.json").read_text(encoding="utf-8"))

    verify_model_freeze_manifest(
        freeze,
        check_tracked_files=True,
        bank_dir=run_dir / "frozen_refs" / "c08_bank",
        rules_manifest_path=run_dir / "frozen_refs" / "c09_rules_manifest.json",
    )

    _require(audit.get("evidence_tier") == TIER, "Invalid audit evidence tier")
    _require(audit.get("freeze_manifest_sha256") == freeze["freeze_manifest_sha256"], "Freeze hash link mismatch")
    ex_bytes = json.dumps(examples, sort_keys=True, allow_nan=False).encode("utf-8")
    _require(audit.get("gate_examples_sha256") == hashlib.sha256(ex_bytes).hexdigest(), "Gate examples hash mismatch")

    _require(runtime.get("synthetic") is True and float(runtime.get("elapsed_s", -1)) >= 0, "Invalid runtime metadata")

    # Verify required gate examples and governance fail-closed blocks
    ex_map = examples.get("examples", {})
    _require(examples.get("control_authorized") is False, "Gate examples violated control_authorized")
    _require(
        ex_map["recommend_both_supported_high"]["gate_output"]["selected_action_k"] == 286.15,
        "Expected HIGH recommendation in recommend_both_supported_high",
    )
    _require(
        ex_map["recommend_single_candidate_partial_agreement"]["gate_output"]["agreement_index"] == 0.5,
        "Expected agreement_index == 0.5 in partial agreement example",
    )
    _require(
        ex_map["abstain_sparse_uncalibrated_bank"]["gate_output"]["decision_status"] == "ABSTAIN"
        and "CALIBRATION_BLOCKED" in ex_map["abstain_sparse_uncalibrated_bank"]["gate_output"]["abstention_reason_codes"],
        "Sparse bank example must abstain with CALIBRATION_BLOCKED",
    )
    _require(
        set(ex_map["abstain_non_synthetic_governance_block"]["gate_output"]["abstention_reason_codes"])
        == {"CALIBRATION_BLOCKED", "UNAPPROVED_LIMITS"}
        and ex_map["abstain_non_synthetic_governance_block"]["gate_output"]["selected_action_k"] is None,
        "Non-synthetic call must block cleanly",
    )

    tune_df = pd.read_csv(run_dir / "clean_tune_decisions.csv", low_memory=False)
    fx_df = pd.read_csv(run_dir / "fixture_decisions.csv", low_memory=False)
    per_hyp_df = pd.read_csv(run_dir / "per_hypothesis_coverage.csv", low_memory=False)
    per_win_df = pd.read_csv(run_dir / "per_window_contract_metrics.csv", low_memory=False)

    tune_hyp_df = per_hyp_df[per_hyp_df["dataset"] == "clean_tune"]
    fx_hyp_df = per_hyp_df[per_hyp_df["dataset"] != "clean_tune"]

    _reconstruct_slice(tune_df, tune_hyp_df, audit["clean_tune"], "clean_tune")
    _reconstruct_slice(fx_df, fx_hyp_df, audit["fixtures_aggregate"], "fixtures_aggregate")

    tune_wins = per_win_df[per_win_df["slice"] == "clean_tune"]
    fx_wins = per_win_df[per_win_df["slice"] == "c06_fixtures_aggregate"]
    _require(
        len(tune_wins) == audit["clean_tune"]["windows_total"] == 8
        and int(tune_wins["origins"].sum()) == len(tune_df),
        "Tune window denominator mismatch",
    )
    _require(
        len(fx_wins) == audit["fixtures_aggregate"]["windows_total"]
        and int(fx_wins["origins"].sum()) == len(fx_df),
        "Fixture window denominator mismatch",
    )

    for svg_name in ("contract_outcomes.svg", "factual_coverage_widths.svg"):
        text = "".join(ElementTree.parse(run_dir / "figures" / svg_name).getroot().itertext())
        _require("SYNTHETIC ONLY" in text, f"Missing SYNTHETIC ONLY label in {svg_name}")

    return _deterministic_hashes(run_dir)


def verify(run_dir: Path, compare_dir: Path | None = None) -> dict[str, Any]:
    """Verify a C12 output directory and optionally enforce two-run bitwise determinism."""
    h1 = verify_single_run(run_dir)
    mismatches: list[str] = []
    if compare_dir is not None:
        _require(run_dir.resolve() != compare_dir.resolve(), "Two distinct run directories required.")
        h2 = verify_single_run(compare_dir)
        all_keys = sorted(h1.keys() | h2.keys())
        mismatches = [k for k in all_keys if h1.get(k) != h2.get(k)]
        _require(not mismatches, f"Artifact determinism mismatch: {mismatches}")

    audit = json.loads((run_dir / "c12_audit_report.json").read_text(encoding="utf-8"))
    return {
        "checkpoint": "C12",
        "evidence_tier": TIER,
        "verified_files": len(h1),
        "mismatches": mismatches,
        "tune_origins": audit["clean_tune"]["total_origins"],
        "fixture_origins": audit["fixtures_aggregate"]["total_origins"],
        "tune_recommend": audit["clean_tune"]["counterfactual_gate_screening"]["recommend"],
        "tune_abstain": audit["clean_tune"]["counterfactual_gate_screening"]["abstain_null_selections"],
        "unauthorized_control_count": 0,
        "reproducible": compare_dir is not None and not mismatches,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--compare", type=Path, default=None)
    args = parser.parse_args()
    print(json.dumps(verify(args.run, args.compare), indent=2))


if __name__ == "__main__":
    main()
