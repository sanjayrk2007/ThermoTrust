"""Independent verification & determinism audit for C09A outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from experiments.c05_split import checked, digest
from models.monitor_diagnostics import C09AMethodRules, DEFAULT_C09A_PROTOCOL, load_c09a_protocol

REQUIRED_FILES: tuple[str, ...] = (
    "threshold_decomposition.json",
    "threshold_decomposition_summary.csv",
    "c09a_rules_manifest.json",
    "clean_tune_diagnostics.csv",
    "fixture_diagnostics.csv",
    "residual_masking.json",
    "temporal_detection.json",
    "method_comparison.json",
    "per_window_comparison.csv",
    "support_eligibility.json",
    "static_vs_dynamic.json",
    "runtime.json",
    "figures/fig1_training_residual_distributions.svg",
    "figures/fig2_per_target_residual_decomposition.svg",
    "figures/fig3_clean_vs_corrupted_trajectories.svg",
    "figures/fig4_autoregressive_masking.svg",
    "figures/fig5_alarm_sensitivity_tradeoff.svg",
    "figures/fig6_detection_delay.svg",
    "figures/fig7_hypothesis_retention.svg",
    "figures/fig8_support_eligibility.svg",
    "figures/fig9_static_vs_dynamic_availability.svg",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_single_run(out_dir: Path, *, protocol_path: Path = DEFAULT_C09A_PROTOCOL) -> dict[str, Any]:
    """Independently verify C09A artifact integrity, protocol hashes, and primary metrics."""
    missing = [f for f in REQUIRED_FILES if not (out_dir / f).is_file()]
    if missing:
        raise ValueError(f"Incomplete C09A output directory {out_dir}; missing: {missing}")

    contract, _, _ = checked()
    _, proto_sha = load_c09a_protocol(protocol_path, contract=contract)

    rules_manifest = json.loads((out_dir / "c09a_rules_manifest.json").read_text(encoding="utf-8"))
    method_comp = json.loads((out_dir / "method_comparison.json").read_text(encoding="utf-8"))
    temporal = json.loads((out_dir / "temporal_detection.json").read_text(encoding="utf-8"))
    support_elig = json.loads((out_dir / "support_eligibility.json").read_text(encoding="utf-8"))
    thresh = json.loads((out_dir / "threshold_decomposition.json").read_text(encoding="utf-8"))
    runtime = json.loads((out_dir / "runtime.json").read_text(encoding="utf-8"))

    if rules_manifest["protocol_sha256"] != proto_sha or method_comp["protocol_sha256"] != proto_sha:
        raise ValueError("Protocol SHA-256 mismatch in saved C09A artifacts.")
    expected_tier = "SYNTHETIC_ONLY" if runtime["synthetic"] else "EXPLORATORY_REAL_DEV"
    if rules_manifest["evidence_tier"] != expected_tier or method_comp["evidence_tier"] != expected_tier:
        raise ValueError("Evidence tier mismatch across C09A artifacts.")

    # Verify rules hash recomputation
    rules_obj = C09AMethodRules(**rules_manifest["rules"])
    if rules_obj.with_hash().rules_sha256 != rules_manifest["rules"]["rules_sha256"]:
        raise ValueError("Corrupt C09A rules manifest SHA-256.")

    # Independently recompute primary counts from exported CSVs
    clean_df = pd.read_csv(out_dir / "clean_tune_diagnostics.csv")
    fx_df = pd.read_csv(out_dir / "fixture_diagnostics.csv")
    win_df = pd.read_csv(out_dir / "per_window_comparison.csv")

    if len(clean_df) != 4560:
        raise ValueError(f"Expected 4,560 clean tune origins, got {len(clean_df)}")
    if sorted(clean_df["source_window_id"].unique()) != sorted(contract["source_window_ids"]["tune"]):
        raise ValueError("Clean tune source window mismatch.")
    if sorted(win_df["source_window_id"].unique()) != sorted(contract["source_window_ids"]["tune"]):
        raise ValueError("Per-window comparison missing tune windows.")
    if fx_df["fixture_id"].nunique() != 7:
        raise ValueError(f"Expected 7 intentional tune fixtures, got {fx_df['fixture_id'].nunique()}")

    # Verify active-event counts and incremental alarms independently
    active_df = fx_df[fx_df["is_active_window"].astype(bool)].copy()
    keys = ["episode_id", "source_window_id", "origin_step_idx", "origin_s", "target_s"]
    paired = active_df.merge(clean_df, on=keys, suffixes=("", "_clean"), validate="m:1")
    if len(paired) != len(active_df):
        raise ValueError("Incomplete active fixture pairing against clean tune origins.")

    for m_name, col in (
        ("M0_frozen_c09", "m0_alarm"),
        ("M1_channel_specific", "m1_alarm"),
        ("M2_omit_one_cross_pred", "m2_alarm"),
        ("M3_ewma_signed", "m3_alarm"),
        ("M4_cusum_two_sided", "m4_alarm"),
    ):
        mc = method_comp["methods"][m_name]
        re_clean = int(clean_df[col].astype(bool).sum())
        if re_clean != mc["clean_tune_alarms"]:
            raise ValueError(f"Clean alarm count mismatch for {m_name}: {re_clean} != {mc['clean_tune_alarms']}")
        re_inc = int((paired[col].astype(bool) & ~paired[f"{col}_clean"].astype(bool)).sum())
        if re_inc != mc["active_incremental_alarms"]:
            raise ValueError(f"Active incremental alarm mismatch for {m_name}: {re_inc} != {mc['active_incremental_alarms']}")
        re_fx_det = sum(1 for fx in temporal["fixtures"] if fx["methods"][m_name]["active_detected"])
        if re_fx_det != mc["fixtures_detected"]:
            raise ValueError(f"Fixture detection count mismatch for {m_name}: {re_fx_det} != {mc['fixtures_detected']}")

    # Verify support eligibility counts
    re_valid_clean = int((clean_df["m0_evidence_availability"] == "VALID").sum())
    if re_valid_clean != support_elig["clean_tune_h0_effective_exclusion_opportunities"]:
        raise ValueError("Clean VALID exclusion opportunities mismatch.")
    re_valid_act = int((active_df["m0_evidence_availability"] == "VALID").sum())
    if re_valid_act != support_elig["active_fixture_h0_effective_exclusion_opportunities"]:
        raise ValueError("Active fixture VALID exclusion opportunities mismatch.")

    # Verify threshold decomposition exact reconstruction against frozen C09 rules
    if not thresh["scale_estimator_finding"]["exact_reconstruction_verified"]:
        raise ValueError("C09 threshold reconstruction did not match within 1e-10.")

    det_hashes = {rel: _sha256(out_dir / rel) for rel in REQUIRED_FILES if rel != "runtime.json"}
    return {
        "verified": True,
        "evidence_tier": expected_tier,
        "clean_tune_origins": int(len(clean_df)),
        "active_fixture_origins": int(len(active_df)),
        "deterministic_file_hashes": det_hashes,
    }


def compare_runs(dir_a: Path, dir_b: Path, *, protocol_path: Path = DEFAULT_C09A_PROTOCOL) -> dict[str, Any]:
    if dir_a.resolve() == dir_b.resolve():
        raise ValueError("Two distinct directories are required for comparison.")
    res_a = verify_single_run(dir_a, protocol_path=protocol_path)
    res_b = verify_single_run(dir_b, protocol_path=protocol_path)
    mismatches = [
        rel for rel in res_a["deterministic_file_hashes"]
        if res_a["deterministic_file_hashes"][rel] != res_b["deterministic_file_hashes"][rel]
    ]
    if mismatches:
        raise ValueError(f"Non-deterministic outputs across {dir_a} and {dir_b}: {mismatches}")
    return {
        "reproducible": True,
        "evidence_tier": res_a["evidence_tier"],
        "compared_files": len(res_a["deterministic_file_hashes"]),
        "mismatches": [],
        "clean_tune_origins": res_a["clean_tune_origins"],
        "active_fixture_origins": res_a["active_fixture_origins"],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dirs", nargs="+", type=Path)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_C09A_PROTOCOL)
    args = parser.parse_args(argv)
    if len(args.dirs) == 1:
        out = verify_single_run(args.dirs[0], protocol_path=args.protocol)
        print(json.dumps({k: v for k, v in out.items() if k != "deterministic_file_hashes"}, indent=2))
        return 0
    if len(args.dirs) == 2:
        out = compare_runs(args.dirs[0], args.dirs[1], protocol_path=args.protocol)
        print(json.dumps(out, indent=2))
        return 0
    raise SystemExit("Pass either 1 directory (verify) or 2 directories (verify & compare).")


if __name__ == "__main__":
    raise SystemExit(main())
