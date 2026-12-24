"""Independent verification & determinism audit for C09A outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from experiments.c05_split import checked, digest
from models.features import TARGETS
from models.monitor_diagnostics import (
    C09AMethodRules,
    DEFAULT_C09A_PROTOCOL,
    analyze_m2_support_breakdown,
    analyze_residual_masking_for_fixture,
    analyze_temporal_detection_for_fixture,
    load_c09a_protocol,
)
from models.quality_fixtures import load_and_validate_quality_manifest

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
    "m2_support_breakdown.json",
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


def _values_equal(a: Any, b: Any, *, atol: float = 1e-10) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=atol)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_values_equal(x, y, atol=atol) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a.keys()) == set(b.keys()) and all(_values_equal(a[k], b[k], atol=atol) for k in a)
    return a == b


def _validate_origin_frame(
    df: pd.DataFrame,
    label: str,
    specs: dict[str, Any],
    *,
    keys: list[str],
    horizon_s: float = 300.0,
    clock_tol_s: float = 1e-6,
) -> None:
    missing_cols = [c for c in keys if c not in df.columns]
    if missing_cols:
        raise ValueError(f"{label} missing required key columns: {missing_cols}")
    if df[keys].isna().any().any():
        raise ValueError(f"{label} contains null values in key columns.")
    if df.duplicated(keys).any():
        raise ValueError(f"Duplicate origin keys detected in {label}.")
    dt = df["target_s"].astype(float) - df["origin_s"].astype(float)
    if not np.allclose(dt.to_numpy(dtype=float), horizon_s, rtol=0.0, atol=clock_tol_s):
        raise ValueError(f"Altered forecast horizon/timing in {label}: expected {horizon_s} s.")
    ep_map = df["episode_id"].astype(str).map(lambda e: str(specs[e]["source_window_id"]) if e in specs else None)
    if ep_map.isna().any() or not (ep_map == df["source_window_id"].astype(str)).all():
        raise ValueError(f"Episode/source_window_id mismatch in {label}.")


def verify_single_run(
    out_dir: Path,
    *,
    protocol_path: Path = DEFAULT_C09A_PROTOCOL,
    quality_manifest_path: Path = Path("data/quality_manifest.yaml"),
) -> dict[str, Any]:
    """Independently verify C09A artifact integrity, protocol hashes, and primary metrics."""
    missing = [f for f in REQUIRED_FILES if not (out_dir / f).is_file()]
    if missing:
        raise ValueError(f"Incomplete C09A output directory {out_dir}; missing: {missing}")

    contract, specs, _ = checked()
    _, proto_sha = load_c09a_protocol(protocol_path, contract=contract)

    rules_manifest = json.loads((out_dir / "c09a_rules_manifest.json").read_text(encoding="utf-8"))
    method_comp = json.loads((out_dir / "method_comparison.json").read_text(encoding="utf-8"))
    temporal = json.loads((out_dir / "temporal_detection.json").read_text(encoding="utf-8"))
    masking = json.loads((out_dir / "residual_masking.json").read_text(encoding="utf-8"))
    support_elig = json.loads((out_dir / "support_eligibility.json").read_text(encoding="utf-8"))
    m2_bd = json.loads((out_dir / "m2_support_breakdown.json").read_text(encoding="utf-8"))
    static_vs_dyn = json.loads((out_dir / "static_vs_dynamic.json").read_text(encoding="utf-8"))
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

    # Load and strictly validate origin-level CSVs
    clean_df = pd.read_csv(out_dir / "clean_tune_diagnostics.csv")
    fx_df = pd.read_csv(out_dir / "fixture_diagnostics.csv")
    win_df = pd.read_csv(out_dir / "per_window_comparison.csv")

    clean_keys = ["episode_id", "source_window_id", "origin_step_idx", "origin_s", "target_s"]
    fx_keys = ["fixture_id"] + clean_keys
    _validate_origin_frame(clean_df, "clean_tune_diagnostics.csv", specs, keys=clean_keys)
    _validate_origin_frame(fx_df, "fixture_diagnostics.csv", specs, keys=fx_keys)

    expected_tune_eps = sorted(contract["episode_ids"]["tune"])
    if len(clean_df) != 4560 or sorted(clean_df["episode_id"].unique()) != expected_tune_eps:
        raise ValueError(f"Unexpected clean tune membership or row count: {len(clean_df)}")
    if not clean_df.groupby("episode_id").size().eq(285).all():
        raise ValueError("Clean tune episodes must each contain exactly 285 origin rows.")
    if sorted(clean_df["source_window_id"].unique()) != sorted(contract["source_window_ids"]["tune"]):
        raise ValueError("Clean tune source window mismatch.")
    if sorted(win_df["source_window_id"].unique()) != sorted(contract["source_window_ids"]["tune"]):
        raise ValueError("Per-window comparison missing tune windows.")

    # Validate exact fixture identities and active-window boundaries from frozen quality manifest
    q_manifest = load_and_validate_quality_manifest(quality_manifest_path)
    expected_fxs = {
        fx.fixture_id: fx
        for fx in q_manifest["fixtures"]
        if fx.reliability_role == "unreliable_single_sensor" and fx.split == "tune"
    }
    if set(fx_df["fixture_id"].unique()) != set(expected_fxs.keys()):
        raise ValueError("Fixture identities in fixture_diagnostics.csv do not match frozen manifest.")

    recomputed_temporal: list[dict[str, Any]] = []
    recomputed_masking: list[dict[str, Any]] = []
    for fid, fx in sorted(expected_fxs.items()):
        part = fx_df[fx_df["fixture_id"] == fid].copy()
        if len(part) != 285 or not part["origin_step_idx"].nunique() == 285:
            raise ValueError(f"Fixture {fid} must have exactly 285 unique origin steps.")
        if not part["episode_id"].eq(fx.source_episode_id).all():
            raise ValueError(f"Fixture {fid} episode_id mismatch against frozen manifest.")
        if not part["source_window_id"].eq(fx.source_window_id).all():
            raise ValueError(f"Fixture {fid} source_window_id mismatch against frozen manifest.")
        if not part["origin_step_idx"].between(2, 286).all():
            raise ValueError(f"Fixture {fid} contains out-of-range origin_step_idx.")
        exp_active = part["origin_step_idx"].between(fx.start_step, fx.end_step, inclusive="left")
        if not exp_active.equals(part["is_active_window"].astype(bool)):
            raise ValueError(f"Inconsistent active-window boundary in fixture {fid}.")

        c_part = clean_df[clean_df["episode_id"] == fx.source_episode_id].copy()
        fx_meta = {
            "fixture_id": fx.fixture_id,
            "affected_sensor": fx.affected_sensor,
            "transformation_type": fx.transformation_type,
            "start_step": fx.start_step,
            "end_step": fx.end_step,
        }
        recomputed_temporal.append(analyze_temporal_detection_for_fixture(c_part, part, fx_meta))
        recomputed_masking.append(analyze_residual_masking_for_fixture(c_part, part, fx_meta))

    # Reconstruct active-event and clean alarm counts + detection/latency classification
    active_df = fx_df[fx_df["is_active_window"].astype(bool)].copy()
    paired = active_df.merge(clean_df, on=clean_keys, suffixes=("", "_clean"), validate="m:1")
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
        re_raw = int(paired[col].astype(bool).sum())
        if re_raw != mc["active_dirty_alarms"]:
            raise ValueError(f"Raw active alarm mismatch for {m_name}: {re_raw} != {mc['active_dirty_alarms']}")
        re_inc = int((paired[col].astype(bool) & ~paired[f"{col}_clean"].astype(bool)).sum())
        if re_inc != mc["active_incremental_alarms"]:
            raise ValueError(f"Active incremental alarm mismatch for {m_name}: {re_inc} != {mc['active_incremental_alarms']}")
        re_fx_det = sum(1 for fx_t in recomputed_temporal if fx_t["methods"][m_name]["active_detected"])
        if re_fx_det != mc["fixtures_detected"]:
            raise ValueError(f"Fixture detection count mismatch for {m_name}: {re_fx_det} != {mc['fixtures_detected']}")

    # Independently verify every fixture's temporal detection & latency JSON
    exp_temp_by_id = {x["fixture_id"]: x for x in recomputed_temporal}
    act_temp_by_id = {x["fixture_id"]: x for x in temporal["fixtures"]}
    if set(exp_temp_by_id.keys()) != set(act_temp_by_id.keys()):
        raise ValueError("temporal_detection.json fixture set mismatch.")
    for fid, exp_t in exp_temp_by_id.items():
        if not _values_equal(exp_t, act_temp_by_id[fid]):
            raise ValueError(f"temporal_detection.json classification/latency mismatch for {fid}.")

    # Independently verify corrected residual masking statistics
    exp_mask_by_id = {x["fixture_id"]: x for x in recomputed_masking}
    act_mask_by_id = {x["fixture_id"]: x for x in masking["fixtures"]}
    if set(exp_mask_by_id.keys()) != set(act_mask_by_id.keys()):
        raise ValueError("residual_masking.json fixture set mismatch.")
    for fid, exp_m in exp_mask_by_id.items():
        if not _values_equal(exp_m, act_mask_by_id[fid]):
            raise ValueError(f"residual_masking.json statistic mismatch for {fid}.")

    # Independently verify predictor-specific M2 support breakdown (FIX 2)
    re_m2_bd = analyze_m2_support_breakdown(clean_df, fx_df)
    if not _values_equal(re_m2_bd, m2_bd):
        raise ValueError("m2_support_breakdown.json does not match independent reconstruction.")

    # Verify static vs dynamic status contract (FIX 1: never fabricated zeros)
    if static_vs_dyn.get("status") not in ("VERIFIED_INDEPENDENT", "UNAVAILABLE"):
        raise ValueError(f"Invalid static_vs_dynamic.json status: {static_vs_dyn.get('status')!r}")
    if static_vs_dyn["status"] == "VERIFIED_INDEPENDENT":
        b = static_vs_dyn["B_static_all_eight"]
        c = static_vs_dyn["C_frozen_dynamic_c09"]
        d = static_vs_dyn["delta_dynamic_minus_static"]
        if b["n_origins"] != 4560 or c["n_origins"] != 4560:
            raise ValueError("static_vs_dynamic.json origin count mismatch.")
        for k in ("common_low", "common_high", "common_both", "common_any", "common_neither", "abstention"):
            if d[k] != c[k] - b[k]:
                raise ValueError(f"static_vs_dynamic.json delta mismatch for {k}.")
    elif not runtime["synthetic"]:
        raise ValueError("Real-data C09A verification requires VERIFIED_INDEPENDENT static_vs_dynamic.json.")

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
