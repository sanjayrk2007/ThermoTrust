"""C10A Phase D — Hydraulic coupling audit, safe parameter export & pilot planner.

Strictly read-only with respect to upstream and protected splits.
NEVER executes real FMU simulations or opens calibration/fresh_reserved/excluded CSVs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from plant.hydraulic_head import (
    CP_WATER_J_PER_KG_K,
    PINNED_MLP_SHA256,
    ModelUnavailableError,
    extract_head_mlp_safely,
    sha256_file,
)

DEFAULT_CONFIG = Path("configs/c10a_hydraulic.yaml")


def export_local_params(cfg: dict[str, Any]) -> dict[str, Any]:
    """Safely extract upstream mlp.pth into local gitignored NPZ (no pickle.load)."""
    um = cfg["upstream_model"]
    pth = Path(um["path"])
    out_npz = Path(um["exported_local_npz"])
    try:
        params = extract_head_mlp_safely(pth, expected_sha256=um["sha256"])
        params.save_npz(out_npz)
        return {
            "status": "EXTRACTED_SAFELY_NO_PICKLE",
            "source_path": str(pth),
            "source_sha256": params.source_sha256,
            "exported_npz": str(out_npz),
            "exported_npz_sha256": sha256_file(out_npz),
            "in_min": params.in_min.tolist(),
            "in_max": params.in_max.tolist(),
            "out_low": params.out_low,
            "out_high": params.out_high,
            "torch_load_used": False,
            "pickle_load_used": False,
        }
    except ModelUnavailableError as exc:
        return {
            "status": "MODEL_UNAVAILABLE",
            "reason": str(exc),
            "torch_load_used": False,
            "pickle_load_used": False,
        }


def compute_algebraic_sensitivity(cfg: dict[str, Any]) -> dict[str, Any]:
    """Independently compute power-coefficient sensitivity on the 26 train windows.

    In __calc_Mcw = Mchw + P_chillers_sum / (4200 * (Tchw_r - Tchws_set_CHI)),
    the power-dependent coefficient is c = 1 / (4200 * (Tchw_r - Tchws_set_CHI)).
    Replacing recorded Tchws_set_CHI with candidate u changes c by:
      rel_change = |c(u) - c(rec)| / |c(rec)| = |u - rec| / |Tchw_r - u|.
    """
    splits = yaml.safe_load(Path("data/splits.yaml").read_text())
    ep_exp = yaml.safe_load(Path("data/episode_manifest_expanded.yaml").read_text())
    win_lookup = {str(w["source_window_id"]): w for w in ep_exp["source_windows"]}
    train_ids = sorted(splits["source_window_ids"]["train"])

    actions = pd.read_csv(
        "upstream/alpha/Resources/Initialization_actions.csv",
        usecols=["time", "Tchws_set_CHI"],
    )
    dist = pd.read_csv(
        "upstream/alpha/Resources/Disturbance.csv",
        usecols=["time", "Tchw_r", "Mchw"],
    )
    merged = actions.merge(dist, on="time", how="inner", validate="1:1")

    parts = []
    for wid in train_ids:
        spec = win_lookup[wid]
        s = float(spec["start_time_s"])
        steps = int(spec.get("steps", 288))
        sub = merged[(merged["time"] >= s) & (merged["time"] < s + steps * 300.0)].copy()
        assert len(sub) == steps
        parts.append(sub)
    df = pd.concat(parts, ignore_index=True)

    rec = df["Tchws_set_CHI"].to_numpy(dtype=float)
    t_ret = df["Tchw_r"].to_numpy(dtype=float)
    dt_rec = t_ret - rec
    assert np.all(dt_rec > 0.0), "Unexpected non-positive recorded dT on train"
    c_rec = 1.0 / (CP_WATER_J_PER_KG_K * dt_rec)

    by_candidate: dict[str, Any] = {}
    for cand in cfg["candidate_actions_k"]:
        u = float(cand)
        dt_cand = t_ret - u
        assert np.all(dt_cand > 0.0), f"Non-positive dT for candidate {u}"
        c_cand = 1.0 / (CP_WATER_J_PER_KG_K * dt_cand)
        abs_rel = np.abs(c_cand - c_rec) / np.abs(c_rec)
        changed = ~np.isclose(rec, u, atol=1e-9)
        by_candidate[f"{u:.2f}"] = {
            "total_rows": int(len(df)),
            "changed_coefficients": int(changed.sum()),
            "unchanged_coefficients": int((~changed).sum()),
            "abs_rel_gt_10pct": int((abs_rel > 0.10).sum()),
            "abs_rel_gt_20pct": int((abs_rel > 0.20).sum()),
            "mean_abs_rel_pct": float(abs_rel.mean() * 100.0),
            "median_abs_rel_pct": float(np.median(abs_rel) * 100.0),
            "q95_abs_rel_pct": float(np.quantile(abs_rel, 0.95) * 100.0),
            "max_abs_rel_pct": float(abs_rel.max() * 100.0),
            "max_abs_setpoint_shift_k": float(np.abs(rec - u).max()),
        }

    return {
        "scope": "APPROVED_TRAIN_SPLIT_ONLY_26_WINDOWS",
        "n_train_windows": len(train_ids),
        "n_rows": int(len(df)),
        "note": (
            "Measures algebraic sensitivity of power-dependent coefficient "
            "1 / (4200 * (Tchw_r - Tchws_set_CHI)) only; NOT measured Head_required error."
        ),
        "mcw_difference_status": "UNAVAILABLE_WITHOUT_DYNAMIC_FMU_POWER_FEEDBACK",
        "head_required_difference_status": "UNAVAILABLE_WITHOUT_DYNAMIC_FMU_RUN",
        "candidates": by_candidate,
    }


def build_pilot_plan(cfg: dict[str, Any]) -> dict[str, Any]:
    """Generate the controlled 4-condition development-only pilot plan (no FMU run)."""
    splits = yaml.safe_load(Path("data/splits.yaml").read_text())
    train_set = set(splits["source_window_ids"]["train"])
    train_only = set(splits["train_only"])
    protected = set(splits["protected"]) | set(splits["source_window_ids"]["calibration"])

    pilot_wids = list(cfg["pilot_windows_train_only"])
    for wid in pilot_wids:
        if wid in protected:
            raise ValueError(f"Protected window forbidden in pilot: {wid}")
        if wid not in train_set:
            raise ValueError(f"Pilot window must belong to C05 train split: {wid}")
        if wid in train_only:
            raise ValueError(f"Pilot window overlaps C04 pilot: {wid}")

    n_ep = len(pilot_wids) * len(cfg["pilot_conditions"])
    est_s_per_ep = 10.54
    est_mb_per_ep = 0.48
    return {
        "status": "PLANNED_NOT_EXECUTED",
        "pilot_windows": pilot_wids,
        "conditions": list(cfg["pilot_conditions"]),
        "total_episodes": n_ep,
        "steps_per_episode": int(cfg["pilot_conditions"][0].get("steps", 288))
        if cfg["pilot_conditions"]
        else 288,
        "estimated_runtime_seconds": round(n_ep * est_s_per_ep, 1),
        "estimated_runtime_minutes": round(n_ep * est_s_per_ep / 60.0, 2),
        "estimated_storage_mb": round(n_ep * est_mb_per_ep, 2),
        "evidence_tier": "PLANNED_REAL_FMU_PILOT",
        "automatic_replacement_on_failure": False,
        "planned_metrics": [
            "Head_required differences (dynamic vs recorded)",
            "VolumeFlowRate_cw differences",
            "Tcw_returnPipe differences",
            "Tcw_supply differences",
            "Tchw_supply differences",
            "P_chillers_sum differences",
            "FMI warning and failure counts",
            "C08 prediction error changes",
            "C09 support changes",
            "C10 matched-action eligibility changes",
        ],
    }


def run_audit(out_dir: Path, config_path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty directory: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "checkpoint": "C10A_phase_d",
        "evidence_tier": "ALGEBRAIC_AND_SAFE_EXTRACTION_AUDIT_NO_FMU",
        "fmu_executions": 0,
        "protected_csvs_opened": 0,
        "gate_a": "BLOCKED",
        "gate_b": "PENDING",
        "upstream_permission": "UNCONFIRMED",
        "config_sha256": sha256_file(config_path),
        "model_extraction": export_local_params(cfg),
        "algebraic_sensitivity": compute_algebraic_sensitivity(cfg),
        "pilot_plan": build_pilot_plan(cfg),
    }
    (out_dir / "hydraulic_audit.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = run_audit(args.out, args.config)
    print(json.dumps(report["model_extraction"], indent=2))
    print(json.dumps(report["algebraic_sensitivity"]["candidates"], indent=2))


if __name__ == "__main__":
    main()
