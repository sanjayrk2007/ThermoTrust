"""C02 pilot runner: C01 replay comparison, channel independence check, and disjoint omit-one Ridge forecasts."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from models.c02_pilot import (
    DEFAULT_TARGETS,
    SENSOR_CHANNELS,
    evaluate_subset_forecasts,
)
from plant.adapter import (
    CLEAN_OUTPUT_VARS,
    COMMUNICATION_INTERVAL_S,
    DISTURBANCE_VARS,
    HEAD_REQUIRED_VAR,
    AlphaFMUAdapter,
    load_recorded_window,
    sha256_file,
)


DISJOINT_WINDOWS: tuple[tuple[str, float], ...] = (
    ("day7_chi4", 3348300.0),
    ("day8_chi4", 3434700.0),
    ("day9_chi4", 3521100.0),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run C02 sensor inventory check and disjoint omit-one Ridge forecasts."
    )
    parser.add_argument(
        "--c01-dir",
        type=Path,
        default=Path("artifacts/c01"),
        help="Path to replayed C01 artifacts directory (observations/*.csv + runtime.json).",
    )
    parser.add_argument(
        "--c01-handoff",
        type=Path,
        default=Path("handoffs/C01.yaml"),
        help="Path to C01 handoff YAML for replay comparison.",
    )
    parser.add_argument(
        "--sensors-yaml",
        type=Path,
        default=Path("data/sensors.yaml"),
        help="Path to C02 sensor inventory YAML.",
    )
    parser.add_argument(
        "--alpha",
        type=Path,
        default=None,
        help="Optional path to upstream/alpha to generate disjoint-day mechanical episodes.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts/c02"),
        help="Directory for C02 outputs.",
    )
    parser.add_argument(
        "--lags",
        type=int,
        default=2,
        help="Lag depth L (uses t, t-1, ..., t-L).",
    )
    parser.add_argument(
        "--ridge-alpha",
        type=float,
        default=10.0,
        help="Ridge L2 penalty alpha.",
    )
    return parser.parse_args()


def compare_c01_replay(c01_dir: Path, c01_handoff_path: Path) -> dict[str, Any]:
    """Compare local replayed C01 runtime.json against C01 handoff metrics and hashes."""
    local_runtime = json.loads((c01_dir / "runtime.json").read_text(encoding="utf-8"))
    c01_handoff = yaml.safe_load(c01_handoff_path.read_text(encoding="utf-8"))
    c01_res = c01_handoff["results"]
    c01_hashes = c01_handoff["local_artifacts_sha256"]["outputs"]

    wa_local = local_runtime["paired_response"]["window_a_steps_60_89"]
    wa_c01 = c01_res["paired_response"]["window_a_steps_60_89"]
    wb_local = local_runtime["paired_response"]["window_b_steps_144_173"]
    wb_c01 = c01_res["paired_response"]["window_b_steps_144_173"]

    sha_matches = {}
    for rel, meta in local_runtime["artifacts_sha256"].items():
        ref = c01_hashes[rel]
        sha_matches[rel] = {
            "sha256_match": meta["sha256"] == ref["sha256"],
            "local_sha256": meta["sha256"],
            "c01_sha256": ref["sha256"],
            "local_bytes": meta["size_bytes"],
            "c01_bytes": ref["size_bytes"],
        }

    return {
        "local_wall_clock_seconds": local_runtime["total_wall_clock_seconds"],
        "c01_wall_clock_seconds": c01_res["total_wall_clock_seconds"],
        "local_exact_nominal_match": local_runtime["nominal_replay_diff"]["exact_match"],
        "all_fmi_ok": all(ep["all_fmi_ok"] for ep in local_runtime["episodes"]),
        "window_a_mean_diff_abs_delta_k": abs(
            wa_local["mean_diff_high_low_minus_low_high_k"]
            - wa_c01["mean_diff_high_low_minus_low_high_k"]
        ),
        "window_b_mean_diff_abs_delta_k": abs(
            wb_local["mean_diff_high_low_minus_low_high_k"]
            - wb_c01["mean_diff_high_low_minus_low_high_k"]
        ),
        "csv_checksum_comparison": sha_matches,
    }


def channel_independence_audit(obs_df: pd.DataFrame) -> dict[str, Any]:
    """Compute observation correlations and physical heat-balance checks."""
    cols = [
        *CLEAN_OUTPUT_VARS,
        *DISTURBANCE_VARS,
        "Tchws_set_CHI_applied",
        "Head_required",
    ]
    corr = obs_df[cols].corr().round(6).to_dict()
    sp_diff = (obs_df["Tchw_supply"] - obs_df["Tchws_set_CHI_applied"]).abs()

    q_chw = obs_df["Mchw"] * 4184.0 * (obs_df["Tchw_r"] - obs_df["Tchw_supply"])
    q_cw = (
        obs_df["VolumeFlowRate_cw"]
        * 997.0
        * 4184.0
        * (obs_df["Tcw_returnPipe"] - obs_df["Tcw_supply"])
    )
    ratio = q_cw / q_chw

    return {
        "n_rows": int(len(obs_df)),
        "tchw_supply_minus_setpoint_abs_k": {
            "mean": float(sp_diff.mean()),
            "max": float(sp_diff.max()),
        },
        "head_required_vs_volumeflow_cw_r": float(
            np.corrcoef(obs_df["Head_required"], obs_df["VolumeFlowRate_cw"])[0, 1]
        ),
        "cross_loop_energy_balance": {
            "corr_q_chw_q_cw": float(np.corrcoef(q_chw, q_cw)[0, 1]),
            "q_cw_over_q_chw_mean": float(ratio.mean()),
            "q_cw_over_q_chw_std": float(ratio.std()),
        },
        "correlation_matrix": corr,
    }


def ensure_disjoint_day_observations(
    alpha_dir: Path,
    out_dir: Path,
    steps: int = 288,
) -> dict[str, Path]:
    """Ensure disjoint 24-hour mechanical-cooling observation CSVs exist locally."""
    obs_dir = out_dir / "disjoint_obs"
    obs_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    missing = [(n, t0) for n, t0 in DISJOINT_WINDOWS if not (obs_dir / f"{n}.csv").is_file()]
    if missing:
        fields = [
            "step_idx",
            "action_time_s",
            "obs_time_s",
            "Tchws_set_CHI_applied",
            "Tchws_set_CHI_recorded",
            "Head_required",
            *CLEAN_OUTPUT_VARS,
            *DISTURBANCE_VARS,
        ]
        with AlphaFMUAdapter(alpha_dir=alpha_dir, step_size=COMMUNICATION_INTERVAL_S) as adapter:
            for name, t0 in missing:
                ts = [t0 - COMMUNICATION_INTERVAL_S] + [
                    t0 + i * COMMUNICATION_INTERVAL_S for i in range(steps)
                ]
                acts, _ = load_recorded_window(alpha_dir, ts)
                adapter.reset(start_time=t0, warmup=True, preload_steps=steps)
                rows = []
                for i in range(steps):
                    at = t0 + i * COMMUNICATION_INTERVAL_S
                    sp = float(acts[at]["Tchws_set_CHI"])
                    obs = adapter.step()
                    row: dict[str, Any] = {
                        "step_idx": i,
                        "action_time_s": at,
                        "obs_time_s": obs["time_s"],
                        "Tchws_set_CHI_applied": sp,
                        "Tchws_set_CHI_recorded": sp,
                        "Head_required": float(acts[at][HEAD_REQUIRED_VAR]),
                    }
                    for k in (*CLEAN_OUTPUT_VARS, *DISTURBANCE_VARS):
                        row[k] = obs[k]
                    rows.append(row)
                with (obs_dir / f"{name}.csv").open("w", encoding="utf-8", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(rows)
    for name, _ in DISJOINT_WINDOWS:
        paths[name] = obs_dir / f"{name}.csv"
    return paths


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sensors_meta = yaml.safe_load(args.sensors_yaml.read_text(encoding="utf-8"))

    replay_comp = compare_c01_replay(args.c01_dir, args.c01_handoff)

    obs_dir = args.c01_dir / "observations"
    nom1 = pd.read_csv(obs_dir / "nominal_1.csv")
    plh = pd.read_csv(obs_dir / "pair_low_high.csv")
    phl = pd.read_csv(obs_dir / "pair_high_low.csv")

    independence = channel_independence_audit(nom1)

    all_subset_rows: list[dict[str, Any]] = []
    all_action_rows: list[dict[str, Any]] = []

    folds: list[tuple[str, list[pd.DataFrame], list[pd.DataFrame]]] = [
        ("c01_fold_test_pair_high_low", [nom1, plh], [phl]),
        ("c01_fold_test_pair_low_high", [nom1, phl], [plh]),
    ]

    disjoint_paths: dict[str, Path] = {}
    if args.alpha is not None or all(
        (args.out / "disjoint_obs" / f"{n}.csv").is_file() for n, _ in DISJOINT_WINDOWS
    ):
        if args.alpha is not None:
            disjoint_paths = ensure_disjoint_day_observations(args.alpha, args.out)
        else:
            disjoint_paths = {
                n: args.out / "disjoint_obs" / f"{n}.csv" for n, _ in DISJOINT_WINDOWS
            }
        d7 = pd.read_csv(disjoint_paths["day7_chi4"])
        d8 = pd.read_csv(disjoint_paths["day8_chi4"])
        d9 = pd.read_csv(disjoint_paths["day9_chi4"])
        folds.append(("disjoint_days_test_day9_chi4", [plh, phl, d7, d8], [d9]))

    for split_name, train_dfs, test_dfs in folds:
        for target in DEFAULT_TARGETS:
            s_res, a_rows = evaluate_subset_forecasts(
                train_dfs=train_dfs,
                test_dfs=test_dfs,
                target=target,
                lags=args.lags,
                ridge_alpha=args.ridge_alpha,
                channels=SENSOR_CHANNELS,
                include_candidate_action=True,
                exclude_correlated_head_when_flow_omitted=True,
            )
            for item in s_res:
                d = asdict(item)
                d["split"] = split_name
                d["weak_reasons"] = "; ".join(item.weak_reasons)
                all_subset_rows.append(d)
            for row in a_rows:
                row["split"] = split_name
                all_action_rows.append(row)

    subset_df = pd.DataFrame(all_subset_rows)
    action_df = pd.DataFrame(all_action_rows)

    subset_csv = args.out / "per_subset_errors.csv"
    action_csv = args.out / "per_action_errors.csv"
    subset_df.to_csv(subset_csv, index=False)
    action_df.to_csv(action_csv, index=False)

    weak_flagged = subset_df[subset_df["weak_flag"]].to_dict(orient="records")

    payload = {
        "checkpoint": "C02",
        "sensors_yaml_channels": [c["name"] for c in sensors_meta["channels"]],
        "lags": args.lags,
        "ridge_alpha": args.ridge_alpha,
        "c01_replay_comparison": replay_comp,
        "channel_independence": independence,
        "splits": [name for name, _, _ in folds],
        "weak_subsets_flagged": weak_flagged,
        "outputs": {
            "per_subset_errors.csv": {
                "sha256": sha256_file(subset_csv),
                "size_bytes": subset_csv.stat().st_size,
            },
            "per_action_errors.csv": {
                "sha256": sha256_file(action_csv),
                "size_bytes": action_csv.stat().st_size,
            },
        },
    }
    results_json = args.out / "c02_results.json"
    results_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(
        f"C01 replay: wall_s={replay_comp['local_wall_clock_seconds']:.3f} "
        f"window_a_delta_k={replay_comp['window_a_mean_diff_abs_delta_k']:.3e} "
        f"all_fmi_ok={replay_comp['all_fmi_ok']}"
    )
    print(
        f"Energy balance: corr(Q_chw, Q_cw)={independence['cross_loop_energy_balance']['corr_q_chw_q_cw']:.4f}, "
        f"Head_required vs VolumeFlowRate_cw r={independence['head_required_vs_volumeflow_cw_r']:.4f}"
    )
    print(f"Evaluated {len(subset_df)} subset runs across {len(folds)} splits; weak_flagged={len(weak_flagged)}")
    for w in weak_flagged:
        print(
            f"  WEAK [{w['split']}] target={w['target']} hyp={w['hypothesis']} "
            f"MAE={w['mae']:.5f} ratio={w['mae_ratio_vs_persistence']:.3f} reasons={w['weak_reasons']}"
        )


if __name__ == "__main__":
    main()
