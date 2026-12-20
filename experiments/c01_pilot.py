"""C01 mechanical-mode Alpha FMU pilot: 2 nominal replays + 2 paired setpoint runs."""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

from plant.adapter import (
    CLEAN_OUTPUT_VARS,
    COMMUNICATION_INTERVAL_S,
    DEFAULT_MANIFEST_PATH,
    DISTURBANCE_VARS,
    HEAD_REQUIRED_VAR,
    AlphaFMUAdapter,
    fmi_status_label,
    load_recorded_window,
    sha256_file,
    verify_resource_hashes,
)

DEFAULT_START_TIME_S = 2743500.0
DEFAULT_STEPS = 288
SETPOINT_VAR = "Tchws_set_CHI"
SETPOINT_LOW_K = 285.95
SETPOINT_HIGH_K = 286.15
WINDOW_A = (60, 89)  # inclusive, zero-based (30 steps)
WINDOW_B = (144, 173)  # inclusive, zero-based (30 steps)
CHILLER_BOOL_VARS = tuple(f"CHI0{i}" for i in range(1, 7))

OBSERVATION_FIELDS = (
    "step_idx",
    "action_time_s",
    "obs_time_s",
    "Tchws_set_CHI_applied",
    "Tchws_set_CHI_recorded",
    "Head_required",
    *CLEAN_OUTPUT_VARS,
    *DISTURBANCE_VARS,
    "setpoint_override",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the C01 mechanical-mode pilot (4 episodes x 288 steps) "
            "starting at simulated time 2743500 s."
        )
    )
    parser.add_argument(
        "--alpha",
        type=Path,
        required=True,
        help="Path to the local pinned AlphaDataCenterCooling repository.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Directory where observations/, evaluator/, and runtime.json are written.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help="Path to alpha_resources.json manifest.",
    )
    parser.add_argument(
        "--start-time",
        type=float,
        default=DEFAULT_START_TIME_S,
        help=f"Simulation start time after 300s warm-up (default: {DEFAULT_START_TIME_S:.0f}).",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=DEFAULT_STEPS,
        help=f"Measured 300s steps per episode (default: {DEFAULT_STEPS}).",
    )
    return parser.parse_args()


def _verify_source_window(
    alpha_dir: Path,
    start_time_s: float,
    steps: int,
) -> tuple[dict[float, dict[str, float]], dict[str, Any]]:
    """Verify mechanical cooling mode and setpoint presence in the source window."""
    if start_time_s < COMMUNICATION_INTERVAL_S or start_time_s % COMMUNICATION_INTERVAL_S != 0:
        raise ValueError(
            f"start_time must be >= {COMMUNICATION_INTERVAL_S}s and a multiple of "
            f"{COMMUNICATION_INTERVAL_S}s; got {start_time_s}s"
        )
    if steps <= WINDOW_B[1]:
        raise ValueError(
            f"steps must exceed max override index {WINDOW_B[1]}; got {steps}"
        )

    warmup_start_s = start_time_s - COMMUNICATION_INTERVAL_S
    step_times = [start_time_s + i * COMMUNICATION_INTERVAL_S for i in range(steps)]
    actions, _ = load_recorded_window(alpha_dir, [warmup_start_s, *step_times])

    sp_counts: Counter[float] = Counter()
    chi_patterns: Counter[str] = Counter()
    active_chiller_steps = 0

    for t in step_times:
        row = actions[t]
        sp_val = round(float(row[SETPOINT_VAR]), 4)
        sp_counts[sp_val] += 1
        chis = tuple(int(round(row[name])) for name in CHILLER_BOOL_VARS)
        chi_patterns["".join(str(v) for v in chis)] += 1
        if any(chis):
            active_chiller_steps += 1

    if active_chiller_steps == 0:
        raise ValueError(
            f"Source window starting at {start_time_s:.0f}s has no active chillers "
            "(not in mechanical cooling mode)."
        )

    low_present = round(SETPOINT_LOW_K, 4) in sp_counts
    high_present = round(SETPOINT_HIGH_K, 4) in sp_counts
    if not (low_present and high_present):
        raise ValueError(
            f"Required setpoints ({SETPOINT_LOW_K} K, {SETPOINT_HIGH_K} K) not both present "
            f"in source window starting at {start_time_s:.0f}s. "
            f"Observed: {dict(sorted(sp_counts.items()))}"
        )

    summary = {
        "warmup_start_s": warmup_start_s,
        "start_time_s": start_time_s,
        "end_time_s": start_time_s + steps * COMMUNICATION_INTERVAL_S,
        "steps": steps,
        "active_chiller_steps": active_chiller_steps,
        "chiller_patterns": dict(sorted(chi_patterns.items())),
        "recorded_setpoint_counts": {
            f"{k:.2f}": v for k, v in sorted(sp_counts.items())
        },
        "low_setpoint_k": SETPOINT_LOW_K,
        "high_setpoint_k": SETPOINT_HIGH_K,
        "low_setpoint_present": low_present,
        "high_setpoint_present": high_present,
        "override_windows": {
            "window_a_inclusive": list(WINDOW_A),
            "window_b_inclusive": list(WINDOW_B),
        },
    }
    return actions, summary


def _setpoint_override(episode_name: str, step_idx: int) -> float | None:
    """Return the Tchws_set_CHI override (K) for a given episode and 0-based step."""
    if episode_name == "pair_low_high":
        if WINDOW_A[0] <= step_idx <= WINDOW_A[1]:
            return SETPOINT_LOW_K
        if WINDOW_B[0] <= step_idx <= WINDOW_B[1]:
            return SETPOINT_HIGH_K
    elif episode_name == "pair_high_low":
        if WINDOW_A[0] <= step_idx <= WINDOW_A[1]:
            return SETPOINT_HIGH_K
        if WINDOW_B[0] <= step_idx <= WINDOW_B[1]:
            return SETPOINT_LOW_K
    return None


def _write_csv(path: Path, fieldnames: list[str] | tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _run_episode(
    adapter: AlphaFMUAdapter,
    episode_name: str,
    description: str,
    actions: dict[float, dict[str, float]],
    start_time_s: float,
    steps: int,
    obs_path: Path,
    eval_path: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Reset the FMU fresh, warm up 300s, run `steps`, and save separated CSVs."""
    t0_init = time.perf_counter()
    adapter.reset(start_time=start_time_s, warmup=True, preload_steps=steps)
    init_warmup_s = time.perf_counter() - t0_init
    warmup_snap = adapter.evaluator_snapshot()
    warmup_status = warmup_snap["fmi_status"]

    obs_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    status_counts: Counter[int] = Counter()
    raw_output_names = sorted(warmup_snap["raw_outputs"].keys())

    t0_steps = time.perf_counter()
    for step_idx in range(steps):
        action_time_s = start_time_s + step_idx * COMMUNICATION_INTERVAL_S
        recorded_row = actions[action_time_s]
        recorded_sp = float(recorded_row[SETPOINT_VAR])
        override_sp = _setpoint_override(episode_name, step_idx)

        action_override = {SETPOINT_VAR: override_sp} if override_sp is not None else None
        obs = adapter.step(action=action_override)
        snap = adapter.evaluator_snapshot()

        status = int(snap["fmi_status"])
        status_counts[status] += 1

        applied_sp = override_sp if override_sp is not None else recorded_sp
        obs_row: dict[str, Any] = {
            "step_idx": step_idx,
            "action_time_s": action_time_s,
            "obs_time_s": obs["time_s"],
            "Tchws_set_CHI_applied": applied_sp,
            "Tchws_set_CHI_recorded": recorded_sp,
            "Head_required": float(recorded_row[HEAD_REQUIRED_VAR]),
            "setpoint_override": int(override_sp is not None),
        }
        for name in (*CLEAN_OUTPUT_VARS, *DISTURBANCE_VARS):
            obs_row[name] = obs[name]
        obs_rows.append(obs_row)

        eval_row: dict[str, Any] = {
            "step_idx": step_idx,
            "action_time_s": action_time_s,
            "obs_time_s": snap["time_s"],
            "fmi_status": status,
            "fmi_status_label": snap["fmi_status_label"],
        }
        for name in raw_output_names:
            eval_row[name] = snap["raw_outputs"][name]
        eval_rows.append(eval_row)

    episode_steps_s = time.perf_counter() - t0_steps
    _write_csv(obs_path, OBSERVATION_FIELDS, obs_rows)

    eval_fields = [
        "step_idx",
        "action_time_s",
        "obs_time_s",
        "fmi_status",
        "fmi_status_label",
        *raw_output_names,
    ]
    _write_csv(eval_path, eval_fields, eval_rows)

    all_ok = (warmup_status == 0) and all(code == 0 for code in status_counts)
    meta = {
        "name": episode_name,
        "description": description,
        "init_warmup_seconds": round(init_warmup_s, 6),
        "episode_steps_seconds": round(episode_steps_s, 6),
        "episode_total_seconds": round(init_warmup_s + episode_steps_s, 6),
        "mean_step_seconds": round(episode_steps_s / steps, 6),
        "warmup_fmi_status": warmup_status,
        "warmup_fmi_status_label": (
            fmi_status_label(warmup_status) if warmup_status is not None else None
        ),
        "step_fmi_status_counts": {str(k): v for k, v in sorted(status_counts.items())},
        "all_fmi_ok": all_ok,
        "observation_file": f"observations/{obs_path.name}",
        "evaluator_file": f"evaluator/{eval_path.name}",
    }
    print(
        f"episode={episode_name} steps={steps} "
        f"warmup_s={init_warmup_s:.3f} run_s={episode_steps_s:.3f} "
        f"warmup_status={warmup_status} step_statuses={dict(sorted(status_counts.items()))}"
    )
    return meta, obs_rows, eval_rows


def _nominal_replay_diff(
    eval_1: list[dict[str, Any]],
    eval_2: list[dict[str, Any]],
) -> dict[str, Any]:
    skip = {"step_idx", "action_time_s", "obs_time_s", "fmi_status", "fmi_status_label"}
    out_keys = [k for k in eval_1[0].keys() if k not in skip]

    tchw_diffs = [
        abs(float(r1["Tchw_supply"]) - float(r2["Tchw_supply"]))
        for r1, r2 in zip(eval_1, eval_2)
    ]
    max_raw_diff = 0.0
    max_raw_var = ""
    for k in out_keys:
        var_max = max(abs(float(r1[k]) - float(r2[k])) for r1, r2 in zip(eval_1, eval_2))
        if var_max > max_raw_diff:
            max_raw_diff = var_max
            max_raw_var = k

    return {
        "Tchw_supply_max_abs_diff_k": max(tchw_diffs),
        "Tchw_supply_mean_abs_diff_k": sum(tchw_diffs) / len(tchw_diffs),
        "raw_outputs_max_abs_diff": max_raw_diff,
        "raw_outputs_max_abs_diff_var": max_raw_var,
        "exact_match": max_raw_diff == 0.0,
    }


def _window_response(
    obs_low_high: list[dict[str, Any]],
    obs_high_low: list[dict[str, Any]],
    start_idx: int,
    end_idx: int,
) -> dict[str, float]:
    lh = [float(obs_low_high[i]["Tchw_supply"]) for i in range(start_idx, end_idx + 1)]
    hl = [float(obs_high_low[i]["Tchw_supply"]) for i in range(start_idx, end_idx + 1)]
    diffs_hl_minus_lh = [b - a for a, b in zip(lh, hl)]
    abs_diffs = [abs(d) for d in diffs_hl_minus_lh]
    return {
        "mean_pair_low_high_k": sum(lh) / len(lh),
        "mean_pair_high_low_k": sum(hl) / len(hl),
        "mean_diff_high_low_minus_low_high_k": sum(diffs_hl_minus_lh) / len(diffs_hl_minus_lh),
        "max_abs_diff_k": max(abs_diffs),
        "final_step_diff_high_low_minus_low_high_k": diffs_hl_minus_lh[-1],
    }


def _paired_response(
    obs_low_high: list[dict[str, Any]],
    obs_high_low: list[dict[str, Any]],
) -> dict[str, Any]:
    all_abs = [
        abs(float(b["Tchw_supply"]) - float(a["Tchw_supply"]))
        for a, b in zip(obs_low_high, obs_high_low)
    ]
    return {
        "overall_max_abs_diff_k": max(all_abs),
        "overall_mean_abs_diff_k": sum(all_abs) / len(all_abs),
        "window_a_steps_60_89": _window_response(
            obs_low_high, obs_high_low, WINDOW_A[0], WINDOW_A[1]
        ),
        "window_b_steps_144_173": _window_response(
            obs_low_high, obs_high_low, WINDOW_B[0], WINDOW_B[1]
        ),
    }


def _artifact_checksums(out_dir: Path, rel_paths: list[str]) -> dict[str, dict[str, Any]]:
    checksums: dict[str, dict[str, Any]] = {}
    for rel in rel_paths:
        p = out_dir / rel
        checksums[rel] = {
            "sha256": sha256_file(p),
            "size_bytes": p.stat().st_size,
        }
    return checksums


def main() -> None:
    args = parse_args()
    out_dir: Path = args.out
    obs_dir = out_dir / "observations"
    eval_dir = out_dir / "evaluator"
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = verify_resource_hashes(args.alpha, args.manifest)
    actions, window_summary = _verify_source_window(
        args.alpha, args.start_time, args.steps
    )
    print(
        f"Verified window start={args.start_time:.0f}s steps={args.steps} "
        f"active_chiller_steps={window_summary['active_chiller_steps']}/{args.steps} "
        f"setpoints={window_summary['recorded_setpoint_counts']}"
    )

    episode_specs = (
        ("nominal_1", "Nominal replay of recorded actions."),
        ("nominal_2", "Repeat nominal replay of recorded actions."),
        (
            "pair_low_high",
            f"{SETPOINT_LOW_K} K in steps {WINDOW_A[0]}-{WINDOW_A[1]}, "
            f"{SETPOINT_HIGH_K} K in steps {WINDOW_B[0]}-{WINDOW_B[1]}.",
        ),
        (
            "pair_high_low",
            f"{SETPOINT_HIGH_K} K in steps {WINDOW_A[0]}-{WINDOW_A[1]}, "
            f"{SETPOINT_LOW_K} K in steps {WINDOW_B[0]}-{WINDOW_B[1]}.",
        ),
    )

    t0_total = time.perf_counter()
    episode_meta: list[dict[str, Any]] = []
    obs_by_name: dict[str, list[dict[str, Any]]] = {}
    eval_by_name: dict[str, list[dict[str, Any]]] = {}
    artifact_rels: list[str] = []

    with AlphaFMUAdapter(
        alpha_dir=args.alpha,
        manifest_path=args.manifest,
        step_size=COMMUNICATION_INTERVAL_S,
    ) as adapter:
        for name, desc in episode_specs:
            meta, obs_rows, eval_rows = _run_episode(
                adapter=adapter,
                episode_name=name,
                description=desc,
                actions=actions,
                start_time_s=args.start_time,
                steps=args.steps,
                obs_path=obs_dir / f"{name}.csv",
                eval_path=eval_dir / f"{name}.csv",
            )
            episode_meta.append(meta)
            obs_by_name[name] = obs_rows
            eval_by_name[name] = eval_rows
            artifact_rels.append(meta["observation_file"])
            artifact_rels.append(meta["evaluator_file"])

    total_wall_s = time.perf_counter() - t0_total
    replay_diff = _nominal_replay_diff(eval_by_name["nominal_1"], eval_by_name["nominal_2"])
    pair_resp = _paired_response(obs_by_name["pair_low_high"], obs_by_name["pair_high_low"])

    runtime_payload = {
        "source_revision": manifest["source_revision"],
        "source_version": manifest["source_version"],
        "communication_interval_s": COMMUNICATION_INTERVAL_S,
        "window": window_summary,
        "episodes": episode_meta,
        "nominal_replay_diff": replay_diff,
        "paired_response": pair_resp,
        "total_wall_clock_seconds": round(total_wall_s, 6),
        "artifacts_sha256": _artifact_checksums(out_dir, artifact_rels),
    }
    runtime_path = out_dir / "runtime.json"
    runtime_path.write_text(json.dumps(runtime_payload, indent=2) + "\n", encoding="utf-8")

    print(
        f"nominal_replay_diff Tchw_supply_max_abs_k={replay_diff['Tchw_supply_max_abs_diff_k']:.6g} "
        f"raw_max_abs={replay_diff['raw_outputs_max_abs_diff']:.6g}"
    )
    print(
        f"paired_response window_a_mean_diff_k="
        f"{pair_resp['window_a_steps_60_89']['mean_diff_high_low_minus_low_high_k']:.6g} "
        f"window_b_mean_diff_k="
        f"{pair_resp['window_b_steps_144_173']['mean_diff_high_low_minus_low_high_k']:.6g}"
    )
    print(f"Wrote {runtime_path}")


if __name__ == "__main__":
    main()
