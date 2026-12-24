"""C10A Phase D — Isolated controlled recorded_head vs dynamic_head FMU pilot runner.

Does NOT modify frozen C01-C10 execution behaviour. Uses AlphaFMUAdapter.step()
with explicit head_required overrides (real mode) or SyntheticPlantAdapter
(--synthetic). Real FMU execution requires --authorize-alpha-dev.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import yaml

from experiments.c01_pilot import SETPOINT_VAR
from experiments.generate import (
    CANDIDATE_SETPOINTS_K,
    SyntheticPlantAdapter,
    _build_synthetic_inputs,
    _format_duration_hhmmss,
    generate_action_schedule,
)
from plant.adapter import (
    CLEAN_OUTPUT_VARS,
    COMMUNICATION_INTERVAL_S,
    DISTURBANCE_VARS,
    HEAD_REQUIRED_VAR,
    AlphaFMUAdapter,
    fmi_status_label,
    load_recorded_window,
)
from plant.hydraulic_head import (
    CHILLER_KEYS,
    CT_VALVE_KEYS,
    HEX_VALVE_KEYS,
    PINNED_MLP_SHA256,
    POWER_OUTPUT_KEYS,
    DynamicHeadController,
    HeadMLPParams,
    HydraulicError,
    ModelUnavailableError,
    compute_component_counts,
    compute_mcw_kg_s,
    extract_head_mlp_safely,
    extract_power_sum_w,
    mcw_to_head_input,
    sha256_file,
)

DEFAULT_CONFIG = Path("configs/c10a_hydraulic.yaml")
ALLOWED_CONDITIONS = (
    "A_recorded_nominal",
    "B_dynamic_nominal",
    "C_recorded_seeded",
    "D_dynamic_seeded",
)

# Runtime observations strictly exclude Pchi1..Pchi6 and all evaluator-only channels.
OBS_FIELDS: tuple[str, ...] = (
    "step_idx",
    "action_time_s",
    "obs_time_s",
    "source_window_id",
    "condition_id",
    "head_mode",
    "schedule_mode",
    "Tchws_set_CHI_commanded",
    "Tchws_set_CHI_applied",
    "Tchws_set_CHI_recorded",
    "Head_required",
    "Head_required_recorded",
    *CLEAN_OUTPUT_VARS,
    *DISTURBANCE_VARS,
    "setpoint_override",
    "mlp_out_of_domain",
)

EVAL_FIELDS: tuple[str, ...] = (
    "step_idx",
    "action_time_s",
    "obs_time_s",
    "fmi_status",
    "fmi_status_label",
    "head_mode",
    "Head_required_applied",
    "Head_required_recorded",
    "prev_P_chillers_sum_W",
    "Mcw_calc_kg_s",
    "P_chillers_sum",
    *POWER_OUTPUT_KEYS,
    "mlp_out_of_domain",
    "mlp_ood_features",
)


def _sha256_json(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (repr(row[k]) if isinstance(row[k], float) else row[k]) for k in fieldnames})
    os.replace(tmp, path)


def _check_mlp_domain(
    params: HeadMLPParams,
    chiller_n: float,
    hex_n: float,
    ct_valve_n: float,
    mcw_m3s: float,
) -> list[str]:
    """Detect out-of-normalization-domain inputs WITHOUT silently clipping."""
    names = ("chiller_count", "heat_exchanger_count", "cooling_tower_valve_count", "mcw_m3s")
    vals = (chiller_n, hex_n, ct_valve_n, mcw_m3s)
    ood: list[str] = []
    for name, val, lo, hi in zip(names, vals, params.in_min.tolist(), params.in_max.tolist()):
        if val < lo or val > hi:
            ood.append(f"{name}={val:.6g} outside [{lo:.6g},{hi:.6g}]")
    return ood


def _synthetic_mlp_params() -> HeadMLPParams:
    """Physically plausible synthetic MLP parameters for --synthetic software testing only."""
    w0 = np.zeros((64, 4), dtype=np.float32)
    w0[0, 3] = 1.0  # linear dependence on normalized Mcw
    w0[0, 2] = 0.15
    b0 = np.zeros((64,), dtype=np.float32)
    w1 = np.zeros((64, 64), dtype=np.float32)
    w1[0, 0] = 1.0
    b1 = np.zeros((64,), dtype=np.float32)
    w2 = np.zeros((1, 64), dtype=np.float32)
    w2[0, 0] = 0.8
    b2 = np.array([0.05], dtype=np.float32)
    return HeadMLPParams(
        w0=w0, b0=b0, w1=w1, b1=b1, w2=w2, b2=b2,
        in_min=np.array([0.0, 0.0, 2.0, 0.10], dtype=np.float32),
        in_max=np.array([4.0, 6.0, 12.0, 0.65], dtype=np.float32),
        out_low=4.8, out_high=31.6,
        source_sha256="SYNTHETIC_SOFTWARE_TEST_ONLY",
    )


def load_validated_pilot_spec(
    config_path: Path,
    *,
    window_ids: Sequence[str] | None = None,
    conditions: Sequence[str] | None = None,
    max_episodes: int | None = None,
    seed_override: int | None = None,
) -> dict[str, Any]:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    splits = yaml.safe_load(Path("data/splits.yaml").read_text(encoding="utf-8"))
    ep_exp = yaml.safe_load(Path("data/episode_manifest_expanded.yaml").read_text(encoding="utf-8"))
    win_lookup = {str(w["source_window_id"]): w for w in ep_exp["source_windows"]}

    train_set = set(splits["source_window_ids"]["train"])
    train_only = set(splits["train_only"])
    protected = set(splits["protected"]) | set(splits["source_window_ids"]["calibration"])

    all_pilot_wids = list(cfg["pilot_windows_train_only"])
    selected_wids = list(window_ids) if window_ids else all_pilot_wids
    for wid in selected_wids:
        if wid in protected:
            raise ValueError(f"Protected window forbidden in C10A pilot: {wid}")
        if wid not in train_set:
            raise ValueError(f"Window must belong to C05 train split: {wid}")
        if wid in train_only:
            raise ValueError(f"Window overlaps C04 pilot (excluded from C10A pilot): {wid}")
        if wid not in win_lookup:
            raise ValueError(f"Window metadata missing from expanded manifest: {wid}")

    all_conds = list(cfg["pilot_conditions"])
    cond_map = {str(c["id"]): dict(c) for c in all_conds}
    for cid in cond_map:
        if cid not in ALLOWED_CONDITIONS:
            raise ValueError(f"Unknown condition_id in config: {cid}")
    selected_conds = [cond_map[cid] for cid in conditions] if conditions else all_conds

    sched_cfg = cfg["pilot_schedule"]
    seed = int(sched_cfg["seed"]) if seed_override is None else int(seed_override)
    steps = int(sched_cfg["default_steps"])
    block_len = int(sched_cfg["block_length_steps"])
    override_frac = float(sched_cfg["override_fraction"])

    planned: list[dict[str, Any]] = []
    for wid in selected_wids:
        wmeta = win_lookup[wid]
        start_s = float(wmeta["start_time_s"])
        for cond in selected_conds:
            cid = str(cond["id"])
            ep_id = f"{wid}__{cid}"
            schedule = generate_action_schedule(
                {
                    "schedule_mode": cond["schedule_mode"],
                    "steps": steps,
                    "seed_offset": 0,  # C & D MUST share the exact same seeded schedule per window
                    "block_length_steps": block_len,
                    "override_fraction": override_frac,
                },
                base_seed=seed,
                candidates_k=CANDIDATE_SETPOINTS_K,
                warmup_guard_steps=3,
            )
            planned.append({
                "episode_id": ep_id,
                "source_window_id": wid,
                "condition_id": cid,
                "head_mode": str(cond["head_mode"]),
                "schedule_mode": str(cond["schedule_mode"]),
                "start_time_s": start_s,
                "steps": steps,
                "seed": seed,
                "schedule": schedule,
                "schedule_sha256": _sha256_json(schedule),
                "chiller_pattern": str(wmeta.get("chiller_pattern", "")),
            })

    if max_episodes is not None:
        if max_episodes <= 0:
            raise ValueError("--max-episodes must be positive")
        planned = planned[:max_episodes]

    return {
        "cfg": cfg,
        "config_sha256": sha256_file(config_path),
        "splits_sha256": splits["sha256"],
        "seed": seed,
        "steps": steps,
        "planned_episodes": planned,
    }


def _build_synthetic_episode_inputs(
    start_time_s: float,
    steps: int,
    seed: int,
) -> tuple[dict[float, dict[str, float]], dict[float, dict[str, float]]]:
    actions, disturbances = _build_synthetic_inputs(start_time_s, steps, seed)
    for row in actions.values():
        for k in HEX_VALVE_KEYS:
            row[k] = 0.0
        for k in CT_VALVE_KEYS:
            row[k] = 1.0 if k in ("U_CT1", "U_CT2") else 0.0
    return actions, disturbances


def _ensure_synthetic_power_keys(raw_outputs: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    total_p = float(raw_outputs.get("P_Chillers_sum", 0.0))
    for i, key in enumerate(POWER_OUTPUT_KEYS):
        out[key] = float(raw_outputs.get(key, total_p if i == 2 else 0.0))
    return out


def _run_one_episode(
    ep: Mapping[str, Any],
    *,
    alpha_dir: Path | None,
    mlp_params: HeadMLPParams,
    out_dir: Path,
    synthetic: bool,
    progress_every_steps: int,
) -> dict[str, Any]:
    eid = str(ep["episode_id"])
    wid = str(ep["source_window_id"])
    cid = str(ep["condition_id"])
    head_mode = str(ep["head_mode"])
    schedule_mode = str(ep["schedule_mode"])
    start_s = float(ep["start_time_s"])
    steps = int(ep["steps"])
    schedule: list[float | None] = list(ep["schedule"])

    timestamps = [start_s + i * COMMUNICATION_INTERVAL_S for i in range(-1, steps)]
    if synthetic:
        actions_by_t, dist_by_t = _build_synthetic_episode_inputs(start_s, steps, int(ep["seed"]))
        adapter: Any = SyntheticPlantAdapter(
            actions_by_time=actions_by_t,
            disturbances_by_time=dist_by_t,
            step_size=COMMUNICATION_INTERVAL_S,
        )
    else:
        assert alpha_dir is not None
        actions_by_t, dist_by_t = load_recorded_window(alpha_dir, timestamps)
        adapter = AlphaFMUAdapter(
            alpha_dir=alpha_dir,
            step_size=COMMUNICATION_INTERVAL_S,
            instance_name=f"c10a_{eid}"[:48],
        )

    ctrl = DynamicHeadController(
        mode=head_mode,
        params=mlp_params if head_mode == "dynamic_head" else None,
    )
    ctrl.reset()  # prev_P_chillers_sum = 0.0 W (matches upstream testcase.py:121)

    obs_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    warning_steps = 0
    ood_steps = 0
    t0 = time.monotonic()

    with adapter:
        # Preload full episode horizon (288 steps) so _ensure_recorded_timestamps()
        # does not rescan 28.9 MB Initialization_actions.csv on steps 3..287.
        adapter.reset(start_time=start_s, warmup=True, preload_steps=steps)
        for step_idx in range(steps):
            t_act = start_s + step_idx * COMMUNICATION_INTERVAL_S
            t_obs = t_act + COMMUNICATION_INTERVAL_S
            arow = actions_by_t[t_act]
            drow = dist_by_t[t_act]
            rec_sp = float(arow[SETPOINT_VAR])
            rec_head = float(arow[HEAD_REQUIRED_VAR])
            override = schedule[step_idx]
            cmd_sp = float(override) if override is not None else rec_sp

            step_inputs = dict(arow)
            step_inputs[SETPOINT_VAR] = cmd_sp
            prev_p_sum = ctrl.prev_p_chillers_sum_w

            ood_features: list[str] = []
            mcw_calc = float("nan")
            if head_mode == "dynamic_head":
                mcw_calc = compute_mcw_kg_s(
                    float(drow["Mchw"]), prev_p_sum, float(drow["Tchw_r"]), cmd_sp
                )
                mcw_m3s = mcw_to_head_input(mcw_calc)
                chi_n, hex_n, ct_n = compute_component_counts(step_inputs)
                ood_features = _check_mlp_domain(mlp_params, chi_n, hex_n, ct_n, mcw_m3s)
                if ood_features:
                    ood_steps += 1
                applied_head = ctrl.resolve_head_required(
                    inputs=step_inputs,
                    disturbance=drow,
                    recorded_head_m=rec_head,
                )
            else:
                applied_head = ctrl.resolve_head_required(
                    inputs=step_inputs,
                    disturbance=drow,
                    recorded_head_m=rec_head,
                )

            obs = adapter.step(
                action={SETPOINT_VAR: cmd_sp},
                disturbance=drow,
                head_required=applied_head,
            )
            snap = adapter.evaluator_snapshot()
            raw_out = dict(snap["raw_outputs"])
            if synthetic:
                p_dict = _ensure_synthetic_power_keys(raw_out)
                raw_out.update(p_dict)
            else:
                p_dict = {k: float(raw_out[k]) for k in POWER_OUTPUT_KEYS}

            p_sum_now = extract_power_sum_w(raw_out)
            fmi_status = int(snap["fmi_status"]) if snap["fmi_status"] is not None else 0
            if fmi_status == 1:
                warning_steps += 1

            # Causal feedback update strictly for NEXT step (private, never in obs_rows)
            ctrl.update_power_from_evaluator(raw_out)

            # Validate finite observations
            for ch in (*CLEAN_OUTPUT_VARS, *DISTURBANCE_VARS):
                if not math.isfinite(float(obs[ch])):
                    raise ValueError(f"Non-finite observation {ch}={obs[ch]!r} at step {step_idx}")

            obs_row: dict[str, Any] = {
                "step_idx": step_idx,
                "action_time_s": t_act,
                "obs_time_s": t_obs,
                "source_window_id": wid,
                "condition_id": cid,
                "head_mode": head_mode,
                "schedule_mode": schedule_mode,
                "Tchws_set_CHI_commanded": cmd_sp,
                "Tchws_set_CHI_applied": cmd_sp,
                "Tchws_set_CHI_recorded": rec_sp,
                "Head_required": applied_head,
                "Head_required_recorded": rec_head,
                "setpoint_override": override is not None,
                "mlp_out_of_domain": bool(ood_features),
            }
            for ch in (*CLEAN_OUTPUT_VARS, *DISTURBANCE_VARS):
                obs_row[ch] = float(obs[ch])
            obs_rows.append(obs_row)

            eval_row: dict[str, Any] = {
                "step_idx": step_idx,
                "action_time_s": t_act,
                "obs_time_s": t_obs,
                "fmi_status": fmi_status,
                "fmi_status_label": fmi_status_label(fmi_status),
                "head_mode": head_mode,
                "Head_required_applied": applied_head,
                "Head_required_recorded": rec_head,
                "prev_P_chillers_sum_W": prev_p_sum,
                "Mcw_calc_kg_s": mcw_calc,
                "P_chillers_sum": p_sum_now,
                "mlp_out_of_domain": bool(ood_features),
                "mlp_ood_features": "; ".join(ood_features),
            }
            eval_row.update(p_dict)
            eval_rows.append(eval_row)

            if progress_every_steps > 0 and (step_idx + 1) % progress_every_steps == 0:
                print(
                    f"  [{eid}] step {step_idx + 1}/{steps} "
                    f"({time.monotonic() - t0:.1f}s elapsed)",
                    flush=True,
                )

    obs_rel = f"observations/{eid}.csv"
    eval_rel = f"evaluator/{eid}.csv"
    obs_path = out_dir / obs_rel
    eval_path = out_dir / eval_rel
    _atomic_write_csv(obs_path, OBS_FIELDS, obs_rows)
    _atomic_write_csv(eval_path, EVAL_FIELDS, eval_rows)

    return {
        "episode_id": eid,
        "source_window_id": wid,
        "condition_id": cid,
        "head_mode": head_mode,
        "schedule_mode": schedule_mode,
        "start_time_s": start_s,
        "steps": steps,
        "seed": int(ep["seed"]),
        "schedule_sha256": str(ep["schedule_sha256"]),
        "observation_file": obs_rel,
        "observation_sha256": sha256_file(obs_path),
        "observation_bytes": obs_path.stat().st_size,
        "evaluator_file": eval_rel,
        "evaluator_sha256": sha256_file(eval_path),
        "evaluator_bytes": eval_path.stat().st_size,
        "fmi_warning_steps": warning_steps,
        "all_fmi_ok": warning_steps == 0,
        "mlp_ood_steps": ood_steps,
        "wall_clock_seconds": round(time.monotonic() - t0, 6),
    }


def run_pilot(
    *,
    alpha: Path | None,
    config: Path,
    out: Path,
    seed: int | None = None,
    dry_run: bool = False,
    synthetic: bool = False,
    window_id: list[str] | None = None,
    condition: list[str] | None = None,
    max_episodes: int | None = None,
    progress_every_steps: int = 72,
    authorize_alpha_dev: bool = False,
) -> dict[str, Any]:
    if not synthetic and not dry_run and not authorize_alpha_dev:
        raise PermissionError(
            "Real Alpha FMU execution requires explicit --authorize-alpha-dev flag."
        )
    if not synthetic and not dry_run and alpha is None:
        raise ValueError("--alpha is required for real FMU execution.")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty directory: {out}")

    plan = load_validated_pilot_spec(
        config,
        window_ids=window_id,
        conditions=condition,
        max_episodes=max_episodes,
        seed_override=seed,
    )
    planned = plan["planned_episodes"]
    um = plan["cfg"]["upstream_model"]

    if dry_run:
        return {
            "status": "DRY_RUN",
            "evidence_tier": "DRY_RUN_METADATA_ONLY",
            "planned_episodes": len(planned),
            "episode_ids": [p["episode_id"] for p in planned],
            "config_sha256": plan["config_sha256"],
            "splits_sha256": plan["splits_sha256"],
            "seed": plan["seed"],
        }

    if synthetic:
        mlp_params = _synthetic_mlp_params()
        exec_mode = "synthetic"
        evidence_tier = "SYNTHETIC_SOFTWARE_TEST_ONLY"
        mlp_sha = "SYNTHETIC_SOFTWARE_TEST_ONLY"
    else:
        npz_path = Path(um["exported_local_npz"])
        if npz_path.is_file():
            mlp_params = HeadMLPParams.load_npz(npz_path, expected_source_sha256=um["sha256"])
        else:
            mlp_params = extract_head_mlp_safely(Path(um["path"]), expected_sha256=um["sha256"])
        exec_mode = "alpha_fmu"
        evidence_tier = "EXPLORATORY_TRAIN_DOMAIN_REAL_FMU"
        mlp_sha = mlp_params.source_sha256

    out.mkdir(parents=True, exist_ok=True)
    completed: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    t_batch = time.monotonic()

    runtime: dict[str, Any] = {
        "checkpoint": "C10A_phase_d_pilot",
        "execution_mode": exec_mode,
        "evidence_tier": evidence_tier,
        "status": "IN_PROGRESS",
        "gate_a": "BLOCKED",
        "gate_b": "PENDING",
        "upstream_permission": "UNCONFIRMED",
        "config_path": str(config),
        "config_sha256": plan["config_sha256"],
        "splits_sha256": plan["splits_sha256"],
        "mlp_source_sha256": mlp_sha,
        "seed": plan["seed"],
        "communication_interval_s": COMMUNICATION_INTERVAL_S,
        "warmup_power_state_note": (
            "Matches upstream testcase.py:121 & :242-259: warm-up runs from "
            "start_time - 300s to start_time using recorded inputs, and "
            "prev_P_chillers_sum is initialized to 0.0 W for measured step 0."
        ),
        "planned_episode_count": len(planned),
        "planned_episode_ids": [p["episode_id"] for p in planned],
        "automatic_replacement_on_failure": False,
        "episodes": completed,
        "failed_episodes": failed,
    }
    _atomic_write_json(out / "runtime.json", runtime)

    for idx, ep in enumerate(planned):
        ep_id = ep["episode_id"]
        elapsed = time.monotonic() - t_batch
        eta_s = (elapsed / idx) * (len(planned) - idx) if idx > 0 else 0.0
        print(
            f"[{idx + 1}/{len(planned)}] Running {ep_id} "
            f"(elapsed {_format_duration_hhmmss(elapsed)}, ETA {_format_duration_hhmmss(eta_s)})",
            flush=True,
        )
        try:
            meta = _run_one_episode(
                ep,
                alpha_dir=alpha,
                mlp_params=mlp_params,
                out_dir=out,
                synthetic=synthetic,
                progress_every_steps=progress_every_steps,
            )
            completed.append(meta)
        except Exception as exc:
            msg = str(exc)
            failed.append({
                "episode_id": ep_id,
                "source_window_id": ep["source_window_id"],
                "condition_id": ep["condition_id"],
                "head_mode": ep["head_mode"],
                "error_type": type(exc).__name__,
                "error_message": msg,
                "negative_pressure_hint": "port_b.p" in msg or "Pressure =" in msg,
            })
            print(f"  [FAILED] {ep_id}: {type(exc).__name__}: {msg}", flush=True)
        runtime["total_wall_clock_seconds"] = round(time.monotonic() - t_batch, 6)
        _atomic_write_json(out / "runtime.json", runtime)

    runtime["status"] = "COMPLETE" if not failed else "PARTIAL_WITH_FAILURES"
    runtime["total_wall_clock_seconds"] = round(time.monotonic() - t_batch, 6)
    _atomic_write_json(out / "runtime.json", runtime)
    return runtime


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alpha", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--window-id", action="append", default=None)
    parser.add_argument("--condition", action="append", default=None)
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--progress-every-steps", type=int, default=72)
    parser.add_argument("--authorize-alpha-dev", action="store_true")
    args = parser.parse_args()
    result = run_pilot(**vars(args))
    print(
        f"status={result['status']} evidence={result['evidence_tier']} "
        f"completed={len(result.get('episodes', result.get('episode_ids', [])))}"
    )


if __name__ == "__main__":
    main()
