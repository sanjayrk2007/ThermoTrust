"""Independent verification, temperature sensitivity, and flow-support audit for C04 runs.

Supports both:
- Legacy 4-batch pilot verification (default when --run-dir is omitted):
  artifacts/c04_smoke_01, c04_smoke_02, c04_real_01, c04_real_02
- Generic single-batch or two-batch verification (--run-dir [--compare-dir])
  driven by any validated --manifest YAML.

Reads observations/*.csv for all runtime/sensitivity/flow diagnostics. Computes SHA-256
checksums on both observations/*.csv and evaluator/*.csv strictly for reproducibility
verification without leaking evaluator-only columns into any diagnostic or model.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from experiments.c01_pilot import SETPOINT_HIGH_K, SETPOINT_LOW_K
from experiments.generate import (
    CANDIDATE_SETPOINTS_K,
    DEFAULT_EPISODE_MANIFEST,
    OBSERVATION_FIELDS,
    load_episode_manifest,
    validate_episode_manifest,
)
from plant.adapter import (
    CLEAN_OUTPUT_VARS,
    COMMUNICATION_INTERVAL_S,
    DISTURBANCE_VARS,
    sha256_file,
)

SENSITIVITY_THRESHOLDS_C: tuple[float, ...] = (30.0, 33.0, 35.0, 37.0)
PROTECTED_TAGS: frozenset[str] = frozenset({"historical_reference", "fresh_reserved"})
C04_PILOT_EXPLORED_INTERVALS: tuple[tuple[str, float, float], ...] = (
    ("dev_chi3_5594700", 5594700.0, 5594700.0 + 288 * COMMUNICATION_INTERVAL_S),
    ("dev_chi4_6545100", 6545100.0, 6545100.0 + 288 * COMMUNICATION_INTERVAL_S),
    ("dev_chi5_3693900", 3693900.0, 3693900.0 + 288 * COMMUNICATION_INTERVAL_S),
    ("dev_chi6_4385100", 4385100.0, 4385100.0 + 288 * COMMUNICATION_INTERVAL_S),
)


def _longest_consecutive_run(mask: np.ndarray) -> int:
    best = 0
    cur = 0
    for flag in mask:
        if bool(flag):
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best


def _interval_overlap(a: tuple[float, float], b: tuple[float, float]) -> dict[str, Any]:
    lo_a, hi_a = a
    lo_b, hi_b = b
    overlap = max(0.0, min(hi_a, hi_b) - max(lo_a, lo_b))
    union = max(hi_a, hi_b) - min(lo_a, lo_b)
    return {
        "overlap_width": float(overlap),
        "iou": float(overlap / union) if union > 0.0 else 0.0,
        "is_disjoint": overlap == 0.0,
    }


def find_previously_explored_windows(
    source_windows: Mapping[str, Mapping[str, Any]],
    explored_intervals: Sequence[tuple[str, float, float]] = C04_PILOT_EXPLORED_INTERVALS,
) -> list[dict[str, Any]]:
    """Detect source windows overlapping previously explored intervals by time, not ID alone."""
    hits: list[dict[str, Any]] = []
    for wid, win in sorted(source_windows.items()):
        if win.get("provenance_tag") in PROTECTED_TAGS:
            continue
        s = float(win["start_time_s"])
        e = float(win.get("end_time_s", s + int(win.get("steps", 288)) * COMMUNICATION_INTERVAL_S))
        for ref_id, rs, re in explored_intervals:
            if s < re and e > rs:
                hits.append(
                    {
                        "source_window_id": wid,
                        "matched_pilot_window": ref_id,
                        "interval": [s, e],
                        "overlap_seconds": float(min(e, re) - max(s, rs)),
                    }
                )
    return hits


def verify_batch_artifacts(
    batch_dir: Path,
    expected_episodes: int,
    protected_window_ids: set[str],
    steps_per_episode: int = 288,
    expected_manifest_sha256: str | None = None,
    expected_episode_map: Mapping[str, Mapping[str, Any]] | None = None,
    allow_partial: bool = False,
) -> dict[str, Any]:
    rt = json.loads((batch_dir / "runtime.json").read_text(encoding="utf-8"))
    errors: list[str] = []
    episodes = rt.get("episodes", [])
    status = rt.get("status")
    allowed_statuses = ("COMPLETED", "PARTIAL") if allow_partial else ("COMPLETED",)
    if status not in allowed_statuses:
        errors.append(f"Unexpected status: {status}")
    if not allow_partial:
        if not rt.get("batch_all_fmi_ok", False):
            errors.append("batch_all_fmi_ok is not True")
        if rt.get("batch_has_fmi_warnings", True) or rt.get("batch_total_warning_steps", 1) != 0:
            errors.append("Non-zero FMI warnings detected")
    if expected_manifest_sha256 is not None and rt.get("episode_manifest_sha256") != expected_manifest_sha256:
        errors.append(
            f"episode_manifest_sha256 mismatch: expected {expected_manifest_sha256}, "
            f"got {rt.get('episode_manifest_sha256')}"
        )
    if not allow_partial and (len(episodes) != expected_episodes or rt.get("completed_episodes") != expected_episodes):
        errors.append(f"Expected {expected_episodes} episodes, found {len(episodes)}")

    seen_ids: set[str] = set()
    total_steps = 0
    obs_hashes: dict[str, str] = {}
    eval_hashes: dict[str, str] = {}
    sched_hashes: dict[str, str] = {}
    source_windows: dict[str, str] = {}
    allowed_set = set(CANDIDATE_SETPOINTS_K)

    for ep in episodes:
        eid = ep["episode_id"]
        wid = ep["source_window_id"]
        if eid in seen_ids:
            errors.append(f"Duplicate episode_id: {eid}")
        seen_ids.add(eid)
        if wid in protected_window_ids:
            errors.append(f"Protected window contamination: {eid} -> {wid}")
        exp_steps = steps_per_episode
        if expected_episode_map is not None:
            if eid not in expected_episode_map:
                errors.append(f"Unexpected episode_id not in manifest: {eid}")
            else:
                exp = expected_episode_map[eid]
                if wid != exp["source_window_id"]:
                    errors.append(f"{eid}: source_window_id {wid} != manifest {exp['source_window_id']}")
                exp_steps = int(exp["steps"])
        if ep.get("steps") != exp_steps:
            errors.append(f"{eid}: expected {exp_steps} steps, got {ep.get('steps')}")
        if (
            not ep.get("all_fmi_ok", False)
            or ep.get("fmi2_warning_steps", 1) != 0
            or ep.get("fmi2_error_or_other_steps", 1) != 0
        ):
            errors.append(f"{eid}: non-OK FMI status recorded")

        obs_path = batch_dir / ep["observation_file"]
        eval_path = batch_dir / ep["evaluator_file"]
        if not obs_path.is_file() or not eval_path.is_file():
            errors.append(f"{eid}: missing observation or evaluator CSV")
            continue

        actual_obs_sha = sha256_file(obs_path)
        actual_eval_sha = sha256_file(eval_path)
        if actual_obs_sha != ep["observation_sha256"]:
            errors.append(f"{eid}: observation SHA-256 mismatch")
        if actual_eval_sha != ep["evaluator_sha256"]:
            errors.append(f"{eid}: evaluator SHA-256 mismatch")

        obs_hashes[eid] = actual_obs_sha
        eval_hashes[eid] = actual_eval_sha
        sched_hashes[eid] = ep["schedule_sha256"]
        source_windows[eid] = wid

        df = pd.read_csv(obs_path)
        if tuple(df.columns) != OBSERVATION_FIELDS:
            errors.append(f"{eid}: observation columns do not match approved runtime inventory")
        if len(df) != exp_steps:
            errors.append(f"{eid}: CSV row count {len(df)} != {exp_steps}")
        total_steps += len(df)
        if not np.allclose(df["obs_time_s"] - df["action_time_s"], COMMUNICATION_INTERVAL_S):
            errors.append(f"{eid}: obs_time_s - action_time_s != 300s")
        if len(df) > 1 and not np.allclose(np.diff(df["action_time_s"]), COMMUNICATION_INTERVAL_S):
            errors.append(f"{eid}: non-300s action_time_s step")
        for col in (*CLEAN_OUTPUT_VARS, *DISTURBANCE_VARS):
            if col not in df.columns or not np.isfinite(df[col].to_numpy(dtype=float)).all():
                errors.append(f"{eid}: missing or non-finite values in {col}")

        # Candidate override validation
        ov_mask = df["setpoint_override"].to_numpy(dtype=int) == 1
        if ov_mask.any():
            ov_vals = df.loc[ov_mask, "Tchws_set_CHI_applied"].to_numpy(dtype=float)
            if not all(any(np.isclose(v, c, atol=1e-9) for c in allowed_set) for v in ov_vals):
                errors.append(f"{eid}: override value outside documented candidates {sorted(allowed_set)}")
        if not ov_mask.all():
            nom_app = df.loc[~ov_mask, "Tchws_set_CHI_applied"].to_numpy(dtype=float)
            nom_rec = df.loc[~ov_mask, "Tchws_set_CHI_recorded"].to_numpy(dtype=float)
            if not np.allclose(nom_app, nom_rec, atol=1e-9):
                errors.append(f"{eid}: non-override applied setpoint differs from recorded setpoint")

        # Verify evaluator CSV row count & FMI status column strictly without exposing raw outputs
        ev_df = pd.read_csv(eval_path, usecols=["step_idx", "fmi_status"])
        if len(ev_df) != exp_steps:
            errors.append(f"{eid}: evaluator row count {len(ev_df)} != {exp_steps}")
        if not (ev_df["fmi_status"] == 0).all():
            errors.append(f"{eid}: evaluator CSV contains non-zero fmi_status")

    if expected_episode_map is not None and not allow_partial:
        missing_ids = sorted(set(expected_episode_map.keys()) - seen_ids)
        if missing_ids:
            errors.append(f"Missing expected episode_ids from manifest: {missing_ids[:5]}")

    # Strict partial-batch accounting when explicit failed/pending lists are present.
    partial_accounting_verified: bool | None = None
    partial_accounting_note: str | None = None
    if allow_partial and expected_episode_map is not None:
        has_failed_list = isinstance(rt.get("failed_episodes"), list)
        has_pending_list = isinstance(rt.get("pending_episodes"), list)
        if not (has_failed_list and has_pending_list):
            partial_accounting_verified = False
            partial_accounting_note = (
                "Historical checkpoint format lacks explicit failed_episodes and/or "
                "pending_episodes lists; full partial accounting could not be verified."
            )
        else:
            comp_ids = [str(ep["episode_id"]) for ep in episodes]
            fail_ids = [str(f["episode_id"]) for f in rt["failed_episodes"]]
            pend_ids = [str(pid) for pid in rt["pending_episodes"]]
            if len(comp_ids) != len(set(comp_ids)):
                errors.append("Partial accounting: duplicate IDs in completed episodes")
            if len(fail_ids) != len(set(fail_ids)):
                errors.append("Partial accounting: duplicate IDs in failed_episodes")
            if len(pend_ids) != len(set(pend_ids)):
                errors.append("Partial accounting: duplicate IDs in pending_episodes")
            s_comp, s_fail, s_pend = set(comp_ids), set(fail_ids), set(pend_ids)
            if s_comp & s_fail:
                errors.append(f"Partial accounting: overlap between completed and failed: {sorted(s_comp & s_fail)[:5]}")
            if s_comp & s_pend:
                errors.append(f"Partial accounting: overlap between completed and pending: {sorted(s_comp & s_pend)[:5]}")
            if s_fail & s_pend:
                errors.append(f"Partial accounting: overlap between failed and pending: {sorted(s_fail & s_pend)[:5]}")
            expected_set = set(expected_episode_map.keys())
            union_set = s_comp | s_fail | s_pend
            missing_union = sorted(expected_set - union_set)
            unexpected_union = sorted(union_set - expected_set)
            if missing_union:
                errors.append(f"Partial accounting: missing manifest episode IDs: {missing_union[:5]}")
            if unexpected_union:
                errors.append(f"Partial accounting: unexpected episode IDs: {unexpected_union[:5]}")
            if int(rt.get("completed_episodes", -1)) != len(comp_ids):
                errors.append("Partial accounting: completed_episodes count mismatch")
            if int(rt.get("failed_episode_count", -1)) != len(fail_ids):
                errors.append("Partial accounting: failed_episode_count mismatch")
            if int(rt.get("pending_episode_count", -1)) != len(pend_ids):
                errors.append("Partial accounting: pending_episode_count mismatch")
            planned = int(rt.get("planned_episodes", -1))
            if len(comp_ids) + len(fail_ids) + len(pend_ids) != planned or planned != len(expected_set):
                errors.append(
                    f"Partial accounting: {len(comp_ids)}+{len(fail_ids)}+{len(pend_ids)} != planned {planned} "
                    f"(manifest {len(expected_set)})"
                )
            partial_accounting_verified = not any(e.startswith("Partial accounting:") for e in errors)

    reused_sources = sorted({str(ep["reused_from"]) for ep in episodes if ep.get("reused") and ep.get("reused_from")})
    return {
        "batch_dir": str(batch_dir),
        "status": status,
        "execution_mode": rt.get("execution_mode"),
        "alpha_revision": rt.get("alpha_revision"),
        "alpha_resources_manifest_sha256": rt.get("alpha_resources_manifest_sha256"),
        "episode_manifest_sha256": rt.get("episode_manifest_sha256"),
        "resume_from": rt.get("resume_from"),
        "reused_episode_count": sum(1 for ep in episodes if ep.get("reused")),
        "reused_sources": reused_sources,
        "failed_episode_count": int(rt.get("failed_episode_count", len(rt.get("failed_episodes", [])))),
        "pending_episode_count": int(rt.get("pending_episode_count", len(rt.get("pending_episodes", [])))),
        "partial_accounting_verified": partial_accounting_verified,
        "partial_accounting_note": partial_accounting_note,
        "total_wall_clock_seconds": rt.get("total_wall_clock_seconds"),
        "episode_count": len(episodes),
        "total_measured_steps": total_steps,
        "mean_seconds_per_episode": round(rt["total_wall_clock_seconds"] / len(episodes), 6) if episodes else None,
        "mean_seconds_per_step": round(rt["total_wall_clock_seconds"] / total_steps, 6) if total_steps else None,
        "obs_hashes": obs_hashes,
        "eval_hashes": eval_hashes,
        "sched_hashes": sched_hashes,
        "source_windows": source_windows,
        "total_obs_bytes": sum(ep["observation_bytes"] for ep in episodes),
        "total_eval_bytes": sum(ep["evaluator_bytes"] for ep in episodes),
        "errors": errors,
        "passed": len(errors) == 0,
    }


def compare_batches(a: Mapping[str, Any], b: Mapping[str, Any]) -> dict[str, Any]:
    same_ids = list(a["obs_hashes"].keys()) == list(b["obs_hashes"].keys())
    same_windows = a["source_windows"] == b["source_windows"]
    same_sched = a["sched_hashes"] == b["sched_hashes"]
    same_obs = a["obs_hashes"] == b["obs_hashes"]
    same_eval = a["eval_hashes"] == b["eval_hashes"]
    same_rev = a["alpha_revision"] == b["alpha_revision"]
    same_manifest = (
        a["alpha_resources_manifest_sha256"] == b["alpha_resources_manifest_sha256"]
        and a["episode_manifest_sha256"] == b["episode_manifest_sha256"]
    )
    return {
        "compared": True,
        "same_episode_ids": same_ids,
        "same_source_windows": same_windows,
        "same_schedules": same_sched,
        "same_observation_hashes": same_obs,
        "same_evaluator_hashes": same_eval,
        "same_alpha_revision": same_rev,
        "same_input_manifests": same_manifest,
        "exact_reproducibility": all(
            [same_ids, same_windows, same_sched, same_obs, same_eval, same_rev, same_manifest]
        ),
    }


def temperature_sensitivity_audit(
    batch_dir: Path,
    episode_meta: Sequence[Mapping[str, Any]],
    thresholds_c: Sequence[float] = SENSITIVITY_THRESHOLDS_C,
) -> dict[str, Any]:
    """Compute exploratory Tcw_returnPipe sensitivity stats from observations/*.csv only."""
    ep_dfs: list[tuple[str, str, pd.DataFrame]] = []
    for ep in episode_meta:
        df = pd.read_csv(batch_dir / ep["observation_file"])
        ep_dfs.append((ep["episode_id"], ep["source_window_id"], df))

    results: dict[str, Any] = {}
    for thr_c in thresholds_c:
        thr_k = thr_c + 273.15
        ep_exceed_steps = 0
        ep_total_steps = 0
        ep_deg_min = 0.0
        ep_max_excess = 0.0
        ep_longest_steps = 0

        by_win: dict[str, list[dict[str, float]]] = defaultdict(list)
        for _eid, wid, df in ep_dfs:
            temps = df["Tcw_returnPipe"].to_numpy(dtype=float)
            excess = np.maximum(temps - thr_k, 0.0)
            above = excess > 0.0
            n_above = int(above.sum())
            n_tot = int(len(temps))
            dm = float(excess.sum() * 5.0)
            mx = float(excess.max())
            longest = _longest_consecutive_run(above)

            ep_exceed_steps += n_above
            ep_total_steps += n_tot
            ep_deg_min += dm
            if mx > ep_max_excess:
                ep_max_excess = mx
            if longest > ep_longest_steps:
                ep_longest_steps = longest

            by_win[wid].append(
                {
                    "exceed_steps": n_above,
                    "total_steps": n_tot,
                    "rate_pct": 100.0 * n_above / n_tot,
                    "degree_minutes": dm,
                    "max_excess_c": mx,
                    "longest_steps": longest,
                }
            )

        per_window = {}
        for wid, items in sorted(by_win.items()):
            per_window[wid] = {
                "episode_count": len(items),
                "mean_exceed_rate_pct": float(np.mean([i["rate_pct"] for i in items])),
                "mean_exceed_steps_per_ep": float(np.mean([i["exceed_steps"] for i in items])),
                "mean_degree_minutes_per_ep": float(np.mean([i["degree_minutes"] for i in items])),
                "max_excess_c": float(max(i["max_excess_c"] for i in items)),
                "longest_consecutive_minutes": int(max(i["longest_steps"] for i in items) * 5),
            }

        results[f"{thr_c:.0f}C"] = {
            "threshold_c": thr_c,
            "threshold_k": thr_k,
            "episode_weighted": {
                "exceeded_steps": ep_exceed_steps,
                "total_steps": ep_total_steps,
                "exceeded_pct": 100.0 * ep_exceed_steps / ep_total_steps,
                "total_degree_minutes": ep_deg_min,
                "mean_degree_minutes_per_episode": ep_deg_min / len(ep_dfs),
                "max_excess_c": ep_max_excess,
                "longest_consecutive_steps_single_episode": ep_longest_steps,
                "longest_consecutive_minutes_single_episode": ep_longest_steps * 5,
            },
            "source_window_balanced": {
                "n_source_windows": len(per_window),
                "mean_exceed_rate_pct": float(np.mean([w["mean_exceed_rate_pct"] for w in per_window.values()])),
                "mean_degree_minutes_per_episode": float(
                    np.mean([w["mean_degree_minutes_per_ep"] for w in per_window.values()])
                ),
                "max_excess_c": float(max(w["max_excess_c"] for w in per_window.values())),
                "longest_consecutive_minutes_single_episode": int(
                    max(w["longest_consecutive_minutes"] for w in per_window.values())
                ),
            },
            "per_source_window": per_window,
        }
    return results


def enhanced_flow_support_audit(
    batch_dir: Path,
    episode_meta: Sequence[Mapping[str, Any]],
    source_windows_meta: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute central 5-95% overlap, action-conditional flow overlap, and chiller distributions."""
    by_win: dict[str, list[pd.DataFrame]] = defaultdict(list)
    for ep in episode_meta:
        df = pd.read_csv(batch_dir / ep["observation_file"])
        by_win[ep["source_window_id"]].append(df)

    win_dfs = {wid: pd.concat(dfs, ignore_index=True) for wid, dfs in sorted(by_win.items())}
    wids = sorted(win_dfs.keys())

    q_ranges = {
        wid: (
            float(np.quantile(df["VolumeFlowRate_cw"], 0.05)),
            float(np.quantile(df["VolumeFlowRate_cw"], 0.95)),
        )
        for wid, df in win_dfs.items()
    }
    pairwise_q05_q95 = []
    disjoint_q05_q95 = 0
    for i in range(len(wids)):
        for j in range(i + 1, len(wids)):
            wa, wb = wids[i], wids[j]
            ov = _interval_overlap(q_ranges[wa], q_ranges[wb])
            if ov["is_disjoint"]:
                disjoint_q05_q95 += 1
            pairwise_q05_q95.append({"window_a": wa, "window_b": wb, **ov})

    action_conditional: dict[str, Any] = {}
    for sp_k in (SETPOINT_LOW_K, SETPOINT_HIGH_K):
        act_ranges = {}
        for wid, df in win_dfs.items():
            sub = df[np.isclose(df["Tchws_set_CHI_applied"], sp_k, atol=1e-6)]["VolumeFlowRate_cw"]
            if len(sub) > 0:
                act_ranges[wid] = {
                    "n": int(len(sub)),
                    "min": float(sub.min()),
                    "q05": float(np.quantile(sub, 0.05)),
                    "q95": float(np.quantile(sub, 0.95)),
                    "max": float(sub.max()),
                }
        disjoint_full = 0
        disjoint_q = 0
        for i in range(len(wids)):
            for j in range(i + 1, len(wids)):
                wa, wb = wids[i], wids[j]
                if wa in act_ranges and wb in act_ranges:
                    ov_f = _interval_overlap(
                        (act_ranges[wa]["min"], act_ranges[wa]["max"]),
                        (act_ranges[wb]["min"], act_ranges[wb]["max"]),
                    )
                    ov_q = _interval_overlap(
                        (act_ranges[wa]["q05"], act_ranges[wa]["q95"]),
                        (act_ranges[wb]["q05"], act_ranges[wb]["q95"]),
                    )
                    if ov_f["is_disjoint"]:
                        disjoint_full += 1
                    if ov_q["is_disjoint"]:
                        disjoint_q += 1
        action_conditional[f"{sp_k:.2f}K"] = {
            "per_window": act_ranges,
            "disjoint_pairs_full_range": disjoint_full,
            "disjoint_pairs_q05_q95": disjoint_q,
        }

    chiller_dist = {}
    for wid, df in win_dfs.items():
        pat = source_windows_meta.get(wid, {}).get("chiller_pattern", "unknown")
        chiller_dist[wid] = {
            "chiller_pattern": pat,
            "n_episodes": len(by_win[wid]),
            "n_rows_total": int(len(df)),
            "flow_m3s": {
                "min": float(df["VolumeFlowRate_cw"].min()),
                "q05": float(np.quantile(df["VolumeFlowRate_cw"], 0.05)),
                "q50": float(np.quantile(df["VolumeFlowRate_cw"], 0.50)),
                "q95": float(np.quantile(df["VolumeFlowRate_cw"], 0.95)),
                "max": float(df["VolumeFlowRate_cw"].max()),
            },
            "Tcw_returnPipe_c": {
                "min": float(df["Tcw_returnPipe"].min() - 273.15),
                "mean": float(df["Tcw_returnPipe"].mean() - 273.15),
                "max": float(df["Tcw_returnPipe"].max() - 273.15),
            },
            "Tcw_supply_c": {
                "min": float(df["Tcw_supply"].min() - 273.15),
                "mean": float(df["Tcw_supply"].mean() - 273.15),
                "max": float(df["Tcw_supply"].max() - 273.15),
            },
            "Tchw_supply_c": {
                "min": float(df["Tchw_supply"].min() - 273.15),
                "mean": float(df["Tchw_supply"].mean() - 273.15),
                "max": float(df["Tchw_supply"].max() - 273.15),
            },
        }

    return {
        "effective_distinct_source_windows": len(wids),
        "total_episodes": len(episode_meta),
        "pairwise_q05_q95_overlap": pairwise_q05_q95,
        "disjoint_pairs_q05_q95": disjoint_q05_q95,
        "action_conditional_flow_overlap": action_conditional,
        "chiller_specific_distributions": chiller_dist,
        "range_overlap_implies_multivariate_support": False,
        "c03_blocker_resolved": False,
    }


def _strip_hashes(batch: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in batch.items() if k not in ("obs_hashes", "eval_hashes", "sched_hashes", "source_windows")}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Independently verify C04 real FMU artifacts.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_EPISODE_MANIFEST)
    parser.add_argument("--artifacts-root", type=Path, default=Path("artifacts"))
    parser.add_argument("--run-dir", type=Path, default=None, help="Generic single-batch verification directory.")
    parser.add_argument("--compare-dir", type=Path, default=None, help="Optional repeat batch directory to compare against --run-dir.")
    parser.add_argument("--allow-partial", action="store_true", help="Verify integrity of completed episodes inside a PARTIAL batch without treating it as COMPLETED.")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    manifest = load_episode_manifest(args.manifest)
    manifest_sha = sha256_file(args.manifest)
    validated = validate_episode_manifest(manifest)
    sw = validated["source_windows"]
    protected_ids = {wid for wid, w in sw.items() if w.get("provenance_tag") in PROTECTED_TAGS}
    ep_map = {e["episode_id"]: e for e in validated["episodes"]}
    explored_hits = find_previously_explored_windows(sw)

    if args.run_dir is not None:
        primary = verify_batch_artifacts(
            args.run_dir,
            expected_episodes=len(ep_map),
            protected_window_ids=protected_ids,
            expected_manifest_sha256=manifest_sha,
            expected_episode_map=ep_map,
            allow_partial=args.allow_partial,
        )
        batches: dict[str, Any] = {"run_dir": _strip_hashes(primary)}
        if args.compare_dir is not None:
            repeat = verify_batch_artifacts(
                args.compare_dir,
                expected_episodes=len(ep_map),
                protected_window_ids=protected_ids,
                expected_manifest_sha256=manifest_sha,
                expected_episode_map=ep_map,
                allow_partial=args.allow_partial,
            )
            batches["compare_dir"] = _strip_hashes(repeat)
            repro = compare_batches(primary, repeat)
            all_ok = primary["passed"] and repeat["passed"] and repro["exact_reproducibility"]
        else:
            repro = {"compared": False, "exact_reproducibility": None}
            all_ok = primary["passed"]

        rt_primary = json.loads((args.run_dir / "runtime.json").read_text(encoding="utf-8"))
        temp_sens = temperature_sensitivity_audit(args.run_dir, rt_primary["episodes"])
        flow_audit = enhanced_flow_support_audit(args.run_dir, rt_primary["episodes"], sw)
        report: dict[str, Any] = {
            "mode": "two_batch" if args.compare_dir is not None else "single_batch",
            "manifest": str(args.manifest),
            "manifest_sha256": manifest_sha,
            "previously_explored_windows_detected": explored_hits,
            "batches": batches,
            "reproducibility": repro,
            "temperature_sensitivity_Tcw_returnPipe": temp_sens,
            "enhanced_flow_support": flow_audit,
            "all_checks_passed": all_ok,
        }
    else:
        smoke1 = verify_batch_artifacts(
            args.artifacts_root / "c04_smoke_01", 1, protected_ids, expected_manifest_sha256=manifest_sha
        )
        smoke2 = verify_batch_artifacts(
            args.artifacts_root / "c04_smoke_02", 1, protected_ids, expected_manifest_sha256=manifest_sha
        )
        real1 = verify_batch_artifacts(
            args.artifacts_root / "c04_real_01", 12, protected_ids,
            expected_manifest_sha256=manifest_sha, expected_episode_map=ep_map,
        )
        real2 = verify_batch_artifacts(
            args.artifacts_root / "c04_real_02", 12, protected_ids,
            expected_manifest_sha256=manifest_sha, expected_episode_map=ep_map,
        )
        smoke_cmp = compare_batches(smoke1, smoke2)
        real_cmp = compare_batches(real1, real2)
        all_ok = all([
            smoke1["passed"],
            smoke2["passed"],
            real1["passed"],
            real2["passed"],
            smoke_cmp["exact_reproducibility"],
            real_cmp["exact_reproducibility"],
        ])
        rt_real1 = json.loads((args.artifacts_root / "c04_real_01" / "runtime.json").read_text(encoding="utf-8"))
        temp_sens = temperature_sensitivity_audit(args.artifacts_root / "c04_real_01", rt_real1["episodes"])
        flow_audit = enhanced_flow_support_audit(args.artifacts_root / "c04_real_01", rt_real1["episodes"], sw)
        report = {
            "mode": "pilot_four_batch",
            "manifest": str(args.manifest),
            "manifest_sha256": manifest_sha,
            "previously_explored_windows_detected": explored_hits,
            "batches": {
                "c04_smoke_01": _strip_hashes(smoke1),
                "c04_smoke_02": _strip_hashes(smoke2),
                "c04_real_01": _strip_hashes(real1),
                "c04_real_02": _strip_hashes(real2),
            },
            "reproducibility": {
                "smoke_01_vs_smoke_02": smoke_cmp,
                "real_01_vs_real_02": real_cmp,
            },
            "temperature_sensitivity_Tcw_returnPipe": temp_sens,
            "enhanced_flow_support": flow_audit,
            "all_checks_passed": all_ok,
        }

    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text)
    return 0 if report["all_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
