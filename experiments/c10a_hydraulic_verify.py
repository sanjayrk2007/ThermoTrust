"""C10A Phase D — Independent verifier and paired scientific comparison CLI.

Checks checksums, episode accounting, clock alignment, evaluator isolation,
recorded-head source equality, dynamic-head recomputation from lagged power,
optional repeat-run reproducibility, and paired A/B & C/D sensitivity metrics.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import yaml

from experiments.c10a_hydraulic_pilot import _synthetic_mlp_params
from plant.adapter import COMMUNICATION_INTERVAL_S, load_recorded_window
from plant.hydraulic_head import (
    POWER_OUTPUT_KEYS,
    HeadMLPParams,
    compute_component_counts,
    compute_mcw_kg_s,
    extract_head_mlp_safely,
    mcw_to_head_input,
    sha256_file,
)

DEFAULT_CONFIG = Path("configs/c10a_hydraulic.yaml")
COMPARE_CHANNELS = (
    "Head_required",
    "VolumeFlowRate_cw",
    "Tcw_returnPipe",
    "Tcw_supply",
    "Tchw_supply",
    "P_chillers_sum",
)


def _diff_stats(diff: np.ndarray) -> dict[str, float]:
    ad = np.abs(diff)
    return {
        "n": int(len(diff)),
        "mae": float(ad.mean()),
        "signed_bias": float(diff.mean()),
        "rmse": float(np.sqrt(np.mean(diff ** 2))),
        "median_abs": float(np.median(ad)),
        "p95_abs": float(np.quantile(ad, 0.95)),
        "max_abs": float(ad.max()),
    }


def _load_mlp_for_run(rt: Mapping[str, Any], cfg: Mapping[str, Any]) -> HeadMLPParams:
    if rt["execution_mode"] == "synthetic":
        return _synthetic_mlp_params()
    um = cfg["upstream_model"]
    npz_path = Path(um["exported_local_npz"])
    if npz_path.is_file():
        return HeadMLPParams.load_npz(npz_path, expected_source_sha256=um["sha256"])
    return extract_head_mlp_safely(Path(um["path"]), expected_sha256=um["sha256"])


def verify_run(
    run_dir: Path,
    *,
    config_path: Path = DEFAULT_CONFIG,
    alpha_dir: Path | None = None,
) -> dict[str, Any]:
    errors: list[str] = []
    rt_path = run_dir / "runtime.json"
    if not rt_path.is_file():
        raise FileNotFoundError(f"Missing runtime.json in {run_dir}")
    rt = json.loads(rt_path.read_text(encoding="utf-8"))
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    splits = yaml.safe_load(Path("data/splits.yaml").read_text(encoding="utf-8"))
    protected = set(splits["protected"]) | set(splits["source_window_ids"]["calibration"])

    if rt["config_sha256"] != sha256_file(config_path):
        errors.append("config_sha256 mismatch")
    if rt["splits_sha256"] != splits["sha256"]:
        errors.append("splits_sha256 mismatch")

    episodes = rt.get("episodes", [])
    seen_ids = [e["episode_id"] for e in episodes]
    if len(seen_ids) != len(set(seen_ids)):
        errors.append("duplicate episode_id in runtime.json")

    mlp_params = _load_mlp_for_run(rt, cfg)
    is_real = rt["execution_mode"] == "alpha_fmu"
    if is_real and alpha_dir is None:
        errors.append("alpha_dir required to verify recorded-head equality on real FMU run")

    checked = 0
    for ep in episodes:
        eid = ep["episode_id"]
        wid = ep["source_window_id"]
        if wid in protected:
            errors.append(f"{eid}: protected window contamination ({wid})")

        obs_path = run_dir / ep["observation_file"]
        eval_path = run_dir / ep["evaluator_file"]
        if not obs_path.is_file() or not eval_path.is_file():
            errors.append(f"{eid}: missing obs or eval CSV")
            continue
        if sha256_file(obs_path) != ep["observation_sha256"]:
            errors.append(f"{eid}: observation SHA-256 mismatch")
        if sha256_file(eval_path) != ep["evaluator_sha256"]:
            errors.append(f"{eid}: evaluator SHA-256 mismatch")

        obs_df = pd.read_csv(obs_path)
        ev_df = pd.read_csv(eval_path)
        # Evaluator leakage guard
        leaked = [c for c in (*POWER_OUTPUT_KEYS, "P_chillers_sum", "prev_P_chillers_sum_W") if c in obs_df.columns]
        if leaked:
            errors.append(f"{eid}: evaluator leakage in observations CSV: {leaked}")

        steps = int(ep["steps"])
        start_s = float(ep["start_time_s"])
        if len(obs_df) != steps or len(ev_df) != steps:
            errors.append(f"{eid}: row count mismatch ({len(obs_df)}/{len(ev_df)} != {steps})")
            continue
        expected_act = start_s + np.arange(steps) * COMMUNICATION_INTERVAL_S
        expected_obs = expected_act + COMMUNICATION_INTERVAL_S
        if not np.allclose(obs_df["action_time_s"].to_numpy(), expected_act, atol=1e-6):
            errors.append(f"{eid}: action_time_s misalignment")
        if not np.allclose(obs_df["obs_time_s"].to_numpy(), expected_obs, atol=1e-6):
            errors.append(f"{eid}: obs_time_s misalignment")

        # Finite checks on numeric observation columns
        num_cols = [c for c in ("Tchw_supply", "Tcw_supply", "Tcw_returnPipe", "VolumeFlowRate_cw", "Head_required") if c in obs_df.columns]
        if not np.isfinite(obs_df[num_cols].to_numpy(dtype=float)).all():
            errors.append(f"{eid}: non-finite values in observations CSV")

        # Verify previous-step power causality inside evaluator CSV
        prev_p = ev_df["prev_P_chillers_sum_W"].to_numpy(dtype=float)
        cur_p = ev_df["P_chillers_sum"].to_numpy(dtype=float)
        if abs(prev_p[0]) > 1e-12:
            errors.append(f"{eid}: step 0 prev_P_chillers_sum_W != 0.0")
        if not np.allclose(prev_p[1:], cur_p[:-1], atol=1e-9, rtol=1e-12):
            errors.append(f"{eid}: lagged power causality violation")

        if ep["head_mode"] == "recorded_head":
            if not np.allclose(obs_df["Head_required"].to_numpy(dtype=float), obs_df["Head_required_recorded"].to_numpy(dtype=float), atol=1e-12):
                errors.append(f"{eid}: recorded_head != Head_required_recorded")
            if is_real and alpha_dir is not None:
                rec_a, _ = load_recorded_window(alpha_dir, expected_act.tolist())
                src_heads = np.array([rec_a[float(t)]["Head_required"] for t in expected_act], dtype=float)
                if not np.allclose(obs_df["Head_required"].to_numpy(dtype=float), src_heads, atol=1e-12):
                    errors.append(f"{eid}: recorded_head != upstream source CSV")
        elif ep["head_mode"] == "dynamic_head":
            # Independently recompute Mcw and Head_required from lagged power
            if is_real and alpha_dir is not None:
                rec_a, _ = load_recorded_window(alpha_dir, expected_act.tolist())
                for i in range(steps):
                    t = float(expected_act[i])
                    mcw = compute_mcw_kg_s(
                        float(obs_df["Mchw"].iloc[i]),
                        float(prev_p[i]),
                        float(obs_df["Tchw_r"].iloc[i]),
                        float(obs_df["Tchws_set_CHI_commanded"].iloc[i]),
                    )
                    chi_n, hex_n, ct_n = compute_component_counts(rec_a[t])
                    h_re = mlp_params.predict(chi_n, hex_n, ct_n, mcw_to_head_input(mcw))
                    if abs(h_re - float(obs_df["Head_required"].iloc[i])) > 1e-5:
                        errors.append(f"{eid}: dynamic Head_required recompute mismatch at step {i}")
                        break

        checked += 1

    # Check paired A/B and C/D action & disturbance matching
    by_wc: dict[tuple[str, str], dict[str, Any]] = {
        (e["source_window_id"], e["condition_id"]): e for e in episodes
    }
    for wid in sorted({e["source_window_id"] for e in episodes}):
        for c_rec, c_dyn in (("A_recorded_nominal", "B_dynamic_nominal"), ("C_recorded_seeded", "D_dynamic_seeded")):
            if (wid, c_rec) in by_wc and (wid, c_dyn) in by_wc:
                o1 = pd.read_csv(run_dir / by_wc[(wid, c_rec)]["observation_file"])
                o2 = pd.read_csv(run_dir / by_wc[(wid, c_dyn)]["observation_file"])
                for col in ("Tchws_set_CHI_commanded", "Twb_outside", "Mchw", "Tchw_r"):
                    if not np.allclose(o1[col].to_numpy(dtype=float), o2[col].to_numpy(dtype=float), atol=1e-12):
                        errors.append(f"{wid} {c_rec} vs {c_dyn}: mismatched {col}")

    return {
        "run_dir": str(run_dir),
        "execution_mode": rt["execution_mode"],
        "evidence_tier": rt["evidence_tier"],
        "checked_episodes": checked,
        "failed_episodes": len(rt.get("failed_episodes", [])),
        "all_checks_passed": len(errors) == 0,
        "errors": errors,
    }


def compare_runs(run1: Path, run2: Path) -> dict[str, Any]:
    rt1 = json.loads((run1 / "runtime.json").read_text(encoding="utf-8"))
    rt2 = json.loads((run2 / "runtime.json").read_text(encoding="utf-8"))
    ep1 = {e["episode_id"]: e for e in rt1["episodes"]}
    ep2 = {e["episode_id"]: e for e in rt2["episodes"]}
    mismatches: list[str] = []
    if set(ep1) != set(ep2):
        mismatches.append("episode_id sets differ")
    for eid in sorted(set(ep1) & set(ep2)):
        for k in ("observation_sha256", "evaluator_sha256", "schedule_sha256"):
            if ep1[eid][k] != ep2[eid][k]:
                mismatches.append(f"{eid}: {k} mismatch")
    return {
        "reproducible": len(mismatches) == 0,
        "compared_episodes": len(set(ep1) & set(ep2)),
        "mismatches": mismatches,
    }


def analyze_paired(run_dir: Path) -> dict[str, Any]:
    """Produce paired A/B (nominal) and C/D (seeded) scientific comparison metrics."""
    rt = json.loads((run_dir / "runtime.json").read_text(encoding="utf-8"))
    by_wc: dict[tuple[str, str], dict[str, Any]] = {
        (e["source_window_id"], e["condition_id"]): e for e in rt["episodes"]
    }
    windows = sorted({e["source_window_id"] for e in rt["episodes"]})
    pairs = (("AB_nominal", "A_recorded_nominal", "B_dynamic_nominal"), ("CD_seeded", "C_recorded_seeded", "D_dynamic_seeded"))

    result: dict[str, Any] = {
        "scope": "TRAINING_DOMAIN_SIMULATOR_FIDELITY_DIAGNOSTIC_ONLY",
        "evidence_tier": rt["evidence_tier"],
        "execution_mode": rt["execution_mode"],
        "generalization_claim": False,
        "pairs": {},
    }
    for pname, c_rec, c_dyn in pairs:
        per_window: dict[str, Any] = {}
        pooled_diffs: dict[str, list[np.ndarray]] = {ch: [] for ch in COMPARE_CHANNELS}
        wb_mae: dict[str, list[float]] = {ch: [] for ch in COMPARE_CHANNELS}
        for wid in windows:
            if (wid, c_rec) not in by_wc or (wid, c_dyn) not in by_wc:
                continue
            o_rec = pd.read_csv(run_dir / by_wc[(wid, c_rec)]["observation_file"])
            o_dyn = pd.read_csv(run_dir / by_wc[(wid, c_dyn)]["observation_file"])
            e_rec = pd.read_csv(run_dir / by_wc[(wid, c_rec)]["evaluator_file"])
            e_dyn = pd.read_csv(run_dir / by_wc[(wid, c_dyn)]["evaluator_file"])

            w_stats: dict[str, Any] = {}
            for ch in COMPARE_CHANNELS:
                if ch == "P_chillers_sum":
                    d = e_dyn[ch].to_numpy(dtype=float) - e_rec[ch].to_numpy(dtype=float)
                else:
                    d = o_dyn[ch].to_numpy(dtype=float) - o_rec[ch].to_numpy(dtype=float)
                st = _diff_stats(d)
                w_stats[ch] = st
                pooled_diffs[ch].append(d)
                wb_mae[ch].append(st["mae"])
            per_window[wid] = w_stats

        summary: dict[str, Any] = {}
        for ch in COMPARE_CHANNELS:
            if pooled_diffs[ch]:
                all_d = np.concatenate(pooled_diffs[ch])
                st = _diff_stats(all_d)
                st["window_balanced_mae"] = float(np.mean(wb_mae[ch]))
                summary[ch] = st
        result["pairs"][pname] = {
            "n_paired_windows": len(per_window),
            "summary_dynamic_minus_recorded": summary,
            "per_window": per_window,
        }
    return result


def analyze_paired_dirs(
    rec_dir: Path,
    dyn_dir: Path,
    *,
    c07_mae_k: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Strict cross-directory paired comparison (recorded_head vs dynamic_head).

    Unlike compare_runs() (which checks repeat-run bitwise reproducibility),
    this function pairs matched source windows across distinct hydraulic modes.
    """
    rt_rec = json.loads((rec_dir / "runtime.json").read_text(encoding="utf-8"))
    rt_dyn = json.loads((dyn_dir / "runtime.json").read_text(encoding="utf-8"))
    ep_rec = {e["source_window_id"]: e for e in rt_rec["episodes"] if e["head_mode"] == "recorded_head"}
    ep_dyn = {e["source_window_id"]: e for e in rt_dyn["episodes"] if e["head_mode"] == "dynamic_head"}
    common = sorted(set(ep_rec) & set(ep_dyn))
    if not common:
        raise ValueError("No overlapping source_window_id between recorded and dynamic directories")

    # C07 exploratory tune MAE reference (K) from paper/evidence/C07.md / HANDOFF.md
    c07_ref = dict(c07_mae_k) if c07_mae_k is not None else {
        "Tcw_returnPipe": 0.2636,
        "Tcw_supply": 0.2050,
        "Tchw_supply": 0.0572,
    }

    per_window: dict[str, Any] = {}
    for wid in common:
        m_rec, m_dyn = ep_rec[wid], ep_dyn[wid]
        o_rec = pd.read_csv(rec_dir / m_rec["observation_file"])
        o_dyn = pd.read_csv(dyn_dir / m_dyn["observation_file"])
        e_rec = pd.read_csv(rec_dir / m_rec["evaluator_file"])
        e_dyn = pd.read_csv(dyn_dir / m_dyn["evaluator_file"])

        # Strict alignment & pairing checks
        checks: dict[str, bool] = {
            "same_start_time_s": float(m_rec["start_time_s"]) == float(m_dyn["start_time_s"]),
            "same_steps": int(m_rec["steps"]) == int(m_dyn["steps"]),
            "same_schedule_sha256": m_rec["schedule_sha256"] == m_dyn["schedule_sha256"],
            "same_obs_timestamps": bool(np.allclose(o_rec["obs_time_s"], o_dyn["obs_time_s"], atol=1e-9)),
            "same_act_timestamps": bool(np.allclose(o_rec["action_time_s"], o_dyn["action_time_s"], atol=1e-9)),
            "same_commanded_setpoints": bool(np.allclose(o_rec["Tchws_set_CHI_commanded"], o_dyn["Tchws_set_CHI_commanded"], atol=1e-12)),
            "same_disturbances": all(
                bool(np.allclose(o_rec[c], o_dyn[c], atol=1e-12))
                for c in ("Twb_outside", "Mchw", "Tchw_r")
            ),
            "rec_power_causal": bool(
                abs(e_rec["prev_P_chillers_sum_W"].iloc[0]) <= 1e-12
                and np.allclose(e_rec["prev_P_chillers_sum_W"].iloc[1:], e_rec["P_chillers_sum"].iloc[:-1], atol=1e-9, rtol=1e-12)
            ),
            "dyn_power_causal": bool(
                abs(e_dyn["prev_P_chillers_sum_W"].iloc[0]) <= 1e-12
                and np.allclose(e_dyn["prev_P_chillers_sum_W"].iloc[1:], e_dyn["P_chillers_sum"].iloc[:-1], atol=1e-9, rtol=1e-12)
            ),
        }
        if not all(checks.values()):
            bad = [k for k, v in checks.items() if not v]
            raise ValueError(f"Paired alignment failed for {wid}: {bad}")

        obs_t = o_rec["obs_time_s"].to_numpy(dtype=float)
        metrics: dict[str, Any] = {}
        for ch in COMPARE_CHANNELS:
            if ch == "P_chillers_sum":
                v_rec = e_rec[ch].to_numpy(dtype=float)
                v_dyn = e_dyn[ch].to_numpy(dtype=float)
            else:
                v_rec = o_rec[ch].to_numpy(dtype=float)
                v_dyn = o_dyn[ch].to_numpy(dtype=float)
            d = v_dyn - v_rec
            ad = np.abs(d)
            i_max = int(np.argmax(ad))
            rec_mean = float(v_rec.mean())
            dyn_mean = float(v_dyn.mean())
            st_all = _diff_stats(d)
            st_rest = _diff_stats(d[1:]) if len(d) > 1 else st_all
            entry: dict[str, Any] = {
                "recorded_mean": rec_mean,
                "dynamic_mean": dyn_mean,
                "all_288_steps": st_all,
                "step_0_diff": float(d[0]),
                "steps_1_to_287": st_rest,
                "max_abs_diff_obs_time_s": float(obs_t[i_max]),
                "max_abs_diff_step_idx": i_max,
                "rel_bias_pct_vs_rec_mean": float(d.mean() / rec_mean * 100.0) if abs(rec_mean) > 1e-12 else None,
                "rel_mae_pct_vs_rec_mean": float(ad.mean() / abs(rec_mean) * 100.0) if abs(rec_mean) > 1e-12 else None,
                "rel_max_pct_vs_rec_at_max": float(ad[i_max] / abs(v_rec[i_max]) * 100.0) if abs(v_rec[i_max]) > 1e-12 else None,
            }
            if ch in c07_ref:
                entry["c07_tune_mae_ref_k"] = float(c07_ref[ch])
                entry["mae_ratio_vs_c07_mae"] = float(st_all["mae"] / c07_ref[ch])
                entry["max_ratio_vs_c07_mae"] = float(st_all["max_abs"] / c07_ref[ch])
            metrics[ch] = entry

        # Integrated chiller electrical energy (kWh) via uniform 300 s step sum (W * 300s / 3.6e6 J/kWh)
        dt_h = COMMUNICATION_INTERVAL_S / 3600.0
        e_rec_kwh = float(np.sum(e_rec["P_chillers_sum"].to_numpy(dtype=float)) * dt_h / 1000.0)
        e_dyn_kwh = float(np.sum(e_dyn["P_chillers_sum"].to_numpy(dtype=float)) * dt_h / 1000.0)
        per_window[wid] = {
            "pairing_checks": checks,
            "fmi_warning_steps": {
                "recorded": int(m_rec["fmi_warning_steps"]),
                "dynamic": int(m_dyn["fmi_warning_steps"]),
            },
            "mlp_ood_steps": {
                "recorded": int(m_rec["mlp_ood_steps"]),
                "dynamic": int(m_dyn["mlp_ood_steps"]),
            },
            "runtime_s": {
                "recorded": float(m_rec["wall_clock_seconds"]),
                "dynamic": float(m_dyn["wall_clock_seconds"]),
            },
            "energy_kwh_riemann_300s": {
                "recorded": e_rec_kwh,
                "dynamic": e_dyn_kwh,
                "diff_kwh": e_dyn_kwh - e_rec_kwh,
                "rel_diff_pct": (e_dyn_kwh - e_rec_kwh) / e_rec_kwh * 100.0 if e_rec_kwh > 0 else None,
            },
            "channels": metrics,
        }

    return {
        "scope": "TRAINING_DOMAIN_SINGLE_WINDOW_PAIRED_MODE_DIAGNOSTIC" if len(common) == 1 else "TRAINING_DOMAIN_PAIRED_MODE_DIAGNOSTIC",
        "recorded_dir": str(rec_dir),
        "dynamic_dir": str(dyn_dir),
        "statistical_equivalence_claim": False,
        "generalization_claim": False,
        "n_paired_windows": len(common),
        "per_window": per_window,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=None)
    parser.add_argument("--compare", type=Path, default=None)
    parser.add_argument("--paired-recorded", type=Path, default=None)
    parser.add_argument("--paired-dynamic", type=Path, default=None)
    parser.add_argument("--alpha", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--analyze", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    out_obj: dict[str, Any] = {}
    if args.paired_recorded is not None or args.paired_dynamic is not None:
        if args.paired_recorded is None or args.paired_dynamic is None:
            raise ValueError("Supply both --paired-recorded and --paired-dynamic")
        out_obj["paired_mode_analysis"] = analyze_paired_dirs(args.paired_recorded, args.paired_dynamic)
    if args.run is not None:
        out_obj["verification"] = verify_run(args.run, config_path=args.config, alpha_dir=args.alpha)
        if args.compare is not None:
            out_obj["repeat_comparison"] = compare_runs(args.run, args.compare)
        if args.analyze:
            out_obj["paired_analysis"] = analyze_paired(args.run)
    if not out_obj:
        raise ValueError("Specify --run or both --paired-recorded and --paired-dynamic")

    text = json.dumps(out_obj, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text)
    if "verification" in out_obj and not out_obj["verification"]["all_checks_passed"]:
        raise SystemExit(1)
    if "repeat_comparison" in out_obj and not out_obj["repeat_comparison"]["reproducible"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
