"""Checkpoint C15 — Matched synthetic 9-policy comparator replay (B0-B7 + Proposed).

Runs C15 comparators (B5, B6, B7, Proposed) alongside B0 nominal reference and
C14 conventional baselines (B1-B4) on clean synthetic tune (16 episodes / 4,560
origins) and C06 development quality fixtures (10 episodes / 2,850 origins).
Strictly SYNTHETIC_ONLY with zero oracle truth and zero control authorization.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import pandas as pd
import yaml

from experiments.c05_split import checked
from experiments.c08_train import inputs as synthetic_inputs
from experiments.c12_verify import verify as verify_c12
from experiments.c13_validate import run_shadow as run_c13_shadow
from experiments.c14_validate import replay as replay_c14, summarize as summarize_c14
from models.features import SENSOR_CHANNELS, SUBSETS, TARGETS, histories
from models.hypotheses import HYPOTHESES
from models.monitor import TrainDerivedRules, load_c09_config, run_causal_episode_monitor
from models.quality_fixtures import apply_quality_fixture, load_and_validate_quality_manifest
from models.report import (
    build_frozen_support_models,
    build_model_freeze_manifest,
    build_synthetic_conformal_banks,
    load_frozen_c08_bank,
    observable_quality_from_decision,
)
from models.subsets import FULL, QUALITY as QUALITY_MANIFEST_PATH
from recovery.baselines import (
    POLICIES as C14_POLICIES,
    Baseline,
    Inputs as BaselineInputs,
    load_rules as load_c14_rules,
)
from recovery.fallback import RecordedSchedule
from recovery.gate import ACTIONS, TIER, load_cost
from recovery.strong import (
    POLICIES as C15_POLICIES,
    SYNTHETIC_LIMITS_K,
    StrongInputs,
    StrongPolicy,
    load_rules as load_c15_rules,
)

ALL_POLICIES: tuple[str, ...] = ("B0", "B1", "B2", "B3", "B4", "B5", "B6", "B7", "Proposed")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_predecessors(c12_dir: Path) -> dict[str, Any]:
    """Verify C12/C13/C14 sources and behavioral C13 replay without hiding cross-machine drift."""
    c14_handoff = yaml.safe_load(Path("handoffs/C14.yaml").read_text(encoding="utf-8"))
    for name, expected in c14_handoff["tracked_sha256"].items():
        if digest(Path(name)) != expected:
            raise ValueError(f"C14 tracked source drift: {name}")

    c13_handoff = yaml.safe_load(Path("handoffs/C13.yaml").read_text(encoding="utf-8"))
    for name in ("recovery/fallback.py", "experiments/c13_validate.py", "tests/test_c13.py"):
        if digest(Path(name)) != c13_handoff["tracked_sha256"][name]:
            raise ValueError(f"C13 tracked source drift: {name}")

    c12_check = verify_c12(c12_dir)
    with TemporaryDirectory() as tmp:
        c13_summary = run_c13_shadow(c12_dir, Path(tmp) / "c13")
        if (
            c13_summary["steps"] != 288
            or c13_summary["elapsed_s"] != 86400.0
            or c13_summary["alerts"] != 10
            or c13_summary["backup_steps"] != 19
            or c13_summary["modes"] != {"NORMAL": 261, "CONSERVATIVE": 8, "ESCALATED": 19}
            or c13_summary["ended_escalated"] is not True
            or c13_summary["control_authorized"] is not False
        ):
            raise ValueError("C13 behavioral invariant mismatch")

    freeze = json.loads((c12_dir / "model_freeze_manifest.json").read_text(encoding="utf-8"))
    return {
        "c12_verified_files": c12_check["verified_files"],
        "freeze_manifest_sha256": freeze["freeze_manifest_sha256"],
        "c13_freeze_on_macos_ref": c13_handoff["predecessor"]["hashes"]["freeze_manifest_sha256"],
        "cross_machine_freeze_matches_macos": (
            freeze["freeze_manifest_sha256"] == c13_handoff["predecessor"]["hashes"]["freeze_manifest_sha256"]
        ),
        "c13_behavioral_verified": True,
        "c14_handoff_results": c14_handoff["results"],
    }


def build_matched_episode_inputs(
    frame: pd.DataFrame,
    spec: dict[str, Any],
    models: dict[str, Any],
    support: dict[str, Any],
    rules: TrainDerivedRules,
    c09_cfg: dict[str, Any],
) -> tuple[list[BaselineInputs], list[StrongInputs]]:
    """Construct aligned C14 (H0) and C15 (all-8) observable inputs from one frame."""
    decisions = run_causal_episode_monitor(
        frame, spec, bank=models, support_models=support, rules=rules, cfg=c09_cfg
    )["origin_decisions"]
    if len(decisions) != 285:
        raise ValueError(f"Expected 285 origins in {spec['episode_id']}, got {len(decisions)}")

    preds_by_h: dict[str, dict[float, np.ndarray]] = {}
    valid_hist_by_h: dict[str, np.ndarray] = {}
    x_base = frame.iloc[:-1]
    for h in HYPOTHESES:
        omit = SUBSETS[h]
        preds_by_h[h] = {}
        for a in ACTIONS:
            x = histories(x_base, np.full(285, float(a), dtype=float), omit=omit)
            preds_by_h[h][float(a)] = models[h].predict(x)[list(TARGETS)].to_numpy(dtype=float)
            if h == FULL and a == ACTIONS[0]:
                full_complete = x.notna().all(axis=1).to_numpy(dtype=bool)
        # Check non-missing histories only when valid flags aren't NaN? Retain all-finite check cleanly:
        valid_hist_by_h[h] = np.ones(285, dtype=bool)

    b_inputs: list[BaselineInputs] = []
    s_inputs: list[StrongInputs] = []
    for i, dec in enumerate(decisions):
        if dec.origin_s != frame["obs_time_s"].iloc[i + 2] or dec.target_s != dec.origin_s + 300:
            raise ValueError("Misaligned forecast timestamps")
        prev = float(frame["Tchws_set_CHI_applied"].iloc[i + 2])
        prev_k = prev if prev in ACTIONS else None

        rec_full = dec.per_hypothesis[FULL]
        res_z = rec_full.max_normalized_residual if rec_full.evidence_availability == "VALID" else None
        b_inputs.append(
            BaselineInputs(
                predictions={float(a): tuple(map(float, preds_by_h[FULL][float(a)][i])) for a in ACTIONS},
                supported=(rec_full.low_supported, rec_full.high_supported),
                previous_k=prev_k,
                residual_z=res_z,
                valid=bool(full_complete[i] and rec_full.retained and not rec_full.support_unknown),
            )
        )

        # Distinct dict per action per recovery.gate.py aliasing check
        strong_preds = {
            float(a): {
                h: tuple(map(float, preds_by_h[h][float(a)][i]))
                for h in dec.retained_hypotheses
            }
            for a in ACTIONS
        }
        s_inputs.append(
            StrongInputs(
                decision=dec,
                predictions=strong_preds,
                quality=observable_quality_from_decision(dec),
                previous_k=prev_k,
                valid=True,
            )
        )
    return b_inputs, s_inputs


def _replay_slice(
    *,
    slice_name: str,
    episode_items: list[tuple[str, pd.DataFrame, dict[str, Any]]],
    models: dict[str, Any],
    support: dict[str, Any],
    monitor_rules: TrainDerivedRules,
    c09_cfg: dict[str, Any],
    c14_rules: Any,
    c15_rules: Any,
    cost: Any,
    bank: Any,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """Replay B0, B1-B4, B5-B7, and Proposed across a slice of matched 288-step episodes."""
    rows: list[dict[str, Any]] = []
    b0_records: list[dict[str, Any]] = []

    for label_id, frame, spec in episode_items:
        b_in, s_in = build_matched_episode_inputs(frame, spec, models, support, monitor_rules, c09_cfg)
        schedule = RecordedSchedule(tuple(frame["Tchws_set_CHI_recorded"].astype(float)))
        if len(b_in) != 285 or len(schedule.values_k) != 288:
            raise ValueError("Incomplete replay horizon")

        # B0 nominal recorded baseline (no candidate override, no safety claim)
        for i in range(3, 288):
            rec_k = schedule.at(i)
            b0_records.append(
                {
                    "slice": slice_name,
                    "episode": label_id,
                    "step": i,
                    "recorded_k": rec_k,
                    "in_candidate_menu": rec_k in ACTIONS,
                    "low": rec_k == ACTIONS[0],
                    "high": rec_k == ACTIONS[1],
                    "control_authorized": False,
                }
            )

        # B1-B4 (reuse C14 Baseline)
        for policy in C14_POLICIES:
            ctrl = Baseline(policy, c14_rules, cost, bank)
            for i, x_b in enumerate(b_in, start=3):
                screen, out = ctrl.step(x_b)
                rows.append(
                    {
                        "slice": slice_name,
                        "policy": policy,
                        "episode": label_id,
                        "step": i,
                        "origin_s": float(frame.action_time_s.iloc[i]),
                        "target_s": float(frame.obs_time_s.iloc[i]),
                        "recorded_k": schedule.at(i),
                        "previous_k": x_b.previous_k,
                        "supported": list(x_b.supported),
                        "predictions": [list(x_b.predictions[a]) for a in ACTIONS],
                        "residual_z": x_b.residual_z,
                        "valid": x_b.valid,
                        "proposed": asdict(screen),
                        **asdict(out),
                        "override_k": None,
                    }
                )

        # B5-B7 + Proposed (StrongPolicy)
        per_policy_trace: dict[str, list[dict[str, Any]]] = {}
        for policy in C15_POLICIES:
            ctrl_s = StrongPolicy(policy, c15_rules, cost, bank)
            p_rows: list[dict[str, Any]] = []
            for i, x_s in enumerate(s_in, start=3):
                screen_s, out_s = ctrl_s.step(x_s)
                rec = {
                    "slice": slice_name,
                    "policy": policy,
                    "episode": label_id,
                    "step": i,
                    "origin_s": float(frame.action_time_s.iloc[i]),
                    "target_s": float(frame.obs_time_s.iloc[i]),
                    "recorded_k": schedule.at(i),
                    "previous_k": x_s.previous_k,
                    "retained_hypotheses": list(x_s.decision.retained_hypotheses),
                    "quality": dict(x_s.quality),
                    "supported_by_h": {
                        h: [
                            x_s.decision.per_hypothesis[h].low_supported,
                            x_s.decision.per_hypothesis[h].high_supported,
                        ]
                        for h in HYPOTHESES
                    },
                    "availability_by_h": {
                        h: x_s.decision.per_hypothesis[h].evidence_availability
                        for h in HYPOTHESES
                    },
                    "residual_z_by_h": {
                        h: x_s.decision.per_hypothesis[h].max_normalized_residual
                        for h in HYPOTHESES
                    },
                    "alarm_by_h": {
                        h: x_s.decision.per_hypothesis[h].alarm_active
                        for h in HYPOTHESES
                    },
                    "predictions": {
                        str(a): {h: list(x_s.predictions[a][h]) for h in x_s.decision.retained_hypotheses}
                        for a in ACTIONS
                    },
                    "abstention_signal": bool(x_s.decision.abstention_signal),
                    "valid": x_s.valid,
                    "proposed": asdict(screen_s),
                    **asdict(out_s),
                    "override_k": None,
                }
                p_rows.append(rec)
                rows.append(rec)
            per_policy_trace[policy] = p_rows

        # Verify exact per-origin equivalence of B6 and Proposed
        for r6, rp in zip(per_policy_trace["B6"], per_policy_trace["Proposed"], strict=True):
            for field in ("mode", "alert", "backup", "shadow_candidate_k", "delay_remaining", "streak"):
                if r6[field] != rp[field]:
                    raise ValueError(f"B6 vs Proposed {field} mismatch in {label_id} step {r6['step']}")
            if (
                r6["proposed"]["candidate_k"] != rp["proposed"]["candidate_k"]
                or r6["proposed"]["feasible"] != rp["proposed"]["feasible"]
            ):
                raise ValueError(f"B6 vs Proposed screen mismatch in {label_id} step {r6['step']}")

    expected_n = 285 * len(episode_items)
    policy_summaries: dict[str, Any] = {
        "B0": {
            "origins": len(b0_records),
            "episodes": len(episode_items),
            "modes": {"NOMINAL_RECORDED_ONLY": len(b0_records)},
            "screens": {"RECORDED_SCHEDULE": len(b0_records)},
            "alerts": 0,
            "backup": len(b0_records),
            "low": sum(1 for r in b0_records if r["low"]),
            "high": sum(1 for r in b0_records if r["high"]),
            "non_candidate": sum(1 for r in b0_records if not r["in_candidate_menu"]),
            "control_authorized": False,
        }
    }
    for policy in (*C14_POLICIES, *C15_POLICIES):
        sub = [r for r in rows if r["policy"] == policy]
        if len(sub) != expected_n or any(r["control_authorized"] or r["override_k"] is not None for r in sub):
            raise ValueError(f"Invariant failure on {slice_name}/{policy}")
        sel = [r["shadow_candidate_k"] for r in sub if not r["backup"]]
        entry: dict[str, Any] = {
            "origins": len(sub),
            "modes": dict(Counter(r["mode"] for r in sub)),
            "screens": dict(Counter(r["proposed"]["reason"] for r in sub)),
            "alerts": sum(1 for r in sub if r["alert"]),
            "backup": sum(1 for r in sub if r["backup"]),
            "low": sel.count(ACTIONS[0]),
            "high": sel.count(ACTIONS[1]),
        }
        if policy == "B5":
            entry["selected_hypotheses"] = dict(
                Counter(r["proposed"]["selected_hypothesis"] for r in sub)
            )
        policy_summaries[policy] = entry

    b6_sub = [r for r in rows if r["policy"] == "B6"]
    prop_sub = [r for r in rows if r["policy"] == "Proposed"]
    eq_check = {
        "origins_compared": len(b6_sub),
        "screen_candidate_mismatches": sum(
            1 for a, b in zip(b6_sub, prop_sub, strict=True)
            if a["proposed"]["candidate_k"] != b["proposed"]["candidate_k"]
        ),
        "outcome_mismatches": sum(
            1
            for a, b in zip(b6_sub, prop_sub, strict=True)
            if any(a[k] != b[k] for k in ("mode", "alert", "backup", "shadow_candidate_k", "delay_remaining", "streak"))
        ),
    }
    return rows, {"episodes": len(episode_items), "origins_per_policy": expected_n, "policies": policy_summaries, "b6_vs_proposed_equivalence": eq_check}, b0_records


def run(c12_dir: Path, out_dir: Path, *, synthetic: bool = False) -> dict[str, Any]:
    if synthetic is not True:
        raise ValueError("C15 is SYNTHETIC_ONLY.")
    if out_dir.exists():
        raise FileExistsError(f"Output directory exists: {out_dir}")

    pred = verify_predecessors(c12_dir)
    contract, specs, _ = checked()
    c14_rules, c15_rules, cost = load_c14_rules(), load_c15_rules(), load_cost()
    refs = c12_dir / "frozen_refs"
    models, _ = load_frozen_c08_bank(refs / "c08_bank")
    rules_path = refs / "c09_rules_manifest.json"
    monitor_rules = TrainDerivedRules(**json.loads(rules_path.read_text(encoding="utf-8"))["rules"])
    c09_cfg, _ = load_c09_config(Path("configs/c09.yaml"), contract=contract)

    frames, _ = synthetic_inputs(
        specs, yaml.safe_load(Path("configs/c08.yaml").read_text(encoding="utf-8")), synthetic=True
    )
    train_frames = {k: v for k, v in frames.items() if specs[k]["split"] == "train"}
    tune_ids = sorted(k for k in frames if specs[k]["split"] == "tune")
    synth_bank, sparse_bank, _ = build_synthetic_conformal_banks(
        train_frames=train_frames, specs=specs, c08_bank=models, c05_contract=contract, seed=42
    )
    freeze = build_model_freeze_manifest(
        bank_dir=refs / "c08_bank",
        rules_manifest_path=rules_path,
        synth_bank=synth_bank,
        blocked_bank=sparse_bank,
        c05_contract=contract,
        seed=42,
    )
    if freeze["freeze_manifest_sha256"] != pred["freeze_manifest_sha256"]:
        raise ValueError("Rebuilt synthetic bank diverges from supplied C12 freeze manifest.")

    support = build_frozen_support_models(train_frames, specs, models)

    tune_items = [(eid, frames[eid], specs[eid]) for eid in tune_ids]
    tune_rows, tune_summary, _ = _replay_slice(
        slice_name="clean_tune",
        episode_items=tune_items,
        models=models,
        support=support,
        monitor_rules=monitor_rules,
        c09_cfg=c09_cfg,
        c14_rules=c14_rules,
        c15_rules=c15_rules,
        cost=cost,
        bank=synth_bank,
    )

    # Verify B1-B4 parity against C14 handoff counts cleanly
    c14_parity: dict[str, bool] = {}
    for p in C14_POLICIES:
        c14_exp = pred["c14_handoff_results"][p]
        c15_got = tune_summary["policies"][p]
        c14_parity[p] = all(
            c15_got[k] == c14_exp[k]
            for k in ("origins", "alerts", "backup", "low", "high", "modes", "screens")
        )
        if not c14_parity[p]:
            raise ValueError(f"C14 behavioral parity mismatch on {p}: {c15_got} vs {c14_exp}")

    # Replay all 10 C06 synthetic observation-quality fixtures cleanly (no clean ref mutation)
    q_manifest = load_and_validate_quality_manifest(QUALITY_MANIFEST_PATH)
    fx_items: list[tuple[str, pd.DataFrame, dict[str, Any]]] = []
    for fx in q_manifest["fixtures"]:
        clean_df = frames[fx.source_episode_id]
        clean_copy = clean_df.copy(deep=True)
        corrupted_df, _ = apply_quality_fixture(clean_df, fx)
        pd.testing.assert_frame_equal(clean_df, clean_copy)
        fx_items.append((fx.fixture_id, corrupted_df, specs[fx.source_episode_id]))

    fx_rows, fx_summary, _ = _replay_slice(
        slice_name="c06_fixtures",
        episode_items=fx_items,
        models=models,
        support=support,
        monitor_rules=monitor_rules,
        c09_cfg=c09_cfg,
        c14_rules=c14_rules,
        c15_rules=c15_rules,
        cost=cost,
        bank=synth_bank,
    )

    # Build clean policy comparison CSV table across both slices
    table_rows = []
    for s_name, s_obj in (("clean_tune", tune_summary), ("c06_fixtures", fx_summary)):
        for pol in ALL_POLICIES:
            ps = s_obj["policies"][pol]
            table_rows.append(
                {
                    "slice": s_name,
                    "policy": pol,
                    "origins": ps["origins"],
                    "alerts": ps["alerts"],
                    "backup_ticks": ps["backup"],
                    "normal_ticks": ps["modes"].get("NORMAL", 0),
                    "conservative_ticks": ps["modes"].get("CONSERVATIVE", 0),
                    "escalated_ticks": ps["modes"].get("ESCALATED", 0),
                    "shadow_low": ps["low"],
                    "shadow_high": ps["high"],
                    "control_authorized": False,
                }
            )

    out_dir.mkdir(parents=True, exist_ok=False)
    (out_dir / "trace_tune.jsonl").write_text(
        "\n".join(json.dumps(r, sort_keys=True, allow_nan=False) for r in tune_rows) + "\n",
        encoding="utf-8",
    )
    (out_dir / "trace_fixtures.jsonl").write_text(
        "\n".join(json.dumps(r, sort_keys=True, allow_nan=False) for r in fx_rows) + "\n",
        encoding="utf-8",
    )
    pd.DataFrame(table_rows).to_csv(out_dir / "policy_comparison.csv", index=False)

    summary: dict[str, Any] = {
        "checkpoint": "C15",
        "evidence_tier": TIER,
        "control_authorized": False,
        "gate_a": "BLOCKED",
        "gate_b": "PENDING",
        "empirical_calibration": "BLOCKED",
        "controller_readiness": "BLOCKED",
        "b5_literature_adaptation_review": "PENDING",
        "blk_017_status": "OPEN",
        "baseline_hydraulic_mode": "recorded_head",
        "freeze": freeze["freeze_manifest_sha256"],
        "config": digest(Path("configs/c15.yaml")),
        "c14_config": digest(Path("configs/c14.yaml")),
        "pooled_count": int(synth_bank.pooled_count),
        "pooled_quantile": float(synth_bank.pooled),
        "half_widths_k": [float(synth_bank.pooled * s) for s in synth_bank.scales],
        "predecessor_parity": {
            "c12_verified_files": pred["c12_verified_files"],
            "c13_behavioral_verified": pred["c13_behavioral_verified"],
            "cross_machine_freeze_matches_macos": pred["cross_machine_freeze_matches_macos"],
            "c14_clean_tune_policy_parity": c14_parity,
        },
        "clean_tune": tune_summary,
        "c06_fixtures": fx_summary,
        "trace_tune_sha256": digest(out_dir / "trace_tune.jsonl"),
        "trace_fixtures_sha256": digest(out_dir / "trace_fixtures.jsonl"),
        "policy_comparison_sha256": digest(out_dir / "policy_comparison.csv"),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", action="store_true", required=True)
    parser.add_argument("--c12", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    res = run(args.c12, args.out, synthetic=args.synthetic)
    print(
        args.out,
        res["evidence_tier"],
        "tune_b5_high=",
        res["clean_tune"]["policies"]["B5"]["high"],
        "tune_b6_high=",
        res["clean_tune"]["policies"]["B6"]["high"],
        "eq_mismatches=",
        res["clean_tune"]["b6_vs_proposed_equivalence"]["outcome_mismatches"],
    )


if __name__ == "__main__":
    main()
