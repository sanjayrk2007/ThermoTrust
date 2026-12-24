"""Checkpoint C09 — Causal consistency monitor & hypothesis-manager audit runner.

Reuses frozen C05 splits, C06 observation-quality fixtures, Gate A / C08 support
definitions, and C08's fixed eight-member Ridge bank (alpha=0.1, 300 s horizon).
Reproduces the static all-eight C08 reference before running training-derived
C09 monitoring rules on train, tune, and all 10 C06 fixtures (without ever
opening calibration, fresh_reserved, or excluded CSVs).
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import matplotlib as mpl
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
import yaml

from experiments.c05_split import checked, digest
from experiments.c08_train import inputs as load_c08_inputs, run as train_c08_bank
from models.features import SENSOR_CHANNELS, SUBSETS, TARGETS, build_episode
from models.hypotheses import HYPOTHESES, PLAUSIBILITY_STATUSES
from models.monitor import (
    DEFAULT_C09_CONFIG,
    PHYSICS_CHECK_SPECS,
    ActionSupportModel,
    TrainDerivedRules,
    _vectorized_support_flags,
    derive_training_rules,
    load_c09_config,
    run_causal_episode_monitor,
)
from models.quality_fixtures import apply_quality_fixture, load_and_validate_quality_manifest
from models.subsets import CONFIG as C08_CONFIG, QUALITY, load_bank


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _decisions_to_origin_df(decisions: Sequence[Any], split: str) -> pd.DataFrame:
    rows = []
    for d in decisions:
        rows.append(
            {
                "split": split,
                "episode_id": d.episode_id,
                "source_window_id": d.source_window_id,
                "origin_s": float(d.origin_s),
                "target_s": float(d.target_s),
                "logged_action_k": float(d.logged_action_k) if d.logged_action_k is not None else np.nan,
                "retained_count": int(d.retained_count),
                "ambiguity": bool(d.ambiguity),
                "common_low_supported": bool(d.common_low_supported),
                "common_high_supported": bool(d.common_high_supported),
                "common_both_supported": bool(d.common_both_supported),
                "common_any_supported": bool(d.common_any_supported),
                "manager_outcome": d.manager_outcome,
                "abstention_signal": bool(d.abstention_signal),
                "any_alarm_active": bool(any(r.alarm_active for r in d.per_hypothesis.values())),
                "h0_excluded": bool(not d.per_hypothesis["H0_full"].retained),
                "retained_hypotheses": "|".join(d.retained_hypotheses),
                "excluded_hypotheses": "|".join(d.excluded_hypotheses),
            }
        )
    return pd.DataFrame(rows)


def _decisions_to_reason_df(decisions: Sequence[Any], split: str) -> pd.DataFrame:
    rows = []
    for d in decisions:
        for h in HYPOTHESES:
            r = d.per_hypothesis[h]
            rows.append(
                {
                    "split": split,
                    "episode_id": r.episode_id,
                    "source_window_id": r.source_window_id,
                    "origin_s": float(r.origin_s),
                    "target_s": float(r.target_s),
                    "hypothesis": r.hypothesis,
                    "omitted_sensor": r.omitted_sensor or "NONE",
                    "plausibility_status": r.plausibility_status,
                    "evidence_availability": r.evidence_availability,
                    "retained": bool(r.retained),
                    "alarm_active": bool(r.alarm_active),
                    "inconsistency_streak": int(r.inconsistency_streak),
                    "max_normalized_residual": r.max_normalized_residual if r.max_normalized_residual is not None else np.nan,
                    "low_supported": bool(r.low_supported),
                    "high_supported": bool(r.high_supported),
                    "logged_supported": bool(r.logged_supported),
                    "support_unknown": bool(r.support_unknown),
                    "reason_codes": "|".join(r.reason_codes),
                    "physics_flags": "|".join(r.physics_flags),
                }
            )
    return pd.DataFrame(rows)


def _summarize_origin_and_reason_dfs(
    origin_df: pd.DataFrame,
    reason_df: pd.DataFrame,
    *,
    true_hypothesis_by_episode: Mapping[str, str],
) -> dict[str, Any]:
    """Compute numerator/denominator counts and window-balanced summaries."""
    n_orig = int(len(origin_df))
    if n_orig == 0:
        return {"total_origins": 0}

    n_eps = int(origin_df["episode_id"].nunique())
    n_wins = int(origin_df["source_window_id"].nunique())

    # Separately count alarms, exclusions, and support failures
    alarm_origins = int(origin_df["any_alarm_active"].sum())
    h0_rows = reason_df[reason_df["hypothesis"] == "H0_full"]
    h0_alarm_origins = int(h0_rows["alarm_active"].sum())
    h0_excl_origins = int((~h0_rows["retained"]).sum())
    h0_excl_episodes = int((~h0_rows["retained"]).groupby(h0_rows["episode_id"]).any().sum())

    # True-hypothesis retention and false exclusion
    true_mask = np.array(
        [
            h == true_hypothesis_by_episode[eid]
            for eid, h in zip(reason_df["episode_id"], reason_df["hypothesis"])
        ],
        dtype=bool,
    )
    true_rows = reason_df.loc[true_mask]
    true_retained_origins = int(true_rows["retained"].sum())
    true_excluded_origins = int((~true_rows["retained"]).sum())
    true_unavail_origins = int(
        true_rows["evidence_availability"].isin(["PENDING_STARTUP", "UNAVAILABLE_MISSING", "UNAVAILABLE_GAP", "UNAVAILABLE_MISMATCH"]).sum()
    )
    true_diag_only_origins = int((true_rows["evidence_availability"] == "DIAGNOSTIC_ONLY").sum())
    ep_erroneous_excl = int((~true_rows["retained"]).groupby(true_rows["episode_id"]).any().sum())

    common_low = int(origin_df["common_low_supported"].sum())
    common_high = int(origin_df["common_high_supported"].sum())
    common_both = int(origin_df["common_both_supported"].sum())
    common_any = int(origin_df["common_any_supported"].sum())
    common_neither = int((~origin_df["common_any_supported"]).sum())
    no_retained = int((origin_df["manager_outcome"] == "NO_RETAINED_HYPOTHESIS").sum())
    abstentions = int(origin_df["abstention_signal"].sum())
    ambiguity_origins = int(origin_df["ambiguity"].sum())

    status_counts = {
        st: int((reason_df["plausibility_status"] == st).sum()) for st in PLAUSIBILITY_STATUSES
    }
    ret_hist = {
        str(k): int(v) for k, v in sorted(origin_df["retained_count"].value_counts().items())
    }

    # Window-balanced aggregation (preserving zero-support windows in denominators)
    win_rows = []
    for wid, g in origin_df.groupby("source_window_id", sort=True):
        sub_r = reason_df[reason_df["source_window_id"] == wid]
        sub_true = true_rows[true_rows["source_window_id"] == wid]
        win_rows.append(
            {
                "source_window_id": wid,
                "origins": int(len(g)),
                "common_low": int(g["common_low_supported"].sum()),
                "common_high": int(g["common_high_supported"].sum()),
                "common_both": int(g["common_both_supported"].sum()),
                "common_any": int(g["common_any_supported"].sum()),
                "common_neither": int((~g["common_any_supported"]).sum()),
                "abstention_rate": float(g["abstention_signal"].mean()),
                "alarm_rate": float(g["any_alarm_active"].mean()),
                "h0_exclusion_rate": float((~sub_r[sub_r["hypothesis"] == "H0_full"]["retained"]).mean()),
                "true_retention_rate": float(sub_true["retained"].mean()),
                "mean_retained_count": float(g["retained_count"].mean()),
                "ambiguity_rate": float(g["ambiguity"].mean()),
            }
        )
    win_df = pd.DataFrame(win_rows)

    return {
        "total_origins": n_orig,
        "total_hypothesis_origin_rows": int(len(reason_df)),
        "total_episodes": n_eps,
        "total_source_windows": n_wins,
        "alarms": {
            "any_hypothesis_alarm_origins": {"num": alarm_origins, "den": n_orig, "rate": alarm_origins / n_orig},
            "h0_alarm_origins": {"num": h0_alarm_origins, "den": n_orig, "rate": h0_alarm_origins / n_orig},
        },
        "exclusions": {
            "h0_excluded_origins": {"num": h0_excl_origins, "den": n_orig, "rate": h0_excl_origins / n_orig},
            "h0_excluded_episodes": {"num": h0_excl_episodes, "den": n_eps, "rate": h0_excl_episodes / n_eps},
            "true_hypothesis_retained_origins": {"num": true_retained_origins, "den": n_orig, "rate": true_retained_origins / n_orig},
            "true_hypothesis_excluded_origins": {"num": true_excluded_origins, "den": n_orig, "rate": true_excluded_origins / n_orig},
            "episode_level_erroneous_exclusion": {"num": ep_erroneous_excl, "den": n_eps, "rate": ep_erroneous_excl / n_eps},
            "true_hypothesis_unavailable_evidence_origins": {"num": true_unavail_origins, "den": n_orig, "rate": true_unavail_origins / n_orig},
            "true_hypothesis_diagnostic_only_origins": {"num": true_diag_only_origins, "den": n_orig, "rate": true_diag_only_origins / n_orig},
        },
        "ambiguity_and_retention": {
            "ambiguous_origins_gt1_retained": {"num": ambiguity_origins, "den": n_orig, "rate": ambiguity_origins / n_orig},
            "retained_count_mean": float(origin_df["retained_count"].mean()),
            "retained_count_min": int(origin_df["retained_count"].min()),
            "retained_count_max": int(origin_df["retained_count"].max()),
            "retained_count_histogram": ret_hist,
            "plausibility_status_counts": status_counts,
        },
        "support_and_abstention": {
            "common_low": {"num": common_low, "den": n_orig, "rate": common_low / n_orig},
            "common_high": {"num": common_high, "den": n_orig, "rate": common_high / n_orig},
            "common_both": {"num": common_both, "den": n_orig, "rate": common_both / n_orig},
            "common_any": {"num": common_any, "den": n_orig, "rate": common_any / n_orig},
            "common_neither": {"num": common_neither, "den": n_orig, "rate": common_neither / n_orig},
            "no_retained_hypothesis": {"num": no_retained, "den": n_orig, "rate": no_retained / n_orig},
            "abstention": {"num": abstentions, "den": n_orig, "rate": abstentions / n_orig},
        },
        "window_balanced": {
            col: float(win_df[col].mean())
            for col in (
                "abstention_rate",
                "alarm_rate",
                "h0_exclusion_rate",
                "true_retention_rate",
                "mean_retained_count",
                "ambiguity_rate",
            )
        },
        "per_window": win_rows,
    }


def compute_static_all_eight_reference(
    tune_episodes_by_h: Mapping[str, Sequence[Any]],
    bank: Mapping[str, Any],
    support_models: Mapping[str, ActionSupportModel],
    actions_k: Sequence[float],
) -> dict[str, Any]:
    """Reproduce static all-8 C08 intersection counts without any dynamic C09 exclusion."""
    low_k, high_k = float(actions_k[0]), float(actions_k[1])
    low_by_h: dict[str, np.ndarray] = {}
    high_by_h: dict[str, np.ndarray] = {}
    keys_ref: list[tuple[str, str, float, float]] | None = None

    for h in HYPOTHESES:
        eps = sorted(tune_episodes_by_h[h], key=lambda ep: (ep.episode_id, ep.window))
        prep = bank[h].preprocessor
        sup_m = support_models[h]
        low_chunks = []
        high_chunks = []
        keys_h: list[tuple[str, str, float, float]] = []
        for ep in eps:
            scaled = prep.transform(ep.x)[list(sup_m.phys_columns)].to_numpy(dtype=float)
            valid = ep.x[list(sup_m.phys_columns)].notna().all(axis=1).to_numpy(dtype=bool)
            n_ep = len(ep.x)
            l_arr, _ = _vectorized_support_flags(sup_m, scaled, valid, np.full(n_ep, low_k))
            h_arr, _ = _vectorized_support_flags(sup_m, scaled, valid, np.full(n_ep, high_k))
            low_chunks.append(l_arr)
            high_chunks.append(h_arr)
            for orig_t, targ_t in zip(ep.x.index, ep.y.index):
                keys_h.append((ep.episode_id, ep.window, float(orig_t), float(targ_t)))
        if keys_ref is None:
            keys_ref = keys_h
        elif keys_ref != keys_h:
            raise ValueError("Static reference origin key mismatch across hypotheses.")
        low_by_h[h] = np.concatenate(low_chunks)
        high_by_h[h] = np.concatenate(high_chunks)

    assert keys_ref is not None
    low_mat = np.column_stack([low_by_h[h] for h in HYPOTHESES])
    high_mat = np.column_stack([high_by_h[h] for h in HYPOTHESES])
    c_low = low_mat.all(axis=1)
    c_high = high_mat.all(axis=1)
    c_both = c_low & c_high
    c_any = c_low | c_high
    c_neither = ~c_any

    win_ser = pd.Series([k[1] for k in keys_ref])
    by_window = {}
    zero_windows = []
    for wid, idx in win_ser.groupby(win_ser).indices.items():
        w_low = int(c_low[idx].sum())
        w_high = int(c_high[idx].sum())
        w_both = int(c_both[idx].sum())
        w_any = int(c_any[idx].sum())
        if w_any == 0:
            zero_windows.append(str(wid))
        by_window[str(wid)] = {
            "origins": int(len(idx)),
            "common_low": w_low,
            "common_high": w_high,
            "common_both": w_both,
            "common_at_least_one": w_any,
            "common_neither": int(c_neither[idx].sum()),
        }

    # Unique flow-omission veto count matching BLK-014 audit
    flow_idx = HYPOTHESES.index("H_omit_VolumeFlowRate_cw")
    other_low = np.delete(low_mat, flow_idx, axis=1).all(axis=1)
    other_high = np.delete(high_mat, flow_idx, axis=1).all(axis=1)
    flow_unique_veto_low = int((other_low & ~low_mat[:, flow_idx]).sum())
    flow_unique_veto_high = int((other_high & ~high_mat[:, flow_idx]).sum())

    return {
        "total_origins": len(keys_ref),
        "common_low": int(c_low.sum()),
        "common_high": int(c_high.sum()),
        "common_both": int(c_both.sum()),
        "common_at_least_one": int(c_any.sum()),
        "common_neither": int(c_neither.sum()),
        "zero_support_windows": sorted(zero_windows),
        "by_window": by_window,
        "per_hypothesis": {
            h: {
                "low_supported": int(low_by_h[h].sum()),
                "high_supported": int(high_by_h[h].sum()),
                "both_supported": int((low_by_h[h] & high_by_h[h]).sum()),
                "low_radius": support_models[h].by_action[low_k].get("radius"),
                "high_radius": support_models[h].by_action[high_k].get("radius"),
            }
            for h in HYPOTHESES
        },
        "flow_omission_unique_vetoes": {
            "low": flow_unique_veto_low,
            "high": flow_unique_veto_high,
        },
    }


def _render_figures(
    out: Path,
    aggregate: Mapping[str, Any],
    static_ref: Mapping[str, Any],
    fixture_summaries: Sequence[Mapping[str, Any]],
    synthetic: bool,
) -> None:
    folder = out / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    tag = "SYNTHETIC • SOFTWARE CHECK ONLY" if synthetic else "EXPLORATORY • DEVELOPMENT ONLY"

    # 1. Static C08 vs Dynamic C09 Tune Support Bar Chart
    tune_sup = aggregate["clean_tune"]["support_and_abstention"]
    cats = ["Low", "High", "Both", "Any", "Neither"]
    static_vals = [
        static_ref["common_low"],
        static_ref["common_high"],
        static_ref["common_both"],
        static_ref["common_at_least_one"],
        static_ref["common_neither"],
    ]
    dyn_vals = [
        tune_sup["common_low"]["num"],
        tune_sup["common_high"]["num"],
        tune_sup["common_both"]["num"],
        tune_sup["common_any"]["num"],
        tune_sup["common_neither"]["num"],
    ]
    with mpl.rc_context({"svg.hashsalt": "C09", "svg.fonttype": "none", "font.size": 10}):
        fig = Figure(figsize=(8, 4.2), layout="constrained")
        ax = fig.subplots()
        x = np.arange(len(cats))
        w = 0.36
        ax.bar(x - w / 2, static_vals, width=w, label="Static C08 (all 8 retained)")
        ax.bar(x + w / 2, dyn_vals, width=w, label="Dynamic C09 monitor")
        ax.set_xticks(x, cats)
        ax.set_ylabel("Tune origins (out of 4,560)")
        ax.set_title(f"Clean Tune Candidate Support: Static vs C09\n{tag}", loc="left")
        ax.legend()
        fig.savefig(folder / "support_comparison.svg", metadata={"Date": None}, bbox_inches="tight")

    # 2. Fixture Pre-Event vs Post-Onset Retention & Alarm Heatmap
    fids = [f["fixture_id"] for f in fixture_summaries]
    mat = np.array(
        [
            [
                f["post_onset"]["h0_alarm_rate"],
                f["post_onset"]["h0_exclusion_rate"],
                f["post_onset"]["true_retention_rate"],
                f["post_onset"]["abstention_rate"],
            ]
            for f in fixture_summaries
        ],
        dtype=float,
    )
    cols = ["H0 Alarm", "H0 Excl.", "True Retained", "Abstention"]
    with mpl.rc_context({"svg.hashsalt": "C09", "svg.fonttype": "none", "font.size": 9}):
        fig = Figure(figsize=(7.5, max(3.8, 0.45 * len(fids) + 1.5)), layout="constrained")
        ax = fig.subplots()
        im = ax.imshow(mat, vmin=0.0, vmax=1.0, cmap="viridis", aspect="auto")
        ax.set_xticks(range(len(cols)), cols)
        ax.set_yticks(range(len(fids)), fids)
        ax.set_title(f"C06 Fixtures Post-Onset C09 Rates\n{tag}", loc="left")
        for (i, j), v in np.ndenumerate(mat):
            rgb = im.cmap(im.norm(v))[:3]
            clr = "black" if np.dot(rgb, [0.299, 0.587, 0.114]) > 0.55 else "white"
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", color=clr)
        fig.savefig(folder / "fixture_rates.svg", metadata={"Date": None}, bbox_inches="tight")


def run_c09(
    *,
    bank_dir: Path | None,
    out_dir: Path,
    config_path: Path = DEFAULT_C09_CONFIG,
    synthetic: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Execute complete C09 monitor audit cleanly."""
    t0 = time.perf_counter()
    if bank_dir and (out_dir.resolve() == bank_dir.resolve() or bank_dir.resolve() in out_dir.resolve().parents):
        raise ValueError("Keep C08 bank read-only")
    if out_dir.exists() and not overwrite:
        raise FileExistsError(f"Output directory {out_dir} already exists; use a fresh path or --overwrite.")
    out_dir.mkdir(parents=True, exist_ok=True)

    contract, specs, windows = checked()
    cfg, cfg_sha = load_c09_config(config_path, contract=contract)

    # Verify or synthesize C08 bank
    if bank_dir is None:
        if not synthetic:
            raise FileNotFoundError(
                "PENDING_SANJAY_LOCAL_EXECUTION: --bank <c08_bank_dir> is required for real C09 execution."
            )
        bank_dir = out_dir / "synthetic_c08_bank"
        if not (bank_dir / "model_bank_manifest.json").is_file():
            train_c08_bank(bank_dir, synthetic=True)

    bank = load_bank(bank_dir)
    bank_manifest = json.loads((bank_dir / "model_bank_manifest.json").read_text(encoding="utf-8"))
    expected_tier = "SYNTHETIC_ONLY" if synthetic else "PASS"
    if bank_manifest.get("predecessor_check") != expected_tier:
        raise ValueError(
            f"Bank evidence tier mismatch: expected {expected_tier!r}, got {bank_manifest.get('predecessor_check')!r}"
        )

    c08_cfg = yaml.safe_load(C08_CONFIG.read_text(encoding="utf-8"))
    frames, provenance = load_c08_inputs(specs, c08_cfg, synthetic)

    if bank_manifest["provenance"] != provenance:
        raise ValueError("C08 bank and input provenance disagree")

    # Separate train and tune specs/episodes
    train_ids = sorted(k for k, s in specs.items() if s["split"] == "train")
    tune_ids = sorted(k for k, s in specs.items() if s["split"] == "tune")
    train_frames = {eid: frames[eid] for eid in train_ids}

    train_eps_by_h = {
        h: [build_episode(frames[eid], eid, specs[eid], h) for eid in train_ids]
        for h in HYPOTHESES
    }
    tune_eps_by_h = {
        h: [build_episode(frames[eid], eid, specs[eid], h) for eid in tune_ids]
        for h in HYPOTHESES
    }

    support_models = {
        h: ActionSupportModel.from_training_episodes(
            train_eps_by_h[h], bank[h].preprocessor, h, cfg["actions_k"]
        )
        for h in HYPOTHESES
    }

    # Step A: Reproduce static all-8 C08 reference BEFORE C09 rules
    static_ref = compute_static_all_eight_reference(tune_eps_by_h, bank, support_models, cfg["actions_k"])
    if not synthetic:
        if (
            {wid for wid, r in static_ref["by_window"].items() if r["common_at_least_one"] == 0}
            != {"exp_chi3_17863500", "exp_chi5_17172300"}
            or static_ref["common_low"] != 2312
            or static_ref["common_high"] != 795
            or static_ref["common_both"] != 785
            or static_ref["common_at_least_one"] != 2322
            or static_ref["common_neither"] != 2238
        ):
            raise ValueError(f"Failed to reproduce frozen C08 static reference: {static_ref}")

    # Step B: Derive & freeze training-only OOF residual rules BEFORE running tune
    rules = derive_training_rules(train_frames, specs, cfg, cfg_sha)
    rules_payload = {
        "checkpoint": "C09",
        "evidence_tier": "SYNTHETIC_ONLY" if synthetic else "EXPLORATORY_REAL_DEV",
        "config_sha256": cfg_sha,
        "rules_sha256": rules.rules_sha256,
        "bank_manifest_sha256": digest(bank_dir / "model_bank_manifest.json"),
        "c08_bank_config_sha256": bank_manifest["config_sha256"],
        "physics_check_specs": PHYSICS_CHECK_SPECS,
        "rules": rules.to_dict(),
    }
    _write_json(out_dir / "rules_manifest.json", rules_payload)
    _write_json(out_dir / "static_reference.json", static_ref)

    # Step C1: Causal monitoring over clean train & clean tune episodes
    clean_train_decisions = []
    for eid in train_ids:
        res = run_causal_episode_monitor(
            frames[eid], specs[eid], bank=bank, support_models=support_models, rules=rules, cfg=cfg
        )
        clean_train_decisions.extend(res["origin_decisions"])

    clean_tune_decisions = []
    for eid in tune_ids:
        res = run_causal_episode_monitor(
            frames[eid], specs[eid], bank=bank, support_models=support_models, rules=rules, cfg=cfg
        )
        clean_tune_decisions.extend(res["origin_decisions"])

    train_orig_df = _decisions_to_origin_df(clean_train_decisions, "train")
    train_rsn_df = _decisions_to_reason_df(clean_train_decisions, "train")
    tune_orig_df = _decisions_to_origin_df(clean_tune_decisions, "tune")
    tune_rsn_df = _decisions_to_reason_df(clean_tune_decisions, "tune")

    clean_train_summary = _summarize_origin_and_reason_dfs(
        train_orig_df,
        train_rsn_df,
        true_hypothesis_by_episode={eid: "H0_full" for eid in train_ids},
    )
    clean_tune_summary = _summarize_origin_and_reason_dfs(
        tune_orig_df,
        tune_rsn_df,
        true_hypothesis_by_episode={eid: "H0_full" for eid in tune_ids},
    )

    # Step C2: Causal replay of all 10 C06 fixtures (corrupted stream recomputes BOTH forecasts & support)
    manifest_info = load_and_validate_quality_manifest(QUALITY)
    fixture_orig_frames: list[pd.DataFrame] = []
    fixture_rsn_frames: list[pd.DataFrame] = []
    fixture_summaries: list[dict[str, Any]] = []

    for fx in manifest_info["fixtures"]:
        eid = fx.source_episode_id
        clean_df = frames[eid]
        clean_copy = clean_df.copy(deep=True)
        corrupted_df, _ = apply_quality_fixture(clean_df, fx)
        pd.testing.assert_frame_equal(clean_df, clean_copy)  # clean reference immutable

        clean_ep_res = run_causal_episode_monitor(
            clean_df, specs[eid], bank=bank, support_models=support_models, rules=rules, cfg=cfg
        )
        fx_res = run_causal_episode_monitor(
            corrupted_df, specs[eid], bank=bank, support_models=support_models, rules=rules, cfg=cfg
        )

        clean_dec = clean_ep_res["origin_decisions"]
        fx_dec = fx_res["origin_decisions"]
        # Pre-event origins (origin step_idx < fx.start_step, where step_idx = origin_idx + 2) must match clean bit-for-bit!
        pre_count = max(0, min(len(fx_dec), fx.start_step - 2))
        for p_i in range(pre_count):
            if clean_dec[p_i].to_dict() != fx_dec[p_i].to_dict():
                raise AssertionError(
                    f"Causal violation in {fx.fixture_id}: pre-event origin index {p_i} diverged from clean!"
                )

        group = "clean" if fx.transformation_type == "clean" else (
            "benign" if fx.reliability_role == "benign_ambient_quality" else "intentional"
        )
        true_h = "H0_full" if group in ("clean", "benign") else f"H_omit_{fx.affected_sensor}"

        f_orig = _decisions_to_origin_df(fx_dec, fx.split)
        f_orig.insert(0, "fixture_id", fx.fixture_id)
        f_orig.insert(1, "fixture_group", group)
        f_orig.insert(2, "origin_step_idx", np.arange(2, 2 + len(f_orig)))
        f_orig["is_post_onset"] = f_orig["origin_step_idx"] >= int(fx.start_step)
        f_orig["is_in_corruption_window"] = (
            (f_orig["origin_step_idx"] >= int(fx.start_step))
            & (f_orig["origin_step_idx"] < int(fx.end_step))
        )

        f_rsn = _decisions_to_reason_df(fx_dec, fx.split)
        f_rsn.insert(0, "fixture_id", fx.fixture_id)
        f_rsn.insert(1, "fixture_group", group)
        f_rsn.insert(2, "origin_step_idx", np.repeat(np.arange(2, 2 + len(f_orig)), len(HYPOTHESES)))
        f_rsn["is_post_onset"] = f_rsn["origin_step_idx"] >= int(fx.start_step)

        fixture_orig_frames.append(f_orig)
        fixture_rsn_frames.append(f_rsn)

        def _slice_stats(mask: pd.Series) -> dict[str, Any]:
            sub_o = f_orig.loc[mask]
            n_o = int(len(sub_o))
            if n_o == 0:
                return dict(origins=0, h0_alarm_rate=None, h0_exclusion_rate=None,
                            true_retention_rate=None, true_excluded_origins=0,
                            abstention_rate=None, mean_retained_count=None,
                            common_low=0, common_high=0, common_both=0, common_any=0)
            sub_r = f_rsn.loc[f_rsn["origin_step_idx"].isin(sub_o["origin_step_idx"])]
            sub_h0 = sub_r[sub_r["hypothesis"] == "H0_full"]
            sub_tr = sub_r[sub_r["hypothesis"] == true_h]
            return {
                "origins": n_o,
                "h0_alarm_rate": float(sub_h0["alarm_active"].mean()),
                "h0_exclusion_rate": float((~sub_h0["retained"]).mean()),
                "true_retention_rate": float(sub_tr["retained"].mean()),
                "true_excluded_origins": int((~sub_tr["retained"]).sum()),
                "abstention_rate": float(sub_o["abstention_signal"].mean()),
                "mean_retained_count": float(sub_o["retained_count"].mean()),
                "common_low": int(sub_o["common_low_supported"].sum()),
                "common_high": int(sub_o["common_high_supported"].sum()),
                "common_both": int(sub_o["common_both_supported"].sum()),
                "common_any": int(sub_o["common_any_supported"].sum()),
            }

        pre_stats = _slice_stats(~f_orig["is_post_onset"])
        post_stats = _slice_stats(f_orig["is_post_onset"])
        win_stats = _slice_stats(f_orig["is_in_corruption_window"])

        # Runtime MAE comparison under H0 vs true_h vs worst-wrong over corrupted tune frames
        ret_ch = "Tcw_returnPipe"
        ep_clean = build_episode(clean_df, eid, specs[eid], "H0_full")
        mae_by_h = {}
        for h in HYPOTHESES:
            ep_h = build_episode(corrupted_df, eid, specs[eid], h)
            pred_h = bank[h].predict(ep_h.x)[ret_ch].to_numpy(dtype=float)
            y_true = ep_clean.y[ret_ch].to_numpy(dtype=float)
            mae_by_h[h] = float(np.mean(np.abs(pred_h - y_true)))

        fixture_summaries.append(
            {
                "fixture_id": fx.fixture_id,
                "group": group,
                "split": fx.split,
                "source_episode_id": eid,
                "source_window_id": fx.source_window_id,
                "transformation_type": fx.transformation_type,
                "affected_sensor": fx.affected_sensor,
                "true_hypothesis": true_h,
                "start_step": int(fx.start_step),
                "end_step": int(fx.end_step),
                "pre_event_matches_clean": True,
                "pre_event": pre_stats,
                "post_onset": post_stats,
                "during_corruption_window": win_stats,
                "degraded_Tcw_returnPipe_mae_k": mae_by_h,
            }
        )

    # Compare dynamic C09 vs static C08 on clean tune & explain any support shift
    dyn_low = clean_tune_summary["support_and_abstention"]["common_low"]["num"]
    dyn_high = clean_tune_summary["support_and_abstention"]["common_high"]["num"]
    dyn_both = clean_tune_summary["support_and_abstention"]["common_both"]["num"]
    dyn_any = clean_tune_summary["support_and_abstention"]["common_any"]["num"]
    support_comparison = {
        "static_c08": {
            "common_low": static_ref["common_low"],
            "common_high": static_ref["common_high"],
            "common_both": static_ref["common_both"],
            "common_at_least_one": static_ref["common_at_least_one"],
            "common_neither": static_ref["common_neither"],
        },
        "dynamic_c09_tune": {
            "common_low": dyn_low,
            "common_high": dyn_high,
            "common_both": dyn_both,
            "common_any": dyn_any,
            "common_neither": clean_tune_summary["support_and_abstention"]["common_neither"]["num"],
        },
        "delta_c09_minus_static": {
            "common_low": dyn_low - static_ref["common_low"],
            "common_high": dyn_high - static_ref["common_high"],
            "common_both": dyn_both - static_ref["common_both"],
            "common_any": dyn_any - static_ref["common_at_least_one"],
        },
        "explanation": (
            "Zero clean tune hypotheses excluded under frozen training-derived OOF rule -> dynamic C09 preserves all 8 hypotheses and reproduces exact static C08 support."
            if (tune_rsn_df["retained"].all())
            else "Non-zero exclusions on clean tune; compare static and dynamic masks; inspect excluded_hypotheses counts."
        ),
    }

    # Explicit BLK-014 and BLK-015 findings summary
    flow_tune_rows = tune_rsn_df[tune_rsn_df["hypothesis"] == "H_omit_VolumeFlowRate_cw"]
    blocker_investigation = {
        "BLK-014": {
            "flow_omission_retained_tune_origins": int(flow_tune_rows["retained"].sum()),
            "flow_omission_total_tune_origins": int(len(flow_tune_rows)),
            "flow_omission_unique_vetoes_static": static_ref["flow_omission_unique_vetoes"],
            "forecast_availability_tune": float(np.mean([
                np.isfinite(bank[h].predict(ep.x).to_numpy()).all(axis=1).mean()
                for h in HYPOTHESES for ep in tune_eps_by_h[h]
            ])),
            "both_candidate_common_support_rate_tune": dyn_both / len(tune_orig_df),
            "static_both_count": static_ref["common_both"],
            "dynamic_both_count": dyn_both,
            "flow_excluded_origins": int((~flow_tune_rows["retained"]).sum()),
        },
        "BLK-015": {
            "oracle_best_vs_h0_counts_intentional_tune": {
                "total_intentional_tune_fixtures": sum(1 for f in fixture_summaries if f["group"] == "intentional"),
                "oracle_improves_over_h0": sum(
                    1
                    for f in fixture_summaries
                    if f["group"] == "intentional"
                    and f["degraded_Tcw_returnPipe_mae_k"][f["true_hypothesis"]]
                    < f["degraded_Tcw_returnPipe_mae_k"]["H0_full"]
                ),
            },
            "fixture_level_details": [
                {
                    "fixture_id": f["fixture_id"],
                    "group": f["group"],
                    "true_hypothesis": f["true_hypothesis"],
                    "h0_mae_k": f["degraded_Tcw_returnPipe_mae_k"]["H0_full"],
                    "true_h_mae_k": f["degraded_Tcw_returnPipe_mae_k"][f["true_hypothesis"]],
                    "worst_wrong_h_mae_k": max(v for h, v in f["degraded_Tcw_returnPipe_mae_k"].items() if h not in ("H0_full", f["true_hypothesis"])),
                    "post_onset_true_retained_rate": f["post_onset"]["true_retention_rate"],
                    "post_onset_h0_exclusion_rate": f["post_onset"]["h0_exclusion_rate"],
                }
                for f in fixture_summaries
            ],
        },
    }

    aggregate = {
        "checkpoint": "C09",
        "evidence_tier": "SYNTHETIC_ONLY" if synthetic else "EXPLORATORY_REAL_DEV",
        "governance": {
            "gate_a_status": "BLOCKED",
            "controller_readiness": "BLOCKED",
            "calibration_readiness": "BLOCKED",
            "upstream_permission": "UNCONFIRMED",
            "final_evaluation": "PENDING",
            "statistical_independence_verified": False,
        },
        "config_sha256": cfg_sha,
        "rules_sha256": rules.rules_sha256,
        "prior_exposure_note": cfg["prior_exposure_note"],
        "clean_train": clean_train_summary,
        "clean_tune": clean_tune_summary,
        "static_vs_dynamic_tune": support_comparison,
        "fixture_summaries": fixture_summaries,
        "fixture_group_totals": {
            grp: {
                "fixture_count": sum(1 for f in fixture_summaries if f["group"] == grp),
                "post_onset_origins": sum(f["post_onset"]["origins"] for f in fixture_summaries if f["group"] == grp),
                "post_onset_true_excluded_origins": sum(
                    f["post_onset"]["true_excluded_origins"] for f in fixture_summaries if f["group"] == grp
                ),
            }
            for grp in ("clean", "benign", "intentional")
        },
    }

    # Persist all CSVs and JSONs deterministically
    tune_orig_df.to_csv(out_dir / "origin_decisions_tune.csv", index=False, lineterminator="\n")
    tune_rsn_df.to_csv(out_dir / "per_origin_reason_log.csv", index=False, lineterminator="\n")
    pd.concat(fixture_orig_frames, ignore_index=True).to_csv(
        out_dir / "fixture_replay_log.csv", index=False, lineterminator="\n"
    )
    pd.concat(fixture_rsn_frames, ignore_index=True).to_csv(
        out_dir / "fixture_reason_log.csv", index=False, lineterminator="\n"
    )
    pd.DataFrame(clean_tune_summary["per_window"]).to_csv(
        out_dir / "per_window_metrics.csv", index=False, lineterminator="\n"
    )
    _write_json(out_dir / "aggregate_metrics.json", aggregate)
    _write_json(out_dir / "blocker_investigation.json", blocker_investigation)
    _render_figures(out_dir, aggregate, static_ref, fixture_summaries, synthetic)
    _write_json(
        out_dir / "runtime.json",
        {
            "checkpoint": "C09",
            "synthetic": synthetic,
            "python": platform.python_version(),
            "packages": {p: version(p) for p in ("numpy", "pandas", "scikit-learn", "scipy", "PyYAML", "matplotlib")},
            "provenance": provenance,
            "bank_dir": str(bank_dir.as_posix()),
            "seconds": round(time.perf_counter() - t0, 6),
        },
    )
    return aggregate


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, default=None, help="C08 predictor bank directory.")
    parser.add_argument("--out", type=Path, required=True, help="Output directory under artifacts/.")
    parser.add_argument("--config", type=Path, default=DEFAULT_C09_CONFIG)
    parser.add_argument("--synthetic", action="store_true", help="Run self-contained synthetic validation.")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    agg = run_c09(
        bank_dir=args.bank,
        out_dir=args.out,
        config_path=args.config,
        synthetic=args.synthetic,
        overwrite=args.overwrite,
    )
    print(
        json.dumps(
            {
                "checkpoint": agg["checkpoint"],
                "evidence_tier": agg["evidence_tier"],
                "rules_sha256": agg["rules_sha256"],
                "tune_origins": agg["clean_tune"]["total_origins"],
                "static_both": agg["static_vs_dynamic_tune"]["static_c08"]["common_both"],
                "dynamic_both": agg["static_vs_dynamic_tune"]["dynamic_c09_tune"]["common_both"],
            },
            indent=2,
            allow_nan=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
