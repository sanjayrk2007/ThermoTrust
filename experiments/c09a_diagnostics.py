"""Checkpoint C09A — Residual Sensitivity & Hypothesis Discrimination Audit Runner.

Executes Diagnostics A–E across the frozen C08 predictor bank, frozen C09 rules,
and supplementary diagnostic-only monitors (M1–M5) on verified C04 train/tune data
(or synthetic validation data when --synthetic is passed).

Never opens calibration, fresh_reserved, or excluded CSVs. Never modifies or
overwrites existing C08/C09 artifacts.
"""

from __future__ import annotations

import argparse
from importlib.metadata import version
import json
import math
from pathlib import Path
import platform
import time
from typing import Any, Mapping, Sequence

import matplotlib as mpl
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
import yaml

from experiments.c05_split import checked, digest
from experiments.c08_train import inputs as load_c08_inputs, run as train_c08_bank
from models.features import SUBSETS, TARGETS, build_episode
from models.hypotheses import HYPOTHESES
from models.monitor import (
    DEFAULT_C09_CONFIG,
    ActionSupportModel,
    TrainDerivedRules,
    derive_training_rules,
    load_c09_config,
)
from models.monitor_diagnostics import (
    DEFAULT_C09A_PROTOCOL,
    OMIT_ONE_CROSS_PREDICTOR,
    analyze_residual_masking_for_fixture,
    analyze_temporal_detection_for_fixture,
    analyze_threshold_decomposition,
    compute_oof_residual_bundle,
    derive_c09a_method_rules,
    evaluate_episode_diagnostics,
    load_c09a_protocol,
)
from models.quality_fixtures import apply_quality_fixture, load_and_validate_quality_manifest
from models.subsets import CONFIG as C08_CONFIG, QUALITY, load_bank


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=True) + "\n",
        encoding="utf-8",
    )


def _log_stage(t0: float, msg: str) -> None:
    print(f"[C09A {time.perf_counter() - t0:6.2f}s] {msg}", flush=True)


def _sanitize_json(obj: Any) -> Any:
    """Convert numpy scalars and NaN/Inf to strict JSON-safe values."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return f if math.isfinite(f) else None
    return obj


def _write_strict_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_sanitize_json(payload), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _save_svg(fig: Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="svg", metadata={"Date": None, "Creator": "ThermoTrust-C09A"})


def generate_figures(
    fig_dir: Path,
    *,
    oof_bundle: Mapping[str, Any],
    thresh_decomp: Mapping[str, Any],
    frozen_rules: TrainDerivedRules,
    c09a_rules: Any,
    clean_df: pd.DataFrame,
    fixture_df: pd.DataFrame,
    masking_list: Sequence[Mapping[str, Any]],
    method_comp: Mapping[str, Any],
    temporal_list: Sequence[Mapping[str, Any]],
    support_elig: Mapping[str, Any],
    static_vs_dyn: Mapping[str, Any],
    baseline_origin_df: pd.DataFrame | None,
) -> list[str]:
    """Generate all 9 required reproducible SVG figures from actual experimental data."""
    mpl.rcParams["svg.hashsalt"] = "thermotrust-c09a"
    mpl.rcParams["font.family"] = "DejaVu Sans"
    created: list[str] = []

    # 1. Training residual distributions and threshold lines (H0_full)
    fig = Figure(figsize=(12, 4.2), constrained_layout=True)
    for i, t in enumerate(TARGETS):
        ax = fig.add_subplot(1, 3, i + 1)
        all_r = np.concatenate([oof_bundle["residuals"]["H0_full"][eid][t] for eid in oof_bundle["train_episodes"]])
        sc = float(frozen_rules.scales_k["H0_full"][t])
        z_abs = np.abs(all_r) / sc
        ax.hist(np.clip(z_abs, 0, 20), bins=60, color="#3b82f6", alpha=0.72, density=True, label="|r|/scale (clipped 20)")
        ax.axvline(float(frozen_rules.alarm_threshold_z["H0_full"]), color="#dc2626", lw=1.8, label=f"C09 alarm ({frozen_rules.alarm_threshold_z['H0_full']:.2f})")
        ax.axvline(float(c09a_rules.m1_thresholds_bonf["H0_full"][t]), color="#059669", lw=1.6, ls="--", label=f"M1 Bonf ({c09a_rules.m1_thresholds_bonf['H0_full'][t]:.2f})")
        ax.set_title(f"H0_full · {t}")
        ax.set_xlabel("Normalized |residual|")
        ax.set_ylabel("Density")
        ax.set_yscale("log")
        ax.legend(fontsize=7, loc="upper right")
    p = fig_dir / "fig1_training_residual_distributions.svg"
    _save_svg(fig, p)
    created.append(p.name)

    # 2. Per-target residual decomposition (C09 scale vs classical MAD vs Q99)
    fig = Figure(figsize=(9, 4.2), constrained_layout=True)
    ax = fig.add_subplot(1, 1, 1)
    x = np.arange(len(TARGETS))
    w = 0.25
    c09_s = [thresh_decomp["by_hypothesis_target"]["H0_full"][t]["c09_scale_reconstructed_k"] for t in TARGETS]
    mad_s = [thresh_decomp["by_hypothesis_target"]["H0_full"][t]["classical_mad_window_balanced_scaled_k"] for t in TARGETS]
    q99_k = [thresh_decomp["by_hypothesis_target"]["H0_full"][t]["quantiles_abs_k"]["q99"] for t in TARGETS]
    ax.bar(x - w, c09_s, width=w, color="#2563eb", label="C09 scale (1.4826·med|r|)")
    ax.bar(x, mad_s, width=w, color="#0d9488", label="Classical MAD (1.4826·med|r−med|)")
    ax.bar(x + w, q99_k, width=w, color="#f59e0b", label="Pooled OOF Q99 |r| (K)")
    ax.set_xticks(x)
    ax.set_xticklabels(TARGETS)
    ax.set_ylabel("Kelvin (K)")
    ax.set_title("H0_full Training OOF Scale & Tail Decomposition")
    ax.legend(fontsize=8)
    p = fig_dir / "fig2_per_target_residual_decomposition.svg"
    _save_svg(fig, p)
    created.append(p.name)

    # 3. Clean vs corrupted residual trajectories (offset_tune_03 on Tcw_returnPipe)
    offset_fx = next((m for m in masking_list if m["fixture_id"] == "qf_c06_offset_tune_03"), masking_list[0])
    fid = offset_fx["fixture_id"]
    aff = offset_fx["affected_sensor"] if offset_fx["affected_sensor"] in TARGETS else "Tcw_returnPipe"
    sub_d = fixture_df[fixture_df["fixture_id"] == fid].sort_values("origin_step_idx")
    eid = str(sub_d["episode_id"].iloc[0])
    sub_c = clean_df[clean_df["episode_id"] == eid].sort_values("origin_step_idx")
    fig = Figure(figsize=(10, 4.2), constrained_layout=True)
    ax = fig.add_subplot(1, 1, 1)
    ax.axvspan(offset_fx["start_step"], offset_fx["end_step"], color="#fee2e2", alpha=0.65, label="Active corruption window")
    ax.plot(sub_c["origin_step_idx"], sub_c[f"z_abs_h0_{aff}"], color="#64748b", lw=1.2, label="Clean H0 |z|")
    ax.plot(sub_d["origin_step_idx"], sub_d[f"z_abs_h0_{aff}"], color="#dc2626", lw=1.2, label="Corrupted H0 |z|")
    ax.plot(sub_d["origin_step_idx"], sub_d[f"z_abs_cross_{aff}"], color="#059669", lw=1.1, ls="--", label="Corrupted M2 omit-one |z|")
    ax.axhline(float(frozen_rules.alarm_threshold_z["H0_full"]), color="#991b1b", ls=":", lw=1.2, label="C09 alarm cutoff")
    ax.set_xlabel("Origin step index (300 s steps)")
    ax.set_ylabel("Normalized |residual|")
    ax.set_title(f"Clean vs Corrupted Normalized Residual ({fid} · {aff})")
    ax.legend(fontsize=8, loc="upper right")
    p = fig_dir / "fig3_clean_vs_corrupted_trajectories.svg"
    _save_svg(fig, p)
    created.append(p.name)

    # 4. Autoregressive masking decomposition (Δy_obs vs Δy_pred vs Δr)
    temp_mask = [m for m in masking_list if m["is_predicted_temperature_target"]]
    fig = Figure(figsize=(9, 4.2), constrained_layout=True)
    ax = fig.add_subplot(1, 1, 1)
    if temp_mask:
        labels = [f"{m['fixture_id']}\n({m['affected_sensor']})" for m in temp_mask]
        x = np.arange(len(labels))
        w = 0.25
        d_obs = [m["per_target"][m["affected_sensor"]]["active"]["mean_abs_dy_obs_k"] or 0.0 for m in temp_mask]
        d_pred = [m["per_target"][m["affected_sensor"]]["active"]["mean_abs_dy_pred_k"] or 0.0 for m in temp_mask]
        d_res = [m["per_target"][m["affected_sensor"]]["active"]["mean_abs_dr_k"] or 0.0 for m in temp_mask]
        ax.bar(x - w, d_obs, width=w, color="#2563eb", label="Mean |Δy_obs| (K)")
        ax.bar(x, d_pred, width=w, color="#f97316", label="Mean |Δy_pred| (K)")
        ax.bar(x + w, d_res, width=w, color="#dc2626", label="Mean |Δr| (K)")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Mean absolute change (K)")
    ax.set_title("Autoregressive Masking: Δr = Δy_obs − Δy_pred (Active Event)")
    ax.legend(fontsize=8)
    p = fig_dir / "fig4_autoregressive_masking.svg"
    _save_svg(fig, p)
    created.append(p.name)

    # 5. Alarm sensitivity vs false-alarm trade-off
    fig = Figure(figsize=(7.5, 4.8), constrained_layout=True)
    ax = fig.add_subplot(1, 1, 1)
    methods_plot = [
        ("M0_frozen_c09", "M0 Frozen C09", "#1e293b", "o"),
        ("M1_channel_specific", "M1 Channel-specific", "#2563eb", "s"),
        ("M2_omit_one_cross_pred", "M2 Omit-one cross", "#059669", "^"),
        ("M3_ewma_signed", "M3 EWMA", "#d97706", "D"),
        ("M4_cusum_two_sided", "M4 CUSUM", "#dc2626", "v"),
    ]
    for key, lbl, col, mk in methods_plot:
        mc = method_comp["methods"][key]
        fa_pct = 100.0 * mc["clean_tune_alarm_rate"]
        det_cnt = mc["active_incremental_alarms"]
        ax.scatter([fa_pct], [det_cnt], s=110, color=col, marker=mk, label=f"{lbl} ({mc['fixtures_detected']}/7 fx)")
        ax.annotate(lbl, (fa_pct, det_cnt), xytext=(6, 4), textcoords="offset points", fontsize=8)
    ax.set_xlabel("Clean tune alarm rate (%) [4,560 origins]")
    ax.set_ylabel("Active incremental alarms [509 fixture origins]")
    ax.set_title("False-Alarm Rate vs Active-Event Incremental Alarms")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, loc="best")
    p = fig_dir / "fig5_alarm_sensitivity_tradeoff.svg"
    _save_svg(fig, p)
    created.append(p.name)

    # 6. Detection-delay comparison (censored clearly marked)
    fig = Figure(figsize=(10, 4.6), constrained_layout=True)
    ax = fig.add_subplot(1, 1, 1)
    fx_labels = [t["fixture_id"].replace("qf_c06_", "") for t in temporal_list]
    y_pos = np.arange(len(fx_labels))
    offsets = np.linspace(-0.28, 0.28, len(methods_plot))
    max_obs = 0.0
    for (key, lbl, col, mk), off in zip(methods_plot, offsets):
        xs = []
        ys = []
        for idx, t in enumerate(temporal_list):
            d = t["methods"][key]["time_to_first_incremental_alarm_s"]
            if d is not None:
                val = d / 60.0
                max_obs = max(max_obs, val)
                xs.append(val)
                ys.append(y_pos[idx] + off)
        if xs:
            ax.scatter(xs, ys, color=col, marker=mk, s=55, label=lbl)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(fx_labels, fontsize=8)
    ax.set_xlabel("Time to first incremental alarm (minutes; undetected censored)")
    ax.set_title("Detection Delay Across 7 Intentional Tune Fixtures")
    if max_obs == 0.0:
        ax.set_xlim(-1, 10)
    ax.grid(True, axis="x", alpha=0.3)
    ax.legend(fontsize=7, loc="best")
    p = fig_dir / "fig6_detection_delay.svg"
    _save_svg(fig, p)
    created.append(p.name)

    # 7. Hypothesis retention comparison (mean retained count across static/dynamic/oracle)
    fig = Figure(figsize=(8, 4.2), constrained_layout=True)
    ax = fig.add_subplot(1, 1, 1)
    comp_labels = ["H0 only", "Static All-8", "Frozen C09", "Oracle Omission\n(offline)"]
    comp_vals = [
        1.0,
        8.0,
        float(static_vs_dyn["C_frozen_dynamic_c09"]["mean_retained_hypotheses"]),
        1.0,
    ]
    bars = ax.bar(comp_labels, comp_vals, color=["#64748b", "#2563eb", "#0d9488", "#94a3b8"])
    ax.set_ylim(0, 9.2)
    ax.set_ylabel("Mean retained hypotheses per origin")
    ax.set_title("Hypothesis Retention (Clean Tune, n=4,560)")
    for b, v in zip(bars, comp_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.15, f"{v:.2f}", ha="center", fontsize=8)
    p = fig_dir / "fig7_hypothesis_retention.svg"
    _save_svg(fig, p)
    created.append(p.name)

    # 8. Support eligibility analysis (H0_full clean tune vs 7 intentional active fixtures)
    fig = Figure(figsize=(8.5, 4.3), constrained_layout=True)
    ax = fig.add_subplot(1, 1, 1)
    strata = ["VALID_SUPPORTED", "DIAGNOSTIC_ONLY_UNSUPPORTED", "DIAGNOSTIC_ONLY_IMPUTED", "UNAVAILABLE"]
    short = ["Valid\nSupported", "Diag-Only\nUnsupported", "Diag-Only\nImputed", "Unavailable"]
    c_vals = [support_elig["clean_tune_h0_strata"].get(s, 0) for s in strata]
    f_vals = [support_elig["active_fixture_h0_strata"].get(s, 0) for s in strata]
    x = np.arange(len(strata))
    w = 0.36
    ax.bar(x - w / 2, c_vals, width=w, color="#2563eb", label="Clean tune (n=4,560)")
    ax.bar(x + w / 2, f_vals, width=w, color="#dc2626", label="Active fixtures (n=509)")
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=8)
    ax.set_ylabel("Origins (count)")
    ax.set_title("H0_full Evidence Eligibility Strata (Fail-Closed)")
    ax.legend(fontsize=8)
    p = fig_dir / "fig8_support_eligibility.svg"
    _save_svg(fig, p)
    created.append(p.name)

    # 9. Static vs dynamic action availability
    fig = Figure(figsize=(8.5, 4.3), constrained_layout=True)
    ax = fig.add_subplot(1, 1, 1)
    cats = ["Common Low", "Common High", "Both", "At Least One", "Abstention"]
    keys = ["common_low", "common_high", "common_both", "common_any", "abstention"]
    b_vals = [static_vs_dyn["B_static_all_eight"][k] for k in keys]
    c_dyn = [static_vs_dyn["C_frozen_dynamic_c09"][k] for k in keys]
    x = np.arange(len(cats))
    w = 0.36
    ax.bar(x - w / 2, b_vals, width=w, color="#3b82f6", label="B · Static All-8")
    ax.bar(x + w / 2, c_dyn, width=w, color="#0d9488", label="C · Frozen Dynamic C09")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8)
    ax.set_ylabel("Origins (of 4,560)")
    ax.set_title("Action Support Availability: Static All-8 vs Frozen C09")
    ax.legend(fontsize=8)
    p = fig_dir / "fig9_static_vs_dynamic_availability.svg"
    _save_svg(fig, p)
    created.append(p.name)

    return created


def run_c09a(
    *,
    bank_dir: Path,
    baseline_dir: Path | None,
    out_dir: Path,
    protocol_path: Path = DEFAULT_C09A_PROTOCOL,
    c09_config_path: Path = DEFAULT_C09_CONFIG,
    synthetic: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Output directory {out_dir} is non-empty; choose a fresh directory.")
    out_dir.mkdir(parents=True, exist_ok=True)

    _log_stage(t0, "Loading C05 split contract and frozen protocols")
    contract, specs, _ = checked()
    proto_cfg, proto_sha = load_c09a_protocol(protocol_path, contract=contract)
    c09_cfg, c09_sha = load_c09_config(c09_config_path, contract=contract)
    c08_cfg = yaml.safe_load(C08_CONFIG.read_text(encoding="utf-8"))
    evidence_tier = "SYNTHETIC_ONLY" if synthetic else "EXPLORATORY_REAL_DEV"

    _log_stage(t0, f"Loading approved dev frames (mode={evidence_tier})")
    frames, provenance = load_c08_inputs(specs, c08_cfg, synthetic)
    train_frames = {eid: frames[eid] for eid in sorted(specs) if specs[eid]["split"] == "train"}
    tune_specs = {eid: specs[eid] for eid in sorted(specs) if specs[eid]["split"] == "tune"}

    # Load or build C08 predictor bank
    if synthetic and not (bank_dir / "model_bank_manifest.json").is_file():
        syn_bank = out_dir / "synthetic_c08_bank"
        _log_stage(t0, f"Training synthetic C08 bank in {syn_bank}")
        train_c08_bank(syn_bank, synthetic=True)
        bank = load_bank(syn_bank)
        bank_manifest_sha = digest(syn_bank / "model_bank_manifest.json")
    else:
        _log_stage(t0, f"Loading frozen C08 bank from {bank_dir}")
        bank = load_bank(bank_dir)
        bank_manifest_sha = digest(bank_dir / "model_bank_manifest.json")

    # Build frozen C09 support models strictly from training episodes
    _log_stage(t0, "Building frozen training-only ActionSupportModel references")
    support_models: dict[str, ActionSupportModel] = {}
    for h in HYPOTHESES:
        train_eps = [build_episode(train_frames[eid], eid, specs[eid], subset=h) for eid in sorted(train_frames)]
        prep = bank[h].preprocessor
        assert prep is not None
        support_models[h] = ActionSupportModel.from_training_episodes(
            train_eps, prep, h, candidates_k=c09_cfg["actions_k"]
        )

    # Load frozen C09 baseline rules (or derive identically if synthetic)
    baseline_origin_df: pd.DataFrame | None = None
    baseline_reason_df: pd.DataFrame | None = None
    if baseline_dir is not None and (baseline_dir / "rules_manifest.json").is_file() and not synthetic:
        _log_stage(t0, f"Loading frozen C09 baseline rules from {baseline_dir}")
        rm = json.loads((baseline_dir / "rules_manifest.json").read_text(encoding="utf-8"))
        frozen_rules = TrainDerivedRules(**rm["rules"])
        if frozen_rules.with_hash().rules_sha256 != rm["rules_sha256"]:
            raise ValueError("Frozen C09 baseline rules hash mismatch.")
        if (baseline_dir / "origin_decisions_tune.csv").is_file():
            baseline_origin_df = pd.read_csv(baseline_dir / "origin_decisions_tune.csv")
        if (baseline_dir / "per_origin_reason_log.csv").is_file():
            baseline_reason_df = pd.read_csv(baseline_dir / "per_origin_reason_log.csv")
    else:
        _log_stage(t0, "Deriving frozen C09 rules from grouped OOF training folds")
        frozen_rules = derive_training_rules(train_frames, specs, c09_cfg, c09_sha)

    # Diagnostic A: OOF bundle & threshold decomposition
    _log_stage(t0, "Diagnostic A: computing 5-fold grouped OOF residuals & threshold decomposition")
    oof_bundle = compute_oof_residual_bundle(train_frames, specs, proto_cfg)
    thresh_decomp = analyze_threshold_decomposition(oof_bundle, frozen_rules, proto_cfg)
    _write_strict_json(out_dir / "threshold_decomposition.json", thresh_decomp)

    td_rows = []
    for h in HYPOTHESES:
        for t, vals in thresh_decomp["by_hypothesis_target"][h].items():
            td_rows.append({
                "hypothesis": h,
                "target": t,
                "n_train_obs": vals["n_train_obs"],
                "n_source_windows": vals["n_source_windows"],
                "median_abs_residual_pooled_k": vals["median_abs_residual_pooled_k"],
                "classical_mad_pooled_k": vals["classical_mad_pooled_k"],
                "c09_scale_reconstructed_k": vals["c09_scale_reconstructed_k"],
                "c09_scale_recorded_k": vals["c09_scale_recorded_k"],
                "classical_mad_wb_scaled_k": vals["classical_mad_window_balanced_scaled_k"],
                "mean_residual_k": vals["mean_residual_k"],
                "std_residual_k": vals["std_residual_k"],
                "q50_abs_k": vals["quantiles_abs_k"]["q50"],
                "q90_abs_k": vals["quantiles_abs_k"]["q90"],
                "q95_abs_k": vals["quantiles_abs_k"]["q95"],
                "q99_abs_k": vals["quantiles_abs_k"]["q99"],
                "q995_abs_k": vals["quantiles_abs_k"]["q995"],
                "max_abs_k": vals["quantiles_abs_k"]["max"],
                "single_target_q99_z": vals["single_target_q99_z"],
            })
    pd.DataFrame(td_rows).to_csv(out_dir / "threshold_decomposition_summary.csv", index=False)

    # Derive C09A rules strictly from training OOF
    _log_stage(t0, "Deriving training-only C09A thresholds for M1-M4")
    c09a_rules = derive_c09a_method_rules(oof_bundle, proto_cfg, proto_sha)
    _write_strict_json(out_dir / "c09a_rules_manifest.json", {
        "checkpoint": "C09A",
        "evidence_tier": evidence_tier,
        "protocol_sha256": proto_sha,
        "c09_config_sha256": c09_sha,
        "c09_rules_sha256": frozen_rules.rules_sha256,
        "bank_manifest_sha256": bank_manifest_sha,
        "rules": c09a_rules.to_dict(),
    })

    # Run all diagnostic monitors on clean tune episodes
    _log_stage(t0, "Running M0-M5 diagnostics across 16 clean tune episodes (4,560 origins)")
    clean_parts = []
    for eid in sorted(tune_specs):
        ep_df = evaluate_episode_diagnostics(
            frames[eid],
            tune_specs[eid],
            bank=bank,
            support_models=support_models,
            frozen_rules=frozen_rules,
            c09a_rules=c09a_rules,
            c09_cfg=c09_cfg,
        )
        clean_parts.append(ep_df)
    clean_df = pd.concat(clean_parts, ignore_index=True)
    clean_df.to_csv(out_dir / "clean_tune_diagnostics.csv", index=False)

    # Run all diagnostic monitors on all 7 intentional tune fixtures
    _log_stage(t0, "Running M0-M5 diagnostics across 7 intentional C06 tune fixtures")
    q_manifest = load_and_validate_quality_manifest(QUALITY)
    intentional_tune_fxs = [
        fx for fx in q_manifest["fixtures"]
        if fx.reliability_role == "unreliable_single_sensor" and fx.split == "tune"
    ]
    fx_parts = []
    masking_list = []
    temporal_list = []
    for fx in intentional_tune_fxs:
        clean_src = frames[fx.source_episode_id]
        runtime_obs, priv_meta = apply_quality_fixture(clean_src, fx)
        d_df = evaluate_episode_diagnostics(
            runtime_obs,
            specs[fx.source_episode_id],
            bank=bank,
            support_models=support_models,
            frozen_rules=frozen_rules,
            c09a_rules=c09a_rules,
            c09_cfg=c09_cfg,
        )
        d_df.insert(0, "fixture_id", fx.fixture_id)
        d_df.insert(1, "is_active_window", d_df["origin_step_idx"].between(fx.start_step, fx.end_step, inclusive="left"))
        fx_parts.append(d_df)

        c_df = clean_df[clean_df["episode_id"] == fx.source_episode_id].copy()
        masking_list.append(analyze_residual_masking_for_fixture(c_df, d_df, priv_meta))
        temporal_list.append(analyze_temporal_detection_for_fixture(c_df, d_df, priv_meta))

    fixture_df = pd.concat(fx_parts, ignore_index=True)
    fixture_df.to_csv(out_dir / "fixture_diagnostics.csv", index=False)

    _write_strict_json(out_dir / "residual_masking.json", {"fixtures": masking_list})
    _write_strict_json(out_dir / "temporal_detection.json", {"fixtures": temporal_list})

    # Diagnostic C: Method comparison summary (M0-M4 + M5 strata)
    _log_stage(t0, "Diagnostic C: aggregating M0-M5 comparison metrics")
    method_keys = (
        ("M0_frozen_c09", "m0_alarm", "m0_alarm", True),
        ("M1_channel_specific", "m1_alarm", "m1_alarm_unadj", False),
        ("M2_omit_one_cross_pred", "m2_alarm", "m2_alarm_unadj", False),
        ("M3_ewma_signed", "m3_alarm", "m3_alarm_unadj", False),
        ("M4_cusum_two_sided", "m4_alarm", "m4_alarm_unadj", False),
    )
    methods_summary: dict[str, Any] = {}
    n_clean = int(len(clean_df))
    active_fx_df = fixture_df[fixture_df["is_active_window"]].copy()
    n_active = int(len(active_fx_df))

    for m_name, col, col_u, excl_auth in method_keys:
        clean_alarms = int(clean_df[col].sum())
        clean_alarms_u = int(clean_df[col_u].sum())
        wb_fa = float(clean_df.groupby("source_window_id")[col].mean().mean())
        act_inc = sum(t["methods"][m_name]["active_incremental_alarms"] for t in temporal_list)
        act_dirty = sum(t["methods"][m_name]["active_dirty_alarms"] for t in temporal_list)
        act_clean = sum(t["methods"][m_name]["active_clean_alarms"] for t in temporal_list)
        fx_det = sum(1 for t in temporal_list if t["methods"][m_name]["active_detected"])
        ttds = [t["methods"][m_name]["time_to_first_incremental_alarm_s"] for t in temporal_list if t["methods"][m_name]["time_to_first_incremental_alarm_s"] is not None]
        methods_summary[m_name] = {
            "role": "baseline_frozen" if excl_auth else "diagnostic_only",
            "exclusion_authorized": excl_auth,
            "clean_tune_alarms": clean_alarms,
            "clean_tune_origins": n_clean,
            "clean_tune_alarm_rate": clean_alarms / n_clean,
            "clean_tune_window_balanced_alarm_rate": wb_fa,
            "clean_tune_alarms_unadjusted_secondary": clean_alarms_u,
            "active_clean_alarms": act_clean,
            "active_dirty_alarms": act_dirty,
            "active_incremental_alarms": act_inc,
            "active_origins": n_active,
            "fixtures_detected": fx_det,
            "total_intentional_fixtures": len(temporal_list),
            "median_ttd_detected_only_s": float(np.median(ttds)) if ttds else None,
            "undetected_censored_fixtures": len(temporal_list) - fx_det,
            "active_exclusions": int(active_fx_df["m0_excluded"].sum()) if excl_auth else None,
        }

    # M5: Support-stratified breakdown
    m5_clean: dict[str, Any] = {}
    for st, g in clean_df.groupby("support_stratum", sort=True):
        m5_clean[str(st)] = {
            "origins": int(len(g)),
            "m0_alarms": int(g["m0_alarm"].sum()),
            "m1_alarms": int(g["m1_alarm"].sum()),
            "m2_alarms": int(g["m2_alarm"].sum()),
            "m3_alarms": int(g["m3_alarm"].sum()),
            "m4_alarms": int(g["m4_alarm"].sum()),
        }
    m5_active: dict[str, Any] = {}
    for st, g in active_fx_df.groupby("support_stratum", sort=True):
        m5_active[str(st)] = {
            "origins": int(len(g)),
            "m0_alarms": int(g["m0_alarm"].sum()),
            "m1_alarms": int(g["m1_alarm"].sum()),
            "m2_alarms": int(g["m2_alarm"].sum()),
            "m3_alarms": int(g["m3_alarm"].sum()),
            "m4_alarms": int(g["m4_alarm"].sum()),
        }
    methods_summary["M5_support_stratified"] = {
        "role": "diagnostic_only",
        "exclusion_authorized": False,
        "clean_tune_by_stratum": m5_clean,
        "active_fixtures_by_stratum": m5_active,
    }

    method_comp = {
        "evidence_tier": evidence_tier,
        "protocol_sha256": proto_sha,
        "clean_tune_origins": n_clean,
        "active_fixture_origins": n_active,
        "methods": methods_summary,
    }
    _write_strict_json(out_dir / "method_comparison.json", method_comp)

    # Per-window comparison CSV
    win_rows = []
    for wid, g in clean_df.groupby("source_window_id", sort=True):
        win_rows.append({
            "source_window_id": wid,
            "origins": int(len(g)),
            "m0_alarms": int(g["m0_alarm"].sum()),
            "m1_alarms": int(g["m1_alarm"].sum()),
            "m2_alarms": int(g["m2_alarm"].sum()),
            "m3_alarms": int(g["m3_alarm"].sum()),
            "m4_alarms": int(g["m4_alarm"].sum()),
            "valid_supported_origins": int((g["support_stratum"] == "VALID_SUPPORTED").sum()),
            "diag_unsupported_origins": int((g["support_stratum"] == "DIAGNOSTIC_ONLY_UNSUPPORTED").sum()),
            "diag_imputed_origins": int((g["support_stratum"] == "DIAGNOSTIC_ONLY_IMPUTED").sum()),
            "unavailable_origins": int((g["support_stratum"] == "UNAVAILABLE").sum()),
        })
    pd.DataFrame(win_rows).to_csv(out_dir / "per_window_comparison.csv", index=False)

    # Diagnostic D: Support eligibility analysis
    _log_stage(t0, "Diagnostic D: support eligibility & exclusion opportunities")
    clean_strata = clean_df["support_stratum"].value_counts().to_dict()
    act_strata = active_fx_df["support_stratum"].value_counts().to_dict()
    support_elig = {
        "clean_tune_h0_strata": {str(k): int(v) for k, v in clean_strata.items()},
        "active_fixture_h0_strata": {str(k): int(v) for k, v in act_strata.items()},
        "clean_tune_h0_effective_exclusion_opportunities": int((clean_df["m0_evidence_availability"] == "VALID").sum()),
        "active_fixture_h0_effective_exclusion_opportunities": int((active_fx_df["m0_evidence_availability"] == "VALID").sum()),
        "clean_tune_h0_excl_threshold_exceedances": int(clean_df["m0_excl_exceed"].sum()),
        "active_fixture_h0_excl_threshold_exceedances": int(active_fx_df["m0_excl_exceed"].sum()),
        "clean_tune_h0_max_excl_streak": int(clean_df["m0_excl_streak"].max()),
        "active_fixture_h0_max_excl_streak": int(active_fx_df["m0_excl_streak"].max()),
        "clean_tune_h0_range_or_distance_reasons": {
            str(k): int(v) for k, v in clean_df["m0_logged_support_reason"].value_counts().items()
        },
        "active_fixture_h0_range_or_distance_reasons": {
            str(k): int(v) for k, v in active_fx_df["m0_logged_support_reason"].value_counts().items()
        },
    }
    if baseline_reason_df is not None:
        by_h_elig = {}
        for h, g in baseline_reason_df.groupby("hypothesis", sort=True):
            by_h_elig[str(h)] = {
                str(k): int(v) for k, v in g["evidence_availability"].value_counts().items()
            }
        support_elig["clean_tune_baseline_all_hypotheses_availability"] = by_h_elig
    _write_strict_json(out_dir / "support_eligibility.json", support_elig)

    # Static vs dynamic comparison
    if baseline_origin_df is not None:
        b_common_low = int(baseline_origin_df["common_low_supported"].sum())
        b_common_high = int(baseline_origin_df["common_high_supported"].sum())
        b_common_both = int(baseline_origin_df["common_both_supported"].sum())
        b_common_any = int(baseline_origin_df["common_any_supported"].sum())
        b_abst = int(baseline_origin_df["abstention_signal"].sum())
        b_mean_ret = float(baseline_origin_df["retained_count"].mean())
        b_ambig = float(baseline_origin_df["ambiguity"].mean())
        b_h0_excl = int(baseline_origin_df["h0_excluded"].sum())
    else:
        b_common_low = b_common_high = b_common_both = b_common_any = b_abst = b_h0_excl = 0
        b_mean_ret = 8.0
        b_ambig = 1.0

    static_vs_dyn = {
        "note": "Feature-space action support does NOT establish physical safety or constraint feasibility.",
        "A_h0_full_only": {
            "clean_tune_alarms": int(clean_df["m0_alarm"].sum()),
            "retained_hypotheses": 1,
            "ambiguity_rate": 0.0,
        },
        "B_static_all_eight": {
            "common_low": b_common_low,
            "common_high": b_common_high,
            "common_both": b_common_both,
            "common_any": b_common_any,
            "abstention": b_abst,
            "mean_retained_hypotheses": 8.0,
            "ambiguity_rate": 1.0,
        },
        "C_frozen_dynamic_c09": {
            "common_low": b_common_low,
            "common_high": b_common_high,
            "common_both": b_common_both,
            "common_any": b_common_any,
            "abstention": b_abst,
            "mean_retained_hypotheses": b_mean_ret,
            "ambiguity_rate": b_ambig,
            "h0_exclusions": b_h0_excl,
        },
        "D_supplementary_methods": "DIAGNOSTIC_ONLY — no validated exclusion rule; dynamic decision counts intentionally withheld.",
        "E_oracle_correct_omission_offline_only": {
            "note": "Offline upper-bound diagnostic only; assumes unknown runtime fault identity (see BLK-015).",
            "retained_hypotheses": 1,
        },
    }
    _write_strict_json(out_dir / "static_vs_dynamic.json", static_vs_dyn)

    # Generate all 9 reproducible SVG figures
    _log_stage(t0, "Generating 9 scientific SVG figures")
    figs = generate_figures(
        out_dir / "figures",
        oof_bundle=oof_bundle,
        thresh_decomp=thresh_decomp,
        frozen_rules=frozen_rules,
        c09a_rules=c09a_rules,
        clean_df=clean_df,
        fixture_df=fixture_df,
        masking_list=masking_list,
        method_comp=method_comp,
        temporal_list=temporal_list,
        support_elig=support_elig,
        static_vs_dyn=static_vs_dyn,
        baseline_origin_df=baseline_origin_df,
    )

    elapsed = time.perf_counter() - t0
    _write_strict_json(out_dir / "runtime.json", {
        "checkpoint": "C09A",
        "evidence_tier": evidence_tier,
        "synthetic": bool(synthetic),
        "elapsed_s": elapsed,
        "protocol_sha256": proto_sha,
        "c09_config_sha256": c09_sha,
        "bank_manifest_sha256": bank_manifest_sha,
        "provenance": provenance,
        "figures_created": figs,
        "environment": {
            "os": platform.platform(),
            "python": platform.python_version(),
            "numpy": version("numpy"),
            "pandas": version("pandas"),
            "scikit_learn": version("scikit-learn"),
            "scipy": version("scipy"),
            "PyYAML": version("PyYAML"),
            "matplotlib": version("matplotlib"),
        },
    })
    _log_stage(t0, f"Completed C09A run in {out_dir}")
    return {"out_dir": str(out_dir), "evidence_tier": evidence_tier, "elapsed_s": elapsed, "figures": figs}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, default=Path("artifacts/c08_real_01"))
    parser.add_argument("--baseline", type=Path, default=Path("artifacts/c09_review_JW3Jt6/run1"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_C09A_PROTOCOL)
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args(argv)
    run_c09a(
        bank_dir=args.bank,
        baseline_dir=None if args.synthetic else args.baseline,
        out_dir=args.out,
        protocol_path=args.protocol,
        synthetic=args.synthetic,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
