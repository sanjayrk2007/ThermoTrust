"""Checkpoint C12 — Synthetic forecast-to-decision contract runner CLI.

Wires frozen C08 predictors, C09 causal monitor + 8-hypothesis decisions,
C10 grouped conformal intervals (40-window synthetic contract bank vs 9-window
blocked comparator), and C11 unanimous action screening cleanly without ever
opening calibration/fresh_reserved/excluded CSVs or claiming empirical safety.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time
from typing import Any

import matplotlib as mpl
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
import yaml

from experiments.c05_split import checked, digest
from experiments.c08_train import inputs as load_c08_inputs
from models.hypotheses import HYPOTHESES
from models.monitor import TrainDerivedRules, derive_training_rules, load_c09_config
from models.subsets import CONFIG as C08_CONFIG_PATH, config as load_c08_config, episodes as build_c08_episodes, fit_member, save_member
from models.report import (
    GOVERNANCE_STATUS,
    TIER,
    build_gate_input_examples,
    build_model_freeze_manifest,
    build_synthetic_conformal_banks,
    canonical_sha256,
    evaluate_forecast_to_decision_contract,
    json_safe,
    load_frozen_c08_bank,
    verify_model_freeze_manifest,
)
from recovery.gate import load_cost

REQUIRED_DETERMINISTIC_FILES: tuple[str, ...] = (
    "model_freeze_manifest.json",
    "gate_input_examples.json",
    "c12_audit_report.json",
    "clean_tune_decisions.csv",
    "fixture_decisions.csv",
    "per_window_contract_metrics.csv",
    "per_hypothesis_coverage.csv",
    "figures/contract_outcomes.svg",
    "figures/factual_coverage_widths.svg",
)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(json_safe(payload), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _copy_frozen_references(bank_dir: Path, rules_manifest_path: Path, dest_dir: Path) -> tuple[Path, Path]:
    """Copy deterministic C08 bank and C09 rules artifacts (excluding runtime timings)."""
    bank_dest = dest_dir / "c08_bank"
    bank_dest.mkdir(parents=True, exist_ok=True)
    shutil.copy2(bank_dir / "model_bank_manifest.json", bank_dest / "model_bank_manifest.json")
    for h in HYPOTHESES:
        src_h = bank_dir / h
        dst_h = bank_dest / h
        dst_h.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_h / "metadata.json", dst_h / "metadata.json")
        shutil.copy2(src_h / "arrays.npz", dst_h / "arrays.npz")

    rules_dest = dest_dir / "c09_rules_manifest.json"
    shutil.copy2(rules_manifest_path, rules_dest)
    return bank_dest, rules_dest


def _render_figures(summary: dict[str, Any], out_dir: Path) -> None:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tag = f"SYNTHETIC ONLY · C12 Contract Audit ({TIER})"

    tune_cs = summary["clean_tune"]["counterfactual_gate_screening"]
    fx_cs = summary["fixtures_aggregate"]["counterfactual_gate_screening"]

    # 1. Counterfactual gate decision & abstention breakdown
    categories = [
        "Recommend\n(285.95/286.15 K)",
        "Abstain\n(Null selection)",
        "Missing Evidence\n(Incomplete)",
        "Blocked Bank\n(9-win Abstain)",
    ]
    tune_vals = [
        100.0 * tune_cs["recommend"] / max(1, summary["clean_tune"]["total_origins"]),
        100.0 * tune_cs["abstain_null_selections"] / max(1, summary["clean_tune"]["total_origins"]),
        100.0 * tune_cs["missing_evidence_origins"] / max(1, summary["clean_tune"]["total_origins"]),
        100.0 * tune_cs["blocked_bank_abstain"] / max(1, summary["clean_tune"]["total_origins"]),
    ]
    fx_vals = [
        100.0 * fx_cs["recommend"] / max(1, summary["fixtures_aggregate"]["total_origins"]),
        100.0 * fx_cs["abstain_null_selections"] / max(1, summary["fixtures_aggregate"]["total_origins"]),
        100.0 * fx_cs["missing_evidence_origins"] / max(1, summary["fixtures_aggregate"]["total_origins"]),
        100.0 * fx_cs["blocked_bank_abstain"] / max(1, summary["fixtures_aggregate"]["total_origins"]),
    ]

    with mpl.rc_context({"svg.hashsalt": "C12", "svg.fonttype": "none", "font.size": 10}):
        fig = Figure(figsize=(8.2, 4.4), layout="constrained")
        ax = fig.subplots()
        x = np.arange(len(categories))
        w = 0.35
        ax.bar(x - w / 2, tune_vals, width=w, label=f"Clean Tune (n={summary['clean_tune']['total_origins']})")
        ax.bar(x + w / 2, fx_vals, width=w, label=f"C06 Fixtures (n={summary['fixtures_aggregate']['total_origins']})")
        ax.set_xticks(x, categories)
        ax.set_ylim(0, 112)
        ax.set_ylabel("Origins (%)")
        ax.set_title(f"Forecast-to-Decision Screening Outcomes\n{tag}", loc="left")
        ax.legend()
        fig.savefig(fig_dir / "contract_outcomes.svg", metadata={"Date": None}, bbox_inches="tight")

    # 2. Per-hypothesis factual logged-action coverage and Tcw_returnPipe width
    fact_tune = summary["clean_tune"]["factual_logged_action_evaluation"]["per_hypothesis"]
    fact_fx = summary["fixtures_aggregate"]["factual_logged_action_evaluation"]["per_hypothesis"]
    labels = [h.replace("H_omit_", "omit ") for h in HYPOTHESES]
    cov_tune = [100.0 * (fact_tune[h]["factual_coverage_rate"] or 0.0) for h in HYPOTHESES]
    cov_fx = [100.0 * (fact_fx[h]["factual_coverage_rate"] or 0.0) for h in HYPOTHESES]
    w_tune = [(fact_tune[h]["mean_width_k"] or [0.0])[0] for h in HYPOTHESES]

    with mpl.rc_context({"svg.hashsalt": "C12", "svg.fonttype": "none", "font.size": 9}):
        fig = Figure(figsize=(9.0, 4.6), layout="constrained")
        ax1, ax2 = fig.subplots(1, 2)
        y = np.arange(len(labels))
        h_bar = 0.36
        ax1.barh(y - h_bar / 2, cov_tune, height=h_bar, label="Clean Tune")
        ax1.barh(y + h_bar / 2, cov_fx, height=h_bar, label="C06 Fixtures")
        ax1.set_yticks(y, labels)
        ax1.set_xlim(0, 108)
        ax1.set_xlabel("Factual Matched Coverage (%)")
        ax1.set_title(f"Factual Logged Coverage\n{tag}", loc="left")
        ax1.legend(loc="lower right")

        ax2.barh(y, w_tune, height=0.55)
        ax2.set_yticks(y, [])
        ax2.set_xlabel("Mean Condenser-Return Interval Width (K)")
        ax2.set_title("Synthetic 40-Window Interval Width", loc="left")
        fig.savefig(fig_dir / "factual_coverage_widths.svg", metadata={"Date": None}, bbox_inches="tight")


def _build_synthetic_c08_bank_in_dir(
    dest_dir: Path,
    *,
    frames: dict[str, pd.DataFrame],
    specs: dict[str, dict[str, Any]],
    contract: dict[str, Any],
) -> Path:
    """Fit and serialize the frozen 8-member C08 bank cleanly without redundant plot rendering."""
    c08_cfg = load_c08_config(contract)
    dest_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "configuration": c08_cfg,
        "config_sha256": digest(C08_CONFIG_PATH),
        "provenance": {"execution_mode": "SYNTHETIC_ONLY"},
        "predecessor_check": "SYNTHETIC_ONLY",
        "models": {},
    }
    for h in HYPOTHESES:
        train_eps = build_c08_episodes(frames, specs, h, "train")
        model = fit_member(h, train_eps, specs, c08_cfg)
        manifest["models"][h] = save_member(dest_dir, model)
    _write_json(dest_dir / "model_bank_manifest.json", manifest)
    return dest_dir


def _build_c09_rules_manifest(
    dest_path: Path,
    *,
    train_frames: dict[str, pd.DataFrame],
    specs: dict[str, dict[str, Any]],
    c09_cfg: dict[str, Any],
    c09_cfg_sha: str,
    bank_dir: Path,
) -> Path:
    """Derive frozen 5-fold grouped OOF C09 rules cleanly without re-running full C09 plots."""
    rules = derive_training_rules(train_frames, specs, c09_cfg, c09_cfg_sha)
    bank_manifest = json.loads((bank_dir / "model_bank_manifest.json").read_text(encoding="utf-8"))
    payload = {
        "checkpoint": "C09",
        "evidence_tier": TIER,
        "config_sha256": c09_cfg_sha,
        "rules_sha256": rules.rules_sha256,
        "bank_manifest_sha256": digest(bank_dir / "model_bank_manifest.json"),
        "c08_bank_config_sha256": bank_manifest["config_sha256"],
        "rules": rules.to_dict(),
    }
    _write_json(dest_path, payload)
    return dest_path


def run_c12(
    *,
    out_dir: Path,
    synthetic: bool = False,
    seed: int = 42,
    bank_dir: Path | None = None,
    c09_dir: Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Execute synthetic C12 forecast-to-decision contract validation cleanly."""
    t0 = time.perf_counter()
    if not synthetic:
        raise FileNotFoundError(
            "BLOCKED_BY_GOVERNANCE: Gate A BLOCKED, C10 empirical calibration BLOCKED "
            "(9/40 clean, 0/40 degraded), upstream permission UNCONFIRMED. Pass --synthetic "
            "for authorized SYNTHETIC_ONLY contract validation."
        )
    if out_dir.exists() and not overwrite:
        raise FileExistsError(f"Output directory {out_dir} exists; choose a fresh path or --overwrite.")
    if out_dir.exists() and overwrite:
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)

    contract, specs, _ = checked()
    c08_cfg = yaml.safe_load(Path("configs/c08.yaml").read_text(encoding="utf-8"))
    c09_cfg, c09_cfg_sha = load_c09_config(Path("configs/c09.yaml"), contract=contract)
    frames, _ = load_c08_inputs(specs, c08_cfg, synthetic=True)
    train_frames = {k: frames[k] for k, v in specs.items() if v["split"] == "train"}

    with TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        if bank_dir is None:
            resolved_bank_dir = _build_synthetic_c08_bank_in_dir(
                tmp_path / "c08_bank", frames=frames, specs=specs, contract=contract
            )
        else:
            resolved_bank_dir = bank_dir

        if c09_dir is None:
            resolved_rules_path = _build_c09_rules_manifest(
                tmp_path / "rules_manifest.json",
                train_frames=train_frames,
                specs=specs,
                c09_cfg=c09_cfg,
                c09_cfg_sha=c09_cfg_sha,
                bank_dir=resolved_bank_dir,
            )
        else:
            resolved_rules_path = c09_dir / "rules_manifest.json"

        copied_bank_dir, copied_rules_path = _copy_frozen_references(
            resolved_bank_dir,
            resolved_rules_path,
            out_dir / "frozen_refs",
        )

    c08_bank, _ = load_frozen_c08_bank(copied_bank_dir)
    rules_payload = json.loads(copied_rules_path.read_text(encoding="utf-8"))
    rules = TrainDerivedRules(**rules_payload["rules"])
    cost = load_cost()

    synth_bank, blocked_bank, _ = build_synthetic_conformal_banks(
        train_frames=train_frames,
        specs=specs,
        c08_bank=c08_bank,
        c05_contract=contract,
        seed=seed,
    )
    freeze_manifest = build_model_freeze_manifest(
        bank_dir=copied_bank_dir,
        rules_manifest_path=copied_rules_path,
        synth_bank=synth_bank,
        blocked_bank=blocked_bank,
        c05_contract=contract,
        seed=seed,
    )
    verify_model_freeze_manifest(
        freeze_manifest,
        check_tracked_files=True,
        bank_dir=copied_bank_dir,
        rules_manifest_path=copied_rules_path,
    )
    gate_examples = build_gate_input_examples(synth_bank, blocked_bank)
    contract_eval = evaluate_forecast_to_decision_contract(
        frames=frames,
        specs=specs,
        c05_contract=contract,
        c08_bank=c08_bank,
        rules=rules,
        c09_cfg=c09_cfg,
        synth_bank=synth_bank,
        blocked_bank=blocked_bank,
        cost=cost,
    )

    tune_df: pd.DataFrame = contract_eval["tune_origin_df"]
    fx_df: pd.DataFrame = contract_eval["fixture_origin_df"]
    per_hyp_df = pd.concat(
        [contract_eval["tune_hyp_df"], contract_eval["fixture_hyp_df"]], ignore_index=True
    )

    tune_win_df = pd.DataFrame(contract_eval["summary"]["clean_tune"]["per_window"])
    tune_win_df.insert(0, "slice", "clean_tune")
    fx_win_df = pd.DataFrame(contract_eval["summary"]["fixtures_aggregate"]["per_window"])
    fx_win_df.insert(0, "slice", "c06_fixtures_aggregate")
    per_win_df = pd.concat([tune_win_df, fx_win_df], ignore_index=True)

    tune_df.to_csv(out_dir / "clean_tune_decisions.csv", index=False)
    fx_df.to_csv(out_dir / "fixture_decisions.csv", index=False)
    per_win_df.to_csv(out_dir / "per_window_contract_metrics.csv", index=False)
    per_hyp_df.to_csv(out_dir / "per_hypothesis_coverage.csv", index=False)

    audit_report = dict(contract_eval["summary"])
    audit_report["seed"] = int(seed)
    audit_report["freeze_manifest_sha256"] = freeze_manifest["freeze_manifest_sha256"]
    audit_report["gate_examples_sha256"] = canonical_sha256(gate_examples)

    _write_json(out_dir / "model_freeze_manifest.json", freeze_manifest)
    _write_json(out_dir / "gate_input_examples.json", gate_examples)
    _write_json(out_dir / "c12_audit_report.json", audit_report)
    _render_figures(audit_report, out_dir)

    _write_json(
        out_dir / "runtime.json",
        {
            "elapsed_s": round(time.perf_counter() - t0, 6),
            "synthetic": True,
            "seed": int(seed),
            "governance": dict(GOVERNANCE_STATUS),
        },
    )
    return audit_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bank", type=Path, default=None)
    parser.add_argument("--c09", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    summary = run_c12(
        out_dir=args.out,
        synthetic=args.synthetic,
        seed=args.seed,
        bank_dir=args.bank,
        c09_dir=args.c09,
        overwrite=args.overwrite,
    )
    print(
        args.out,
        summary["evidence_tier"],
        "tune_recommend=",
        summary["clean_tune"]["counterfactual_gate_screening"]["recommend"],
        "tune_abstain=",
        summary["clean_tune"]["counterfactual_gate_screening"]["abstain_null_selections"],
        "fx_recommend=",
        summary["fixtures_aggregate"]["counterfactual_gate_screening"]["recommend"],
    )


if __name__ == "__main__":
    main()
