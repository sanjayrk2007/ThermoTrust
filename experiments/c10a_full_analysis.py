"""C10A Phase D — Complete paired hydraulic comparison, SVGs & offline C08/C09/C10 impact.

Strictly read-only with respect to frozen C08 models, C09 rules, and C05 splits.
Never exposes evaluator-only channels (Pchi1..Pchi6, P_chillers_sum) to predictors.
Treats the 6 source windows as 6 experimental units (training-domain diagnostic only).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from experiments.c05_split import checked
from experiments.c08_train import inputs as load_c08_inputs
from models.features import SUBSETS, TARGETS, histories
from models.predictor import CANDIDATE_ACTIONS_K
from models.subsets import config as load_c08_config, load_bank

CHANNELS = (
    "Head_required",
    "VolumeFlowRate_cw",
    "Tcw_returnPipe",
    "Tcw_supply",
    "Tchw_supply",
    "P_chillers_sum",
)


def _stats(d: np.ndarray) -> dict[str, float]:
    ad = np.abs(d)
    return {
        "n": int(len(d)),
        "mae": float(ad.mean()),
        "signed_bias": float(d.mean()),
        "rmse": float(np.sqrt(np.mean(d ** 2))),
        "median_abs": float(np.median(ad)),
        "p95_abs": float(np.quantile(ad, 0.95)),
        "max_abs": float(ad.max()),
    }


def _to_c05_obs_frame(obs_df: pd.DataFrame) -> pd.DataFrame:
    """Select strictly runtime observable columns matching C05 contract (no evaluator cols)."""
    keep = [
        "step_idx", "action_time_s", "obs_time_s", "source_window_id", "schedule_mode",
        "Tchws_set_CHI_commanded", "Tchws_set_CHI_applied",
        "Tchw_supply", "Tcw_supply", "Tcw_returnPipe", "VolumeFlowRate_cw",
        "Twb_outside", "Mchw", "Tchw_r",
    ]
    return obs_df[keep].copy()


def _downstream_impact(run_dir: Path, bank_dir: Path) -> dict[str, Any]:
    """Offline evaluation of frozen C08 8-hypothesis bank on recorded vs dynamic pilot obs."""
    rt = json.loads((run_dir / "runtime.json").read_text(encoding="utf-8"))
    bank = load_bank(bank_dir)

    # Compute train-only C10 normalization scale (matches models/calibration.py:training_scales)
    contract, specs, _ = checked()
    frames, _ = load_c08_inputs(specs, load_c08_config(contract), synthetic=False)
    train_ids = sorted(k for k, v in specs.items() if v["split"] == "train")
    y_train = np.concatenate([frames[k].iloc[3:][list(TARGETS)].to_numpy(float) for k in train_ids])
    c10_scales = y_train.std(axis=0)

    by_wc = {(e["source_window_id"], e["condition_id"]): e for e in rt["episodes"]}
    windows = sorted({e["source_window_id"] for e in rt["episodes"]})
    cond_pairs = (
        ("AB_nominal", "A_recorded_nominal", "B_dynamic_nominal"),
        ("CD_seeded", "C_recorded_seeded", "D_dynamic_seeded"),
    )

    out: dict[str, Any] = {
        "scope": "TRAINING_DOMAIN_OFFLINE_C08_IMPACT_DIAGNOSTIC_ONLY",
        "generalization_claim": False,
        "frozen_bank": str(bank_dir),
        "c10_train_scale_k": dict(zip(TARGETS, map(float, c10_scales))),
        "pairs": {},
    }

    for pname, c_rec, c_dyn in cond_pairs:
        pair_res: dict[str, Any] = {}
        for mode_label, cid in (("recorded", c_rec), ("dynamic", c_dyn)):
            per_h: dict[str, dict[str, list[np.ndarray]]] = {
                h: {t: [] for t in TARGETS} for h in SUBSETS
            }
            persist_errs: dict[str, list[np.ndarray]] = {t: [] for t in TARGETS}
            cand_counts: dict[str, int] = {"total_origins": 0, "logged_cand": 0, "low": 0, "high": 0}
            win_max_z: dict[str, dict[str, float]] = {h: {} for h in SUBSETS}

            for wid in windows:
                ep = by_wc[(wid, cid)]
                obs_raw = pd.read_csv(run_dir / ep["observation_file"])
                obs = _to_c05_obs_frame(obs_raw)
                y_true_df = obs.iloc[3:][list(TARGETS)].reset_index(drop=True)
                y_persist_df = obs.iloc[2:-1][list(TARGETS)].reset_index(drop=True)
                cmd = obs["Tchws_set_CHI_commanded"].iloc[3:].to_numpy(float)
                is_low = np.isclose(cmd, CANDIDATE_ACTIONS_K[0], atol=1e-6)
                is_high = np.isclose(cmd, CANDIDATE_ACTIONS_K[1], atol=1e-6)
                is_cand = is_low | is_high
                cand_counts["total_origins"] += len(cmd)
                cand_counts["logged_cand"] += int(is_cand.sum())
                cand_counts["low"] += int(is_low.sum())
                cand_counts["high"] += int(is_high.sum())

                for t in TARGETS:
                    persist_errs[t].append(y_persist_df[t].to_numpy(float) - y_true_df[t].to_numpy(float))

                for h, omit in SUBSETS.items():
                    x = histories(obs.iloc[:-1], cmd, omit)
                    y_pred = bank[h].predict(x).reset_index(drop=True)
                    err_mat = y_pred[list(TARGETS)].to_numpy(float) - y_true_df[list(TARGETS)].to_numpy(float)
                    for ti, t in enumerate(TARGETS):
                        per_h[h][t].append(err_mat[:, ti])
                    if is_cand.any():
                        z = np.abs(err_mat[is_cand]) / c10_scales
                        win_max_z[h][wid] = float(z.max())

            h_summary: dict[str, Any] = {}
            for h in SUBSETS:
                ts: dict[str, Any] = {}
                for t in TARGETS:
                    e_all = np.concatenate(per_h[h][t])
                    ts[t] = {
                        "mae_k": float(np.abs(e_all).mean()),
                        "rmse_k": float(np.sqrt(np.mean(e_all ** 2))),
                        "bias_k": float(e_all.mean()),
                    }
                z_vals = list(win_max_z[h].values())
                h_summary[h] = {
                    "targets": ts,
                    "c10_cand_window_max_z_median": float(np.median(z_vals)) if z_vals else None,
                    "c10_cand_window_max_z_max": float(np.max(z_vals)) if z_vals else None,
                    "c10_cand_windows_with_logged_cand": len(z_vals),
                }
            p_summary = {
                t: {
                    "mae_k": float(np.abs(np.concatenate(persist_errs[t])).mean()),
                    "rmse_k": float(np.sqrt(np.mean(np.concatenate(persist_errs[t]) ** 2))),
                    "bias_k": float(np.concatenate(persist_errs[t]).mean()),
                }
                for t in TARGETS
            }
            pair_res[mode_label] = {
                "logged_candidate_counts": cand_counts,
                "persistence": p_summary,
                "hypotheses": h_summary,
            }
        out["pairs"][pname] = pair_res
    return out


def _make_figures(run_dir: Path, out_dir: Path) -> list[str]:
    rt = json.loads((run_dir / "runtime.json").read_text(encoding="utf-8"))
    by_wc = {(e["source_window_id"], e["condition_id"]): e for e in rt["episodes"]}
    windows = sorted({e["source_window_id"] for e in rt["episodes"]})
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.25})
    created: list[str] = []

    for pname, c_rec, c_dyn in (("AB_nominal", "A_recorded_nominal", "B_dynamic_nominal"), ("CD_seeded", "C_recorded_seeded", "D_dynamic_seeded")):
        fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.2))
        for ax, ch in zip(axes.flat, CHANNELS):
            vals = []
            labels = []
            for wid in windows:
                if ch == "P_chillers_sum":
                    d = pd.read_csv(run_dir / by_wc[(wid, c_dyn)]["evaluator_file"])[ch].to_numpy(float) - pd.read_csv(run_dir / by_wc[(wid, c_rec)]["evaluator_file"])[ch].to_numpy(float)
                else:
                    d = pd.read_csv(run_dir / by_wc[(wid, c_dyn)]["observation_file"])[ch].to_numpy(float) - pd.read_csv(run_dir / by_wc[(wid, c_rec)]["observation_file"])[ch].to_numpy(float)
                vals.append(float(np.abs(d).mean()))
                labels.append(wid.replace("exp_", ""))
            ax.bar(labels, vals, color="#2c3e50")
            ax.set_title(ch)
            ax.set_ylabel("MAE |dynamic − recorded|")
            ax.tick_params(axis="x", rotation=35)
        fig.suptitle(f"Per-Window Hydraulic Fidelity Divergence ({pname}, n=6 windows)")
        fig.tight_layout()
        p = out_dir / f"mae_by_window_{pname}.svg"
        fig.savefig(p)
        plt.close(fig)
        created.append(p.name)

    # Energy delta figure (AB vs CD)
    fig, ax = plt.subplots(figsize=(8.8, 4.0))
    x = np.arange(len(windows))
    w = 0.36
    dt_h = 300.0 / 3600.0
    for off, (pname, c_rec, c_dyn) in zip((-w / 2, w / 2), (("AB_nominal", "A_recorded_nominal", "B_dynamic_nominal"), ("CD_seeded", "C_recorded_seeded", "D_dynamic_seeded"))):
        diffs = []
        for wid in windows:
            er = pd.read_csv(run_dir / by_wc[(wid, c_rec)]["evaluator_file"])["P_chillers_sum"].sum() * dt_h / 1000.0
            ed = pd.read_csv(run_dir / by_wc[(wid, c_dyn)]["evaluator_file"])["P_chillers_sum"].sum() * dt_h / 1000.0
            diffs.append(float(ed - er))
        ax.bar(x + off, diffs, width=w, label=pname)
    ax.set_xticks(x)
    ax.set_xticklabels([wid.replace("exp_", "") for wid in windows], rotation=25)
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_ylabel("ΔChiller Energy (kWh, dyn − rec)")
    ax.set_title("24-Hour Chiller Electrical Energy Difference (dynamic − recorded)")
    ax.legend()
    fig.tight_layout()
    p = out_dir / "energy_diff_kwh.svg"
    fig.savefig(p)
    plt.close(fig)
    created.append(p.name)
    return created


def run_full_analysis(run_dir: Path, bank_dir: Path, out_dir: Path) -> dict[str, Any]:
    rt = json.loads((run_dir / "runtime.json").read_text(encoding="utf-8"))
    by_wc = {(e["source_window_id"], e["condition_id"]): e for e in rt["episodes"]}
    windows = sorted({e["source_window_id"] for e in rt["episodes"]})
    dt_h = 300.0 / 3600.0

    paired_detail: dict[str, Any] = {}
    for pname, c_rec, c_dyn in (("AB_nominal", "A_recorded_nominal", "B_dynamic_nominal"), ("CD_seeded", "C_recorded_seeded", "D_dynamic_seeded")):
        per_w: dict[str, Any] = {}
        wb_mae: dict[str, list[float]] = {c: [] for c in CHANNELS}
        wb_bias: dict[str, list[float]] = {c: [] for c in CHANNELS}
        wb_rmse: dict[str, list[float]] = {c: [] for c in CHANNELS}
        wb_med: dict[str, list[float]] = {c: [] for c in CHANNELS}
        wb_p95: dict[str, list[float]] = {c: [] for c in CHANNELS}
        wb_max: dict[str, list[float]] = {c: [] for c in CHANNELS}
        energy_diffs = []
        for wid in windows:
            o_rec = pd.read_csv(run_dir / by_wc[(wid, c_rec)]["observation_file"])
            o_dyn = pd.read_csv(run_dir / by_wc[(wid, c_dyn)]["observation_file"])
            e_rec = pd.read_csv(run_dir / by_wc[(wid, c_rec)]["evaluator_file"])
            e_dyn = pd.read_csv(run_dir / by_wc[(wid, c_dyn)]["evaluator_file"])
            ch_res = {}
            for ch in CHANNELS:
                v_r = (e_rec if ch == "P_chillers_sum" else o_rec)[ch].to_numpy(float)
                v_d = (e_dyn if ch == "P_chillers_sum" else o_dyn)[ch].to_numpy(float)
                d = v_d - v_r
                st_all = _stats(d)
                st_rest = _stats(d[1:])
                ch_res[ch] = {"all_288": st_all, "step_0_diff": float(d[0]), "steps_1_to_287": st_rest}
                wb_mae[ch].append(st_all["mae"])
                wb_bias[ch].append(st_all["signed_bias"])
                wb_rmse[ch].append(st_all["rmse"])
                wb_med[ch].append(st_all["median_abs"])
                wb_p95[ch].append(st_all["p95_abs"])
                wb_max[ch].append(st_all["max_abs"])
            er = float(e_rec["P_chillers_sum"].sum() * dt_h / 1000.0)
            ed = float(e_dyn["P_chillers_sum"].sum() * dt_h / 1000.0)
            energy_diffs.append(ed - er)
            per_w[wid] = {"channels": ch_res, "energy_kwh": {"recorded": er, "dynamic": ed, "diff_kwh": ed - er}}
        paired_detail[pname] = {
            "n_windows": len(windows),
            "window_balanced_summary": {
                ch: {
                    "mean_mae": float(np.mean(wb_mae[ch])),
                    "mean_signed_bias": float(np.mean(wb_bias[ch])),
                    "mean_rmse": float(np.mean(wb_rmse[ch])),
                    "mean_median_abs": float(np.mean(wb_med[ch])),
                    "mean_p95_abs": float(np.mean(wb_p95[ch])),
                    "max_window_max_abs": float(np.max(wb_max[ch])),
                }
                for ch in CHANNELS
            },
            "energy_diff_kwh_summary": {
                "mean": float(np.mean(energy_diffs)),
                "min": float(np.min(energy_diffs)),
                "max": float(np.max(energy_diffs)),
                "total_across_6_windows": float(np.sum(energy_diffs)),
            },
            "per_window": per_w,
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    figs = _make_figures(run_dir, out_dir)
    downstream = _downstream_impact(run_dir, bank_dir)

    report = {
        "checkpoint": "C10A_full_scientific_analysis",
        "run_dir": str(run_dir),
        "evidence_tier": rt["evidence_tier"],
        "experimental_units": "6 distinct source windows (NOT individual steps or repeats)",
        "generalization_claim": False,
        "paired_hydraulic_comparison": paired_detail,
        "downstream_c08_c10_impact": downstream,
        "figures_generated": figs,
    }
    (out_dir / "full_analysis.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("artifacts/c10a_pilot_real_01"))
    parser.add_argument("--bank", type=Path, default=Path("artifacts/c08_real_01"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rep = run_full_analysis(args.run, args.bank, args.out)
    print("Wrote", args.out / "full_analysis.json", "| figures:", rep["figures_generated"])


if __name__ == "__main__":
    main()
