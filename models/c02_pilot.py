"""C02 pilot sensor-subset Ridge/ARX forecasting and evaluation utilities.

Strictly consumes clean observation data (observations/*.csv / observe()), never
private evaluator outputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SENSOR_CHANNELS: tuple[str, ...] = (
    "Tchw_supply",
    "Tcw_supply",
    "Tcw_returnPipe",
    "VolumeFlowRate_cw",
    "Twb_outside",
    "Mchw",
    "Tchw_r",
)

PAST_CONTROL_COLS: tuple[str, ...] = (
    "Tchws_set_CHI_applied",
    "Head_required",
)

CANDIDATE_ACTION_COL = "Tchws_set_CHI_applied"
DEFAULT_TARGETS: tuple[str, ...] = ("Tchw_supply", "Tcw_returnPipe", "Tcw_supply")


@dataclass(frozen=True)
class SubsetAuditResult:
    """Summary metrics for one (target, hypothesis) evaluation."""

    target: str
    hypothesis: str
    omitted_channel: str | None
    n_train: int
    n_test: int
    n_features: int
    mae: float
    rmse: float
    max_abs_error: float
    persistence_mae: float
    persistence_rmse: float
    mae_ratio_vs_persistence: float
    weak_flag: bool
    weak_reasons: tuple[str, ...]


def action_bucket(setpoint_k: float) -> str:
    """Map numeric setpoint (K) to pilot action regime label."""
    val = round(float(setpoint_k), 2)
    if abs(val - 285.95) <= 0.01:
        return "285.95K_low"
    if abs(val - 286.05) <= 0.01:
        return "286.05K_mid"
    if abs(val - 286.15) <= 0.01:
        return "286.15K_high"
    return "other"


def build_lagged_features(
    df: pd.DataFrame,
    target: str,
    omitted_channel: str | None = None,
    lags: int = 2,
    channels: Sequence[str] = SENSOR_CHANNELS,
    past_controls: Sequence[str] = PAST_CONTROL_COLS,
    include_candidate_action: bool = True,
    exclude_correlated_head_when_flow_omitted: bool = False,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Build causally aligned ARX features for predicting `target` at step t+1.

    In C01 observation CSVs, row `r` records the applied action during step r and the
    resulting plant outputs at the end of step r (`obs_time_s[r]`). Therefore, to
    predict `target[t+1]` from state at `t`, past observations `0..lags` come from
    `t - l`, past controls come from `t`, and the candidate action for step `t -> t+1`
    comes from `df.loc[t+1, CANDIDATE_ACTION_COL]`.
    """
    if lags < 0:
        raise ValueError(f"lags must be >= 0, got {lags}")
    if len(df) <= lags + 1:
        raise ValueError(f"Episode length {len(df)} too short for lags={lags}")
    if target not in df.columns:
        raise KeyError(f"Target column {target!r} missing from dataframe")

    kept_channels = [c for c in channels if c != omitted_channel]
    effective_controls = list(past_controls)
    if (
        exclude_correlated_head_when_flow_omitted
        and omitted_channel == "VolumeFlowRate_cw"
        and "Head_required" in effective_controls
    ):
        effective_controls.remove("Head_required")

    feature_rows: list[dict[str, float]] = []
    targets: list[float] = []
    persistence_preds: list[float] = []
    action_values: list[float] = []

    for t in range(lags, len(df) - 1):
        row_feat: dict[str, float] = {}
        for lag in range(lags + 1):
            src_idx = t - lag
            for ch in kept_channels:
                row_feat[f"{ch}_lag{lag}"] = float(df.iloc[src_idx][ch])
        for ctrl in effective_controls:
            row_feat[f"{ctrl}_past"] = float(df.iloc[t][ctrl])
        if include_candidate_action:
            row_feat["candidate_Tchws_set_CHI"] = float(
                df.iloc[t + 1][CANDIDATE_ACTION_COL]
            )

        feature_rows.append(row_feat)
        targets.append(float(df.iloc[t + 1][target]))
        persistence_preds.append(float(df.iloc[t][target]))
        action_values.append(float(df.iloc[t + 1][CANDIDATE_ACTION_COL]))

    X = pd.DataFrame(feature_rows)
    if omitted_channel is not None:
        leaked = [col for col in X.columns if col.startswith(f"{omitted_channel}_")]
        if leaked:
            raise AssertionError(f"Omitted channel leaked into features: {leaked}")

    return (
        X,
        np.asarray(targets, dtype=float),
        np.asarray(persistence_preds, dtype=float),
        np.asarray(action_values, dtype=float),
    )


def compute_error_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_persist: np.ndarray,
) -> dict[str, float]:
    """Compute MAE, RMSE, max absolute error, and ratio vs persistence."""
    err = y_true - y_pred
    p_err = y_true - y_persist
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    max_abs = float(np.max(np.abs(err)))
    p_mae = float(np.mean(np.abs(p_err)))
    p_rmse = float(np.sqrt(np.mean(p_err**2)))
    ratio = float(mae / p_mae) if p_mae > 0.0 else float("inf")
    return {
        "mae": mae,
        "rmse": rmse,
        "max_abs_error": max_abs,
        "persistence_mae": p_mae,
        "persistence_rmse": p_rmse,
        "mae_ratio_vs_persistence": ratio,
    }


def evaluate_subset_forecasts(
    train_dfs: Sequence[pd.DataFrame],
    test_dfs: Sequence[pd.DataFrame],
    target: str,
    lags: int = 2,
    ridge_alpha: float = 10.0,
    channels: Sequence[str] = SENSOR_CHANNELS,
    include_candidate_action: bool = True,
    exclude_correlated_head_when_flow_omitted: bool = False,
    weak_ratio_threshold: float = 0.90,
    weak_degradation_vs_full_threshold: float = 0.05,
) -> tuple[list[SubsetAuditResult], list[dict[str, Any]]]:
    """Fit full (H0) and omit-one Ridge/ARX predictors on disjoint train/test episodes."""
    hypotheses: list[str | None] = [None, *channels]
    subset_results: list[SubsetAuditResult] = []
    per_action_rows: list[dict[str, Any]] = []

    full_mae: float | None = None

    for omitted in hypotheses:
        hyp_name = "H0_full" if omitted is None else f"H_omit_{omitted}"

        X_tr_list, y_tr_list = [], []
        for df in train_dfs:
            X_ep, y_ep, _, _ = build_lagged_features(
                df,
                target=target,
                omitted_channel=omitted,
                lags=lags,
                channels=channels,
                include_candidate_action=include_candidate_action,
                exclude_correlated_head_when_flow_omitted=exclude_correlated_head_when_flow_omitted,
            )
            X_tr_list.append(X_ep)
            y_tr_list.append(y_ep)

        X_te_list, y_te_list, y_p_list, act_list = [], [], [], []
        for df in test_dfs:
            X_ep, y_ep, y_p_ep, act_ep = build_lagged_features(
                df,
                target=target,
                omitted_channel=omitted,
                lags=lags,
                channels=channels,
                include_candidate_action=include_candidate_action,
                exclude_correlated_head_when_flow_omitted=exclude_correlated_head_when_flow_omitted,
            )
            X_te_list.append(X_ep)
            y_te_list.append(y_ep)
            y_p_list.append(y_p_ep)
            act_list.append(act_ep)

        X_train = pd.concat(X_tr_list, ignore_index=True)
        y_train = np.concatenate(y_tr_list)
        X_test = pd.concat(X_te_list, ignore_index=True)
        y_test = np.concatenate(y_te_list)
        y_persist = np.concatenate(y_p_list)
        actions = np.concatenate(act_list)

        model = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=ridge_alpha)),
            ]
        )
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        metrics = compute_error_metrics(y_test, y_pred, y_persist)
        if omitted is None:
            full_mae = metrics["mae"]

        weak_reasons: list[str] = []
        if metrics["mae_ratio_vs_persistence"] >= weak_ratio_threshold:
            weak_reasons.append(
                f"mae_ratio_vs_persistence={metrics['mae_ratio_vs_persistence']:.3f}>={weak_ratio_threshold}"
            )
        if full_mae is not None and full_mae > 0.0 and omitted is not None:
            rel_deg = (metrics["mae"] - full_mae) / full_mae
            if rel_deg >= weak_degradation_vs_full_threshold:
                weak_reasons.append(
                    f"mae_degradation_vs_H0={rel_deg:.3f}>={weak_degradation_vs_full_threshold}"
                )

        subset_results.append(
            SubsetAuditResult(
                target=target,
                hypothesis=hyp_name,
                omitted_channel=omitted,
                n_train=int(len(X_train)),
                n_test=int(len(X_test)),
                n_features=int(X_train.shape[1]),
                mae=metrics["mae"],
                rmse=metrics["rmse"],
                max_abs_error=metrics["max_abs_error"],
                persistence_mae=metrics["persistence_mae"],
                persistence_rmse=metrics["persistence_rmse"],
                mae_ratio_vs_persistence=metrics["mae_ratio_vs_persistence"],
                weak_flag=bool(weak_reasons),
                weak_reasons=tuple(weak_reasons),
            )
        )

        buckets = np.array([action_bucket(a) for a in actions])
        for bucket_name in sorted(set(buckets)):
            mask = buckets == bucket_name
            b_metrics = compute_error_metrics(
                y_test[mask], y_pred[mask], y_persist[mask]
            )
            per_action_rows.append(
                {
                    "target": target,
                    "hypothesis": hyp_name,
                    "omitted_channel": omitted or "NONE",
                    "action_regime": bucket_name,
                    "n_samples": int(np.sum(mask)),
                    **b_metrics,
                }
            )

    return subset_results, per_action_rows
