"""Checkpoint C07A — Experimental physics-informed feature extension & dependency registry.

Preserves the frozen C05 feature contract (``models/features.py``) completely
unchanged for M1. This module defines an explicitly versioned ``c07a_v1``
extension with:
1. Full transitive sensor dependency registry for every derived feature and
   candidate-action interaction.
2. Strict pre-imputation computation from valid raw observable values only.
3. Explicit missingness/validity tracking without substituting clean references.
4. Omission filtering across all seven ``H_omit_<sensor>`` subsets so C08 can
   exclude every direct and indirect derivative of an omitted sensor.

Physical constants are uncalibrated standard liquid-water approximations
consistent with C02 (``data/sensors.yaml``), NOT calibrated plant properties.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from models.features import SENSOR_CHANNELS, SUBSETS

SCHEMA_VERSION = "c07a_v1"
CP_WATER_J_PER_KG_K = 4184.0
RHO_WATER_KG_PER_M3 = 997.0
Q_RATIO_MIN_DENOM_MW = 0.05
CANDIDATE_CENTER_K = 286.05
CANDIDATE_ACTION_COL = "candidate_k"


class PhysicsFeatureError(ValueError):
    """Raised on invalid physics feature schema, subset, or dependency configuration."""


@dataclass(frozen=True)
class FeatureSpec:
    """Explicit metadata and dependency specification for one derived feature."""

    name: str
    formula: str
    unit: str
    physical_interpretation: str
    nonlinear: bool
    sensor_deps: tuple[str, ...]
    derived_deps: tuple[str, ...] = ()
    control_deps: tuple[str, ...] = ()
    lags: tuple[int, ...] = (0,)
    validity_rule: str = "all_required_inputs_finite_and_observable_valid"
    missing_behavior: str = "NaN_until_training_only_mean_imputation"


@dataclass(frozen=True)
class InteractionSpec:
    """Explicit specification for one centered candidate-action interaction term."""

    name: str
    context_feature: str
    formula: str
    unit: str
    physical_interpretation: str
    control_deps: tuple[str, ...] = (CANDIDATE_ACTION_COL,)
    missing_behavior: str = "NaN_until_training_only_mean_imputation"


PHYSICS_FEATURES: tuple[FeatureSpec, ...] = (
    # Linear-combination features (change Ridge regularization geometry only)
    FeatureSpec(
        name="phys_dT_chw_k",
        formula="Tchw_r_lag0 - Tchw_supply_lag0",
        unit="K",
        physical_interpretation="Current chilled-water loop temperature rise across cooling load (linear combination).",
        nonlinear=False,
        sensor_deps=("Tchw_r", "Tchw_supply"),
    ),
    FeatureSpec(
        name="phys_dT_cw_k",
        formula="Tcw_returnPipe_lag0 - Tcw_supply_lag0",
        unit="K",
        physical_interpretation="Current condenser-water loop temperature rise across chiller condenser (linear combination).",
        nonlinear=False,
        sensor_deps=("Tcw_returnPipe", "Tcw_supply"),
    ),
    FeatureSpec(
        name="phys_approach_cw_wb_k",
        formula="Tcw_supply_lag0 - Twb_outside_lag0",
        unit="K",
        physical_interpretation="Cooling tower approach temperature above outdoor wet-bulb (linear combination).",
        nonlinear=False,
        sensor_deps=("Tcw_supply", "Twb_outside"),
    ),
    FeatureSpec(
        name="phys_track_err_prev_k",
        formula="Tchw_supply_lag0 - previous_applied_k",
        unit="K",
        physical_interpretation="Chilled-water supply tracking error against previous applied setpoint (linear combination).",
        nonlinear=False,
        sensor_deps=("Tchw_supply",),
        control_deps=("previous_applied_k",),
    ),
    FeatureSpec(
        name="phys_d1_Tcw_ret_k",
        formula="Tcw_returnPipe_lag0 - Tcw_returnPipe_lag1",
        unit="K/step",
        physical_interpretation="One-step (300 s) backward difference of condenser return temperature (linear combination).",
        nonlinear=False,
        sensor_deps=("Tcw_returnPipe",),
        lags=(0, 1),
    ),
    FeatureSpec(
        name="phys_d1_Tcw_sup_k",
        formula="Tcw_supply_lag0 - Tcw_supply_lag1",
        unit="K/step",
        physical_interpretation="One-step (300 s) backward difference of condenser supply temperature (linear combination).",
        nonlinear=False,
        sensor_deps=("Tcw_supply",),
        lags=(0, 1),
    ),
    FeatureSpec(
        name="phys_d1_Tchw_sup_k",
        formula="Tchw_supply_lag0 - Tchw_supply_lag1",
        unit="K/step",
        physical_interpretation="One-step (300 s) backward difference of chilled-water supply temperature (linear combination).",
        nonlinear=False,
        sensor_deps=("Tchw_supply",),
        lags=(0, 1),
    ),
    FeatureSpec(
        name="phys_d1_Twb_k",
        formula="Twb_outside_lag0 - Twb_outside_lag1",
        unit="K/step",
        physical_interpretation="One-step (300 s) backward difference of outdoor wet-bulb temperature (linear combination).",
        nonlinear=False,
        sensor_deps=("Twb_outside",),
        lags=(0, 1),
    ),
    # Genuinely nonlinear thermodynamic proxy features
    FeatureSpec(
        name="phys_Q_chw_mw",
        formula="Mchw_lag0 * 4184 * phys_dT_chw_k / 1e6",
        unit="MW",
        physical_interpretation="Estimated chilled-water cooling load proxy using uncalibrated liquid-water cp.",
        nonlinear=True,
        sensor_deps=("Mchw",),
        derived_deps=("phys_dT_chw_k",),
    ),
    FeatureSpec(
        name="phys_Q_cw_mw",
        formula="997 * VolumeFlowRate_cw_lag0 * 4184 * phys_dT_cw_k / 1e6",
        unit="MW",
        physical_interpretation="Estimated condenser-water heat rejection proxy using uncalibrated liquid-water rho and cp.",
        nonlinear=True,
        sensor_deps=("VolumeFlowRate_cw",),
        derived_deps=("phys_dT_cw_k",),
    ),
    FeatureSpec(
        name="phys_d1_Q_chw_mw",
        formula="Q_chw(lag0) - Q_chw(lag1)",
        unit="MW/step",
        physical_interpretation="One-step (300 s) change in estimated chilled-water cooling load proxy.",
        nonlinear=True,
        sensor_deps=("Mchw", "Tchw_r", "Tchw_supply"),
        lags=(0, 1),
    ),
    FeatureSpec(
        name="phys_d1_Q_cw_mw",
        formula="Q_cw(lag0) - Q_cw(lag1)",
        unit="MW/step",
        physical_interpretation="One-step (300 s) change in estimated condenser-water heat rejection proxy.",
        nonlinear=True,
        sensor_deps=("VolumeFlowRate_cw", "Tcw_returnPipe", "Tcw_supply"),
        lags=(0, 1),
    ),
    FeatureSpec(
        name="phys_Q_diff_mw",
        formula="phys_Q_cw_mw - phys_Q_chw_mw",
        unit="MW",
        physical_interpretation=(
            "Condenser-minus-chilled thermal proxy difference; NOT independently measured chiller electrical power "
            "(confounds compressor power, transient storage, and uncalibrated fluid properties)."
        ),
        nonlinear=True,
        sensor_deps=(),
        derived_deps=("phys_Q_cw_mw", "phys_Q_chw_mw"),
    ),
    FeatureSpec(
        name="phys_Q_ratio",
        formula="phys_Q_cw_mw / phys_Q_chw_mw (when phys_Q_chw_mw > 0.05 MW else NaN)",
        unit="dimensionless",
        physical_interpretation=(
            "Heat-rejection-to-cooling-load proxy ratio (guarded against small denominators); "
            "NOT assumed constant COP."
        ),
        nonlinear=True,
        sensor_deps=(),
        derived_deps=("phys_Q_cw_mw", "phys_Q_chw_mw"),
        validity_rule=f"required_inputs_valid_and_phys_Q_chw_mw_gt_{Q_RATIO_MIN_DENOM_MW}_MW",
    ),
)

INTERACTION_FEATURES: tuple[InteractionSpec, ...] = (
    InteractionSpec(
        name="int_u_x_Mchw_z",
        context_feature="Mchw_lag0",
        formula="(candidate_k - 286.05) * z_train(Mchw_lag0)",
        unit="K",
        physical_interpretation="Context-dependent candidate action sensitivity scaled by chilled-water mass flow.",
    ),
    InteractionSpec(
        name="int_u_x_Q_chw_z",
        context_feature="phys_Q_chw_mw",
        formula="(candidate_k - 286.05) * z_train(phys_Q_chw_mw)",
        unit="K",
        physical_interpretation="Context-dependent candidate action sensitivity scaled by estimated cooling load proxy.",
    ),
    InteractionSpec(
        name="int_u_x_dT_cw_z",
        context_feature="phys_dT_cw_k",
        formula="(candidate_k - 286.05) * z_train(phys_dT_cw_k)",
        unit="K",
        physical_interpretation="Context-dependent candidate action sensitivity scaled by condenser temperature differential.",
    ),
    InteractionSpec(
        name="int_u_x_Tchw_sup_z",
        context_feature="Tchw_supply_lag0",
        formula="(candidate_k - 286.05) * z_train(Tchw_supply_lag0)",
        unit="K",
        physical_interpretation="Context-dependent candidate action sensitivity scaled by current chilled-water supply temp.",
    ),
)

PHYSICS_SPEC_BY_NAME: dict[str, FeatureSpec] = {s.name: s for s in PHYSICS_FEATURES}
INTERACTION_SPEC_BY_NAME: dict[str, InteractionSpec] = {s.name: s for s in INTERACTION_FEATURES}


def _sensor_deps_of_base_column(col: str) -> frozenset[str]:
    for sensor in SENSOR_CHANNELS:
        if col.startswith(f"{sensor}_lag"):
            return frozenset((sensor,))
    return frozenset()


def resolve_transitive_sensor_deps(feature_name: str) -> frozenset[str]:
    """Resolve direct and transitive source sensor dependencies for any feature."""
    if feature_name in INTERACTION_SPEC_BY_NAME:
        spec = INTERACTION_SPEC_BY_NAME[feature_name]
        return resolve_transitive_sensor_deps(spec.context_feature)
    if feature_name in PHYSICS_SPEC_BY_NAME:
        spec = PHYSICS_SPEC_BY_NAME[feature_name]
        deps: set[str] = set(spec.sensor_deps)
        for d in spec.derived_deps:
            deps.update(resolve_transitive_sensor_deps(d))
        return frozenset(deps)
    base_deps = _sensor_deps_of_base_column(feature_name)
    if base_deps:
        return base_deps
    if feature_name in ("previous_applied_k", CANDIDATE_ACTION_COL):
        return frozenset()
    raise PhysicsFeatureError(f"Unknown feature name in dependency registry: {feature_name!r}")


def resolve_transitive_control_deps(feature_name: str) -> frozenset[str]:
    """Resolve direct and transitive control dependencies for any feature."""
    if feature_name in INTERACTION_SPEC_BY_NAME:
        spec = INTERACTION_SPEC_BY_NAME[feature_name]
        return frozenset(spec.control_deps) | resolve_transitive_control_deps(spec.context_feature)
    if feature_name in PHYSICS_SPEC_BY_NAME:
        spec = PHYSICS_SPEC_BY_NAME[feature_name]
        deps: set[str] = set(spec.control_deps)
        for d in spec.derived_deps:
            deps.update(resolve_transitive_control_deps(d))
        return frozenset(deps)
    if feature_name in ("previous_applied_k", CANDIDATE_ACTION_COL):
        return frozenset((feature_name,))
    return frozenset()


def permitted_physics_features(subset: str) -> tuple[FeatureSpec, ...]:
    """Return physics features permitted under a C05 subset key (H0_full or H_omit_*)."""
    if subset not in SUBSETS:
        raise PhysicsFeatureError(f"Unknown C05 subset: {subset!r}")
    omit = SUBSETS[subset]
    if omit is None:
        return PHYSICS_FEATURES
    return tuple(s for s in PHYSICS_FEATURES if omit not in resolve_transitive_sensor_deps(s.name))


def permitted_interaction_features(subset: str) -> tuple[InteractionSpec, ...]:
    """Return candidate-action interactions permitted under a C05 subset key."""
    if subset not in SUBSETS:
        raise PhysicsFeatureError(f"Unknown C05 subset: {subset!r}")
    omit = SUBSETS[subset]
    if omit is None:
        return INTERACTION_FEATURES
    return tuple(s for s in INTERACTION_FEATURES if omit not in resolve_transitive_sensor_deps(s.name))


def build_dependency_registry() -> dict[str, Any]:
    """Export complete machine-readable dependency registry for auditing and C08 handoff."""
    entries: list[dict[str, Any]] = []
    for spec in PHYSICS_FEATURES:
        t_sensors = sorted(resolve_transitive_sensor_deps(spec.name))
        t_controls = sorted(resolve_transitive_control_deps(spec.name))
        allowed_subsets = [
            sub for sub, omit in SUBSETS.items() if omit is None or omit not in t_sensors
        ]
        entries.append(
            {
                "name": spec.name,
                "family": "physics_derived",
                "formula": spec.formula,
                "unit": spec.unit,
                "nonlinear": spec.nonlinear,
                "physical_interpretation": spec.physical_interpretation,
                "direct_sensor_deps": list(spec.sensor_deps),
                "direct_derived_deps": list(spec.derived_deps),
                "transitive_sensor_deps": t_sensors,
                "control_deps": t_controls,
                "lags": list(spec.lags),
                "validity_rule": spec.validity_rule,
                "missing_behavior": spec.missing_behavior,
                "permitted_subsets": allowed_subsets,
            }
        )
    for ispec in INTERACTION_FEATURES:
        t_sensors = sorted(resolve_transitive_sensor_deps(ispec.name))
        t_controls = sorted(resolve_transitive_control_deps(ispec.name))
        allowed_subsets = [
            sub for sub, omit in SUBSETS.items() if omit is None or omit not in t_sensors
        ]
        entries.append(
            {
                "name": ispec.name,
                "family": "candidate_action_interaction",
                "formula": ispec.formula,
                "unit": ispec.unit,
                "nonlinear": True,
                "physical_interpretation": ispec.physical_interpretation,
                "context_feature": ispec.context_feature,
                "transitive_sensor_deps": t_sensors,
                "control_deps": t_controls,
                "missing_behavior": ispec.missing_behavior,
                "permitted_subsets": allowed_subsets,
            }
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "physical_constants_uncalibrated": {
            "cp_water_j_per_kg_k": CP_WATER_J_PER_KG_K,
            "rho_water_kg_per_m3": RHO_WATER_KG_PER_M3,
            "q_ratio_min_denom_mw": Q_RATIO_MIN_DENOM_MW,
            "candidate_center_k": CANDIDATE_CENTER_K,
        },
        "n_physics_features": len(PHYSICS_FEATURES),
        "n_interaction_features": len(INTERACTION_FEATURES),
        "entries": entries,
    }


def _valid_raw_series(x_base: pd.DataFrame, col: str) -> np.ndarray:
    """Return raw numeric float array with non-finite or observably invalid values forced to NaN."""
    if col not in x_base.columns:
        return np.full(len(x_base), np.nan, dtype=float)
    vals = pd.to_numeric(x_base[col], errors="coerce").to_numpy(dtype=float)
    valid_col = f"{col}_valid"
    if valid_col in x_base.columns:
        ok = x_base[valid_col].to_numpy(dtype=bool) & np.isfinite(vals)
        return np.where(ok, vals, np.nan)
    return np.where(np.isfinite(vals), vals, np.nan)


def compute_physics_features(
    x_base: pd.DataFrame,
    *,
    subset: str = "H0_full",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute permitted physics-informed features strictly BEFORE numerical imputation.

    Returns ``(physics_df, validity_df)`` indexed identically to ``x_base``.
    """
    permitted = permitted_physics_features(subset)
    permitted_names = {s.name for s in permitted}
    if not permitted:
        empty = pd.DataFrame(index=x_base.index.copy())
        return empty, empty.copy()

    # Pre-read raw valid arrays only for sensors not omitted in subset.
    omit = SUBSETS[subset]
    def _get(col: str) -> np.ndarray:
        if omit is not None and col.startswith(f"{omit}_lag"):
            return np.full(len(x_base), np.nan, dtype=float)
        return _valid_raw_series(x_base, col)

    t_chw_s0 = _get("Tchw_supply_lag0")
    t_chw_s1 = _get("Tchw_supply_lag1")
    t_chw_r0 = _get("Tchw_r_lag0")
    t_chw_r1 = _get("Tchw_r_lag1")
    m_chw0 = _get("Mchw_lag0")
    m_chw1 = _get("Mchw_lag1")

    t_cw_s0 = _get("Tcw_supply_lag0")
    t_cw_s1 = _get("Tcw_supply_lag1")
    t_cw_r0 = _get("Tcw_returnPipe_lag0")
    t_cw_r1 = _get("Tcw_returnPipe_lag1")
    v_cw0 = _get("VolumeFlowRate_cw_lag0")
    v_cw1 = _get("VolumeFlowRate_cw_lag1")

    twb0 = _get("Twb_outside_lag0")
    twb1 = _get("Twb_outside_lag1")
    prev_k = pd.to_numeric(x_base["previous_applied_k"], errors="coerce").to_numpy(dtype=float)

    dT_chw0 = t_chw_r0 - t_chw_s0
    dT_chw1 = t_chw_r1 - t_chw_s1
    dT_cw0 = t_cw_r0 - t_cw_s0
    dT_cw1 = t_cw_r1 - t_cw_s1

    Q_chw0 = m_chw0 * CP_WATER_J_PER_KG_K * dT_chw0 / 1e6
    Q_chw1 = m_chw1 * CP_WATER_J_PER_KG_K * dT_chw1 / 1e6
    Q_cw0 = RHO_WATER_KG_PER_M3 * v_cw0 * CP_WATER_J_PER_KG_K * dT_cw0 / 1e6
    Q_cw1 = RHO_WATER_KG_PER_M3 * v_cw1 * CP_WATER_J_PER_KG_K * dT_cw1 / 1e6

    with np.errstate(divide="ignore", invalid="ignore"):
        q_ratio = np.where(
            np.isfinite(Q_cw0) & np.isfinite(Q_chw0) & (Q_chw0 > Q_RATIO_MIN_DENOM_MW),
            Q_cw0 / Q_chw0,
            np.nan,
        )

    computed: dict[str, np.ndarray] = {
        "phys_dT_chw_k": dT_chw0,
        "phys_dT_cw_k": dT_cw0,
        "phys_approach_cw_wb_k": t_cw_s0 - twb0,
        "phys_track_err_prev_k": t_chw_s0 - prev_k,
        "phys_d1_Tcw_ret_k": t_cw_r0 - t_cw_r1,
        "phys_d1_Tcw_sup_k": t_cw_s0 - t_cw_s1,
        "phys_d1_Tchw_sup_k": t_chw_s0 - t_chw_s1,
        "phys_d1_Twb_k": twb0 - twb1,
        "phys_Q_chw_mw": Q_chw0,
        "phys_Q_cw_mw": Q_cw0,
        "phys_d1_Q_chw_mw": Q_chw0 - Q_chw1,
        "phys_d1_Q_cw_mw": Q_cw0 - Q_cw1,
        "phys_Q_diff_mw": Q_cw0 - Q_chw0,
        "phys_Q_ratio": q_ratio,
    }

    phys_cols: dict[str, np.ndarray] = {}
    valid_cols: dict[str, np.ndarray] = {}
    for spec in permitted:
        if spec.name in permitted_names:
            arr = computed[spec.name]
            arr = np.where(np.isfinite(arr), arr, np.nan)
            phys_cols[spec.name] = arr
            valid_cols[spec.name] = np.isfinite(arr)

    idx = x_base.index.copy()
    return pd.DataFrame(phys_cols, index=idx), pd.DataFrame(valid_cols, index=idx)


def compute_interaction_features(
    combined_df: pd.DataFrame,
    context_center: Mapping[str, float],
    context_scale: Mapping[str, float],
    *,
    subset: str = "H0_full",
    candidate_center_k: float = CANDIDATE_CENTER_K,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute centered candidate-action interaction terms using training-only context scaling."""
    permitted = permitted_interaction_features(subset)
    if not permitted:
        empty = pd.DataFrame(index=combined_df.index.copy())
        return empty, empty.copy()

    u_raw = pd.to_numeric(combined_df[CANDIDATE_ACTION_COL], errors="coerce").to_numpy(dtype=float)
    u_centered = u_raw - float(candidate_center_k)

    int_cols: dict[str, np.ndarray] = {}
    valid_cols: dict[str, np.ndarray] = {}
    for ispec in permitted:
        ctx_name = ispec.context_feature
        if ctx_name not in combined_df.columns:
            raise PhysicsFeatureError(f"Required interaction context column {ctx_name!r} missing.")
        if ctx_name not in context_center or ctx_name not in context_scale:
            raise PhysicsFeatureError(f"Missing training-only scaling stats for context {ctx_name!r}.")
        ctx_vals = _valid_raw_series(combined_df, ctx_name)
        mu = float(context_center[ctx_name])
        sd = float(context_scale[ctx_name])
        if sd <= 0.0:
            raise PhysicsFeatureError(f"Invalid context scale {sd} for {ctx_name!r}")
        z_ctx = (ctx_vals - mu) / sd
        val = u_centered * z_ctx
        val = np.where(np.isfinite(val), val, np.nan)
        int_cols[ispec.name] = val
        valid_cols[ispec.name] = np.isfinite(val)

    idx = combined_df.index.copy()
    return pd.DataFrame(int_cols, index=idx), pd.DataFrame(valid_cols, index=idx)
