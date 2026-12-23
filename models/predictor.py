"""Checkpoint C07 — Reusable action-conditioned Ridge/ARX predictor interface.

Establishes the full-channel (``H0_full``) regularized linear predictor on the
frozen C05 feature contract (``models/features.py``) with strict training-only
preprocessing and causal 300 s alignment. The interface also accepts any valid
C05 omit-one subset key (``H_omit_*``) so C08 can extend it into a predictor
bank without rewriting the model layer.

Conventions:
- Forecast horizon: 300.0 s (one communication interval).
- ``residual_k = observed_clean_target - prediction``
- ``error_k = prediction - observed_clean_target`` (matches C06 diagnostics).
- All target temperatures are in Kelvin (K).
- Candidate action encoding: ``candidate_k`` in Kelvin (K), e.g., 285.95 / 286.15 K.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from experiments.generate import CANDIDATE_SETPOINTS_K
from models.features import (
    COMMAND,
    SENSOR_CHANNELS,
    SUBSETS,
    TARGETS,
    Episode,
    Preprocessor,
    histories,
    validate_clock,
)
from plant.adapter import COMMUNICATION_INTERVAL_S

HYPOTHESIS_FULL = "H0_full"
MODEL_FAMILY = "ridge_arx_linear"
ARTIFACT_FORMAT_VERSION = "1.0"
HORIZON_SECONDS = float(COMMUNICATION_INTERVAL_S)  # 300.0 s
CANDIDATE_ACTION_COL = "candidate_k"
CANDIDATE_ACTIONS_K: tuple[float, ...] = tuple(float(x) for x in CANDIDATE_SETPOINTS_K)

RESIDUAL_CONVENTION = "observed_clean_minus_predicted"
SIGNED_ERROR_CONVENTION = "predicted_minus_observed_clean"

ALLOWED_FIT_SPLITS: tuple[str, ...] = ("train",)
ALLOWED_EVAL_SPLITS: tuple[str, ...] = ("train", "tune")

FEATURE_UNITS: dict[str, str] = {
    "Tchw_supply": "K",
    "Tcw_supply": "K",
    "Tcw_returnPipe": "K",
    "VolumeFlowRate_cw": "m3/s",
    "Twb_outside": "K",
    "Mchw": "kg/s",
    "Tchw_r": "K",
    "previous_applied_k": "K",
    "candidate_k": "K",
}
TARGET_UNITS: dict[str, str] = {t: "K" for t in TARGETS}


class PredictorError(ValueError):
    """Raised when predictor configuration, schema, split, or artifact integrity fails."""


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _action_bucket(candidate_k: float, atol: float = 1e-6) -> str:
    for cand in CANDIDATE_ACTIONS_K:
        if math.isclose(candidate_k, cand, rel_tol=0.0, abs_tol=atol):
            return f"{cand:.2f}K"
    return "non_candidate_recorded"


def feature_unit(name: str) -> str:
    """Return physical unit string for a C05 feature column."""
    if name.endswith("_missing") or name.endswith("_valid"):
        return "bool_0_1"
    if name in FEATURE_UNITS:
        return FEATURE_UNITS[name]
    for sensor in SENSOR_CHANNELS:
        if name.startswith(f"{sensor}_lag"):
            return FEATURE_UNITS[sensor]
    return "unknown"


@dataclass(frozen=True)
class PredictorConfig:
    """Immutable configuration for an action-conditioned Ridge/ARX predictor."""

    subset: str = HYPOTHESIS_FULL
    alpha: float = 10.0
    include_candidate_action: bool = True
    targets: tuple[str, ...] = TARGETS
    horizon_s: float = HORIZON_SECONDS
    fit_intercept: bool = True

    def __post_init__(self) -> None:
        if self.subset not in SUBSETS:
            raise PredictorError(f"Unknown C05 subset {self.subset!r}; allowed={sorted(SUBSETS)}")
        if isinstance(self.alpha, bool) or not math.isfinite(float(self.alpha)) or float(self.alpha) < 0.0:
            raise PredictorError(f"Ridge alpha must be finite and >= 0, got {self.alpha!r}")
        if not self.targets or len(set(self.targets)) != len(self.targets):
            raise PredictorError(f"targets must be non-empty and unique, got {self.targets!r}")
        unknown_targets = [t for t in self.targets if t not in TARGETS]
        if unknown_targets:
            raise PredictorError(f"Unknown targets {unknown_targets!r}; allowed={TARGETS}")
        if not math.isclose(float(self.horizon_s), HORIZON_SECONDS, rel_tol=0.0, abs_tol=1e-6):
            raise PredictorError(f"Only 300 s horizon is supported, got {self.horizon_s!r}")

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        raw["targets"] = list(self.targets)
        raw["alpha"] = float(self.alpha)
        raw["horizon_s"] = float(self.horizon_s)
        return raw


class RidgeActionPredictor:
    """Regularized multi-output linear Ridge/ARX predictor on C05 features."""

    def __init__(self, config: PredictorConfig | None = None) -> None:
        self.config: PredictorConfig = config if config is not None else PredictorConfig()
        self.preprocessor: Preprocessor | None = None
        self.preprocessor_feature_names: tuple[str, ...] | None = None
        self.feature_names: tuple[str, ...] | None = None
        self.coef_: np.ndarray | None = None  # shape: (n_targets, n_features)
        self.intercept_: np.ndarray | None = None  # shape: (n_targets,)
        self.fit_metadata: dict[str, Any] = {}

    @property
    def is_fitted(self) -> bool:
        return (
            self.preprocessor is not None
            and self.preprocessor_feature_names is not None
            and self.feature_names is not None
            and self.coef_ is not None
            and self.intercept_ is not None
        )

    def _require_fitted(self) -> None:
        if not self.is_fitted:
            raise PredictorError("RidgeActionPredictor must be fitted before prediction or export.")

    def _select_model_features(self, transformed: pd.DataFrame) -> pd.DataFrame:
        assert self.feature_names is not None
        return transformed.loc[:, list(self.feature_names)]

    def fit(
        self,
        train_episodes: Sequence[Episode],
        specs: Mapping[str, Mapping[str, Any]],
        *,
        split_sha256: str | None = None,
        extra_metadata: Mapping[str, Any] | None = None,
    ) -> "RidgeActionPredictor":
        """Fit preprocessing and Ridge coefficients exclusively on frozen ``train`` episodes."""
        episodes = list(train_episodes)
        if not episodes:
            raise PredictorError("train_episodes must be non-empty.")

        # Enforce strict training-only membership before fitting Preprocessor.
        seen_ids: set[str] = set()
        for ep in episodes:
            if ep.episode_id in seen_ids:
                raise PredictorError(f"Duplicate training episode detected: {ep.episode_id!r}")
            seen_ids.add(ep.episode_id)
            if ep.episode_id not in specs:
                raise PredictorError(f"Unknown or excluded episode passed to fit(): {ep.episode_id!r}")
            spec = specs[ep.episode_id]
            split = spec.get("split")
            if split not in ALLOWED_FIT_SPLITS:
                raise PredictorError(
                    f"Forbidden split {split!r} for episode {ep.episode_id!r} in fit(); "
                    f"only {ALLOWED_FIT_SPLITS} are permitted."
                )
            if ep.subset != self.config.subset:
                raise PredictorError(
                    f"Episode {ep.episode_id!r} has subset={ep.subset!r}, expected {self.config.subset!r}"
                )
            missing_targets = [t for t in self.config.targets if t not in ep.y.columns]
            if missing_targets:
                raise PredictorError(f"Episode {ep.episode_id!r} missing targets: {missing_targets}")
            if len(ep.x) != len(ep.y):
                raise PredictorError(f"Episode {ep.episode_id!r} X/y length mismatch: {len(ep.x)} vs {len(ep.y)}")
            origin_s = ep.x.index.to_numpy(dtype=float)
            target_s = ep.y.index.to_numpy(dtype=float)
            if not np.allclose(target_s - origin_s, self.config.horizon_s, rtol=0.0, atol=1e-6):
                raise PredictorError(
                    f"Episode {ep.episode_id!r} violates {self.config.horizon_s} s target horizon alignment."
                )
            # Note: C05 Preprocessor.fit() enforces exact episode_id membership, unique count,
            # source_window_id consistency, feature schema, and start_time_s + arange(3, 288)*300 index.

        expected_train = {eid for eid, sp in specs.items() if sp.get("split") == "train"}
        if seen_ids != expected_train:
            missing = sorted(expected_train - seen_ids)
            extra = sorted(seen_ids - expected_train)
            raise PredictorError(
                f"Training episode membership mismatch (missing={missing[:5]}, extra={extra[:5]})."
            )

        sorted_eps = sorted(episodes, key=lambda e: e.episode_id)
        try:
            preprocessor = Preprocessor.fit(sorted_eps, specs)
        except ValueError as exc:
            raise PredictorError(f"Preprocessor.fit() rejected training episodes: {exc}") from exc

        prep_cols = tuple(str(c) for c in preprocessor.center.index)
        if self.config.include_candidate_action:
            if CANDIDATE_ACTION_COL not in prep_cols:
                raise PredictorError(f"Required candidate action column {CANDIDATE_ACTION_COL!r} missing.")
            model_cols = prep_cols
        else:
            model_cols = tuple(c for c in prep_cols if c != CANDIDATE_ACTION_COL)

        x_blocks = [preprocessor.transform(ep.x).loc[:, list(model_cols)] for ep in sorted_eps]
        y_blocks = [ep.y.loc[:, list(self.config.targets)].to_numpy(dtype=float) for ep in sorted_eps]
        x_mat = np.vstack([b.to_numpy(dtype=float) for b in x_blocks])
        y_mat = np.vstack(y_blocks)

        if not np.isfinite(x_mat).all():
            raise PredictorError("Non-finite value encountered in scaled training design matrix.")
        if not np.isfinite(y_mat).all():
            raise PredictorError("Non-finite value encountered in training target matrix.")

        ridge = Ridge(alpha=float(self.config.alpha), fit_intercept=bool(self.config.fit_intercept))
        ridge.fit(x_mat, y_mat)

        coef = np.asarray(ridge.coef_, dtype=float)
        intercept = np.asarray(ridge.intercept_, dtype=float)
        if coef.ndim == 1:
            coef = coef.reshape(1, -1)
        if intercept.ndim == 0:
            intercept = intercept.reshape(1)
        expected_coef_shape = (len(self.config.targets), len(model_cols))
        if coef.shape != expected_coef_shape:
            raise PredictorError(f"Unexpected coef shape {coef.shape}, expected {expected_coef_shape}")

        self.preprocessor = preprocessor
        self.preprocessor_feature_names = prep_cols
        self.feature_names = model_cols
        self.coef_ = coef
        self.intercept_ = intercept
        self.fit_metadata = {
            "n_train_episodes": len(sorted_eps),
            "n_train_source_windows": len({ep.window for ep in sorted_eps}),
            "n_train_rows_per_target": int(x_mat.shape[0]),
            "train_episode_ids": [ep.episode_id for ep in sorted_eps],
            "train_source_window_ids": sorted({ep.window for ep in sorted_eps}),
            "split_sha256": split_sha256,
            "extra": dict(extra_metadata) if extra_metadata is not None else {},
        }
        return self

    def validate_input_schema(self, x_raw: pd.DataFrame) -> None:
        """Verify raw C05 feature DataFrame matches fitted feature names and exact ordering."""
        self._require_fitted()
        assert self.preprocessor_feature_names is not None
        actual = tuple(str(c) for c in x_raw.columns)
        if actual != self.preprocessor_feature_names:
            raise PredictorError(
                f"Feature schema mismatch: got {len(actual)} columns, expected {len(self.preprocessor_feature_names)} "
                f"in exact order (first diff may be missing/extra/reordered column)."
            )

    def predict(self, x_raw: pd.DataFrame) -> pd.DataFrame:
        """Predict all configured targets (K) from raw observable C05 history features."""
        self.validate_input_schema(x_raw)
        assert self.preprocessor is not None
        assert self.feature_names is not None
        assert self.coef_ is not None
        assert self.intercept_ is not None

        x_scaled = self.preprocessor.transform(x_raw).loc[:, list(self.feature_names)].to_numpy(dtype=float)
        if not np.isfinite(x_scaled).all():
            raise PredictorError("Non-finite value encountered after preprocessing transform.")
        y_pred = x_scaled @ self.coef_.T + self.intercept_
        return pd.DataFrame(y_pred, index=x_raw.index.copy(), columns=list(self.config.targets))

    def predict_candidates(
        self,
        x_raw: pd.DataFrame,
        candidates_k: Sequence[float] = CANDIDATE_ACTIONS_K,
    ) -> dict[float, pd.DataFrame]:
        """Evaluate predictions across hypothetical candidate actions in physical units (K)."""
        self.validate_input_schema(x_raw)
        if CANDIDATE_ACTION_COL not in x_raw.columns:
            raise PredictorError(f"Column {CANDIDATE_ACTION_COL!r} missing from input frame.")
        out: dict[float, pd.DataFrame] = {}
        for cand in candidates_k:
            cand_f = float(cand)
            if not math.isfinite(cand_f):
                raise PredictorError(f"Candidate action must be finite, got {cand!r}")
            x_mod = x_raw.copy(deep=True)
            x_mod[CANDIDATE_ACTION_COL] = cand_f
            out[cand_f] = self.predict(x_mod)
        return out

    def candidate_action_effect(
        self,
        low_k: float = CANDIDATE_ACTIONS_K[0],
        high_k: float = CANDIDATE_ACTIONS_K[1],
    ) -> dict[str, dict[str, float | None]]:
        """Return exact analytical candidate-action coefficient and step change per target."""
        self._require_fitted()
        assert self.preprocessor is not None
        assert self.feature_names is not None
        assert self.coef_ is not None

        step_k = float(high_k) - float(low_k)
        result: dict[str, dict[str, float | None]] = {}
        if not self.config.include_candidate_action or CANDIDATE_ACTION_COL not in self.feature_names:
            for target in self.config.targets:
                result[target] = {
                    "coef_scaled": None,
                    "candidate_center_k": float(self.preprocessor.center[CANDIDATE_ACTION_COL]),
                    "candidate_scale_k": float(self.preprocessor.scale[CANDIDATE_ACTION_COL]),
                    "coef_per_k": 0.0,
                    "delta_y_for_step_k": 0.0,
                    "step_k": step_k,
                }
            return result

        col_idx = self.feature_names.index(CANDIDATE_ACTION_COL)
        center_k = float(self.preprocessor.center[CANDIDATE_ACTION_COL])
        scale_k = float(self.preprocessor.scale[CANDIDATE_ACTION_COL])
        for t_idx, target in enumerate(self.config.targets):
            coef_scaled = float(self.coef_[t_idx, col_idx])
            coef_per_k = coef_scaled / scale_k
            result[target] = {
                "coef_scaled": coef_scaled,
                "candidate_center_k": center_k,
                "candidate_scale_k": scale_k,
                "coef_per_k": coef_per_k,
                "delta_y_for_step_k": coef_per_k * step_k,
                "step_k": step_k,
            }
        return result

    def coefficient_norms(self) -> dict[str, dict[str, float]]:
        """Return L2 and L1 norms of scaled Ridge coefficients per target."""
        self._require_fitted()
        assert self.coef_ is not None
        norms: dict[str, dict[str, float]] = {}
        for t_idx, target in enumerate(self.config.targets):
            w = self.coef_[t_idx]
            norms[target] = {
                "l2_norm": float(np.linalg.norm(w)),
                "l1_norm": float(np.sum(np.abs(w))),
                "max_abs_coef": float(np.max(np.abs(w))),
            }
        return norms

    def metadata(self) -> dict[str, Any]:
        """Return inspectable model metadata for documentation, auditing, and C08 reuse."""
        self._require_fitted()
        assert self.preprocessor_feature_names is not None
        assert self.feature_names is not None
        return {
            "format_version": ARTIFACT_FORMAT_VERSION,
            "model_family": MODEL_FAMILY,
            "hypothesis": self.config.subset,
            "config": self.config.to_dict(),
            "horizon_s": float(self.config.horizon_s),
            "targets": list(self.config.targets),
            "target_units": {t: TARGET_UNITS[t] for t in self.config.targets},
            "preprocessor_feature_names": list(self.preprocessor_feature_names),
            "feature_names": list(self.feature_names),
            "feature_units": {c: feature_unit(c) for c in self.feature_names},
            "n_preprocessor_features": len(self.preprocessor_feature_names),
            "n_model_features": len(self.feature_names),
            "missing_value_convention": (
                "NaN/invalid values imputed to training-set mean (self.center) during transform; "
                "mask columns (*_missing, *_valid) remain unscaled 0.0/1.0."
            ),
            "mask_semantics": (
                "<sensor>_lag{l}_missing is True (1.0) when raw reading is non-finite; "
                "<sensor>_lag{l}_valid is True (1.0) when finite and observable <sensor>_valid == 1."
            ),
            "residual_convention": RESIDUAL_CONVENTION,
            "signed_error_convention": SIGNED_ERROR_CONVENTION,
            "action_encoding": "candidate_k in Kelvin (K)",
            "fit_metadata": self.fit_metadata,
            "coefficient_norms": self.coefficient_norms(),
        }

    def save(
        self,
        model_dir: Path,
        *,
        overwrite: bool = False,
        extra_metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Serialize model using portable JSON metadata + numeric NPZ arrays (no pickle)."""
        self._require_fitted()
        assert self.preprocessor is not None
        assert self.preprocessor_feature_names is not None
        assert self.feature_names is not None
        assert self.coef_ is not None
        assert self.intercept_ is not None

        model_dir = Path(model_dir)
        meta_path = model_dir / "metadata.json"
        arrays_path = model_dir / "arrays.npz"
        if not overwrite and (meta_path.exists() or arrays_path.exists()):
            raise PredictorError(f"Model artifact already exists in {model_dir}; pass overwrite=True to replace.")
        model_dir.mkdir(parents=True, exist_ok=True)

        np.savez(
            arrays_path,
            coef=self.coef_,
            intercept=self.intercept_,
            center=self.preprocessor.center.to_numpy(dtype=float),
            scale=self.preprocessor.scale.to_numpy(dtype=float),
            preprocessor_feature_names=np.asarray(self.preprocessor_feature_names, dtype=str),
            feature_names=np.asarray(self.feature_names, dtype=str),
            targets=np.asarray(self.config.targets, dtype=str),
        )
        arrays_sha = _sha256_file(arrays_path)

        meta = self.metadata()
        meta["arrays_file"] = arrays_path.name
        meta["arrays_sha256"] = arrays_sha
        if extra_metadata is not None:
            meta["provenance"] = dict(extra_metadata)
        meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        meta_sha = _sha256_file(meta_path)
        return {
            "model_dir": str(model_dir.as_posix()),
            "metadata_file": str(meta_path.as_posix()),
            "metadata_sha256": meta_sha,
            "arrays_file": str(arrays_path.as_posix()),
            "arrays_sha256": arrays_sha,
        }

    @classmethod
    def load(cls, model_dir: Path, *, verify_integrity: bool = True) -> "RidgeActionPredictor":
        """Load and strictly validate a serialized RidgeActionPredictor artifact."""
        model_dir = Path(model_dir)
        meta_path = model_dir / "metadata.json"
        arrays_path = model_dir / "arrays.npz"
        if not meta_path.is_file() or not arrays_path.is_file():
            raise PredictorError(f"Incomplete model artifact in {model_dir}")

        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise PredictorError(f"Corrupt metadata.json in {model_dir}: {exc}") from exc

        if meta.get("format_version") != ARTIFACT_FORMAT_VERSION:
            raise PredictorError(f"Unsupported artifact format_version: {meta.get('format_version')!r}")
        if meta.get("model_family") != MODEL_FAMILY:
            raise PredictorError(f"Unsupported model_family: {meta.get('model_family')!r}")

        if verify_integrity:
            expected_sha = meta.get("arrays_sha256")
            actual_sha = _sha256_file(arrays_path)
            if not expected_sha or actual_sha != expected_sha:
                raise PredictorError(
                    f"Artifact integrity check failed for {arrays_path}: "
                    f"expected {expected_sha}, got {actual_sha}"
                )

        cfg_raw = meta.get("config")
        if not isinstance(cfg_raw, dict):
            raise PredictorError("Missing or invalid config in metadata.json")
        config = PredictorConfig(
            subset=str(cfg_raw["subset"]),
            alpha=float(cfg_raw["alpha"]),
            include_candidate_action=bool(cfg_raw["include_candidate_action"]),
            targets=tuple(str(t) for t in cfg_raw["targets"]),
            horizon_s=float(cfg_raw["horizon_s"]),
            fit_intercept=bool(cfg_raw["fit_intercept"]),
        )

        with np.load(arrays_path, allow_pickle=False) as data:
            coef = np.asarray(data["coef"], dtype=float)
            intercept = np.asarray(data["intercept"], dtype=float)
            center_vals = np.asarray(data["center"], dtype=float)
            scale_vals = np.asarray(data["scale"], dtype=float)
            prep_cols = tuple(str(c) for c in data["preprocessor_feature_names"].tolist())
            model_cols = tuple(str(c) for c in data["feature_names"].tolist())
            targets = tuple(str(t) for t in data["targets"].tolist())

        if prep_cols != tuple(meta.get("preprocessor_feature_names", [])):
            raise PredictorError("preprocessor_feature_names mismatch between metadata.json and arrays.npz")
        if model_cols != tuple(meta.get("feature_names", [])):
            raise PredictorError("feature_names mismatch between metadata.json and arrays.npz")
        if targets != config.targets:
            raise PredictorError("targets mismatch between config and arrays.npz")
        if coef.shape != (len(targets), len(model_cols)):
            raise PredictorError(f"Invalid coef shape {coef.shape}")
        if intercept.shape != (len(targets),):
            raise PredictorError(f"Invalid intercept shape {intercept.shape}")
        if center_vals.shape != (len(prep_cols),) or scale_vals.shape != (len(prep_cols),):
            raise PredictorError("Invalid preprocessor center/scale shapes")
        if not (
            np.isfinite(coef).all()
            and np.isfinite(intercept).all()
            and np.isfinite(center_vals).all()
            and np.isfinite(scale_vals).all()
            and (scale_vals > 0).all()
        ):
            raise PredictorError("Non-finite or non-positive values in model artifact arrays")

        expected_model_cols = (
            prep_cols if config.include_candidate_action else tuple(c for c in prep_cols if c != CANDIDATE_ACTION_COL)
        )
        if model_cols != expected_model_cols:
            raise PredictorError("feature_names inconsistent with include_candidate_action setting")

        predictor = cls(config=config)
        predictor.preprocessor = Preprocessor(
            subset=config.subset,
            center=pd.Series(center_vals, index=pd.Index(prep_cols), dtype=float),
            scale=pd.Series(scale_vals, index=pd.Index(prep_cols), dtype=float),
        )
        predictor.preprocessor_feature_names = prep_cols
        predictor.feature_names = model_cols
        predictor.coef_ = coef
        predictor.intercept_ = intercept
        predictor.fit_metadata = dict(meta.get("fit_metadata", {}))
        return predictor


def build_predictor_episode_predictions(
    predictor: RidgeActionPredictor,
    runtime_obs_frame: pd.DataFrame,
    clean_reference_frame: pd.DataFrame,
    spec: Mapping[str, Any],
    *,
    model_name: str = "ridge_arx_H0_full",
) -> pd.DataFrame:
    """Build causally aligned 300 s predictions from runtime observations against clean targets.

    - Features ``x`` come strictly from ``runtime_obs_frame`` via C05 ``histories()``.
    - Clean observed outcomes ``y_true`` come strictly from immutable ``clean_reference_frame``.
    - No future observations or evaluator-only fields are accessed.
    - Tracks ``history_all_valid`` explicitly so missing/invalid imputed rows remain transparent.
    """
    split = spec.get("split")
    if split not in ALLOWED_EVAL_SPLITS:
        raise PredictorError(
            f"Episode {spec.get('episode_id')!r} belongs to protected/disallowed split {split!r}; "
            f"allowed={ALLOWED_EVAL_SPLITS}."
        )
    window = str(spec["source_window_id"])
    mode = str(spec["schedule_mode"])
    start = float(spec["start_time_s"])
    eid = str(spec["episode_id"])

    validate_clock(runtime_obs_frame, window, mode, start)
    validate_clock(clean_reference_frame, window, mode, start)
    if len(runtime_obs_frame) != len(clean_reference_frame):
        raise PredictorError(f"{eid}: runtime and clean frame lengths differ")
    if not np.array_equal(runtime_obs_frame[COMMAND].to_numpy(), clean_reference_frame[COMMAND].to_numpy()):
        raise PredictorError(f"{eid}: commanded controls differ between runtime and clean frames")
    if not np.array_equal(runtime_obs_frame["obs_time_s"].to_numpy(), clean_reference_frame["obs_time_s"].to_numpy()):
        raise PredictorError(f"{eid}: obs_time_s misalignment between runtime and clean frames")

    omit_sensor = SUBSETS[predictor.config.subset]
    x = histories(runtime_obs_frame.iloc[:-1], runtime_obs_frame[COMMAND].iloc[3:], omit_sensor)
    y_clean = clean_reference_frame.iloc[3:][list(predictor.config.targets)].copy()
    origin_times = x.index.to_numpy(dtype=float)
    target_times = clean_reference_frame["obs_time_s"].iloc[3:].to_numpy(dtype=float)
    if not np.allclose(target_times - origin_times, predictor.config.horizon_s, rtol=0.0, atol=1e-6):
        raise PredictorError(f"{eid}: forecast horizon is not strictly {predictor.config.horizon_s} s")

    y_pred_df = predictor.predict(x)
    phys_cols = [
        c for c in x.columns if not c.endswith(("_missing", "_valid")) and c != CANDIDATE_ACTION_COL
    ]
    history_all_valid = x[phys_cols].notna().all(axis=1).to_numpy(dtype=bool)
    candidate_k = x[CANDIDATE_ACTION_COL].to_numpy(dtype=float)
    action_buckets = [_action_bucket(float(c)) for c in candidate_k]

    records: list[dict[str, Any]] = []
    for target in predictor.config.targets:
        y_pred = y_pred_df[target].to_numpy(dtype=float)
        y_true = pd.to_numeric(y_clean[target], errors="coerce").to_numpy(dtype=float)
        avail = np.isfinite(y_pred) & np.isfinite(y_true)
        residual = np.where(avail, y_true - y_pred, np.nan)
        error = np.where(avail, y_pred - y_true, np.nan)
        abs_err = np.where(avail, np.abs(error), np.nan)
        for i in range(len(x)):
            records.append(
                {
                    "model_name": model_name,
                    "episode_id": eid,
                    "source_window_id": window,
                    "split": str(split),
                    "schedule_mode": mode,
                    "subset": predictor.config.subset,
                    "origin_s": float(origin_times[i]),
                    "target_s": float(target_times[i]),
                    "horizon_s": float(target_times[i] - origin_times[i]),
                    "candidate_k": float(candidate_k[i]),
                    "action_bucket": action_buckets[i],
                    "target": target,
                    "y_pred": float(y_pred[i]) if np.isfinite(y_pred[i]) else np.nan,
                    "y_true": float(y_true[i]) if np.isfinite(y_true[i]) else np.nan,
                    "residual_k": float(residual[i]) if np.isfinite(residual[i]) else np.nan,
                    "error_k": float(error[i]) if np.isfinite(error[i]) else np.nan,
                    "abs_error_k": float(abs_err[i]) if np.isfinite(abs_err[i]) else np.nan,
                    "available": bool(avail[i]),
                    "history_all_valid": bool(history_all_valid[i]),
                    "omitted_target_channel": bool(target == omit_sensor),
                }
            )
    return pd.DataFrame.from_records(records)
