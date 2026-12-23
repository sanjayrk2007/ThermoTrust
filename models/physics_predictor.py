"""Checkpoint C07A — Reusable physics-informed Ridge/ARX predictor (M2a / M2b).

Wraps the unchanged C05 base feature contract (``models/features.py``) and the
versioned ``c07a_v1`` physics/interaction extension (``models/physics_features.py``)
with strict training-only preprocessing, causal 300 s alignment, exact candidate
swap recomputation, and portable JSON+NPZ serialization.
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

from models.features import COMMAND, SUBSETS, TARGETS, Episode, histories, validate_clock
from models.physics_features import (
    CANDIDATE_ACTION_COL,
    CANDIDATE_CENTER_K,
    SCHEMA_VERSION,
    compute_interaction_features,
    compute_physics_features,
    permitted_interaction_features,
    permitted_physics_features,
)
from models.predictor import (
    ALLOWED_EVAL_SPLITS,
    ALLOWED_FIT_SPLITS,
    CANDIDATE_ACTIONS_K,
    HORIZON_SECONDS,
    HYPOTHESIS_FULL,
    RESIDUAL_CONVENTION,
    SIGNED_ERROR_CONVENTION,
    _action_bucket,
)

MODEL_FAMILY = "physics_ridge_arx_linear"
ARTIFACT_FORMAT_VERSION = "1.0"


class PhysicsPredictorError(ValueError):
    """Raised when physics predictor configuration, schema, split, or artifact fails validation."""


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class PhysicsPredictorConfig:
    """Immutable configuration for M2a (physics) or M2b (physics + interactions)."""

    subset: str = HYPOTHESIS_FULL
    alpha: float = 0.1
    include_physics: bool = True
    include_interactions: bool = False
    include_candidate_action: bool = True
    candidate_center_k: float = CANDIDATE_CENTER_K
    targets: tuple[str, ...] = TARGETS
    horizon_s: float = HORIZON_SECONDS
    fit_intercept: bool = True

    def __post_init__(self) -> None:
        if self.subset not in SUBSETS:
            raise PhysicsPredictorError(f"Unknown C05 subset: {self.subset!r}")
        if isinstance(self.alpha, bool) or not math.isfinite(float(self.alpha)) or float(self.alpha) < 0.0:
            raise PhysicsPredictorError(f"alpha must be finite and >= 0, got {self.alpha!r}")
        if self.include_interactions and not self.include_physics:
            raise PhysicsPredictorError("include_interactions=True requires include_physics=True in C07A.")
        if not self.include_candidate_action and self.include_interactions:
            raise PhysicsPredictorError(
                "No-candidate-action ablation cannot include candidate-action interactions."
            )
        if not self.targets or len(set(self.targets)) != len(self.targets):
            raise PhysicsPredictorError(f"targets must be non-empty and unique: {self.targets!r}")
        if any(t not in TARGETS for t in self.targets):
            raise PhysicsPredictorError(f"Unknown targets in {self.targets!r}; allowed={TARGETS}")
        if not math.isclose(float(self.horizon_s), HORIZON_SECONDS, rel_tol=0.0, abs_tol=1e-6):
            raise PhysicsPredictorError(f"Only 300 s horizon supported, got {self.horizon_s!r}")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["targets"] = list(self.targets)
        d["alpha"] = float(self.alpha)
        d["candidate_center_k"] = float(self.candidate_center_k)
        d["horizon_s"] = float(self.horizon_s)
        return d


class PhysicsRidgeActionPredictor:
    """Training-only standardized Ridge/ARX predictor supporting M2a, M2b, and ablations."""

    def __init__(self, config: PhysicsPredictorConfig | None = None) -> None:
        self.config = config if config is not None else PhysicsPredictorConfig()
        self.base_feature_names: tuple[str, ...] | None = None
        self.full_feature_names: tuple[str, ...] | None = None
        self.model_feature_names: tuple[str, ...] | None = None
        self.center_: pd.Series | None = None
        self.scale_: pd.Series | None = None
        self.context_center_: dict[str, float] = {}
        self.context_scale_: dict[str, float] = {}
        self.coef_: np.ndarray | None = None
        self.intercept_: np.ndarray | None = None
        self.fit_metadata: dict[str, Any] = {}

    @property
    def is_fitted(self) -> bool:
        return (
            self.base_feature_names is not None
            and self.full_feature_names is not None
            and self.model_feature_names is not None
            and self.center_ is not None
            and self.scale_ is not None
            and self.coef_ is not None
            and self.intercept_ is not None
        )

    def _require_fitted(self) -> None:
        if not self.is_fitted:
            raise PhysicsPredictorError("PhysicsRidgeActionPredictor must be fitted first.")

    def _assemble_raw_features(
        self,
        x_base: pd.DataFrame,
        context_center: Mapping[str, float],
        context_scale: Mapping[str, float],
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Compute physics features (pre-imputation) and interactions on raw base DataFrame."""
        parts = [x_base]
        valid_parts: list[pd.DataFrame] = []
        if self.config.include_physics:
            phys_df, phys_valid = compute_physics_features(x_base, subset=self.config.subset)
            parts.append(phys_df)
            valid_parts.append(phys_valid)
        combined = pd.concat(parts, axis=1)
        if self.config.include_interactions:
            int_df, int_valid = compute_interaction_features(
                combined,
                context_center=context_center,
                context_scale=context_scale,
                subset=self.config.subset,
                candidate_center_k=self.config.candidate_center_k,
            )
            combined = pd.concat([combined, int_df], axis=1)
            valid_parts.append(int_valid)
        derived_valid = pd.concat(valid_parts, axis=1) if valid_parts else pd.DataFrame(index=x_base.index.copy())
        return combined, derived_valid

    def fit(
        self,
        train_episodes: Sequence[Episode],
        specs: Mapping[str, Mapping[str, Any]],
        *,
        split_sha256: str | None = None,
    ) -> "PhysicsRidgeActionPredictor":
        episodes = list(train_episodes)
        if not episodes:
            raise PhysicsPredictorError("train_episodes must be non-empty.")

        seen: set[str] = set()
        for ep in episodes:
            if ep.episode_id in seen:
                raise PhysicsPredictorError(f"Duplicate training episode: {ep.episode_id!r}")
            seen.add(ep.episode_id)
            if ep.episode_id not in specs:
                raise PhysicsPredictorError(f"Unknown episode passed to fit(): {ep.episode_id!r}")
            sp = specs[ep.episode_id]
            if sp.get("split") not in ALLOWED_FIT_SPLITS:
                raise PhysicsPredictorError(
                    f"Forbidden split {sp.get('split')!r} for {ep.episode_id!r} in fit(); only {ALLOWED_FIT_SPLITS} allowed."
                )
            if ep.subset != self.config.subset:
                raise PhysicsPredictorError(f"Subset mismatch for {ep.episode_id!r}: {ep.subset!r} != {self.config.subset!r}")
            if len(ep.x) != len(ep.y):
                raise PhysicsPredictorError(f"X/y length mismatch for {ep.episode_id!r}")
            if not np.allclose(ep.y.index.to_numpy(dtype=float) - ep.x.index.to_numpy(dtype=float), self.config.horizon_s, atol=1e-6):
                raise PhysicsPredictorError(f"Horizon mismatch for {ep.episode_id!r}")

        expected_train = {eid for eid, sp in specs.items() if sp.get("split") == "train"}
        if seen != expected_train:
            raise PhysicsPredictorError("Training episode membership mismatch against frozen train split.")

        sorted_eps = sorted(episodes, key=lambda e: e.episode_id)
        base_cols = tuple(str(c) for c in sorted_eps[0].x.columns)
        for ep in sorted_eps:
            if tuple(str(c) for c in ep.x.columns) != base_cols:
                raise PhysicsPredictorError(f"Inconsistent base feature columns in {ep.episode_id!r}")

        # Step 1: Assemble base + physics features on training episodes (pre-imputation).
        base_plus_phys_list: list[pd.DataFrame] = []
        for ep in sorted_eps:
            if self.config.include_physics:
                p_df, _ = compute_physics_features(ep.x, subset=self.config.subset)
                base_plus_phys_list.append(pd.concat([ep.x, p_df], axis=1))
            else:
                base_plus_phys_list.append(ep.x)
        train_bp = pd.concat(base_plus_phys_list, axis=0)

        # Step 2: Fit training-only context scaling for any permitted interactions.
        ctx_center: dict[str, float] = {}
        ctx_scale: dict[str, float] = {}
        if self.config.include_interactions:
            for ispec in permitted_interaction_features(self.config.subset):
                cname = ispec.context_feature
                vals = pd.to_numeric(train_bp[cname], errors="coerce").dropna().to_numpy(dtype=float)
                if vals.size == 0:
                    raise PhysicsPredictorError(f"Context feature {cname!r} has zero valid training values.")
                mu = float(vals.mean())
                sd = float(vals.std(ddof=0))
                ctx_center[cname] = mu
                ctx_scale[cname] = sd if sd > 0.0 else 1.0

        # Step 3: Assemble full raw design matrix (including interactions if configured).
        full_blocks = [self._assemble_raw_features(ep.x, ctx_center, ctx_scale)[0] for ep in sorted_eps]
        x_full_train = pd.concat(full_blocks, axis=0)
        full_cols = tuple(str(c) for c in x_full_train.columns)

        # Step 4: Fit training-only center/scale (keep *_missing and *_valid unscaled 0/1).
        center = x_full_train.mean().astype(float)
        scale = x_full_train.std(ddof=0).astype(float).replace(0.0, 1.0)
        if not np.isfinite(center).all() or not np.isfinite(scale).all():
            raise PhysicsPredictorError("Unobserved or non-finite training feature encountered.")
        masks = center.index.str.endswith(("_missing", "_valid"))
        center.loc[masks] = 0.0
        scale.loc[masks] = 1.0

        # Step 5: Select active model columns (drops candidate_k & interactions for ablation).
        if self.config.include_candidate_action:
            model_cols = full_cols
        else:
            int_names = {s.name for s in permitted_interaction_features(self.config.subset)}
            model_cols = tuple(c for c in full_cols if c != CANDIDATE_ACTION_COL and c not in int_names)

        x_scaled = ((x_full_train.astype(float).fillna(center) - center) / scale).loc[:, list(model_cols)].to_numpy(dtype=float)
        y_mat = np.vstack([ep.y.loc[:, list(self.config.targets)].to_numpy(dtype=float) for ep in sorted_eps])
        if not np.isfinite(x_scaled).all() or not np.isfinite(y_mat).all():
            raise PhysicsPredictorError("Non-finite values in scaled training matrix or targets.")

        ridge = Ridge(alpha=float(self.config.alpha), fit_intercept=bool(self.config.fit_intercept))
        ridge.fit(x_scaled, y_mat)

        coef = np.asarray(ridge.coef_, dtype=float)
        intercept = np.asarray(ridge.intercept_, dtype=float)
        if coef.ndim == 1:
            coef = coef.reshape(1, -1)
        if intercept.ndim == 0:
            intercept = intercept.reshape(1)

        self.base_feature_names = base_cols
        self.full_feature_names = full_cols
        self.model_feature_names = model_cols
        self.center_ = center
        self.scale_ = scale
        self.context_center_ = ctx_center
        self.context_scale_ = ctx_scale
        self.coef_ = coef
        self.intercept_ = intercept
        self.fit_metadata = {
            "n_train_episodes": len(sorted_eps),
            "n_train_source_windows": len({ep.window for ep in sorted_eps}),
            "n_train_rows_per_target": int(x_scaled.shape[0]),
            "n_base_features": len(base_cols),
            "n_physics_features": len(permitted_physics_features(self.config.subset)) if self.config.include_physics else 0,
            "n_interaction_features": len(permitted_interaction_features(self.config.subset)) if self.config.include_interactions else 0,
            "n_model_features": len(model_cols),
            "split_sha256": split_sha256,
        }
        return self

    def validate_base_schema(self, x_base: pd.DataFrame) -> None:
        self._require_fitted()
        assert self.base_feature_names is not None
        actual = tuple(str(c) for c in x_base.columns)
        if actual != self.base_feature_names:
            raise PhysicsPredictorError(
                f"Base feature schema mismatch: got {len(actual)} columns, expected {len(self.base_feature_names)} in exact order."
            )

    def predict_with_validity(self, x_base: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Predict targets (K) and return derived-feature observable validity mask."""
        self.validate_base_schema(x_base)
        assert self.center_ is not None and self.scale_ is not None
        assert self.model_feature_names is not None and self.coef_ is not None and self.intercept_ is not None

        x_full, derived_valid = self._assemble_raw_features(x_base, self.context_center_, self.context_scale_)
        x_scaled = ((x_full.astype(float).fillna(self.center_) - self.center_) / self.scale_).loc[:, list(self.model_feature_names)].to_numpy(dtype=float)
        if not np.isfinite(x_scaled).all():
            raise PhysicsPredictorError("Non-finite value encountered after transform.")
        y_pred = x_scaled @ self.coef_.T + self.intercept_
        return pd.DataFrame(y_pred, index=x_base.index.copy(), columns=list(self.config.targets)), derived_valid

    def predict(self, x_base: pd.DataFrame) -> pd.DataFrame:
        return self.predict_with_validity(x_base)[0]

    def predict_candidates(
        self,
        x_base: pd.DataFrame,
        candidates_k: Sequence[float] = CANDIDATE_ACTIONS_K,
    ) -> dict[float, pd.DataFrame]:
        """Evaluate candidate actions by changing candidate_k and RECOMPUTING all interactions."""
        self.validate_base_schema(x_base)
        out: dict[float, pd.DataFrame] = {}
        for cand in candidates_k:
            cand_f = float(cand)
            if not math.isfinite(cand_f):
                raise PhysicsPredictorError(f"Non-finite candidate action: {cand!r}")
            x_mod = x_base.copy(deep=True)
            x_mod[CANDIDATE_ACTION_COL] = cand_f
            out[cand_f] = self.predict(x_mod)
        return out

    def analytical_candidate_response(
        self,
        x_base: pd.DataFrame,
        low_k: float = CANDIDATE_ACTIONS_K[0],
        high_k: float = CANDIDATE_ACTIONS_K[1],
    ) -> pd.DataFrame:
        """Compute exact analytical linear response d(y_hat) for candidate_k: low_k -> high_k."""
        self.validate_base_schema(x_base)
        assert self.center_ is not None and self.scale_ is not None
        assert self.model_feature_names is not None and self.coef_ is not None

        step_k = float(high_k) - float(low_k)
        out: dict[str, np.ndarray] = {}
        if not self.config.include_candidate_action:
            for t in self.config.targets:
                out[t] = np.zeros(len(x_base), dtype=float)
            return pd.DataFrame(out, index=x_base.index.copy())

        x_full, _ = self._assemble_raw_features(x_base, self.context_center_, self.context_scale_)
        c_idx = self.model_feature_names.index(CANDIDATE_ACTION_COL)
        c_scale = float(self.scale_[CANDIDATE_ACTION_COL])

        int_specs = permitted_interaction_features(self.config.subset) if self.config.include_interactions else ()
        int_terms: list[tuple[int, float, np.ndarray]] = []
        for ispec in int_specs:
            if ispec.name in self.model_feature_names:
                j = self.model_feature_names.index(ispec.name)
                j_scale = float(self.scale_[ispec.name])
                cname = ispec.context_feature
                raw_ctx = pd.to_numeric(x_full[cname], errors="coerce").to_numpy(dtype=float)
                mu_c = self.context_center_[cname]
                sd_c = self.context_scale_[cname]
                z_ctx = (raw_ctx - mu_c) / sd_c
                # If raw context is NaN, interaction was imputed to training mean in BOTH low and high -> diff = 0!
                z_ctx = np.where(np.isfinite(z_ctx), z_ctx, 0.0)
                int_terms.append((j, j_scale, z_ctx))

        for t_idx, target in enumerate(self.config.targets):
            delta = np.full(len(x_base), float(self.coef_[t_idx, c_idx]) * (step_k / c_scale), dtype=float)
            for j, j_scale, z_ctx in int_terms:
                delta += float(self.coef_[t_idx, j]) * (step_k * z_ctx / j_scale)
            out[target] = delta
        return pd.DataFrame(out, index=x_base.index.copy())

    def coefficient_norms(self) -> dict[str, dict[str, float]]:
        self._require_fitted()
        assert self.coef_ is not None
        return {
            target: {
                "l2_norm": float(np.linalg.norm(self.coef_[i])),
                "l1_norm": float(np.sum(np.abs(self.coef_[i]))),
                "max_abs_coef": float(np.max(np.abs(self.coef_[i]))),
            }
            for i, target in enumerate(self.config.targets)
        }

    def metadata(self) -> dict[str, Any]:
        self._require_fitted()
        assert self.base_feature_names is not None and self.model_feature_names is not None
        return {
            "format_version": ARTIFACT_FORMAT_VERSION,
            "schema_version": SCHEMA_VERSION,
            "model_family": MODEL_FAMILY,
            "hypothesis": self.config.subset,
            "config": self.config.to_dict(),
            "targets": list(self.config.targets),
            "base_feature_names": list(self.base_feature_names),
            "model_feature_names": list(self.model_feature_names),
            "context_center": self.context_center_,
            "context_scale": self.context_scale_,
            "residual_convention": RESIDUAL_CONVENTION,
            "signed_error_convention": SIGNED_ERROR_CONVENTION,
            "fit_metadata": self.fit_metadata,
            "coefficient_norms": self.coefficient_norms(),
        }

    def save(self, model_dir: Path, *, overwrite: bool = False, extra_metadata: Mapping[str, Any] | None = None) -> dict[str, Any]:
        self._require_fitted()
        assert self.base_feature_names is not None and self.full_feature_names is not None and self.model_feature_names is not None
        assert self.center_ is not None and self.scale_ is not None and self.coef_ is not None and self.intercept_ is not None
        model_dir = Path(model_dir)
        meta_path = model_dir / "metadata.json"
        arrays_path = model_dir / "arrays.npz"
        if not overwrite and (meta_path.exists() or arrays_path.exists()):
            raise PhysicsPredictorError(f"Model artifact already exists in {model_dir}; pass overwrite=True.")
        model_dir.mkdir(parents=True, exist_ok=True)
        np.savez(
            arrays_path,
            coef=self.coef_,
            intercept=self.intercept_,
            center=self.center_.to_numpy(dtype=float),
            scale=self.scale_.to_numpy(dtype=float),
            base_feature_names=np.asarray(self.base_feature_names, dtype=str),
            full_feature_names=np.asarray(self.full_feature_names, dtype=str),
            model_feature_names=np.asarray(self.model_feature_names, dtype=str),
            targets=np.asarray(self.config.targets, dtype=str),
        )
        arrays_sha = _sha256_file(arrays_path)
        meta = self.metadata()
        meta["arrays_file"] = arrays_path.name
        meta["arrays_sha256"] = arrays_sha
        if extra_metadata is not None:
            meta["provenance"] = dict(extra_metadata)
        meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        return {
            "model_dir": str(model_dir.as_posix()),
            "metadata_file": str(meta_path.as_posix()),
            "metadata_sha256": _sha256_file(meta_path),
            "arrays_file": str(arrays_path.as_posix()),
            "arrays_sha256": arrays_sha,
        }

    @classmethod
    def load(cls, model_dir: Path, *, verify_integrity: bool = True) -> "PhysicsRidgeActionPredictor":
        model_dir = Path(model_dir)
        meta_path = model_dir / "metadata.json"
        arrays_path = model_dir / "arrays.npz"
        if not meta_path.is_file() or not arrays_path.is_file():
            raise PhysicsPredictorError(f"Incomplete model artifact in {model_dir}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("format_version") != ARTIFACT_FORMAT_VERSION or meta.get("model_family") != MODEL_FAMILY:
            raise PhysicsPredictorError("Unsupported physics predictor artifact format or family.")
        if verify_integrity:
            if _sha256_file(arrays_path) != meta.get("arrays_sha256"):
                raise PhysicsPredictorError(f"Artifact integrity check failed for {arrays_path}")
        cfg_raw = meta["config"]
        config = PhysicsPredictorConfig(
            subset=str(cfg_raw["subset"]),
            alpha=float(cfg_raw["alpha"]),
            include_physics=bool(cfg_raw["include_physics"]),
            include_interactions=bool(cfg_raw["include_interactions"]),
            include_candidate_action=bool(cfg_raw["include_candidate_action"]),
            candidate_center_k=float(cfg_raw["candidate_center_k"]),
            targets=tuple(str(t) for t in cfg_raw["targets"]),
            horizon_s=float(cfg_raw["horizon_s"]),
            fit_intercept=bool(cfg_raw["fit_intercept"]),
        )
        with np.load(arrays_path, allow_pickle=False) as data:
            coef = np.asarray(data["coef"], dtype=float)
            intercept = np.asarray(data["intercept"], dtype=float)
            center_vals = np.asarray(data["center"], dtype=float)
            scale_vals = np.asarray(data["scale"], dtype=float)
            base_cols = tuple(str(c) for c in data["base_feature_names"].tolist())
            full_cols = tuple(str(c) for c in data["full_feature_names"].tolist())
            model_cols = tuple(str(c) for c in data["model_feature_names"].tolist())
            targets = tuple(str(t) for t in data["targets"].tolist())

        if targets != config.targets or model_cols != tuple(meta.get("model_feature_names", [])):
            raise PhysicsPredictorError("Schema mismatch between metadata.json and arrays.npz")
        if coef.shape != (len(targets), len(model_cols)) or intercept.shape != (len(targets),):
            raise PhysicsPredictorError("Invalid coef/intercept shapes in artifact")
        if not (np.isfinite(coef).all() and np.isfinite(intercept).all() and np.isfinite(center_vals).all() and (scale_vals > 0).all()):
            raise PhysicsPredictorError("Non-finite or invalid numerical values in artifact")

        obj = cls(config=config)
        obj.base_feature_names = base_cols
        obj.full_feature_names = full_cols
        obj.model_feature_names = model_cols
        obj.center_ = pd.Series(center_vals, index=pd.Index(full_cols), dtype=float)
        obj.scale_ = pd.Series(scale_vals, index=pd.Index(full_cols), dtype=float)
        obj.context_center_ = {str(k): float(v) for k, v in meta.get("context_center", {}).items()}
        obj.context_scale_ = {str(k): float(v) for k, v in meta.get("context_scale", {}).items()}
        obj.coef_ = coef
        obj.intercept_ = intercept
        obj.fit_metadata = dict(meta.get("fit_metadata", {}))
        return obj


def build_physics_episode_predictions(
    predictor: PhysicsRidgeActionPredictor,
    runtime_obs_frame: pd.DataFrame,
    clean_reference_frame: pd.DataFrame,
    spec: Mapping[str, Any],
    *,
    model_name: str,
) -> pd.DataFrame:
    """Build causally aligned 300 s predictions from runtime observations against clean targets."""
    split = spec.get("split")
    if split not in ALLOWED_EVAL_SPLITS:
        raise PhysicsPredictorError(f"Protected/disallowed split {split!r}; allowed={ALLOWED_EVAL_SPLITS}")
    window = str(spec["source_window_id"])
    mode = str(spec["schedule_mode"])
    start = float(spec["start_time_s"])
    eid = str(spec["episode_id"])

    validate_clock(runtime_obs_frame, window, mode, start)
    validate_clock(clean_reference_frame, window, mode, start)
    if not np.array_equal(runtime_obs_frame[COMMAND].to_numpy(), clean_reference_frame[COMMAND].to_numpy()):
        raise PhysicsPredictorError(f"{eid}: commanded controls differ between runtime and clean frames")

    x_base = histories(runtime_obs_frame.iloc[:-1], runtime_obs_frame[COMMAND].iloc[3:], SUBSETS[predictor.config.subset])
    y_clean = clean_reference_frame.iloc[3:][list(predictor.config.targets)].copy()
    origin_times = x_base.index.to_numpy(dtype=float)
    target_times = clean_reference_frame["obs_time_s"].iloc[3:].to_numpy(dtype=float)
    if not np.allclose(target_times - origin_times, predictor.config.horizon_s, atol=1e-6):
        raise PhysicsPredictorError(f"{eid}: horizon violation")

    y_pred_df, derived_valid_df = predictor.predict_with_validity(x_base)
    derived_all_valid = derived_valid_df.all(axis=1).to_numpy(dtype=bool) if not derived_valid_df.empty else np.ones(len(x_base), dtype=bool)
    phys_base_cols = [c for c in x_base.columns if not c.endswith(("_missing", "_valid")) and c != CANDIDATE_ACTION_COL]
    history_all_valid = x_base[phys_base_cols].notna().all(axis=1).to_numpy(dtype=bool) & derived_all_valid
    candidate_k = x_base[CANDIDATE_ACTION_COL].to_numpy(dtype=float)
    action_buckets = [_action_bucket(float(c)) for c in candidate_k]

    records: list[dict[str, Any]] = []
    for target in predictor.config.targets:
        y_pred = y_pred_df[target].to_numpy(dtype=float)
        y_true = pd.to_numeric(y_clean[target], errors="coerce").to_numpy(dtype=float)
        avail = np.isfinite(y_pred) & np.isfinite(y_true)
        residual = np.where(avail, y_true - y_pred, np.nan)
        error = np.where(avail, y_pred - y_true, np.nan)
        abs_err = np.where(avail, np.abs(error), np.nan)
        for i in range(len(x_base)):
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
                    "derived_all_valid": bool(derived_all_valid[i]),
                }
            )
    return pd.DataFrame.from_records(records)
