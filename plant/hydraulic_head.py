"""Optional, isolated dynamic hydraulic-head coupling compatible with upstream Alpha.

Matches upstream/alpha/testcase.py:274-370 and utils.py:3-41 without using
torch.load, pickle.load, or any executable deserialization.
Default mode everywhere in ThermoTrust remains ``recorded_head``.
"""

from __future__ import annotations

import hashlib
import math
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

CHILLER_KEYS = ("CHI01", "CHI02", "CHI03", "CHI04", "CHI05", "CHI06")
HEX_VALVE_KEYS = (
    "CHI01_CW3",
    "CHI02_CW3",
    "CHI03_CW3",
    "CHI04_CW3",
    "CHI05_CW3",
    "CHI06_CW3",
)
CT_VALVE_KEYS = ("U_CT1", "U_CT2", "U_CT3", "U_CT4", "U_CT5", "U_CT6")
POWER_OUTPUT_KEYS = ("Pchi1", "Pchi2", "Pchi3", "Pchi4", "Pchi5", "Pchi6")

CP_WATER_J_PER_KG_K = 4200.0
MCW_TO_M3S_DIVISOR = 1000.0
PINNED_MLP_SHA256 = "9041a42f4230793258038d90416e859ecf50dfff896e3d31d5a756e540cfba48"
ALLOWED_HEAD_MODES = ("recorded_head", "dynamic_head")

# Verified layout of upstream mlp.pth via static pickletools.dis inspection (no execution).
_STORAGE_SPEC: tuple[tuple[str, str, tuple[int, ...], int], ...] = (
    ("w0", "mlp3/data/0", (64, 4), 1024),
    ("b0", "mlp3/data/1", (64,), 256),
    ("w1", "mlp3/data/2", (64, 64), 16384),
    ("b1", "mlp3/data/3", (64,), 256),
    ("w2", "mlp3/data/4", (1, 64), 256),
    ("b2", "mlp3/data/5", (1,), 4),
    ("in_min", "mlp3/data/6", (4,), 16),
    ("in_max", "mlp3/data/7", (4,), 16),
    ("out_high", "mlp3/data/8", (), 4),
    ("out_low", "mlp3/data/9", (), 4),
)

_EXPECTED_SHAPES: dict[str, tuple[int, ...]] = {
    name: shape for name, _, shape, _ in _STORAGE_SPEC
}


class HydraulicError(ValueError):
    """Base error for invalid hydraulic coupling inputs or configuration."""


class ZeroDeltaTError(HydraulicError):
    """Mathematical singularity when Tchw_r - Tchws_set_CHI == 0."""


class NegativeDeltaTError(HydraulicError):
    """Physically invalid negative temperature difference Tchw_r < Tchws_set_CHI."""


class ModelUnavailableError(HydraulicError):
    """Raised when validated hydraulic MLP parameters are missing or unusable."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise HydraulicError(f"{name} must be a real number, got bool {value!r}")
    try:
        val = float(value)
    except (TypeError, ValueError) as exc:
        raise HydraulicError(f"{name} must be numeric, got {value!r}") from exc
    if not math.isfinite(val):
        raise HydraulicError(f"{name} must be finite, got {value!r}")
    return val


def compute_mcw_kg_s(
    mchw_kg_s: float,
    p_chillers_sum_w: float,
    tchw_r_k: float,
    tchws_set_chi_k: float,
    *,
    cp_j_per_kg_k: float = CP_WATER_J_PER_KG_K,
    zero_atol_k: float = 1e-12,
) -> float:
    """Compute cooling-water mass flow rate matching upstream testcase.py:296."""
    mchw = _finite_float(mchw_kg_s, "Mchw")
    p_sum = _finite_float(p_chillers_sum_w, "P_chillers_sum")
    t_ret = _finite_float(tchw_r_k, "Tchw_r")
    t_sp = _finite_float(tchws_set_chi_k, "Tchws_set_CHI")
    cp = _finite_float(cp_j_per_kg_k, "cp_j_per_kg_k")
    if cp <= 0.0:
        raise HydraulicError(f"cp_j_per_kg_k must be positive, got {cp}")

    delta_t = t_ret - t_sp
    if abs(delta_t) <= zero_atol_k:
        raise ZeroDeltaTError(
            f"Mathematical singularity in __calc_Mcw: Tchw_r ({t_ret} K) - "
            f"Tchws_set_CHI ({t_sp} K) = {delta_t} K (|dT| <= {zero_atol_k})."
        )
    if delta_t < 0.0:
        raise NegativeDeltaTError(
            f"Physically invalid negative temperature difference in __calc_Mcw: "
            f"Tchw_r ({t_ret} K) < Tchws_set_CHI ({t_sp} K), dT={delta_t} K."
        )
    mcw = mchw + (p_sum / (cp * delta_t))
    if not math.isfinite(mcw):
        raise HydraulicError(f"Computed Mcw is non-finite: {mcw}")
    return float(mcw)


def mcw_to_head_input(mcw_kg_s: float, *, divisor: float = MCW_TO_M3S_DIVISOR) -> float:
    """Convert Mcw (kg/s) to the unit expected by __calc_head_required (testcase.py:362)."""
    mcw = _finite_float(mcw_kg_s, "Mcw")
    div = _finite_float(divisor, "divisor")
    if div <= 0.0:
        raise HydraulicError(f"divisor must be positive, got {div}")
    return float(mcw / div)


def compute_component_counts(inputs: Mapping[str, Any]) -> tuple[float, float, float]:
    """Compute (chiller_count, heat_exchanger_count, cooling_tower_valve_count).

    Matches upstream/alpha/testcase.py:338-340 verbatim.
    """
    for key in (*CHILLER_KEYS, *HEX_VALVE_KEYS, *CT_VALVE_KEYS):
        if key not in inputs:
            raise HydraulicError(f"Missing required plant configuration input: {key}")

    def _as_num(k: str) -> float:
        v = inputs[k]
        if isinstance(v, bool):
            return 1.0 if v else 0.0
        return _finite_float(v, k)

    chiller_count = sum(_as_num(k) for k in CHILLER_KEYS)
    hex_count = sum(_as_num(k) for k in HEX_VALVE_KEYS)
    ct_valve_count = sum(_as_num(k) for k in CT_VALVE_KEYS) * 2.0
    return (float(chiller_count), float(hex_count), float(ct_valve_count))


def extract_power_sum_w(raw_outputs: Mapping[str, Any]) -> float:
    """Extract P_chillers_sum from simulator raw outputs (evaluator-only state)."""
    total = 0.0
    for key in POWER_OUTPUT_KEYS:
        if key not in raw_outputs:
            raise HydraulicError(f"Missing required chiller power output: {key}")
        total += _finite_float(raw_outputs[key], key)
    return float(total)


@dataclass(frozen=True)
class HeadMLPParams:
    """Immutable, non-pickle numeric parameters for the 4->64->64->1 ReLU MLP."""

    w0: np.ndarray
    b0: np.ndarray
    w1: np.ndarray
    b1: np.ndarray
    w2: np.ndarray
    b2: np.ndarray
    in_min: np.ndarray
    in_max: np.ndarray
    out_low: float
    out_high: float
    source_sha256: str = ""

    def validate(self) -> None:
        arrays = {
            "w0": self.w0,
            "b0": self.b0,
            "w1": self.w1,
            "b1": self.b1,
            "w2": self.w2,
            "b2": self.b2,
            "in_min": self.in_min,
            "in_max": self.in_max,
        }
        for name, arr in arrays.items():
            if not isinstance(arr, np.ndarray):
                raise HydraulicError(f"{name} must be a numpy ndarray")
            if arr.shape != _EXPECTED_SHAPES[name]:
                raise HydraulicError(
                    f"{name} shape mismatch: expected {_EXPECTED_SHAPES[name]}, got {arr.shape}"
                )
            if not np.isfinite(arr).all():
                raise HydraulicError(f"{name} contains non-finite values")
        if np.any(self.in_max <= self.in_min):
            raise HydraulicError("in_max must be strictly greater than in_min for all features")
        lo = _finite_float(self.out_low, "out_low")
        hi = _finite_float(self.out_high, "out_high")
        if hi <= lo:
            raise HydraulicError(f"out_high ({hi}) must exceed out_low ({lo})")

    def predict(
        self,
        chiller_count: float,
        heat_exchanger_count: float,
        cooling_tower_valve_count: float,
        mcw_m3s: float,
    ) -> float:
        """Deterministic float32 NumPy forward pass matching upstream utils.py:39-41."""
        x = np.array(
            [
                _finite_float(chiller_count, "chiller_count"),
                _finite_float(heat_exchanger_count, "heat_exchanger_count"),
                _finite_float(cooling_tower_valve_count, "cooling_tower_valve_count"),
                _finite_float(mcw_m3s, "mcw_m3s"),
            ],
            dtype=np.float32,
        )
        in_min = self.in_min.astype(np.float32, copy=False)
        in_max = self.in_max.astype(np.float32, copy=False)
        x_norm = (x - in_min) / (in_max - in_min)
        h1 = np.maximum(
            0.0,
            x_norm @ self.w0.astype(np.float32, copy=False).T
            + self.b0.astype(np.float32, copy=False),
        )
        h2 = np.maximum(
            0.0,
            h1 @ self.w1.astype(np.float32, copy=False).T
            + self.b1.astype(np.float32, copy=False),
        )
        y_norm = (
            h2 @ self.w2.astype(np.float32, copy=False).T
            + self.b2.astype(np.float32, copy=False)
        )
        out_low = np.float32(self.out_low)
        out_high = np.float32(self.out_high)
        y = float(y_norm.reshape(-1)[0] * (out_high - out_low) + out_low)
        if not math.isfinite(y):
            raise HydraulicError(f"Predicted Head_required is non-finite: {y}")
        return y

    def save_npz(self, path: Path) -> Path:
        self.validate()
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            w0=self.w0.astype(np.float32),
            b0=self.b0.astype(np.float32),
            w1=self.w1.astype(np.float32),
            b1=self.b1.astype(np.float32),
            w2=self.w2.astype(np.float32),
            b2=self.b2.astype(np.float32),
            in_min=self.in_min.astype(np.float32),
            in_max=self.in_max.astype(np.float32),
            out_low=np.array(self.out_low, dtype=np.float32),
            out_high=np.array(self.out_high, dtype=np.float32),
            source_sha256=np.array(self.source_sha256),
        )
        return path

    @classmethod
    def load_npz(cls, path: Path, *, expected_source_sha256: str | None = None) -> "HeadMLPParams":
        if not path.is_file():
            raise ModelUnavailableError(f"MODEL_UNAVAILABLE: missing NPZ file {path}")
        with np.load(path, allow_pickle=False) as data:
            params = cls(
                w0=np.asarray(data["w0"], dtype=np.float32),
                b0=np.asarray(data["b0"], dtype=np.float32),
                w1=np.asarray(data["w1"], dtype=np.float32),
                b1=np.asarray(data["b1"], dtype=np.float32),
                w2=np.asarray(data["w2"], dtype=np.float32),
                b2=np.asarray(data["b2"], dtype=np.float32),
                in_min=np.asarray(data["in_min"], dtype=np.float32),
                in_max=np.asarray(data["in_max"], dtype=np.float32),
                out_low=float(np.asarray(data["out_low"]).reshape(-1)[0]),
                out_high=float(np.asarray(data["out_high"]).reshape(-1)[0]),
                source_sha256=str(np.asarray(data["source_sha256"]).item())
                if "source_sha256" in data
                else "",
            )
        if expected_source_sha256 and params.source_sha256 != expected_source_sha256:
            raise ModelUnavailableError(
                f"MODEL_UNAVAILABLE: source SHA-256 mismatch "
                f"(got {params.source_sha256!r}, expected {expected_source_sha256!r})"
            )
        params.validate()
        return params


def extract_head_mlp_safely(
    pth_path: Path,
    *,
    expected_sha256: str = PINNED_MLP_SHA256,
) -> HeadMLPParams:
    """Safely extract numeric float32 tensors from PyTorch ZIP archive without pickle.load.

    Reads ONLY raw little-endian float32 storage entries (mlp3/data/0..9).
    Never calls torch.load, pickle.load, or executes serialized Python objects.
    """
    if not pth_path.is_file():
        raise ModelUnavailableError(f"MODEL_UNAVAILABLE: upstream file not found: {pth_path}")
    actual_sha = sha256_file(pth_path)
    if actual_sha != expected_sha256:
        raise ModelUnavailableError(
            f"MODEL_UNAVAILABLE: checksum mismatch for {pth_path} "
            f"(actual={actual_sha}, expected={expected_sha256})"
        )
    if not zipfile.is_zipfile(pth_path):
        raise ModelUnavailableError(f"MODEL_UNAVAILABLE: {pth_path} is not a ZIP archive")

    extracted: dict[str, np.ndarray] = {}
    with zipfile.ZipFile(pth_path, "r") as zf:
        names = set(zf.namelist())
        for key, member, shape, expected_bytes in _STORAGE_SPEC:
            if member not in names:
                raise ModelUnavailableError(
                    f"MODEL_UNAVAILABLE: missing archive entry {member!r}"
                )
            raw = zf.read(member)
            if len(raw) != expected_bytes:
                raise ModelUnavailableError(
                    f"MODEL_UNAVAILABLE: byte length mismatch for {member!r} "
                    f"(got {len(raw)}, expected {expected_bytes})"
                )
            arr = np.frombuffer(raw, dtype="<f4").copy()
            extracted[key] = arr.reshape(shape) if shape else arr

    params = HeadMLPParams(
        w0=extracted["w0"],
        b0=extracted["b0"],
        w1=extracted["w1"],
        b1=extracted["b1"],
        w2=extracted["w2"],
        b2=extracted["b2"],
        in_min=extracted["in_min"],
        in_max=extracted["in_max"],
        out_low=float(extracted["out_low"].reshape(-1)[0]),
        out_high=float(extracted["out_high"].reshape(-1)[0]),
        source_sha256=actual_sha,
    )
    params.validate()
    return params


class DynamicHeadController:
    """Stateful, causal hydraulic-head resolver isolating internal power state.

    - ``mode='recorded_head'``: returns ``recorded_head_m`` unchanged (default).
    - ``mode='dynamic_head'``: computes Mcw from previous-step P_chillers_sum
      and predicts Head_required via validated non-pickle HeadMLPParams.
    - Explicit ``explicit_head_override_m`` always takes precedence (matching
      upstream testcase.py:368-370).
    - Internal power state is NEVER exposed to runtime predictor observations.
    """

    def __init__(
        self,
        *,
        mode: str = "recorded_head",
        params: HeadMLPParams | None = None,
    ) -> None:
        if mode not in ALLOWED_HEAD_MODES:
            raise HydraulicError(
                f"Unsupported hydraulic mode {mode!r}; allowed={ALLOWED_HEAD_MODES}"
            )
        if mode == "dynamic_head" and params is None:
            raise ModelUnavailableError(
                "MODEL_UNAVAILABLE: dynamic_head mode requires validated HeadMLPParams"
            )
        if params is not None:
            params.validate()
        self.mode = mode
        self._params = params
        self._prev_p_chillers_sum_w: float = 0.0
        self._power_state_available: bool = True

    @property
    def prev_p_chillers_sum_w(self) -> float:
        return self._prev_p_chillers_sum_w

    def reset(self) -> None:
        """Reset internal chiller power state to 0.0 W (testcase.py:121)."""
        self._prev_p_chillers_sum_w = 0.0
        self._power_state_available = True

    def update_power_from_evaluator(self, raw_outputs: Mapping[str, Any]) -> None:
        """Update lagged P_chillers_sum exclusively from end-of-step raw outputs."""
        self._prev_p_chillers_sum_w = extract_power_sum_w(raw_outputs)
        self._power_state_available = True

    def resolve_head_required(
        self,
        *,
        inputs: Mapping[str, Any],
        disturbance: Mapping[str, Any],
        recorded_head_m: float,
        explicit_head_override_m: float | None = None,
    ) -> float:
        """Resolve Head_required for the current control step."""
        if explicit_head_override_m is not None:
            return _finite_float(explicit_head_override_m, "explicit_head_override_m")
        if self.mode == "recorded_head":
            return _finite_float(recorded_head_m, "recorded_head_m")

        if not self._power_state_available:
            raise HydraulicError("Unavailable lagged chiller power state for dynamic_head")
        if self._params is None:
            raise ModelUnavailableError("MODEL_UNAVAILABLE: missing HeadMLPParams")

        mchw = _finite_float(disturbance["Mchw"], "Mchw")
        tchw_r = _finite_float(disturbance["Tchw_r"], "Tchw_r")
        tchws_set = _finite_float(inputs["Tchws_set_CHI"], "Tchws_set_CHI")
        mcw_kg_s = compute_mcw_kg_s(
            mchw, self._prev_p_chillers_sum_w, tchw_r, tchws_set
        )
        mcw_m3s = mcw_to_head_input(mcw_kg_s)
        chiller_n, hex_n, ct_valve_n = compute_component_counts(inputs)
        return self._params.predict(chiller_n, hex_n, ct_valve_n, mcw_m3s)
