"""FMPy FMI 2.0 co-simulation adapter for AlphaDataCenterCooling."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any, Mapping, Sequence

COMMUNICATION_INTERVAL_S = 300.0
DEFAULT_MANIFEST_PATH = Path(__file__).resolve().parent.parent / "data" / "alpha_resources.json"

DISTURBANCE_VARS = ("Twb_outside", "Mchw", "Tchw_r")
HEAD_REQUIRED_VAR = "Head_required"
CLEAN_OUTPUT_VARS = (
    "Tchw_supply",
    "Tcw_supply",
    "Tcw_returnPipe",
    "VolumeFlowRate_cw",
)
FMI2_STATUS_NAMES = {
    0: "fmi2OK",
    1: "fmi2Warning",
    2: "fmi2Discard",
    3: "fmi2Error",
    4: "fmi2Fatal",
    5: "fmi2Pending",
}


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute the SHA-256 hex digest of a file using streaming reads."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(manifest_path: str | Path = DEFAULT_MANIFEST_PATH) -> dict[str, Any]:
    """Load the pinned Alpha resource manifest JSON."""
    path = Path(manifest_path)
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def verify_resource_hashes(
    alpha_dir: str | Path,
    manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
) -> dict[str, Any]:
    """Verify required upstream input files exist and match pinned SHA-256 hashes."""
    alpha_path = Path(alpha_dir)
    manifest = load_manifest(manifest_path)
    required_inputs = manifest.get("required_inputs", {})
    if not required_inputs:
        raise ValueError(f"Manifest has no required_inputs: {manifest_path}")

    for rel_path, meta in required_inputs.items():
        file_path = alpha_path / rel_path
        if not file_path.is_file():
            raise FileNotFoundError(f"Missing required Alpha input: {file_path}")
        expected_hash = meta["sha256"].lower()
        actual_hash = sha256_file(file_path)
        if actual_hash != expected_hash:
            raise ValueError(
                f"SHA-256 mismatch for {rel_path}: "
                f"expected {expected_hash}, got {actual_hash}"
            )
    return manifest


def _load_rows_by_time(csv_path: Path, timestamps: set[float]) -> dict[float, dict[str, float]]:
    """Load only the requested timestamp rows from a CSV file keyed by 'time'."""
    rows: dict[float, dict[str, float]] = {}
    if not timestamps:
        return rows
    remaining = set(timestamps)
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "time" not in reader.fieldnames:
            raise ValueError(f"CSV missing 'time' column: {csv_path}")
        for raw_row in reader:
            t = float(raw_row["time"])
            if t in remaining:
                rows[t] = {k: float(v) for k, v in raw_row.items() if k != "time"}
                remaining.remove(t)
                if not remaining:
                    break
    if remaining:
        missing = sorted(remaining)
        raise KeyError(f"Timestamps {missing} not found in {csv_path}")
    return rows


def load_recorded_window(
    alpha_dir: str | Path,
    timestamps: Sequence[float],
) -> tuple[dict[float, dict[str, float]], dict[float, dict[str, float]]]:
    """Load recorded actions (incl. Head_required) and disturbances for given timestamps."""
    alpha_path = Path(alpha_dir)
    target_times = {float(t) for t in timestamps}
    actions_csv = alpha_path / "Resources" / "Initialization_actions.csv"
    disturbances_csv = alpha_path / "Resources" / "Disturbance.csv"
    actions_by_time = _load_rows_by_time(actions_csv, target_times)
    disturbances_by_time = _load_rows_by_time(disturbances_csv, target_times)
    return actions_by_time, disturbances_by_time


def fmi_status_label(status: int) -> str:
    """Return the human-readable FMI 2.0 status label."""
    return FMI2_STATUS_NAMES.get(int(status), f"unknown({status})")


class AlphaFMUAdapter:
    """Minimal FMI 2.0 co-simulation adapter using FMPy.

    Clean runtime observations (`observe()`) are exposed separately from raw
    evaluator outputs (`evaluator_snapshot()`).
    """

    def __init__(
        self,
        alpha_dir: str | Path,
        manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
        step_size: float = COMMUNICATION_INTERVAL_S,
        tolerance: float = 1e-3,
        instance_name: str = "alpha_c01",
    ) -> None:
        self.alpha_dir = Path(alpha_dir)
        self.manifest_path = Path(manifest_path)
        self.manifest = verify_resource_hashes(self.alpha_dir, self.manifest_path)

        expected_step = float(self.manifest["communication_interval_s"])
        if float(step_size) != expected_step:
            raise ValueError(
                f"Expected communication interval {expected_step}s, got {step_size}s"
            )
        self.step_size = float(step_size)
        self.tolerance = float(tolerance)
        self.instance_name = instance_name

        self.fmu_path = self.alpha_dir / "Resources" / "AlphaDataCenterCooling_FMU.fmu"
        self._unzip_dir: str | None = None
        self._fmu: Any = None
        self._fmu_initialized: bool = False
        self._real_input_vrs: dict[str, int] = {}
        self._bool_input_vrs: dict[str, int] = {}
        self._real_output_vrs: dict[str, int] = {}
        self._units: dict[str, str | None] = {}

        self._recorded_actions: dict[float, dict[str, float]] = {}
        self._recorded_disturbances: dict[float, dict[str, float]] = {}

        self.current_time: float = 0.0
        self.last_status: int | None = None
        self._last_disturbance: dict[str, float] = {}
        self._last_raw_outputs: dict[str, float] = {}
        self._clean_observation: dict[str, float] = {}

        self._load_schema_and_extract()

    def _load_schema_and_extract(self) -> None:
        """Inspect modelDescription.xml and extract the FMU archive."""
        from fmpy import extract, read_model_description

        model_description = read_model_description(str(self.fmu_path))
        if model_description.fmiVersion != "2.0":
            raise ValueError(
                f"Expected FMI 2.0 FMU, got {model_description.fmiVersion}"
            )
        if model_description.coSimulation is None:
            raise ValueError("FMU does not expose an FMI 2.0 Co-Simulation interface")

        expected_guid = self.manifest.get("guid")
        if expected_guid and model_description.guid != expected_guid:
            raise ValueError(
                f"FMU GUID mismatch: expected {expected_guid}, got {model_description.guid}"
            )

        self._model_description = model_description
        self._real_input_vrs.clear()
        self._bool_input_vrs.clear()
        self._real_output_vrs.clear()
        self._units.clear()

        for var in model_description.modelVariables:
            self._units[var.name] = getattr(var, "unit", None)
            if var.causality == "input":
                if var.type == "Real":
                    self._real_input_vrs[var.name] = int(var.valueReference)
                elif var.type == "Boolean":
                    self._bool_input_vrs[var.name] = int(var.valueReference)
                else:
                    raise ValueError(
                        f"Unsupported FMU input type {var.type!r} for {var.name}"
                    )
            elif var.causality == "output":
                if var.type != "Real":
                    raise ValueError(
                        f"Unsupported FMU output type {var.type!r} for {var.name}"
                    )
                self._real_output_vrs[var.name] = int(var.valueReference)

        self._unzip_dir = extract(str(self.fmu_path))

    def _instantiate_fmu(self) -> None:
        """Create a fresh FMU2Slave instance."""
        from fmpy.fmi2 import FMU2Slave

        self._release_fmu_instance()
        assert self._unzip_dir is not None
        self._fmu = FMU2Slave(
            guid=self._model_description.guid,
            unzipDirectory=self._unzip_dir,
            modelIdentifier=self._model_description.coSimulation.modelIdentifier,
            instanceName=self.instance_name,
        )
        self._fmu.instantiate()

    def _release_fmu_instance(self) -> None:
        if self._fmu is not None:
            if self._fmu_initialized:
                try:
                    self._fmu.terminate()
                except Exception:
                    pass
            try:
                self._fmu.freeInstance()
            except Exception:
                pass
            self._fmu = None
            self._fmu_initialized = False

    def close(self) -> None:
        """Release the FMU instance and remove the temporary extraction directory."""
        self._release_fmu_instance()
        if self._unzip_dir is not None:
            shutil.rmtree(self._unzip_dir, ignore_errors=True)
            self._unzip_dir = None

    def __enter__(self) -> "AlphaFMUAdapter":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _ensure_recorded_timestamps(self, timestamps: Sequence[float]) -> None:
        missing = [
            float(t)
            for t in timestamps
            if float(t) not in self._recorded_actions
            or float(t) not in self._recorded_disturbances
        ]
        if missing:
            actions, disturbances = load_recorded_window(self.alpha_dir, missing)
            self._recorded_actions.update(actions)
            self._recorded_disturbances.update(disturbances)

    def _compose_inputs(
        self,
        timestamp: float,
        action: Mapping[str, float] | None = None,
        disturbance: Mapping[str, float] | None = None,
        head_required: float | None = None,
    ) -> tuple[dict[str, float], dict[str, float]]:
        self._ensure_recorded_timestamps([timestamp])
        combined = dict(self._recorded_actions[timestamp])
        dist = dict(self._recorded_disturbances[timestamp])

        if action is not None:
            for key, value in action.items():
                combined[key] = float(value)
        if head_required is not None:
            combined[HEAD_REQUIRED_VAR] = float(head_required)
        if disturbance is not None:
            for key, value in disturbance.items():
                dist[key] = float(value)

        for key in DISTURBANCE_VARS:
            combined[key] = float(dist[key])

        expected_keys = set(self._real_input_vrs) | set(self._bool_input_vrs)
        missing_keys = sorted(expected_keys - set(combined))
        if missing_keys:
            raise ValueError(f"Missing FMU inputs at t={timestamp}s: {missing_keys}")
        return combined, dist

    def _apply_inputs(self, values: Mapping[str, float]) -> None:
        if self._real_input_vrs:
            real_names = sorted(self._real_input_vrs)
            real_vrs = [self._real_input_vrs[name] for name in real_names]
            real_vals = [float(values[name]) for name in real_names]
            self._fmu.setReal(real_vrs, real_vals)

        if self._bool_input_vrs:
            bool_names = sorted(self._bool_input_vrs)
            bool_vrs = [self._bool_input_vrs[name] for name in bool_names]
            bool_vals = [bool(round(values[name])) for name in bool_names]
            self._fmu.setBoolean(bool_vrs, bool_vals)

    def _do_step(self, current_time: float, step_size: float) -> int:
        from fmpy.fmi2 import fmi2OK, fmi2True, fmi2Warning

        status = int(
            self._fmu.fmi2DoStep(
                self._fmu.component,
                float(current_time),
                float(step_size),
                fmi2True,
            )
        )
        self.last_status = status
        if status not in (fmi2OK, fmi2Warning):
            raise RuntimeError(
                f"FMU doStep failed at t={current_time}s (+{step_size}s): "
                f"status={status} ({fmi_status_label(status)})"
            )
        return status

    def _read_outputs(self, timestamp: float, disturbance: Mapping[str, float]) -> None:
        out_names = sorted(self._real_output_vrs)
        out_vrs = [self._real_output_vrs[name] for name in out_names]
        out_vals = self._fmu.getReal(out_vrs)
        raw = {name: float(val) for name, val in zip(out_names, out_vals)}

        self.current_time = float(timestamp)
        self._last_disturbance = {k: float(disturbance[k]) for k in DISTURBANCE_VARS}
        self._last_raw_outputs = raw

        clean: dict[str, float] = {"time_s": self.current_time}
        for name in CLEAN_OUTPUT_VARS:
            clean[name] = raw[name]
        for name in DISTURBANCE_VARS:
            clean[name] = self._last_disturbance[name]
        self._clean_observation = clean

    def reset(
        self,
        start_time: float = 300.0,
        warmup: bool = True,
        preload_steps: int = 3,
    ) -> dict[str, float]:
        """Reset and initialize the FMU, optionally executing a 300s warm-up step.

        When `warmup=True` and `start_time > 0`, initialization starts at
        `start_time - 300.0` and advances one 300-second communication step to
        `start_time`, matching upstream Alpha `testcase.py`.
        """
        start_time = float(start_time)
        if start_time < 0.0 or start_time % self.step_size != 0.0:
            raise ValueError(
                f"start_time must be non-negative and a multiple of {self.step_size}s; "
                f"got {start_time}s"
            )

        do_warmup = bool(warmup and start_time > 0.0)
        init_time = start_time - self.step_size if do_warmup else start_time

        preload = [init_time]
        if do_warmup:
            preload.append(start_time)
        for i in range(max(0, int(preload_steps))):
            preload.append(start_time + i * self.step_size)
        self._ensure_recorded_timestamps(preload)

        self._instantiate_fmu()
        self._fmu.setupExperiment(
            tolerance=self.tolerance,
            startTime=init_time,
        )
        init_inputs, init_dist = self._compose_inputs(init_time)
        self._fmu.enterInitializationMode()
        self._apply_inputs(init_inputs)
        self._fmu.exitInitializationMode()
        self._fmu_initialized = True

        if do_warmup:
            self._apply_inputs(init_inputs)
            self._do_step(init_time, self.step_size)
            self._read_outputs(start_time, init_dist)
        else:
            from fmpy.fmi2 import fmi2OK

            self.last_status = fmi2OK
            self._read_outputs(init_time, init_dist)

        return self.observe()

    def step(
        self,
        action: Mapping[str, float] | None = None,
        disturbance: Mapping[str, float] | None = None,
        head_required: float | None = None,
    ) -> dict[str, float]:
        """Advance the FMU by one 300-second communication interval."""
        if self._fmu is None:
            raise RuntimeError("Adapter must be reset() before calling step()")

        t_now = self.current_time
        inputs, dist = self._compose_inputs(
            t_now,
            action=action,
            disturbance=disturbance,
            head_required=head_required,
        )
        self._apply_inputs(inputs)
        self._do_step(t_now, self.step_size)
        self._read_outputs(t_now + self.step_size, dist)
        return self.observe()

    def observe(self) -> dict[str, float]:
        """Return only the clean runtime observation subset."""
        if not self._clean_observation:
            raise RuntimeError("No observation available; call reset() first")
        return dict(self._clean_observation)

    def evaluator_snapshot(self) -> dict[str, Any]:
        """Return raw FMU outputs and FMI status separately from observe()."""
        if not self._last_raw_outputs:
            raise RuntimeError("No evaluator snapshot available; call reset() first")
        return {
            "time_s": self.current_time,
            "fmi_status": self.last_status,
            "fmi_status_label": (
                fmi_status_label(self.last_status)
                if self.last_status is not None
                else None
            ),
            "raw_outputs": dict(self._last_raw_outputs),
        }
