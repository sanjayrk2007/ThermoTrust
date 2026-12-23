"""C05 one-step features. Only observation fields are eligible predictors."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from models.c02_pilot import CANDIDATE_ACTION_COL, SENSOR_CHANNELS

TARGETS = ("Tcw_returnPipe", "Tcw_supply", "Tchw_supply")
SUBSETS = {"H0_full": None, **{f"H_omit_{s}": s for s in SENSOR_CHANNELS}}
COMMAND = "Tchws_set_CHI_commanded"


def validate_clock(frame, window, mode, start, steps=288):
    """Do this before any lagging. A reset or a gap starts a new episode."""
    if len(frame) != steps or frame.columns.has_duplicates:
        raise ValueError("invalid observation shape")
    idx = np.arange(steps)
    for col, expected in (
        ("source_window_id", [window] * steps),
        ("schedule_mode", [mode] * steps),
        ("step_idx", idx),
        ("action_time_s", start + idx * 300),
        ("obs_time_s", start + (idx + 1) * 300),
    ):
        if not np.array_equal(frame[col].to_numpy(), expected):
            raise ValueError(f"mixed or misaligned episode: {col}")


def histories(frame, candidates, omit=None):
    """X for origins 2..N-1. Supply one proposed command per origin.

    A quality column named <sensor>_valid is an optional *observable* 0/1
    signal. There is no inferred health label. Invalid values stay NaN
    until transformation. Metadata and arbitrary extra columns are ignored.
    """
    if omit is not None and omit not in SENSOR_CHANNELS:
        raise ValueError("unknown omission")
    n = len(frame)
    if n < 3:
        raise ValueError("need three observations")
    validate_clock(
        frame,
        frame.source_window_id.iloc[0],
        frame.schedule_mode.iloc[0],
        frame.action_time_s.iloc[0],
        n,
    )
    action = np.asarray(candidates, dtype=float)
    if action.shape != (n - 2,) or not np.isfinite(action).all():
        raise ValueError("one finite candidate per origin")
    values = {}
    for sensor in SENSOR_CHANNELS:
        if sensor == omit:
            continue
        raw = frame[sensor].to_numpy(dtype=float, na_value=np.nan)
        missing = ~np.isfinite(raw)
        flag = sensor + "_valid"
        good = (
            frame[flag].eq(1).fillna(False).to_numpy(dtype=bool)
            if flag in frame
            else np.ones(n, dtype=bool)
        )
        valid = good & ~missing
        for lag in range(3):
            sl = slice(2 - lag, n - lag)
            key = f"{sensor}_lag{lag}"
            values[key] = np.where(valid[sl], raw[sl], np.nan)
            values[key + "_missing"] = missing[sl]
            values[key + "_valid"] = valid[sl]
    # Head and all hydraulic/heat proxies are excluded in every subset.
    previous = frame[CANDIDATE_ACTION_COL].to_numpy(dtype=float)[2:]
    if not np.isfinite(previous).all():
        raise ValueError("invalid previous control")
    values["previous_applied_k"] = previous
    values["candidate_k"] = action
    return pd.DataFrame(values, index=pd.Index(frame.obs_time_s.iloc[2:], name="origin_s"))


@dataclass(frozen=True)
class Episode:
    episode_id: str
    window: str
    subset: str
    x: pd.DataFrame
    y: pd.DataFrame


def build_episode(frame, episode_id, spec, subset="H0_full"):
    """Replay observed commands only. Labels are separate offline data."""
    window = spec["source_window_id"]
    if episode_id != spec["episode_id"] or spec["split"] not in ("train", "tune", "calibration"):
        raise ValueError("ineligible episode")
    validate_clock(frame, window, spec["schedule_mode"], spec["start_time_s"])
    if not np.array_equal(frame[COMMAND], frame[CANDIDATE_ACTION_COL]):
        raise ValueError("logged command differs from applied action")
    x = histories(frame.iloc[:-1], frame[COMMAND].iloc[3:], SUBSETS[subset])
    y = frame.iloc[3:][list(TARGETS)].copy()
    y.index = pd.Index(frame.obs_time_s.iloc[3:], name="target_s")
    return Episode(episode_id, window, subset, x, y)


@dataclass(frozen=True)
class Preprocessor:
    subset: str
    center: pd.Series
    scale: pd.Series

    @classmethod
    def fit(cls, batches, specs):
        """Require the complete frozen training membership, once each."""
        batches = list(batches)
        expected = {k for k, v in specs.items() if v["split"] == "train"}
        if (
            not batches
            or len(batches) != len(expected)
            or {b.episode_id for b in batches} != expected
        ):
            raise ValueError("training set mismatch")
        for b in batches:
            spec = specs[b.episode_id]
            if (
                b.window != spec["source_window_id"]
                or b.subset != batches[0].subset
                or not b.x.columns.equals(batches[0].x.columns)
                or not np.array_equal(b.x.index, spec["start_time_s"] + np.arange(3, 288) * 300)
            ):
                raise ValueError("inconsistent training episode")
        x = pd.concat([b.x for b in sorted(batches, key=lambda e: e.episode_id)])
        center = x.mean().astype(float)
        scale = x.std(ddof=0).astype(float).replace(0, 1)
        if not np.isfinite(center).all() or not np.isfinite(scale).all():
            raise ValueError("unobserved training feature")
        masks = center.index.str.endswith(("_missing", "_valid"))
        center.loc[masks], scale.loc[masks] = 0.0, 1.0
        return cls(batches[0].subset, center, scale)

    def transform(self, x):
        if not x.columns.equals(self.center.index):
            raise ValueError("wrong feature schema")
        return (x.astype(float).fillna(self.center) - self.center) / self.scale
