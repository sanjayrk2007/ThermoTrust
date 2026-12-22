"""C03 exploratory, observation-only shadow pilot. No autonomous actuation."""
import argparse
import json
import math
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.c01_pilot import (SETPOINT_HIGH_K, SETPOINT_LOW_K, SETPOINT_VAR,
                                   WINDOW_A, WINDOW_B)
from experiments.c02_pilot import DISJOINT_WINDOWS
from models.c02_pilot import CANDIDATE_ACTION_COL, DEFAULT_TARGETS, SENSOR_CHANNELS
from plant.adapter import AlphaFMUAdapter, verify_resource_hashes

ACTIONS = (SETPOINT_LOW_K, SETPOINT_HIGH_K)
HYP = {"H0_full": None, **{f"H_omit_{s}": s for s in SENSOR_CHANNELS}}
MIN_ROWS = 19  # exploratory rank resolution for 95%, not independent episodes
OUT = Path("artifacts/c03")


def features(frame, omit):
    # Same lag convention as C02. No control history or hydraulic proxies.
    cols = [s for s in SENSOR_CHANNELS if s != omit]
    return np.column_stack([frame[cols].shift(i).to_numpy() for i in range(3)])[2:]


def validate(episodes):
    seen = set()
    for df in episodes:
        times = df.obs_time_s.to_numpy()
        if (len(df) < 4 or not np.all(np.diff(times) == 300)
                or seen.intersection(times) or not np.isfinite(df.to_numpy()).all()):
            raise ValueError("invalid or overlapping episodes")
        seen.update(times)


def audit(episodes):
    fit, cal, test = episodes
    validate(episodes)
    actions = [d[CANDIDATE_ACTION_COL].to_numpy()[3:] for d in episodes]
    labels = [d[list(DEFAULT_TARGETS)].to_numpy()[3:] for d in episodes]
    persist = test[list(DEFAULT_TARGETS)].to_numpy()[2:-1]
    models, records = {}, []
    for name, omit in HYP.items():
        X = [np.column_stack((features(d, omit)[:-1], a))
             for d, a in zip(episodes, actions)]
        model = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(X[0], labels[0])
        predictions = [model.predict(x) for x in X[1:]]
        for a in ACTIONS:
            train, calibration, evaluation = [v == a for v in actions]
            n, m, k = map(int, map(sum, (train, calibration, evaluation)))
            residuals = abs(labels[1][calibration] - predictions[0][calibration])
            rank = math.ceil(.95 * (m + 1))
            radius = None
            if min(n, m) >= MIN_ROWS and rank <= m:
                radius = np.sort(residuals, axis=0)[rank - 1]
                domain = X[0][train, :-1]
                models[name, a] = (model, radius, domain.min(0), domain.max(0))
            for j, target in enumerate(DEFAULT_TARGETS):
                row = dict(target=target, hypothesis=name, action_k=a, fit=n,
                           calibration=m, evaluation=k, supported=radius is not None,
                           width_k=None if radius is None else 2 * radius[j])
                if k:
                    truth = labels[2][evaluation, j]
                    errors = abs(truth - predictions[1][evaluation, j])
                    row.update(mae_k=errors.mean(), rmse_k=np.sqrt((errors**2).mean()),
                               persistence_mae_k=abs(truth - persist[evaluation, j]).mean())
                    if n:
                        baseline = a if j == 0 else labels[0][train, j].mean()
                        row["action_only_mae_k"] = abs(truth - baseline).mean()
                    if radius is not None:
                        row["coverage"] = (errors <= radius[j]).mean()
                records.append(row)
    return models, pd.DataFrame(records)


def screen(history, models, limits):
    """Reject whenever any required hypothesis, target or bound is absent."""
    if not limits or set(limits) != set(DEFAULT_TARGETS):
        return [], {"all": "missing limits"}
    bounds = np.array([limits[t] for t in DEFAULT_TARGETS], dtype=float)
    if (bounds.shape != (3, 2) or not np.isfinite(bounds).all()
            or np.any(bounds[:, 0] >= bounds[:, 1])):
        return [], {"all": "invalid limits"}
    if (len(history) != 3 or not set(SENSOR_CHANNELS).issubset(history)
            or not np.isfinite(history[list(SENSOR_CHANNELS)].to_numpy()).all()):
        return [], {"all": "invalid observation"}
    accepted, reasons = [], {}
    for a in ACTIONS:
        failures = {}
        for name, omit in HYP.items():
            if (name, a) not in models:
                failures[name] = "insufficient support"
                continue
            model, radius, low, high = models[name, a]
            x = features(history, omit)[0]
            if not ((low <= x) & (x <= high)).all():
                failures[name] = "outside fit range"
                continue
            y = model.predict(np.r_[x, a][None, :])[0]
            if not (np.isfinite(radius).all() and (radius >= 0).all()
                    and (y - radius >= bounds[:, 0]).all()
                    and (y + radius <= bounds[:, 1]).all()):
                failures[name] = "interval outside limits"
        if failures:
            reasons[str(a)] = failures
        else:
            accepted.append(a)
    return accepted, reasons


def fallback(adapter, alerts):
    start = perf_counter()
    alerts.append("ABSTAIN: release override to recorded simulator controls")
    alert_s = perf_counter() - start
    obs = adapter.step()
    return dict(alert_s=alert_s, response_wall_s=perf_counter() - start,
                fmi_status=adapter.last_status, response_sim_s=300,
                observed_k={t: obs[t] for t in DEFAULT_TARGETS})


def replay(adapter, models, config):
    start = perf_counter()
    adapter.reset(start_time=DISJOINT_WINDOWS[2][1], warmup=True, preload_steps=288)
    result = dict(init_s=perf_counter() - start, warmup_status=adapter.last_status)
    counts, history, alerts = Counter(), [], []
    for i in range(288):
        if i == 60:
            frame = pd.DataFrame(history[-3:])
            tick = perf_counter()
            result["schema_only"] = screen(frame, models, config["observation_box_k"])
            result["screen_s"] = perf_counter() - tick
            tick = perf_counter()
            result["operating"] = screen(frame, models, config["approved_operating_limits_k"])
            result["decision_s"] = perf_counter() - tick
            result["invalid"] = screen(frame.drop(columns="Mchw"), models,
                                       config["observation_box_k"])
            result["fallback"] = fallback(adapter, alerts)
        else:
            adapter.step()
        counts[adapter.last_status] += 1
        history.append(adapter.observe())
    result.update(status_counts=dict(counts), alerts=alerts, episode_s=perf_counter() - start)
    return result


def paired_response(folder):
    """Compare the two C01 interventions to nominal repeatability, by target."""
    runs = [pd.read_csv(folder / f"{name}.csv",
                        usecols=["obs_time_s", CANDIDATE_ACTION_COL, *DEFAULT_TARGETS])
            for name in ("nominal_1", "nominal_2", "pair_low_high", "pair_high_low")]
    for df in runs:
        if (len(df) != 288 or not np.isfinite(df.to_numpy()).all()
                or not df.obs_time_s.equals(runs[0].obs_time_s)
                or not np.all(np.diff(df.obs_time_s) == 300)):
            raise ValueError("invalid C01 pair")
    result = {}
    for label, (start, end), expected in (("A", WINDOW_A, ACTIONS),
                                          ("B", WINDOW_B, ACTIONS[::-1])):
        window = slice(start, end + 1)
        for run, a in zip(runs[2:], expected):
            if not (run[CANDIDATE_ACTION_COL].iloc[window] == a).all():
                raise ValueError("unexpected intervention")
        for target in DEFAULT_TARGETS:
            noise = float(abs(runs[0][target] - runs[1][target]).max())
            delta = float((runs[3][target] - runs[2][target]).iloc[window].mean())
            result[f"{label}_{target}"] = dict(noise_max_k=noise, signed_mean_k=delta,
                                               above_noise=abs(delta) > noise)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--alpha", type=Path, default=Path("upstream/alpha"))
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(Path("configs/plant.yaml").read_text())
    manifest = verify_resource_hashes(args.alpha)
    if (manifest["source_revision"] != config["alpha_revision"]
            or tuple(config["candidates_k"]) != ACTIONS or config["action"] != SETPOINT_VAR
            or config["approved_operating_limits_k"] is not None):
        raise ValueError("C03 pinned shadow configuration required")
    if args.preflight:
        from experiments.c01_pilot import _verify_source_window
        for name, start in DISJOINT_WINDOWS:
            actions, summary = _verify_source_window(args.alpha, start, 288)
            eligible = Counter(actions[start + i * 300][SETPOINT_VAR] for i in range(3, 288))
            print(name, summary["chiller_patterns"], summary["recorded_setpoint_counts"],
                  "eligible", {a: eligible[a] for a in ACTIONS})
        return
    responses = paired_response(Path("artifacts/c01/observations"))
    episodes = []
    for name, start in DISJOINT_WINDOWS:
        df = pd.read_csv(Path("artifacts/c02/disjoint_obs") / f"{name}.csv",
                         usecols=["obs_time_s", CANDIDATE_ACTION_COL, *SENSOR_CHANNELS])
        if not np.array_equal(df.obs_time_s, start + 300 * np.arange(1, 289)):
            raise ValueError(f"unexpected timestamps in {name}")
        episodes.append(df)
    models, metrics = audit(episodes)
    OUT.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(OUT / "metrics.csv", index=False)
    with AlphaFMUAdapter(alpha_dir=args.alpha) as adapter:
        report = replay(adapter, models, config)
    report["paired"] = responses
    print(json.dumps(report, indent=2, allow_nan=False))
    (OUT / "shadow.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    if report["warmup_status"] != 0 or report["status_counts"] != {0: 288}:
        raise RuntimeError("non-OK FMI status")


if __name__ == "__main__":
    main()
