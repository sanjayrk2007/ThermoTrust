"""Post-replay threshold diagnostics. Never issue or modify plant commands."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from experiments.c03_pilot import (DEFAULT_TARGETS, DISJOINT_WINDOWS, ACTIONS,
                                   HYP, SENSOR_CHANNELS, features, audit)
from models.c02_pilot import CANDIDATE_ACTION_COL


def episode_radius(scores, coverage=.95, minimum=40):
    """One maximum normalized error per independent episode, keyed by ID."""
    values = np.asarray(list(scores.values()), dtype=float)
    n = len(values)
    k = math.ceil((n + 1) * coverage)
    if (n < minimum or not 1 <= k <= n or values.ndim != 1
            or not np.isfinite(values).all() or (values < 0).any()):
        return None
    return float(np.sort(values)[k - 1])


def thermal_metrics(kelvin, upper_c):
    x = np.asarray(kelvin, dtype=float)
    if not np.isfinite(x).all() or not math.isfinite(upper_c) or not x.size:
        raise ValueError("invalid temperature")
    excess = np.maximum(x - (upper_c + 273.15), 0)
    return dict(above_steps=int((excess > 0).sum()), minutes=int((excess > 0).sum()) * 5,
                degree_minutes=float(excess.sum() * 5), peak_excess_c=float(excess.max()))


def upper_screen(day, models, channel, upper_c):
    """One-step diagnostics only. No action issued, no counterfactual scoring."""
    j = DEFAULT_TARGETS.index(channel)
    if not math.isfinite(upper_c):
        raise ValueError("invalid ceiling")
    report = {}
    for a in ACTIONS:
        eligible = np.ones(len(day)-3, dtype=bool)
        upper = []
        for name, omit in HYP.items():
            if (name, a) not in models:
                eligible[:] = False
                break
            model, radius, low, high = models[name, a]
            x = features(day, omit)[:-1]
            eligible &= ((low <= x) & (x <= high)).all(axis=1)
            y = model.predict(np.column_stack((x, np.full(len(x), a))))[:, j]
            if not np.isfinite(radius[j]) or radius[j] < 0:
                eligible[:] = False
                break
            upper.append(y + radius[j])
        count = None
        if len(upper) == len(HYP):
            envelope = np.max(upper, axis=0)
            below = np.isfinite(envelope) & (envelope <= upper_c + 273.15)
            count = int(below.sum())
            eligible &= below
        report[str(a)] = dict(upper_only_ignoring_support=count,
                              upper_and_range=int(eligible.sum()))
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('artifacts'))
    root = parser.parse_args().root
    config = yaml.safe_load(Path('configs/plant.yaml').read_text())
    threshold = config['provisional_threshold']
    if threshold['channel'] not in DEFAULT_TARGETS:
        raise ValueError('Unknown channel')
    result = {'threshold': threshold, 'observations': {}, 'calibration': {}}
    days = []
    for name, start in DISJOINT_WINDOWS:
        df = pd.read_csv(root / 'c02/disjoint_obs' / f'{name}.csv',
                         usecols=['obs_time_s', CANDIDATE_ACTION_COL, *SENSOR_CHANNELS])
        if not np.array_equal(df.obs_time_s, start + 300 * np.arange(1, 289)):
            raise ValueError(name)
        days.append(df)
    for channel in DEFAULT_TARGETS:
        result['observations'][channel] = thermal_metrics(days[2][channel], threshold['upper_c'])
    models, _ = audit(days)
    result['provisional_screen'] = upper_screen(
        days[2], models, threshold['channel'], threshold['upper_c'])
    contract = config['calibration_contract']
    for action in ACTIONS:
        observed = bool((days[1][CANDIDATE_ACTION_COL].iloc[3:] == action).any())
        n = int(observed)
        # One clean day is at most one independent unit for each model/action.
        # No score can yield a usable order statistic. Do not invent a score.
        k = math.ceil((n + 1) * contract['coverage'])
        result['calibration'][str(action)] = dict(clean_episodes=n, degraded_episodes=0,
            rank=k, minimum=contract['minimum_episodes_per_group'],
            insufficient=n < contract['minimum_episodes_per_group'] or k > n)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
