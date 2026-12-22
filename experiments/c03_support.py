"""Offline day-9 support audit using only the C02 observation tables."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from experiments.c03_pilot import (
    ACTIONS, CANDIDATE_ACTION_COL, DISJOINT_WINDOWS, HYP, SENSOR_CHANNELS,
    audit, features, screen,
)


def support_summary(episodes, models, box):
    fit, _, test = episodes
    result = {}
    for action in ACTIONS:
        counts = {}
        for name, omit in HYP.items():
            if (name, action) not in models:
                counts[name] = 0
                continue
            _, _, low, high = models[name, action]
            x = features(test, omit)[:-1]
            counts[name] = int(((low <= x) & (x <= high)).all(axis=1).sum())
        result[str(action)] = counts
    sets = Counter()
    for i in range(3, len(test)):
        valid, _ = screen(test.iloc[i-3:i], models, box)
        sets[','.join(map(str, valid)) or 'none'] += 1
    result['schema_intersection_counts'] = dict(sets)
    result['flow_ranges'] = [
        [float(d.VolumeFlowRate_cw.min()), float(d.VolumeFlowRate_cw.max())]
        for d in (fit, test)
    ]
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('artifacts'))
    root = parser.parse_args().root
    episodes = []
    for name, start in DISJOINT_WINDOWS:
        df = pd.read_csv(root / 'c02/disjoint_obs' / f'{name}.csv',
                         usecols=['obs_time_s', CANDIDATE_ACTION_COL, *SENSOR_CHANNELS])
        if not np.array_equal(df.obs_time_s, start + 300 * np.arange(1, 289)):
            raise ValueError(f'Unexpected timestamps for {name}')
        episodes.append(df)
    models, _ = audit(episodes)
    config = yaml.safe_load(Path('configs/plant.yaml').read_text())
    print(json.dumps(support_summary(episodes, models, config['observation_box_k']),
                     indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
