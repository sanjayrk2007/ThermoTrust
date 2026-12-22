"""Deterministic software fixtures only. No Alpha results."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from experiments.c03_pilot import (
    ACTIONS, CANDIDATE_ACTION_COL, DEFAULT_TARGETS, HYP, SENSOR_CHANNELS,
    audit, features, paired_response, replay, screen,
)

CONFIG = yaml.safe_load(Path("configs/plant.yaml").read_text())
BOX = CONFIG["observation_box_k"]


def episode(day):
    t = np.arange(80)
    a = np.resize(ACTIONS, len(t))
    return pd.DataFrame(dict(obs_time_s=day * 86400 + 300 * t,
                             Tchws_set_CHI_applied=a, Tchw_supply=a,
                             Tcw_returnPipe=304 + day * .01,
                             Tcw_supply=298., VolumeFlowRate_cw=.14,
                             Mchw=120., Tchw_r=291., Twb_outside=290.))


def fixture():
    days = [episode(i) for i in range(3)]
    # Independent timestamps, same state for the range test.
    for df in days:
        df["Tcw_returnPipe"] = 304.
        df["Tchw_supply"] = 286.
    return days


def test_intersection_and_fail_closed():
    days = fixture()
    models, metrics = audit(days)
    assert len(metrics) == 48 and metrics.supported.all()
    history = days[-1].tail(3)
    assert screen(history, models, BOX)[0] == list(ACTIONS)
    assert not screen(history, models, None)[0]
    assert not screen(history.assign(Mchw=np.nan), models, BOX)[0]
    assert not screen(history.assign(Mchw=125.), models, BOX)[0]
    assert not screen(history, models, dict(BOX, Tcw_supply=[300., 310.]))[0]
    del models["H_omit_Mchw", ACTIONS[0]]
    assert screen(history, models, BOX)[0] == [ACTIONS[1]]
    del models["H_omit_VolumeFlowRate_cw", ACTIONS[1]]
    assert not screen(history, models, BOX)[0]


def test_no_proxy_or_omitted_history():
    df = episode(0)
    for ch in SENSOR_CHANNELS:
        changed = df.assign(**{ch: -1., "Head_required": -2.})
        np.testing.assert_equal(features(df, ch), features(changed, ch))


def test_overlap_and_missing_calibration():
    days = fixture()
    with pytest.raises(ValueError):
        audit([days[0], days[0], days[2]])
    days[1][CANDIDATE_ACTION_COL] = ACTIONS[0]
    models, metrics = audit(days)
    assert not metrics[metrics.action_k == ACTIONS[1]].supported.any()
    assert screen(days[2].tail(3), models, BOX)[0] == [ACTIONS[0]]


def test_replay_abstains_and_alerts():
    days = fixture()
    models, _ = audit(days)

    class Stub:
        last_status = 0

        def reset(self, **kwargs):
            self.steps = 0

        def observe(self):
            return days[-1][list(SENSOR_CHANNELS)].iloc[0].to_dict()

        def step(self):
            self.steps += 1
            return self.observe()

    adapter = Stub()
    result = replay(adapter, models, CONFIG)
    assert result["schema_only"][0] == list(ACTIONS)
    assert not result["operating"][0] and not result["invalid"][0]
    assert adapter.steps == 288 and len(result["alerts"]) == 1
    assert result["fallback"]["response_sim_s"] == 300
    json.dumps(result, allow_nan=False)


def test_pair_order_and_noise(tmp_path):
    for name in ("nominal_1", "nominal_2", "pair_low_high", "pair_high_low"):
        d = pd.DataFrame({"obs_time_s": np.arange(288) * 300, CANDIDATE_ACTION_COL: 286.05})
        if name.startswith("pair"):
            lo, hi = ACTIONS if name.endswith("high") else ACTIONS[::-1]
            d.loc[60:89, CANDIDATE_ACTION_COL] = lo
            d.loc[144:173, CANDIDATE_ACTION_COL] = hi
        for target in DEFAULT_TARGETS:
            d[target] = d[CANDIDATE_ACTION_COL]
        d.to_csv(tmp_path / f"{name}.csv", index=False)
    result = paired_response(tmp_path)
    assert result["A_Tchw_supply"]["signed_mean_k"] == pytest.approx(.2)
    assert result["B_Tchw_supply"]["signed_mean_k"] == pytest.approx(-.2)


def test_flow_shift_vetoes_even_when_flow_omission_is_in_range():
    from experiments.c03_support import support_summary

    days = fixture()
    days[-1]["VolumeFlowRate_cw"] = .17
    models, _ = audit(days)
    summary = support_summary(days, models, BOX)
    assert summary["schema_intersection_counts"] == {"none": 77}
    for action in ACTIONS:
        counts = summary[str(action)]
        assert counts["H_omit_VolumeFlowRate_cw"] == 77
        assert counts["H0_full"] == counts["H_omit_Mchw"] == 0


def test_episode_rank_and_sparse_groups():
    from experiments.c03_limits import episode_radius

    assert episode_radius({"day8": 0.1}) is None
    assert episode_radius({i: i for i in range(39)}) is None
    assert episode_radius({i: i for i in range(40)}) == 38
    assert episode_radius({i: np.nan for i in range(40)}) is None


def test_provisional_upper_limit_units():
    from experiments.c03_limits import thermal_metrics

    limit = CONFIG["provisional_threshold"]["upper_c"]
    assert limit == 30
    assert thermal_metrics([303.15, 304.15, 302.15], limit) == dict(
        above_steps=1, minutes=5, degree_minutes=5, peak_excess_c=1)
    with pytest.raises(ValueError):
        thermal_metrics([np.nan], limit)


def test_return_only_diagnostic_never_overrides_missing_support():
    from experiments.c03_limits import upper_screen

    days = fixture()
    models, _ = audit(days)
    channel = CONFIG["provisional_threshold"]["channel"]
    assert channel == "Tcw_returnPipe"
    assert upper_screen(days[2], models, channel, 30)["285.95"]["upper_and_range"] == 0
    assert upper_screen(days[2], models, channel, 31)["285.95"]["upper_and_range"] == 77
    del models["H_omit_Mchw", ACTIONS[0]]
    assert upper_screen(days[2], models, channel, 31)["285.95"]["upper_and_range"] == 0
