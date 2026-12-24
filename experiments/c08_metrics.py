"""Paired development diagnostics. Positive delta means larger error."""

import numpy as np
import pandas as pd
from models.features import SUBSETS, TARGETS
from models.subsets import FULL, QUALITY
from models.quality_fixtures import (
    load_and_validate_quality_manifest,
    apply_quality_fixture,
    build_leakage_safe_episode,
)

KEY = ["episode_id", "source_window_id", "origin_s", "target_s"]


def aligned(df, reference=None):
    if df[KEY].isna().any().any() or df.duplicated(KEY).any():
        raise ValueError("missing or duplicate origin key")
    r = df.set_index(KEY).sort_index()
    if reference is not None and not r.index.equals(reference.index):
        raise ValueError("origin set mismatch")
    return r


def stats(errors):
    e = np.asarray(errors, float)
    v = e[np.isfinite(e)]
    a = np.abs(v)
    output = dict(total=len(e), valid=len(v), availability=len(v) / len(e) if len(e) else None)
    for k, f in dict(
        mae=a.mean,
        rmse=lambda: np.sqrt(np.mean(v * v)),
        bias=v.mean,
        median_abs=lambda: np.median(a),
        p95_abs=lambda: np.quantile(a, 0.95),
        max_abs=a.max,
    ).items():
        output[k] = float(f()) if len(v) else None
    return output


def paired(candidate, baseline):
    a, b = np.asarray(candidate, float), np.asarray(baseline, float)
    if a.shape != b.shape:
        raise ValueError("unequal pair sizes")
    ok = np.isfinite(a) & np.isfinite(b)
    left, right = stats(a[ok]), stats(b[ok])
    return dict(
        n=int(ok.sum()),
        candidate=left,
        reference=right,
        **{"delta_" + k: left[k] - right[k] if ok.any() else None for k in ("mae", "rmse", "bias")}
    )


def evaluate(predictions):
    metrics = {}
    rows = []
    for h, df in predictions.items():
        metrics[h] = {}
        if not df.index.equals(predictions[FULL].index):
            raise ValueError("unaligned hypotheses")
        for t in TARGETS:
            y = df[t + "_truth"]
            if not y.equals(predictions[FULL][t + "_truth"]):
                raise ValueError("inconsistent clean reference")
            err = df[t] - y
            refs = {
                "H0": predictions[FULL][t] - y,
                "offline_clean_persistence": df[t + "_persist"] - y,
            }
            result = stats(err)
            result["runtime_persistence"] = "UNAVAILABLE" if SUBSETS[h] == t else "AVAILABLE"
            result["comparisons"] = {k: paired(err, v) for k, v in refs.items()}
            by_window = []
            for w, idx in df.groupby(level="source_window_id").indices.items():
                r = dict(hypothesis=h, target=t, source_window_id=w, **stats(err.iloc[idx]))
                for k, v in refs.items():
                    cmp = paired(err.iloc[idx], v.iloc[idx])
                    r[k + "_matched"] = cmp["n"]
                    r[k + "_delta_mae"] = cmp["delta_mae"]
                by_window.append(r)
            rows.extend(by_window)
            result["window_balanced"] = {}
            for key in ("mae", "rmse", "bias", "median_abs", "p95_abs", "max_abs", "availability"):
                vals = [r[key] for r in by_window if r[key] is not None]
                result["window_balanced"][key] = float(np.mean(vals)) if vals else None
            for k in refs:
                d = np.array([r[k + "_delta_mae"] for r in by_window], float)
                result["comparisons"][k]["windows"] = dict(
                    wins=int((d < -1e-10).sum()),
                    losses=int((d > 1e-10).sum()),
                    ties=int((abs(d) <= 1e-10).sum()),
                    unavailable=int(np.isnan(d).sum()),
                )
            for col in ("logged_supported", "logged_action_k"):
                result[col] = {}
                for key, idx in df.groupby(col).indices.items():
                    result[col][str(key)] = dict(
                        **stats(err.iloc[idx]),
                        comparisons={k: paired(err.iloc[idx], v.iloc[idx]) for k, v in refs.items()}
                    )
            metrics[h][t] = result
    return metrics, pd.DataFrame(rows)


def disagreement(predictions):
    result = {}
    for act in ("low", "high"):
        shared = np.logical_and.reduce(
            [df[act + "_supported"].values for df in predictions.values()]
        )
        result[act] = {}
        for t in TARGETS:
            mat = np.column_stack([df[t + "_" + act] for df in predictions.values()])
            gap = np.ptp(mat, axis=1)
            result[act][t] = dict(
                range_k=stats(gap),
                common_supported_range_k=stats(gap[shared]),
                differing=int((gap > 1e-10).sum()),
                pairwise_mean_absolute_k={
                    h: {
                        k: float(np.mean(abs(mat[:, i] - mat[:, j])))
                        for j, k in enumerate(predictions)
                    }
                    for i, h in enumerate(predictions)
                },
            )
    return result


def robustness(bank, frames, specs):
    fixtures = load_and_validate_quality_manifest(QUALITY)["fixtures"]
    results = []
    for fx in fixtures:
        eid = fx.source_episode_id
        clean = frames[eid]
        original = clean.copy(deep=True)
        dirty, _ = apply_quality_fixture(clean, fx)
        pd.testing.assert_frame_equal(clean, original)
        correct = "H_omit_" + fx.affected_sensor if fx.affected_sensor else None
        row = dict(
            id=fx.fixture_id,
            split=fx.split,
            episode_id=eid,
            category=fx.transformation_type,
            affected=fx.affected_sensor,
            oracle=correct,
            seed=fx.seed,
            models={},
        )
        errors = {}
        for h, model in bank.items():
            a = build_leakage_safe_episode(clean, clean, specs[eid], subset=h)
            b = build_leakage_safe_episode(clean, dirty, specs[eid], subset=h)
            pd.testing.assert_frame_equal(a.y, b.y)
            if not a.x.index.equals(b.x.index):
                raise ValueError("fixture origin mismatch")
            before, after = model.predict(a.x), model.predict(b.x)
            if h == correct:
                pd.testing.assert_frame_equal(a.x, b.x)
                np.testing.assert_allclose(before, after, atol=1e-10, rtol=0)
            errors[h] = {}
            row["models"][h] = {}
            for t in TARGETS:
                y = a.y[t].to_numpy()
                ea, eb = before[t].to_numpy() - y, after[t].to_numpy() - y
                errors[h][t] = eb
                row["models"][h][t] = dict(
                    clean=stats(ea),
                    degraded=stats(eb),
                    matched=paired(eb, ea),
                    prediction_change=stats(eb - ea),
                    changed=int((abs(eb - ea) > 1e-10).sum()),
                )
        if correct:
            row["oracle_vs_others"] = {
                t: {h: paired(errors[correct][t], errors[h][t]) for h in bank if h != correct}
                for t in TARGETS
            }
        results.append(row)
    return results
