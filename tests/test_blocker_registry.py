"""Regression tests for blocker registry consistency & Gate A key alignment."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import yaml

from experiments.gate_a_feasibility import compute_common_action_intersection


def test_blocker_registry_schema_refs_and_markdown_sync():
    yaml_path = Path("handoffs/blockers.yaml")
    md_path = Path("paper/blocker_registry.md")
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    md_text = md_path.read_text(encoding="utf-8")

    assert data["governance_snapshot"]["gate_a_status"] == "BLOCKED"
    assert data["governance_snapshot"]["c08_exploratory_implementation"] == "READY"
    assert data["governance_snapshot"]["upstream_permission"] == "UNCONFIRMED"
    assert data["governance_snapshot"]["final_evaluation"] == "PENDING"

    blockers = data["blockers"]
    assert len(blockers) >= 13
    ids = [b["id"] for b in blockers]
    assert len(ids) == len(set(ids)), "Duplicate blocker IDs detected"

    required_fields = (
        "id",
        "entry_type",
        "category",
        "severity",
        "status",
        "owner",
        "affected_checkpoints",
        "review_milestone",
        "description",
        "evidence",
        "resolution_criteria",
        "proposed_resolution",
        "consequences_if_unresolved",
        "restricted_alternative",
    )
    milestone_names = {m["milestone"] for m in data["review_milestones"]}
    assert {"M_C08", "M_C10", "M_C15", "M_C20", "M_C25", "M_C30"} <= milestone_names

    for b in blockers:
        for field in required_fields:
            assert field in b and b[field] not in (None, "", []), f"{b.get('id')} missing {field}"
        assert b["review_milestone"] in milestone_names
        for ref in b["evidence"]:
            assert Path(ref).exists(), f"{b['id']} references missing evidence file: {ref}"
        # Ensure ID and status appear in Markdown counterpart
        assert f"`{b['id']}`" in md_text, f"{b['id']} missing from paper/blocker_registry.md"
        assert f"`{b['status']}`" in md_text, f"{b['id']} status {b['status']} missing from paper/blocker_registry.md"


def _sample_sup(order=(0, 1, 2)):
    base = pd.DataFrame(
        {
            "episode_id": ["e1", "e1", "e2"],
            "source_window_id": ["w1", "w1", "w2"],
            "origin_s": [0.0, 300.0, 0.0],
            "target_s": [300.0, 600.0, 300.0],
            "logged_action_k": [285.95, 286.15, 285.95],
            "low_supported": [True, True, False],
            "high_supported": [True, False, False],
        }
    )
    return base.iloc[list(order)].reset_index(drop=True)


def test_common_action_intersection_reordered_matches_sorted():
    specs = {"e1": {"schedule_mode": "nominal"}, "e2": {"schedule_mode": "nominal"}}
    windows = {"w1": {"chiller_pattern": "001000"}, "w2": {"chiller_pattern": "000100"}}
    d_ord = _sample_sup((0, 1, 2))
    d_rev = _sample_sup((2, 0, 1))
    _, _, s1 = compute_common_action_intersection({"h0": d_ord, "h1": d_ord}, ["h0", "h1"], specs, windows)
    _, _, s2 = compute_common_action_intersection({"h0": d_ord, "h1": d_rev}, ["h0", "h1"], specs, windows)
    assert s1["common_low"] == s2["common_low"] == 2
    assert s1["common_high"] == s2["common_high"] == 1
    assert s1["common_both"] == s2["common_both"] == 1


def test_common_action_intersection_rejects_bad_inputs():
    specs = {"e1": {"schedule_mode": "nominal"}, "e2": {"schedule_mode": "nominal"}}
    windows = {"w1": {"chiller_pattern": "001000"}, "w2": {"chiller_pattern": "000100"}}
    good = _sample_sup()

    # Duplicate origin key
    dup = pd.concat([good, good.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate origin keys"):
        compute_common_action_intersection({"h0": good, "h1": dup}, ["h0", "h1"], specs, windows)

    # Missing row / mismatched key count
    with pytest.raises(ValueError, match="origin count mismatch"):
        compute_common_action_intersection({"h0": good, "h1": good.iloc[:2]}, ["h0", "h1"], specs, windows)

    # Null value
    nul = good.copy()
    nul["low_supported"] = nul["low_supported"].astype(object)
    nul.loc[0, "low_supported"] = None
    with pytest.raises(ValueError, match="missing/null values"):
        compute_common_action_intersection({"h0": good, "h1": nul}, ["h0", "h1"], specs, windows)

    # Non-boolean dtype
    nonbool = good.copy()
    nonbool["low_supported"] = [1, 1, 0]
    with pytest.raises(ValueError, match="strict boolean dtype"):
        compute_common_action_intersection({"h0": good, "h1": nonbool}, ["h0", "h1"], specs, windows)

    # Key mismatch with equal length
    bad_key = good.copy()
    bad_key.loc[0, "origin_s"] = 999.0
    with pytest.raises(ValueError, match="key mismatch"):
        compute_common_action_intersection({"h0": good, "h1": bad_key}, ["h0", "h1"], specs, windows)
