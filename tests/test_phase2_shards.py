"""A Phase-2 cut split into shards merges back to the single-run handoff."""

from __future__ import annotations

import random

import pytest

from aind_rutter.optimization.pipeline.handoff import mmr_rank
from aind_rutter.optimization.pipeline.shards import (
    merge_handoffs,
    read_cut,
    shard,
    write_cut,
)


def _config(**settings) -> dict:
    return {
        "settings": {"mmr_lambda": 0.5, "min_clearance": 0.1, **settings},
        "feasibility": {"min_clearance_mm": 0.1},
        "objective": {"coverage_gain": 7.0},
        "threading_margin_mm": 0.04,
        "mmr_lambda": 0.5,
    }


def _results(cut: list[int]) -> dict[int, dict]:
    rng = random.Random(3)
    return {
        idx: {
            "idx": idx,
            "coverage": rng.random(),
            "hole": {"A": rng.randrange(3), "B": rng.randrange(3), "C": 7},
            "kept": rng.random() < 0.6,
            "fcl": 0.0,
        }
        for idx in cut
    }


def _shard_handoffs(cut: list[int], count: int) -> list[dict]:
    results = _results(cut)
    out = []
    for i in range(count):
        ids = shard(cut, i, count)
        # A shard numbers its own records from zero, as select_records does.
        recs = [{**results[c], "rank": r} for r, c in enumerate(ids)]
        config = _config(candidates_file=f"/results/shard_{i}.txt", topk=80)
        out.append({"all": recs, "ranked": [], "config": config})
    return out


CUT = [41, 7, 993, 12, 5, 600, 18, 2, 77, 301, 44]


def test_shards_partition_the_cut_with_the_head_spread():
    parts = [shard(CUT, i, 3) for i in range(3)]
    assert sorted(c for p in parts for c in p) == sorted(CUT)
    assert [p[0] for p in parts] == CUT[:3]


def test_shard_index_out_of_range():
    with pytest.raises(ValueError):
        shard(CUT, 3, 3)


@pytest.mark.parametrize("count", [1, 2, 4])
def test_merge_matches_one_run_over_the_cut(count):
    merged = merge_handoffs(_shard_handoffs(CUT, count), CUT)
    one_run = [{**r, "rank": k} for k, r in enumerate(_results(CUT).values())]
    assert merged["all"] == one_run
    expected = mmr_rank([r for r in one_run if r["kept"]], 0.5)
    assert [r["idx"] for r in merged["ranked"]] == [r["idx"] for r in expected]
    assert merged["config"]["shards"] == count
    assert merged["config"]["settings"]["candidates_file"] is None


def test_merge_refuses_a_missing_shard():
    with pytest.raises(ValueError, match="unsolved"):
        merge_handoffs(_shard_handoffs(CUT, 3)[:2], CUT)


def test_merge_refuses_a_repeated_shard():
    shards = _shard_handoffs(CUT, 2)
    with pytest.raises(ValueError, match="two shards"):
        merge_handoffs([shards[0], shards[0], shards[1]], CUT)


def test_merge_refuses_shards_of_different_problems():
    shards = _shard_handoffs(CUT, 2)
    shards[1]["config"]["settings"]["min_clearance"] = 0.2
    with pytest.raises(ValueError, match="different problem"):
        merge_handoffs(shards, CUT)


def test_cut_round_trips(tmp_path):
    path = tmp_path / "cut.json"
    write_cut(path, CUT, select_by="objective")
    assert read_cut(path) == CUT
