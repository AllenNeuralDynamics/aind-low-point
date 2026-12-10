"""Split one Phase-2 cut across separate runs and merge their handoffs.

The cut is chosen once, as candidate ids in rank order, and each shard solves
its share by id (``RUTTER_CANDIDATES_FILE``), so no shard repeats the learned
ranking. A shard numbers its records from zero, and MMR's diversity penalty
reads the whole kept set, so the merge restores each record's rank in the cut
and ranks the kept set again: the merged handoff is the one a single run over
the cut would have written.

Kept free of jax, like ``handoff`` and ``selection``; only ``select_cut`` loads
the stage module, which configures jax on import.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from aind_rutter.optimization.pipeline.handoff import mmr_rank
from aind_rutter.optimization.pipeline.records import Phase2HandoffPayload
from aind_rutter.optimization.pipeline.settings import RUN_FIELDS, Phase2Settings

CUT_KIND = "phase2_cut"


def select_cut(settings: Phase2Settings) -> list[int]:
    """Candidate ids Phase 2 would solve under ``settings``, in rank order.

    Loads ``pipeline.phase2``, so the caller's environment must already name
    the jax platform it wants.
    """
    from aind_rutter.optimization.pipeline.payloads import read_pool
    from aind_rutter.optimization.pipeline.phase2 import with_config_rig
    from aind_rutter.optimization.pipeline.selection import (
        check_pool_specs,
        select_records,
    )

    settings = with_config_rig(settings)
    pool = read_pool(settings.poses)
    warning = check_pool_specs(pool, settings)
    if warning:
        print(f"WARNING: {warning}", flush=True)
    recs = select_records(pool["records"], settings, log=print)
    return [int(r["idx"]) for r in recs]


def write_cut(path: str | Path, cut: Sequence[int], **context: Any) -> None:
    """Write a cut, with whatever describes how it was chosen."""
    body = {"kind": CUT_KIND, "candidates": [int(c) for c in cut], **context}
    Path(path).write_text(json.dumps(body, indent=1))


def read_cut(path: str | Path) -> list[int]:
    """The candidate ids of a cut written by ``write_cut``."""
    body = json.loads(Path(path).read_text())
    if body.get("kind") != CUT_KIND:
        raise ValueError(f"{path}: not a Phase-2 cut")
    return [int(c) for c in body["candidates"]]


def shard(cut: Sequence[int], index: int, count: int) -> list[int]:
    """The candidates shard ``index`` of ``count`` solves.

    Strided rather than contiguous, so every shard gets a like share of the
    head and the tail, whose solves run longer.
    """
    if count < 1 or not 0 <= index < count:
        raise ValueError(f"shard index {index} outside 0..{count - 1}")
    return list(cut[index::count])


def _problem(config: dict[str, Any]) -> dict[str, Any]:
    """What a shard's handoff records about the problem it solved."""
    settings = {
        k: v for k, v in config.get("settings", {}).items() if k not in RUN_FIELDS
    }
    pinned = {k: config.get(k) for k in ("feasibility", "objective", "rig")}
    return {
        "settings": settings,
        **pinned,
        "threading_margin_mm": config.get("threading_margin_mm"),
        "recorded_share_alone": config.get("recorded_share_alone"),
    }


def merge_handoffs(
    handoffs: Sequence[Phase2HandoffPayload], cut: Sequence[int]
) -> Phase2HandoffPayload:
    """One handoff from shards that together solved ``cut``.

    Raises
    ------
    ValueError
        If the shards solved different problems, a candidate repeats or lies
        outside the cut, or the cut has candidates no shard solved: a merge
        missing them would ship a ranking that silently omits plans.
    """
    if not handoffs:
        raise ValueError("no shards to merge")
    first = _problem(handoffs[0]["config"])
    for i, h in enumerate(handoffs[1:], start=2):
        other = _problem(h["config"])
        if other != first:
            differ = sorted(k for k in first if first[k] != other[k])
            raise ValueError(f"shard {i} solved a different problem: {differ}")
    position = {c: r for r, c in enumerate(cut)}
    records: dict[int, Any] = {}
    for h in handoffs:
        for rec in h["all"]:
            idx = int(rec["idx"])
            if idx in records:
                raise ValueError(f"candidate {idx} was solved by two shards")
            if idx not in position:
                raise ValueError(f"candidate {idx} is not in the cut")
            records[idx] = {**rec, "rank": position[idx]}
    missing = [c for c in cut if c not in records]
    if missing:
        raise ValueError(f"{len(missing)} candidates of the cut unsolved: {missing}")
    merged = sorted(records.values(), key=lambda r: r["rank"])
    config: dict[str, Any] = dict(handoffs[0]["config"])
    settings = {
        **config.get("settings", {}),
        "candidates_file": None,
        "topk": len(cut),
    }
    config.update(settings=settings, topk=len(cut), shards=len(handoffs))
    lam = float(settings.get("mmr_lambda", config["mmr_lambda"]))
    kept = [r for r in merged if r["kept"]]
    return {"ranked": mmr_rank(kept, lam), "all": merged, "config": config}
