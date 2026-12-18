"""Faz 3.3 deterministic random stratified splits: cold / rl / val with strict disjointness.

Note: Real hard/learnable RL selection will happen in Faz 4 using pass_rate;
here both `val` (val_size=500) and `rl` (rl_size=1000) are sampled proportionally
and randomly (fixed seed) across each (domain, source) stratum so cold preserves
DAPO math coverage.
"""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Any


def _proportional_alloc(
    strata: dict[tuple[str, ...], list[dict[str, Any]]],
    target_total: int,
) -> dict[tuple[str, ...], int]:
    """Allocate `target_total` items proportionally across strata using largest-remainder."""
    total_avail = sum(len(v) for v in strata.values())
    if total_avail == 0 or target_total <= 0:
        return {k: 0 for k in strata}
    capped_target = min(target_total, total_avail)

    alloc: dict[tuple[str, ...], int] = {}
    remainders: list[tuple[float, tuple[str, ...]]] = []
    allocated = 0
    for k in sorted(strata.keys()):
        exact = capped_target * (len(strata[k]) / total_avail)
        whole = min(int(exact), len(strata[k]))
        alloc[k] = whole
        allocated += whole
        remainders.append((exact - whole, k))

    remainders.sort(key=lambda x: (-x[0], x[1]))
    for _, k in remainders:
        if allocated >= capped_target:
            break
        if alloc[k] < len(strata[k]):
            alloc[k] += 1
            allocated += 1
    return alloc


def assign_splits(
    records: list[dict[str, Any]],
    splits_cfg: dict[str, Any],
) -> dict[str, list[dict[str, Any]]]:
    """Split question-level records into strictly disjoint `val`, `rl`, and `cold` splits.

    - `val`: proportional random sample of size `val_size` (default 500), fixed seed.
    - `rl`: proportional random sample of size `rl_size` (default 1000), fixed seed.
    - `cold`: all remaining questions for SFT.
    """
    seed = int(splits_cfg.get("seed", 0))
    val_size = int(splits_cfg.get("val_size", 500))
    rl_size = int(splits_cfg.get("rl_size", 1000))
    strat_fields = tuple(splits_cfg.get("stratify_by") or ("domain", "source"))

    if not records:
        return {"cold": [], "rl": [], "val": []}

    # Canonical input order before seeded RNG so caller ordering never affects splits
    ordered = sorted((dict(r) for r in records), key=lambda r: str(r["id"]))
    rng = random.Random(seed)

    strata: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for rec in ordered:
        key = tuple(str(rec.get(f, "unknown")) for f in strat_fields)
        strata[key].append(rec)

    stratum_keys = sorted(strata.keys())
    for k in stratum_keys:
        rng.shuffle(strata[k])

    total = len(ordered)
    target_val = min(val_size, max(0, total - 2)) if total > 2 else min(val_size, total)
    val_alloc = _proportional_alloc(strata, target_val)

    val_records: list[dict[str, Any]] = []
    remaining_strata: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    for k in stratum_keys:
        bucket = strata[k]
        n_val = val_alloc[k]
        for rec in bucket[:n_val]:
            rec["split"] = "val"
            val_records.append(rec)
        remaining_strata[k] = bucket[n_val:]

    # Proportional random draw for `rl` from the already-shuffled remaining buckets
    remaining_total = sum(len(v) for v in remaining_strata.values())
    target_rl = min(rl_size, max(0, remaining_total - 1)) if remaining_total > 1 else 0
    rl_alloc = _proportional_alloc(remaining_strata, target_rl)

    rl_records: list[dict[str, Any]] = []
    cold_records: list[dict[str, Any]] = []
    for k in stratum_keys:
        bucket = remaining_strata[k]
        n_rl = rl_alloc[k]
        for rec in bucket[:n_rl]:
            rec["split"] = "rl"
            rl_records.append(rec)
        for rec in bucket[n_rl:]:
            rec["split"] = "cold"
            cold_records.append(rec)

    # Sort each finished split deterministically by id for clean diffs/reproducibility
    val_records.sort(key=lambda r: str(r["id"]))
    rl_records.sort(key=lambda r: str(r["id"]))
    cold_records.sort(key=lambda r: str(r["id"]))

    ids_v = {str(r["id"]) for r in val_records}
    ids_r = {str(r["id"]) for r in rl_records}
    ids_c = {str(r["id"]) for r in cold_records}
    assert ids_v.isdisjoint(ids_r) and ids_v.isdisjoint(ids_c) and ids_r.isdisjoint(ids_c)
    assert len(ids_v) + len(ids_r) + len(ids_c) == total

    return {"cold": cold_records, "rl": rl_records, "val": val_records}
