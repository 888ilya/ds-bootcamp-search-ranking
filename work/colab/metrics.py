"""Exact competition NDCG@10 metric and within-search score normalization."""
from __future__ import annotations

import numpy as np

CUTOFF = 10
DISCOUNTS = 1.0 / np.log2(np.arange(2, CUTOFF + 2, dtype=np.float64))


def compute_group_bounds(search_codes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (starts, ends) for contiguous sorted search_codes."""
    n = len(search_codes)
    if n == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    change = np.flatnonzero(search_codes[1:] != search_codes[:-1]) + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [n]))
    return starts, ends


def compute_ndcg10(
    search_codes: np.ndarray,
    targets: np.ndarray,
    scores: np.ndarray,
    item_ranks: np.ndarray | None = None,
) -> float:
    """Compute mean NDCG@10 over searches with at least one positive target.

    Assumes rows are contiguous by search_codes (and sorted by item_id ascending if item_ranks is None).
    """
    n = len(targets)
    if n == 0:
        return 0.0

    tie_key = item_ranks if item_ranks is not None else np.arange(n, dtype=np.int64)
    order = np.lexsort((tie_key, -scores.astype(np.float64), search_codes))
    sc = search_codes[order]
    tgt = targets[order]

    starts, ends = compute_group_bounds(sc)
    ideal_order = np.lexsort((-targets.astype(np.float64), search_codes))
    ideal_tgt = targets[ideal_order]
    i_starts, i_ends = compute_group_bounds(search_codes[ideal_order])

    total_ndcg = 0.0
    pos_groups = 0

    for s, e, is_, ie in zip(starts, ends, i_starts, i_ends):
        if ideal_tgt[is_] <= 0:
            continue
        k = min(CUTOFF, ie - is_)
        idcg = float(np.dot(ideal_tgt[is_:is_ + k], DISCOUNTS[:k]))
        if idcg <= 0.0:
            continue
        dcg = float(np.dot(tgt[s:s + k], DISCOUNTS[:k]))
        total_ndcg += dcg / idcg
        pos_groups += 1

    return total_ndcg / pos_groups if pos_groups > 0 else 0.0


def normalize_scores_by_search(
    search_codes: np.ndarray,
    scores: np.ndarray,
    method: str = "zscore",
) -> np.ndarray:
    """Normalize prediction scores within each contiguous search group."""
    out = np.zeros_like(scores, dtype=np.float64)
    starts, ends = compute_group_bounds(search_codes)
    s64 = scores.astype(np.float64)

    if method == "zscore":
        for s, e in zip(starts, ends):
            seg = s64[s:e]
            std = seg.std()
            if std > 1e-12:
                out[s:e] = (seg - seg.mean()) / std
            else:
                out[s:e] = 0.0
    elif method == "minmax":
        for s, e in zip(starts, ends):
            seg = s64[s:e]
            lo, hi = seg.min(), seg.max()
            if hi - lo > 1e-12:
                out[s:e] = (seg - lo) / (hi - lo)
            else:
                out[s:e] = 0.5
    elif method == "rank":
        for s, e in zip(starts, ends):
            seg = s64[s:e]
            m = e - s
            if m <= 1:
                out[s:e] = 0.5
            else:
                ranks = np.argsort(np.argsort(seg, kind="mergesort"), kind="mergesort")
                out[s:e] = ranks / (m - 1.0)
    else:
        return s64
    return out
