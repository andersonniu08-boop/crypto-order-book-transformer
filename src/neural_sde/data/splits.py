"""Purged and embargoed chronological walk-forward cross-validation splits.

Enforces strict temporal separation between train, validation, and test folds so
that neither forward target windows `[t, t + Delta_max]` nor short-range
microstructure autocorrelation can leak across split boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

NS_PER_SEC = 1_000_000_000


@dataclass(frozen=True)
class WalkForwardFold:
    """Index sets and timestamp boundaries for a single walk-forward CV fold."""

    fold_id: int
    train_indices: np.ndarray  # [N_train], int64
    val_indices: np.ndarray    # [N_val], int64
    test_indices: np.ndarray   # [N_test], int64
    train_end_ns: int
    val_start_ns: int
    val_end_ns: int
    test_start_ns: int
    test_end_ns: int


def verify_no_leakage(
    fold: WalkForwardFold,
    timestamps_ns: np.ndarray,
    purge_sec: float,
    embargo_sec: float = 0.0,
) -> None:
    """Assert disjointness and strict purge+embargo timestamp separation."""
    ts = np.asarray(timestamps_ns, dtype=np.int64)
    min_gap_ns = int(round((purge_sec + embargo_sec) * NS_PER_SEC))

    tr = fold.train_indices
    va = fold.val_indices
    te = fold.test_indices

    if np.intersect1d(tr, va).size > 0:
        raise AssertionError(f"Fold {fold.fold_id}: train and val indices overlap.")
    if np.intersect1d(tr, te).size > 0:
        raise AssertionError(f"Fold {fold.fold_id}: train and test indices overlap.")
    if np.intersect1d(va, te).size > 0:
        raise AssertionError(f"Fold {fold.fold_id}: val and test indices overlap.")

    if tr.size > 0 and va.size > 0:
        tr_max = int(ts[tr].max())
        va_min = int(ts[va].min())
        if min_gap_ns > 0:
            if tr_max + min_gap_ns > va_min:
                raise AssertionError(
                    f"Fold {fold.fold_id}: train->val gap {(va_min - tr_max) / NS_PER_SEC:.3f}s "
                    f"< required {purge_sec + embargo_sec:.3f}s."
                )
        elif tr_max >= va_min:
            raise AssertionError(f"Fold {fold.fold_id}: train_max_ts >= val_min_ts.")

    if va.size > 0 and te.size > 0:
        va_max = int(ts[va].max())
        te_min = int(ts[te].min())
        if min_gap_ns > 0:
            if va_max + min_gap_ns > te_min:
                raise AssertionError(
                    f"Fold {fold.fold_id}: val->test gap {(te_min - va_max) / NS_PER_SEC:.3f}s "
                    f"< required {purge_sec + embargo_sec:.3f}s."
                )
        elif va_max >= te_min:
            raise AssertionError(f"Fold {fold.fold_id}: val_max_ts >= test_min_ts.")


def purged_walk_forward_splits(
    timestamps_ns: np.ndarray,
    valid_mask: np.ndarray | None = None,
    n_folds: int = 3,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    test_ratio: float = 0.2,
    purge_sec: float = 30.0,
    embargo_sec: float = 150.0,
) -> list[WalkForwardFold]:
    """Build expanding chronological walk-forward folds with purging and embargo.

    Parameters
    ----------
    timestamps_ns:
        Sorted 1D `int64` event timestamps `[N]`.
    valid_mask:
        Optional boolean mask `[N]` of rows eligible as supervised anchors.
        If `None`, all rows are considered eligible.
    n_folds:
        Number of expanding walk-forward folds (`>= 1`).
    train_ratio, val_ratio, test_ratio:
        Relative proportions for the initial train window and validation/test blocks.
    purge_sec:
        Minimum horizon purge window in seconds (should be `>= max(horizons_sec)`).
    embargo_sec:
        Additional post-boundary buffer in seconds to suppress autocorrelation leakage.
    """
    ts = np.asarray(timestamps_ns, dtype=np.int64)
    if ts.ndim != 1 or ts.size == 0:
        raise ValueError("timestamps_ns must be a non-empty 1D array.")
    if np.any(np.diff(ts) < 0):
        raise ValueError("timestamps_ns must be monotonically non-decreasing.")
    if n_folds < 1:
        raise ValueError("n_folds must be >= 1.")
    if purge_sec < 0.0 or embargo_sec < 0.0:
        raise ValueError("purge_sec and embargo_sec must be non-negative.")

    ratio_sum = train_ratio + val_ratio + test_ratio
    if ratio_sum <= 0.0 or train_ratio <= 0.0 or val_ratio <= 0.0 or test_ratio <= 0.0:
        raise ValueError("train_ratio, val_ratio, and test_ratio must all be > 0.")

    tr_frac = train_ratio / ratio_sum
    va_frac = val_ratio / ratio_sum
    te_frac = test_ratio / ratio_sum

    if valid_mask is None:
        eligible = np.ones(ts.shape[0], dtype=bool)
    else:
        eligible = np.asarray(valid_mask, dtype=bool)
        if eligible.shape != ts.shape:
            raise ValueError("valid_mask must have the same shape as timestamps_ns.")

    t_start = int(ts[0])
    t_end = int(ts[-1])
    total_span = t_end - t_start
    if total_span <= 0:
        raise ValueError("timestamps_ns must span a positive duration.")

    gap_ns = int(round((purge_sec + embargo_sec) * NS_PER_SEC))

    # Partition the post-initial-train span into n_folds expanding steps.
    # For fold k in [0..n_folds-1]:
    #   train expands up to val_start_k (minus purge+embargo)
    #   val covers [val_start_k, val_end_k) (purged before test_start_k)
    #   test covers [test_start_k, test_end_k]
    eval_span = int(round(total_span * (1.0 - tr_frac)))
    init_train_end = t_start + (total_span - eval_span)

    val_share = va_frac / (va_frac + te_frac)
    step_span = eval_span // n_folds
    if step_span <= 0:
        raise ValueError("Time span too short for requested n_folds.")

    folds: list[WalkForwardFold] = []
    for k in range(n_folds):
        val_start_ns = init_train_end + k * step_span
        block_end_ns = t_end if k == n_folds - 1 else init_train_end + (k + 1) * step_span
        block_span = block_end_ns - val_start_ns
        val_raw_end_ns = val_start_ns + int(round(block_span * val_share))
        test_start_ns = val_raw_end_ns
        test_end_ns = block_end_ns

        train_cutoff_ns = val_start_ns - gap_ns
        val_cutoff_ns = test_start_ns - gap_ns

        if gap_ns > 0:
            train_sel = eligible & (ts <= train_cutoff_ns)
            val_sel = eligible & (ts >= val_start_ns) & (ts <= val_cutoff_ns)
        else:
            train_sel = eligible & (ts < val_start_ns)
            val_sel = eligible & (ts >= val_start_ns) & (ts < test_start_ns)

        if k == n_folds - 1:
            test_sel = eligible & (ts >= test_start_ns) & (ts <= test_end_ns)
        else:
            test_sel = eligible & (ts >= test_start_ns) & (ts < test_end_ns)

        fold = WalkForwardFold(
            fold_id=k,
            train_indices=np.flatnonzero(train_sel).astype(np.int64),
            val_indices=np.flatnonzero(val_sel).astype(np.int64),
            test_indices=np.flatnonzero(test_sel).astype(np.int64),
            train_end_ns=train_cutoff_ns,
            val_start_ns=val_start_ns,
            val_end_ns=val_cutoff_ns,
            test_start_ns=test_start_ns,
            test_end_ns=test_end_ns,
        )
        verify_no_leakage(fold, ts, purge_sec=purge_sec, embargo_sec=embargo_sec)
        folds.append(fold)

    return folds


def save_splits(folds: Sequence[WalkForwardFold], path: str | Path) -> Path:
    """Persist walk-forward fold indices and boundaries to `.npz`."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {"n_folds": np.asarray(len(folds), dtype=np.int64)}
    for f in folds:
        p = f"fold_{f.fold_id}"
        payload[f"{p}_train"] = f.train_indices
        payload[f"{p}_val"] = f.val_indices
        payload[f"{p}_test"] = f.test_indices
        payload[f"{p}_bounds"] = np.asarray(
            [f.train_end_ns, f.val_start_ns, f.val_end_ns, f.test_start_ns, f.test_end_ns],
            dtype=np.int64,
        )
    np.savez_compressed(out, **payload)
    return out


def load_splits(path: str | Path) -> list[WalkForwardFold]:
    """Load persisted walk-forward folds from `.npz`."""
    data = np.load(path)
    n_folds = int(data["n_folds"])
    folds: list[WalkForwardFold] = []
    for k in range(n_folds):
        p = f"fold_{k}"
        bounds = data[f"{p}_bounds"]
        folds.append(
            WalkForwardFold(
                fold_id=k,
                train_indices=data[f"{p}_train"].astype(np.int64, copy=False),
                val_indices=data[f"{p}_val"].astype(np.int64, copy=False),
                test_indices=data[f"{p}_test"].astype(np.int64, copy=False),
                train_end_ns=int(bounds[0]),
                val_start_ns=int(bounds[1]),
                val_end_ns=int(bounds[2]),
                test_start_ns=int(bounds[3]),
                test_end_ns=int(bounds[4]),
            )
        )
    return folds
