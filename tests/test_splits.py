"""Unit tests for purged/embargoed walk-forward CV and inference-ready IrregularL2Dataset."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from neural_sde.data.dataset import (
    IrregularL2Dataset,
    build_inference_batch,
    collate_irregular_batch,
)
from neural_sde.data.splits import (
    load_splits,
    purged_walk_forward_splits,
    save_splits,
    verify_no_leakage,
)

NS_PER_SEC = 1_000_000_000


def test_purged_walk_forward_splits_enforce_purge_and_embargo(tmp_path) -> None:
    # 1000 seconds of 1Hz timestamps
    n = 1000
    ts = (1_700_000_000 + np.arange(n, dtype=np.int64)) * NS_PER_SEC
    valid = np.ones(n, dtype=bool)
    valid[-10:] = False  # Simulate tail without forward horizon targets

    folds = purged_walk_forward_splits(
        timestamps_ns=ts,
        valid_mask=valid,
        n_folds=3,
        train_ratio=0.5,
        val_ratio=0.25,
        test_ratio=0.25,
        purge_sec=10.0,
        embargo_sec=15.0,
    )
    assert len(folds) == 3

    prev_train_len = 0
    for fold in folds:
        assert fold.train_indices.size > 0
        assert fold.val_indices.size > 0
        assert fold.test_indices.size > 0
        assert fold.train_indices.size >= prev_train_len
        prev_train_len = fold.train_indices.size
        verify_no_leakage(fold, ts, purge_sec=10.0, embargo_sec=15.0)
        # Ensure invalid tail rows never enter any split
        assert np.all(valid[fold.train_indices])
        assert np.all(valid[fold.val_indices])
        assert np.all(valid[fold.test_indices])

    # Persistence round-trip
    out = save_splits(folds, tmp_path / "splits.npz")
    reloaded = load_splits(out)
    assert len(reloaded) == len(folds)
    for f1, f2 in zip(folds, reloaded):
        assert np.array_equal(f1.train_indices, f2.train_indices)
        assert np.array_equal(f1.val_indices, f2.val_indices)
        assert np.array_equal(f1.test_indices, f2.test_indices)


def test_dataset_supervised_and_inference_modes_and_segment_isolation() -> None:
    n, d, h = 40, 6, 3
    rng = np.random.default_rng(123)
    feats = rng.normal(size=(n, d)).astype(np.float32)
    ts = (1_700_000_000 * NS_PER_SEC) + np.arange(n, dtype=np.int64) * (500 * 1_000_000)
    segs = np.zeros(n, dtype=np.int64)
    segs[20:] = 1

    targets = rng.normal(size=(n, h, 2)).astype(np.float32)
    targets[-5:] = np.nan  # Tail rows without future labels

    # 1. Supervised dataset drops NaN-target tail rows and enforces segment isolation
    sup_ds = IrregularL2Dataset(
        features=feats,
        timestamps_ns=ts,
        segment_ids=segs,
        targets=targets,
        max_history_events=16,
        history_window_sec=10.0,
        min_history_events=3,
    )
    assert not sup_ds.is_inference
    assert int(sup_ds.anchor_indices.max()) < n - 5
    # First 2 rows of segment 1 (indices 20, 21) cannot borrow from segment 0
    assert 20 not in sup_ds.anchor_indices
    assert 21 not in sup_ds.anchor_indices
    assert 22 in sup_ds.anchor_indices

    item_seg1 = sup_ds[int(np.where(sup_ds.anchor_indices == 22)[0][0])]
    assert item_seg1["length"] == 3
    assert item_seg1["segment_id"] == 1
    assert torch.isclose(item_seg1["rel_time_sec"][-1], torch.tensor(0.0))
    assert torch.all(item_seg1["rel_time_sec"] <= 0.0)
    assert "targets" in item_seg1 and item_seg1["targets"].shape == (h, 2)

    # 2. Inference dataset (targets=None) includes the very latest timestamp n-1
    inf_ds = IrregularL2Dataset(
        features=feats,
        timestamps_ns=ts,
        segment_ids=segs,
        targets=None,
        max_history_events=16,
        history_window_sec=10.0,
        min_history_events=3,
    )
    assert inf_ds.is_inference
    assert int(inf_ds.anchor_indices.max()) == n - 1
    last_item = inf_ds[len(inf_ds) - 1]
    assert "targets" not in last_item

    # 3. Collate ragged batches cleanly in both modes
    sup_batch = collate_irregular_batch([sup_ds[0], sup_ds[5]])
    assert sup_batch["features"].shape[0] == 2
    assert sup_batch["mask"].dtype == torch.bool
    assert sup_batch["targets"].shape == (2, h, 2)
    for b in range(2):
        l_b = int(sup_batch["lengths"][b])
        assert torch.all(sup_batch["mask"][b, :l_b])
        assert torch.all(~sup_batch["mask"][b, l_b:])

    inf_batch = collate_irregular_batch([inf_ds[0], inf_ds[-1]])
    assert "targets" not in inf_batch
    assert inf_batch["features"].shape[0] == 2

    # 4. Single-window live inference helper matches collate schema identically
    live_batch = build_inference_batch(
        features=feats[20:],
        timestamps_ns=ts[20:],
        segment_id=1,
        max_history_events=16,
        history_window_sec=10.0,
    )
    assert set(live_batch.keys()) == set(inf_batch.keys())
    assert live_batch["features"].shape == (1, 16, d)
    assert torch.all(live_batch["mask"])
    assert int(live_batch["anchor_ts_ns"][0]) == int(ts[-1])
