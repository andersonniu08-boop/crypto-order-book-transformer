"""Irregular-time PyTorch Dataset and collate utilities open for both training and inference.

Design goals:
- `targets` is strictly optional: passing `targets=None` runs the exact same window
  builder in inference mode up to the latest timestamp with zero dummy labels.
- History windows never cross `segment_id` discontinuities (reconnects / sequence gaps).
- `build_inference_batch` produces the identical batch dictionary schema for live
  streaming or single-window inference in future phases.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from neural_sde.data.features import FeatureFrame

NS_PER_SEC = 1_000_000_000


def _compute_segment_starts(segment_ids: np.ndarray) -> np.ndarray:
    """For each index i, return the starting index of its contiguous segment."""
    n = segment_ids.shape[0]
    starts = np.zeros(n, dtype=np.int64)
    if n == 0:
        return starts
    cur_start = 0
    for i in range(1, n):
        if segment_ids[i] != segment_ids[i - 1]:
            cur_start = i
        starts[i] = cur_start
    return starts


def _slice_causal_window(
    features: np.ndarray,
    timestamps_ns: np.ndarray,
    seg_start: int,
    anchor_idx: int,
    max_history_events: int,
    history_window_ns: int | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(win_features [L, D], rel_time_sec [L], dt_sec [L])` strictly <= anchor_idx."""
    low = max(seg_start, anchor_idx - max_history_events + 1)
    anchor_ts = int(timestamps_ns[anchor_idx])

    if history_window_ns is not None:
        cutoff_ts = anchor_ts - history_window_ns
        time_low = int(np.searchsorted(timestamps_ns[low : anchor_idx + 1], cutoff_ts, side="left")) + low
        low = max(low, time_low)

    win_x = np.asarray(features[low : anchor_idx + 1], dtype=np.float32)
    win_ts = timestamps_ns[low : anchor_idx + 1]

    # Relative time <= 0.0 with anchor at 0.0 for numerical precision in float32.
    rel_time_sec = ((win_ts - anchor_ts) / NS_PER_SEC).astype(np.float32)

    dt_sec = np.zeros(win_ts.shape[0], dtype=np.float32)
    if win_ts.shape[0] > 1:
        dt_sec[1:] = np.maximum(np.diff(win_ts) / NS_PER_SEC, 0.0).astype(np.float32)

    return win_x, rel_time_sec, dt_sec


class IrregularL2Dataset(Dataset[dict[str, Any]]):
    """Causal irregular-time order-book dataset supporting training and inference modes.

    Item dictionary shapes:
    - `features`:     `Tensor[L, D]` (float32)
    - `rel_time_sec`: `Tensor[L]` (float32, `<= 0.0`, ending at `0.0`)
    - `dt_sec`:       `Tensor[L]` (float32, `>= 0.0`, starting at `0.0`)
    - `length`:       `int`
    - `anchor_ts_ns`: `int`
    - `segment_id`:   `int`
    - `targets`:      `Tensor[H, 2]` (float32, included only when `targets is not None`)
    """

    def __init__(
        self,
        features: np.ndarray,
        timestamps_ns: np.ndarray,
        segment_ids: np.ndarray,
        indices: np.ndarray | None = None,
        targets: np.ndarray | None = None,
        max_history_events: int = 128,
        history_window_sec: float | None = 30.0,
        min_history_events: int = 2,
    ) -> None:
        if features.ndim != 2:
            raise ValueError("features must have shape [N, D].")
        n = features.shape[0]
        if timestamps_ns.shape != (n,) or segment_ids.shape != (n,):
            raise ValueError("timestamps_ns and segment_ids must have shape [N].")
        if targets is not None and targets.shape[0] != n:
            raise ValueError("targets first dimension must match features length N.")
        if max_history_events < 1 or min_history_events < 1:
            raise ValueError("max_history_events and min_history_events must be >= 1.")

        self._features = np.asarray(features, dtype=np.float32)
        self._timestamps_ns = np.asarray(timestamps_ns, dtype=np.int64)
        self._segment_ids = np.asarray(segment_ids, dtype=np.int64)
        self._targets = np.asarray(targets, dtype=np.float32) if targets is not None else None
        self.max_history_events = int(max_history_events)
        self.history_window_ns = (
            int(round(history_window_sec * NS_PER_SEC)) if history_window_sec is not None else None
        )
        self.min_history_events = int(min_history_events)
        self._seg_starts = _compute_segment_starts(self._segment_ids)

        candidate_indices = (
            np.arange(n, dtype=np.int64)
            if indices is None
            else np.asarray(indices, dtype=np.int64)
        )

        # Keep only anchors with sufficient causal same-segment history (and finite targets if supervised).
        kept: list[int] = []
        for idx_val in candidate_indices.tolist():
            idx = int(idx_val)
            if idx < 0 or idx >= n:
                continue
            if self._targets is not None and not np.all(np.isfinite(self._targets[idx])):
                continue
            low = max(int(self._seg_starts[idx]), idx - self.max_history_events + 1)
            if self.history_window_ns is not None:
                cutoff = int(self._timestamps_ns[idx]) - self.history_window_ns
                offset = int(np.searchsorted(self._timestamps_ns[low : idx + 1], cutoff, side="left"))
                low += offset
            if (idx - low + 1) >= self.min_history_events:
                kept.append(idx)

        self._anchor_indices = np.asarray(kept, dtype=np.int64)

    @classmethod
    def from_feature_frame(
        cls,
        frame: FeatureFrame,
        indices: np.ndarray | None = None,
        targets: np.ndarray | None = None,
        scaled_features: np.ndarray | None = None,
        max_history_events: int = 128,
        history_window_sec: float | None = 30.0,
        min_history_events: int = 2,
    ) -> IrregularL2Dataset:
        """Construct dataset directly from a `FeatureFrame` (with optional scaled array & targets)."""
        feats = scaled_features if scaled_features is not None else frame.features
        return cls(
            features=feats,
            timestamps_ns=frame.timestamps_ns,
            segment_ids=frame.segment_ids,
            indices=indices,
            targets=targets,
            max_history_events=max_history_events,
            history_window_sec=history_window_sec,
            min_history_events=min_history_events,
        )

    @property
    def is_inference(self) -> bool:
        """True when dataset carries no targets and runs purely in inference mode."""
        return self._targets is None

    @property
    def anchor_indices(self) -> np.ndarray:
        return self._anchor_indices

    def __len__(self) -> int:
        return int(self._anchor_indices.shape[0])

    def __getitem__(self, item: int) -> dict[str, Any]:
        anchor_idx = int(self._anchor_indices[item])
        seg_start = int(self._seg_starts[anchor_idx])
        win_x, rel_time_sec, dt_sec = _slice_causal_window(
            features=self._features,
            timestamps_ns=self._timestamps_ns,
            seg_start=seg_start,
            anchor_idx=anchor_idx,
            max_history_events=self.max_history_events,
            history_window_ns=self.history_window_ns,
        )

        sample: dict[str, Any] = {
            "features": torch.from_numpy(win_x),
            "rel_time_sec": torch.from_numpy(rel_time_sec),
            "dt_sec": torch.from_numpy(dt_sec),
            "length": int(win_x.shape[0]),
            "anchor_ts_ns": int(self._timestamps_ns[anchor_idx]),
            "segment_id": int(self._segment_ids[anchor_idx]),
        }
        if self._targets is not None:
            sample["targets"] = torch.from_numpy(self._targets[anchor_idx].copy())
        return sample


def collate_irregular_batch(batch: Sequence[dict[str, Any]]) -> dict[str, torch.Tensor]:
    """Right-pad ragged irregular-time event windows into dense `[B, L_max, ...]` tensors.

    Output tensor shapes:
    - `features`:     `[B, L_max, D]` (float32)
    - `rel_time_sec`: `[B, L_max]` (float32)
    - `dt_sec`:       `[B, L_max]` (float32)
    - `mask`:         `[B, L_max]` (bool, `True` for valid tokens, `False` for pad)
    - `lengths`:      `[B]` (int64)
    - `anchor_ts_ns`: `[B]` (int64)
    - `segment_id`:   `[B]` (int64)
    - `targets`:      `[B, H, 2]` (float32, present only when batch items include targets)
    """
    if not batch:
        raise ValueError("Cannot collate an empty batch.")

    bsz = len(batch)
    lengths = [int(item["length"]) for item in batch]
    l_max = max(lengths)
    feat_dim = int(batch[0]["features"].shape[-1])

    features = torch.zeros((bsz, l_max, feat_dim), dtype=torch.float32)
    rel_time_sec = torch.zeros((bsz, l_max), dtype=torch.float32)
    dt_sec = torch.zeros((bsz, l_max), dtype=torch.float32)
    mask = torch.zeros((bsz, l_max), dtype=torch.bool)

    for b, item in enumerate(batch):
        length = lengths[b]
        features[b, :length] = item["features"]
        rel_time_sec[b, :length] = item["rel_time_sec"]
        dt_sec[b, :length] = item["dt_sec"]
        mask[b, :length] = True

    out: dict[str, torch.Tensor] = {
        "features": features,
        "rel_time_sec": rel_time_sec,
        "dt_sec": dt_sec,
        "mask": mask,
        "lengths": torch.tensor(lengths, dtype=torch.int64),
        "anchor_ts_ns": torch.tensor([int(item["anchor_ts_ns"]) for item in batch], dtype=torch.int64),
        "segment_id": torch.tensor([int(item["segment_id"]) for item in batch], dtype=torch.int64),
    }

    if "targets" in batch[0]:
        out["targets"] = torch.stack([item["targets"] for item in batch], dim=0)

    return out


def build_inference_batch(
    features: np.ndarray,
    timestamps_ns: np.ndarray,
    segment_id: int = 0,
    max_history_events: int = 128,
    history_window_sec: float | None = 30.0,
) -> dict[str, torch.Tensor]:
    """Convert a single causal streaming buffer into a `[1, L, D]` inference batch dict.

    Produces the exact same keys and tensor dtypes as `collate_irregular_batch`
    without targets, ready to pass straight into Phase 3+ models.
    """
    if features.ndim != 2 or features.shape[0] == 0:
        raise ValueError("features must be a non-empty 2D array [L, D].")
    if timestamps_ns.shape != (features.shape[0],):
        raise ValueError("timestamps_ns must match features length.")

    history_window_ns = (
        int(round(history_window_sec * NS_PER_SEC)) if history_window_sec is not None else None
    )
    anchor_idx = features.shape[0] - 1
    win_x, rel_time_sec, dt_sec = _slice_causal_window(
        features=np.asarray(features, dtype=np.float32),
        timestamps_ns=np.asarray(timestamps_ns, dtype=np.int64),
        seg_start=0,
        anchor_idx=anchor_idx,
        max_history_events=max_history_events,
        history_window_ns=history_window_ns,
    )
    item = {
        "features": torch.from_numpy(win_x),
        "rel_time_sec": torch.from_numpy(rel_time_sec),
        "dt_sec": torch.from_numpy(dt_sec),
        "length": int(win_x.shape[0]),
        "anchor_ts_ns": int(timestamps_ns[anchor_idx]),
        "segment_id": int(segment_id),
    }
    return collate_irregular_batch([item])
