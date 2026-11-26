"""Causal microstructure feature extraction (2A), fold-fit scaling, and optional forward targets.

Features (`extract_causal_features`) and targets (`compute_forward_targets`) are
strictly decoupled so live and offline inference run the exact same feature pipeline
without requiring future timestamps or labels.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Sequence

import numpy as np

from neural_sde.data.ingestion import TradeEvent
from neural_sde.data.orderbook import L2Snapshot

NS_PER_SEC = 1_000_000_000


@dataclass(frozen=True)
class FeatureConfig:
    """Configuration for strictly causal L2 & trade microstructure features."""

    top_k: int = 10
    trade_windows_sec: tuple[float, ...] = (1.0, 5.0)
    rv_window_sec: float = 5.0
    eps_dt: float = 1e-6
    eps_vol: float = 1e-8
    eps_spread: float = 1e-8
    clip_z: float = 10.0


@dataclass(frozen=True)
class TargetConfig:
    """Configuration for multi-horizon forward volatility and OFI targets."""

    horizons_sec: tuple[float, ...] = (1.0, 5.0, 10.0, 30.0)
    volatility_estimator: str = "rv"  # "rv" or "bpv"
    eps_sigma: float = 1e-6
    eps_ofi_scale: float = 1e-6
    ofi_scale_window_sec: float = 30.0


@dataclass
class FeatureFrame:
    """Inference-ready causal feature container (carries no future targets)."""

    features: np.ndarray        # [N, D], float32
    timestamps_ns: np.ndarray   # [N], int64
    segment_ids: np.ndarray     # [N], int64
    mid_prices: np.ndarray      # [N], float64
    ofi_l1: np.ndarray          # [N], float64
    feature_names: list[str] = field(default_factory=list)

    def __len__(self) -> int:
        return int(self.features.shape[0])

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out,
            features=self.features,
            timestamps_ns=self.timestamps_ns,
            segment_ids=self.segment_ids,
            mid_prices=self.mid_prices,
            ofi_l1=self.ofi_l1,
            feature_names=np.asarray(self.feature_names, dtype=object),
        )
        return out

    @classmethod
    def load(cls, path: str | Path) -> FeatureFrame:
        data = np.load(path, allow_pickle=True)
        return cls(
            features=data["features"].astype(np.float32, copy=False),
            timestamps_ns=data["timestamps_ns"].astype(np.int64, copy=False),
            segment_ids=data["segment_ids"].astype(np.int64, copy=False),
            mid_prices=data["mid_prices"].astype(np.float64, copy=False),
            ofi_l1=data["ofi_l1"].astype(np.float64, copy=False),
            feature_names=[str(x) for x in data["feature_names"].tolist()],
        )


def build_feature_names(config: FeatureConfig) -> list[str]:
    k = config.top_k
    names: list[str] = []
    names.extend(f"ask_rel_bps_{i}" for i in range(k))
    names.extend(f"bid_rel_bps_{i}" for i in range(k))
    names.extend(f"ask_log_vol_{i}" for i in range(k))
    names.extend(f"bid_log_vol_{i}" for i in range(k))
    names.extend(f"ofi_lvl_{i}" for i in range(k))
    names.extend(
        [
            "ofi_topk_sum",
            "spread_bps",
            "microprice_dev",
            "queue_imb_l1",
            "queue_imb_topk",
            "bid_depth_slope",
            "ask_depth_slope",
        ]
    )
    names.extend(f"trade_imb_{w:g}s" for w in config.trade_windows_sec)
    names.extend(
        [
            f"rv_{config.rv_window_sec:g}s",
            f"bpv_{config.rv_window_sec:g}s",
            "dt_sec",
            "log_dt",
        ]
    )
    return names


def _cks_ofi_vector(
    prev_bid_p: np.ndarray,
    prev_bid_q: np.ndarray,
    prev_ask_p: np.ndarray,
    prev_ask_q: np.ndarray,
    bid_p: np.ndarray,
    bid_q: np.ndarray,
    ask_p: np.ndarray,
    ask_q: np.ndarray,
) -> np.ndarray:
    """Cont-Kukanov-Stoikov incremental OFI across top-K levels."""
    dw = (bid_p >= prev_bid_p) * bid_q - (bid_p <= prev_bid_p) * prev_bid_q
    dv = (ask_p <= prev_ask_p) * ask_q - (ask_p >= prev_ask_p) * prev_ask_q
    return dw - dv


def extract_causal_features(
    snapshots: Sequence[L2Snapshot],
    trades: Sequence[TradeEvent] | None = None,
    config: FeatureConfig | None = None,
) -> FeatureFrame:
    """Extract strictly causal microstructure features from validated `L2Snapshot`s.

    Modifying any snapshot or trade with timestamp > t_i is guaranteed not to alter
    any feature row at index <= i.
    """
    cfg = config or FeatureConfig()
    k = cfg.top_k
    feature_names = build_feature_names(cfg)
    n = len(snapshots)
    d = len(feature_names)

    if n == 0:
        return FeatureFrame(
            features=np.zeros((0, d), dtype=np.float32),
            timestamps_ns=np.zeros((0,), dtype=np.int64),
            segment_ids=np.zeros((0,), dtype=np.int64),
            mid_prices=np.zeros((0,), dtype=np.float64),
            ofi_l1=np.zeros((0,), dtype=np.float64),
            feature_names=feature_names,
        )

    features = np.zeros((n, d), dtype=np.float32)
    timestamps_ns = np.empty(n, dtype=np.int64)
    segment_ids = np.empty(n, dtype=np.int64)
    mid_prices = np.empty(n, dtype=np.float64)
    ofi_l1 = np.zeros(n, dtype=np.float64)

    # Precompute centered level weights for fast OLS depth slope across levels 0..K-1.
    if k > 1:
        lvl_idx = np.arange(k, dtype=np.float64)
        lvl_centered = lvl_idx - lvl_idx.mean()
        slope_weights = lvl_centered / float(np.dot(lvl_centered, lvl_centered))
    else:
        slope_weights = np.zeros(1, dtype=np.float64)

    # Trade rolling windows (strictly causal two-pointer scan).
    sorted_trades = list(trades) if trades is not None else []
    trade_ptr = 0
    n_trades = len(sorted_trades)
    trade_win_ns = [int(round(w * NS_PER_SEC)) for w in cfg.trade_windows_sec]
    trade_deques: list[deque[tuple[int, float, float]]] = [deque() for _ in trade_win_ns]
    trade_signed_sums = [0.0 for _ in trade_win_ns]
    trade_abs_sums = [0.0 for _ in trade_win_ns]

    # Rolling causal RV & BPV state within current segment.
    rv_win_ns = int(round(cfg.rv_window_sec * NS_PER_SEC))
    ret_deque: deque[tuple[int, float]] = deque()

    prev_snap: L2Snapshot | None = None
    prev_mid: float | None = None

    for i, snap in enumerate(snapshots):
        if snap.bid_prices.shape[0] < k or snap.ask_prices.shape[0] < k:
            raise ValueError(
                f"Snapshot depth ({snap.bid_prices.shape[0]}, {snap.ask_prices.shape[0]}) < top_k ({k})."
            )

        ts_ns = snap.exchange_ts_ns
        seg_id = snap.segment_id
        bid_p = snap.bid_prices[:k]
        bid_q = np.maximum(snap.bid_sizes[:k], 0.0)
        ask_p = snap.ask_prices[:k]
        ask_q = np.maximum(snap.ask_sizes[:k], 0.0)

        mid = 0.5 * (bid_p[0] + ask_p[0])
        spread = max(ask_p[0] - bid_p[0], 0.0)
        timestamps_ns[i] = ts_ns
        segment_ids[i] = seg_id
        mid_prices[i] = mid

        same_segment = prev_snap is not None and prev_snap.segment_id == seg_id
        if not same_segment:
            ret_deque.clear()
            for q_idx in range(len(trade_deques)):
                trade_deques[q_idx].clear()
                trade_signed_sums[q_idx] = 0.0
                trade_abs_sums[q_idx] = 0.0
            # Advance trade pointer past old trades strictly before new segment start window.
            max_tw = max(trade_win_ns) if trade_win_ns else 0
            while trade_ptr < n_trades and sorted_trades[trade_ptr].exchange_ts_ns < ts_ns - max_tw:
                trade_ptr += 1

        # 1. Top-K relative prices (bps) & log-volumes
        inv_mid_bps = 1e4 / max(mid, cfg.eps_spread)
        ask_rel_bps = (ask_p - mid) * inv_mid_bps
        bid_rel_bps = (mid - bid_p) * inv_mid_bps
        ask_log_vol = np.log1p(ask_q)
        bid_log_vol = np.log1p(bid_q)

        # 2. Multi-level OFI
        if same_segment and prev_snap is not None:
            ofi_vec = _cks_ofi_vector(
                prev_snap.bid_prices[:k],
                np.maximum(prev_snap.bid_sizes[:k], 0.0),
                prev_snap.ask_prices[:k],
                np.maximum(prev_snap.ask_sizes[:k], 0.0),
                bid_p,
                bid_q,
                ask_p,
                ask_q,
            )
            dt_sec = max((ts_ns - prev_snap.exchange_ts_ns) / NS_PER_SEC, 0.0)
        else:
            ofi_vec = np.zeros(k, dtype=np.float64)
            dt_sec = 0.0

        ofi_l1[i] = float(ofi_vec[0])
        ofi_topk_sum = float(np.sum(ofi_vec))

        # 3. Book geometry
        spread_bps = spread * inv_mid_bps
        l1_sum = bid_q[0] + ask_q[0]
        microprice = (ask_p[0] * bid_q[0] + bid_p[0] * ask_q[0]) / (l1_sum + cfg.eps_vol)
        microprice_dev = (microprice - mid) / (spread + cfg.eps_spread)
        queue_imb_l1 = (bid_q[0] - ask_q[0]) / (l1_sum + cfg.eps_vol)
        bid_sum = float(np.sum(bid_q))
        ask_sum = float(np.sum(ask_q))
        queue_imb_topk = (bid_sum - ask_sum) / (bid_sum + ask_sum + cfg.eps_vol)
        bid_slope = float(np.dot(slope_weights, bid_log_vol))
        ask_slope = float(np.dot(slope_weights, ask_log_vol))

        # 4. Causal rolling trade-sign imbalance
        while trade_ptr < n_trades and sorted_trades[trade_ptr].exchange_ts_ns <= ts_ns:
            tr = sorted_trades[trade_ptr]
            signed_v = float(tr.side) * float(tr.size)
            abs_v = abs(float(tr.size))
            for q_idx, w_ns in enumerate(trade_win_ns):
                if tr.exchange_ts_ns >= ts_ns - w_ns:
                    trade_deques[q_idx].append((tr.exchange_ts_ns, signed_v, abs_v))
                    trade_signed_sums[q_idx] += signed_v
                    trade_abs_sums[q_idx] += abs_v
            trade_ptr += 1

        trade_imbs: list[float] = []
        for q_idx, w_ns in enumerate(trade_win_ns):
            cutoff = ts_ns - w_ns
            dq = trade_deques[q_idx]
            while dq and dq[0][0] < cutoff:
                _, old_sv, old_av = dq.popleft()
                trade_signed_sums[q_idx] -= old_sv
                trade_abs_sums[q_idx] -= old_av
            trade_imbs.append(trade_signed_sums[q_idx] / (trade_abs_sums[q_idx] + cfg.eps_vol))

        # 5. Causal rolling RV & BPV
        if same_segment and prev_mid is not None and prev_mid > 0.0 and mid > 0.0:
            log_ret = math.log(mid / prev_mid)
            ret_deque.append((ts_ns, log_ret))
        rv_cutoff = ts_ns - rv_win_ns
        while ret_deque and ret_deque[0][0] < rv_cutoff:
            ret_deque.popleft()

        if ret_deque:
            rets = np.fromiter((r for _, r in ret_deque), dtype=np.float64, count=len(ret_deque))
            rv = math.sqrt(float(np.dot(rets, rets)) + cfg.eps_vol)
            if rets.size >= 2:
                bpv_sum = float(np.dot(np.abs(rets[1:]), np.abs(rets[:-1])))
                bpv = math.sqrt(0.5 * math.pi * bpv_sum + cfg.eps_vol)
            else:
                bpv = rv
        else:
            rv = math.sqrt(cfg.eps_vol)
            bpv = rv

        # 6. Inter-arrival time
        log_dt = math.log(dt_sec + cfg.eps_dt)

        # Pack row
        col = 0
        features[i, col : col + k] = ask_rel_bps
        col += k
        features[i, col : col + k] = bid_rel_bps
        col += k
        features[i, col : col + k] = ask_log_vol
        col += k
        features[i, col : col + k] = bid_log_vol
        col += k
        features[i, col : col + k] = ofi_vec
        col += k
        features[i, col : col + 7] = (
            ofi_topk_sum,
            spread_bps,
            microprice_dev,
            queue_imb_l1,
            queue_imb_topk,
            bid_slope,
            ask_slope,
        )
        col += 7
        for val in trade_imbs:
            features[i, col] = val
            col += 1
        features[i, col : col + 4] = (rv, bpv, dt_sec, log_dt)

        prev_snap = snap
        prev_mid = mid

    return FeatureFrame(
        features=features,
        timestamps_ns=timestamps_ns,
        segment_ids=segment_ids,
        mid_prices=mid_prices,
        ofi_l1=ofi_l1,
        feature_names=feature_names,
    )


class CausalFeatureScaler:
    """Fold-fit robust median/IQR scaler with winsorized clipping for train & inference."""

    def __init__(self, clip_z: float = 10.0, eps: float = 1e-6) -> None:
        self.clip_z = float(clip_z)
        self.eps = float(eps)
        self.median_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, x_train: np.ndarray) -> CausalFeatureScaler:
        """Fit strictly on training fold features `x_train` of shape `[N_train, D]`."""
        if x_train.ndim != 2 or x_train.shape[0] == 0:
            raise ValueError("x_train must be a non-empty 2D array [N, D].")
        arr = np.asarray(x_train, dtype=np.float64)
        med = np.median(arr, axis=0)
        q25 = np.percentile(arr, 25.0, axis=0)
        q75 = np.percentile(arr, 75.0, axis=0)
        iqr = q75 - q25
        std = np.std(arr, axis=0)
        scale = np.where(iqr > self.eps, iqr, np.where(std > self.eps, std, 1.0))
        self.median_ = med.astype(np.float32)
        self.scale_ = scale.astype(np.float32)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Apply fitted robust scaling to `[..., D]` features without mutating input."""
        if self.median_ is None or self.scale_ is None:
            raise RuntimeError("CausalFeatureScaler must be fitted before transform().")
        z = (np.asarray(x, dtype=np.float32) - self.median_) / self.scale_
        return np.clip(z, -self.clip_z, self.clip_z).astype(np.float32, copy=False)

    def fit_transform(self, x_train: np.ndarray) -> np.ndarray:
        return self.fit(x_train).transform(x_train)

    def save(self, path: str | Path) -> Path:
        if self.median_ is None or self.scale_ is None:
            raise RuntimeError("Cannot save an unfitted CausalFeatureScaler.")
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            out,
            median=self.median_,
            scale=self.scale_,
            clip_z=np.asarray(self.clip_z, dtype=np.float32),
            eps=np.asarray(self.eps, dtype=np.float32),
        )
        return out

    @classmethod
    def load(cls, path: str | Path) -> CausalFeatureScaler:
        data = np.load(path)
        scaler = cls(clip_z=float(data["clip_z"]), eps=float(data["eps"]))
        scaler.median_ = data["median"].astype(np.float32)
        scaler.scale_ = data["scale"].astype(np.float32)
        return scaler


def compute_forward_targets(
    frame: FeatureFrame,
    config: TargetConfig | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute multi-horizon forward `(log_sigma, normalized_ofi)` targets `[N, H, 2]`.

    Only called during offline training/evaluation; never needed during inference.
    Rows whose segment ends before `t_i + max(horizons_sec)` are marked invalid
    (`valid_mask[i] = False`) so targets never cross segment boundaries or truncate.
    """
    cfg = config or TargetConfig()
    if cfg.volatility_estimator not in {"rv", "bpv"}:
        raise ValueError(f"Unsupported volatility_estimator: {cfg.volatility_estimator!r}")

    n = len(frame)
    horizons_ns = [int(round(h * NS_PER_SEC)) for h in cfg.horizons_sec]
    num_h = len(horizons_ns)
    targets = np.full((n, num_h, 2), np.nan, dtype=np.float32)
    valid_mask = np.zeros(n, dtype=bool)
    if n == 0 or num_h == 0:
        return targets, valid_mask

    max_h_ns = max(horizons_ns)
    scale_win_ns = int(round(cfg.ofi_scale_window_sec * NS_PER_SEC))
    ts = frame.timestamps_ns
    segs = frame.segment_ids
    mids = frame.mid_prices
    ofi1 = frame.ofi_l1

    # Process each contiguous segment independently so targets never cross gaps.
    seg_starts = [0] + [i for i in range(1, n) if segs[i] != segs[i - 1]] + [n]

    for s_idx in range(len(seg_starts) - 1):
        start, end = seg_starts[s_idx], seg_starts[s_idx + 1]
        seg_len = end - start
        if seg_len < 2:
            continue

        seg_ts = ts[start:end]
        seg_mids = mids[start:end]
        seg_ofi = ofi1[start:end]
        seg_last_ts = int(seg_ts[-1])

        # Step log-returns within segment: ret[0] = 0.0, ret[k] = log(m[k] / m[k-1])
        log_rets = np.zeros(seg_len, dtype=np.float64)
        log_rets[1:] = np.log(np.maximum(seg_mids[1:], 1e-12) / np.maximum(seg_mids[:-1], 1e-12))

        # Prefix sums for O(1) window queries over (i, j_end]
        sq_ret_prefix = np.zeros(seg_len + 1, dtype=np.float64)
        sq_ret_prefix[1:] = np.cumsum(log_rets * log_rets)

        bpv_term = np.zeros(seg_len, dtype=np.float64)
        if seg_len >= 2:
            bpv_term[1:] = np.abs(log_rets[1:]) * np.abs(log_rets[:-1])
        bpv_prefix = np.zeros(seg_len + 1, dtype=np.float64)
        bpv_prefix[1:] = np.cumsum(bpv_term)

        ofi_prefix = np.zeros(seg_len + 1, dtype=np.float64)
        ofi_prefix[1:] = np.cumsum(seg_ofi)

        abs_ofi_prefix = np.zeros(seg_len + 1, dtype=np.float64)
        abs_ofi_prefix[1:] = np.cumsum(np.abs(seg_ofi))

        for local_i in range(seg_len):
            t_i = int(seg_ts[local_i])
            if t_i + max_h_ns > seg_last_ts:
                break

            # Strictly causal trailing scale for OFI normalization over [t_i - scale_win, t_i]
            scale_left = int(np.searchsorted(seg_ts, t_i - scale_win_ns, side="left"))
            scale_count = max(1, local_i - scale_left + 1)
            trailing_abs_ofi = (abs_ofi_prefix[local_i + 1] - abs_ofi_prefix[scale_left]) / scale_count
            ofi_denom = trailing_abs_ofi + cfg.eps_ofi_scale

            global_i = start + local_i
            valid_mask[global_i] = True

            for h_idx, h_ns in enumerate(horizons_ns):
                # Exclusive start (local_i), inclusive end (j_end - 1) for timestamps <= t_i + h_ns
                j_end = int(np.searchsorted(seg_ts, t_i + h_ns, side="right"))
                # Events strictly after local_i up to j_end - 1 -> slice [local_i + 1 : j_end]
                if j_end <= local_i + 1:
                    sigma = 0.0
                    cum_ofi = 0.0
                else:
                    if cfg.volatility_estimator == "rv":
                        var_sum = max(0.0, sq_ret_prefix[j_end] - sq_ret_prefix[local_i + 1])
                        sigma = math.sqrt(var_sum)
                    else:
                        # BPV needs adjacent pairs both strictly inside (local_i, j_end - 1]
                        if j_end >= local_i + 3:
                            bpv_sum = max(0.0, bpv_prefix[j_end] - bpv_prefix[local_i + 2])
                            sigma = math.sqrt(0.5 * math.pi * bpv_sum)
                        else:
                            var_sum = max(0.0, sq_ret_prefix[j_end] - sq_ret_prefix[local_i + 1])
                            sigma = math.sqrt(var_sum)
                    cum_ofi = ofi_prefix[j_end] - ofi_prefix[local_i + 1]

                targets[global_i, h_idx, 0] = math.log(sigma + cfg.eps_sigma)
                targets[global_i, h_idx, 1] = cum_ofi / ofi_denom

    return targets, valid_mask
