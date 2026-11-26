"""Unit tests for causal microstructure features, fold-fit scaler, and forward targets."""

from __future__ import annotations

import numpy as np

from neural_sde.data.features import (
    CausalFeatureScaler,
    FeatureConfig,
    TargetConfig,
    compute_forward_targets,
    extract_causal_features,
)
from neural_sde.data.ingestion import TradeEvent
from neural_sde.data.orderbook import L2Snapshot

NS_PER_SEC = 1_000_000_000


def _synthetic_stream(
    n: int = 80,
    top_k: int = 3,
    step_ms: int = 250,
    segment_break_at: int | None = None,
) -> tuple[list[L2Snapshot], list[TradeEvent]]:
    rng = np.random.default_rng(7)
    snaps: list[L2Snapshot] = []
    trades: list[TradeEvent] = []
    mid = 1000.0
    ts = 1_700_000_000 * NS_PER_SEC
    seg = 0

    for i in range(n):
        if segment_break_at is not None and i == segment_break_at:
            seg += 1
            ts += 5 * NS_PER_SEC
        else:
            ts += step_ms * 1_000_000

        mid += float(rng.normal(0.0, 0.2))
        bid_p = np.array([mid - 0.5 - 0.5 * k for k in range(top_k)], dtype=np.float64)
        ask_p = np.array([mid + 0.5 + 0.5 * k for k in range(top_k)], dtype=np.float64)
        bid_q = rng.uniform(1.0, 10.0, size=top_k)
        ask_q = rng.uniform(1.0, 10.0, size=top_k)

        snaps.append(
            L2Snapshot(
                exchange_ts_ns=ts,
                local_recv_ts_ns=ts + 1000,
                segment_id=seg,
                bid_prices=bid_p,
                bid_sizes=bid_q,
                ask_prices=ask_p,
                ask_sizes=ask_q,
            )
        )
        trades.append(
            TradeEvent(
                exchange="BINANCE_FUTURES",
                symbol="BTC-USDT-PERP",
                exchange_ts_ns=ts - 10_000_000,
                local_recv_ts_ns=ts - 9_000_000,
                price=mid,
                size=float(rng.uniform(0.1, 2.0)),
                side=1 if rng.random() > 0.5 else -1,
            )
        )
    return snaps, trades


def test_causal_invariance_future_mutation_does_not_affect_past() -> None:
    snaps, trades = _synthetic_stream(n=60, top_k=3)
    cfg = FeatureConfig(top_k=3, trade_windows_sec=(1.0, 3.0), rv_window_sec=2.0)

    base = extract_causal_features(snaps, trades=trades, config=cfg)

    # Mutate all snapshots and trades strictly after index cut
    cut = 30
    snaps_mut = list(snaps)
    for i in range(cut + 1, len(snaps_mut)):
        s = snaps_mut[i]
        snaps_mut[i] = L2Snapshot(
            exchange_ts_ns=s.exchange_ts_ns,
            local_recv_ts_ns=s.local_recv_ts_ns,
            segment_id=s.segment_id,
            bid_prices=s.bid_prices * 1.5,
            bid_sizes=s.bid_sizes * 20.0,
            ask_prices=s.ask_prices * 1.5,
            ask_sizes=s.ask_sizes * 0.1,
        )
    trades_mut = [
        TradeEvent(
            exchange=t.exchange,
            symbol=t.symbol,
            exchange_ts_ns=t.exchange_ts_ns,
            local_recv_ts_ns=t.local_recv_ts_ns,
            price=t.price * 2.0,
            size=t.size * 50.0,
            side=-t.side,
        )
        if t.exchange_ts_ns > snaps[cut].exchange_ts_ns
        else t
        for t in trades
    ]

    mutated = extract_causal_features(snaps_mut, trades=trades_mut, config=cfg)
    assert np.array_equal(base.features[: cut + 1], mutated.features[: cut + 1])
    assert not np.array_equal(base.features[cut + 1 :], mutated.features[cut + 1 :])


def test_cks_ofi_signs_and_segment_reset() -> None:
    t0 = 1_700_000_000 * NS_PER_SEC
    s0 = L2Snapshot(t0, t0, 0, np.array([100.0]), np.array([5.0]), np.array([101.0]), np.array([5.0]))
    # Bid queue grows by +3 at same price -> OFI = +3
    s1 = L2Snapshot(t0 + NS_PER_SEC, t0 + NS_PER_SEC, 0, np.array([100.0]), np.array([8.0]), np.array([101.0]), np.array([5.0]))
    # Ask queue grows by +4 at same price -> OFI = -4
    s2 = L2Snapshot(t0 + 2 * NS_PER_SEC, t0 + 2 * NS_PER_SEC, 0, np.array([100.0]), np.array([8.0]), np.array([101.0]), np.array([9.0]))
    # New segment resets OFI and dt to 0
    s3 = L2Snapshot(t0 + 10 * NS_PER_SEC, t0 + 10 * NS_PER_SEC, 1, np.array([105.0]), np.array([2.0]), np.array([106.0]), np.array([2.0]))

    cfg = FeatureConfig(top_k=1, trade_windows_sec=(), rv_window_sec=2.0)
    frame = extract_causal_features([s0, s1, s2, s3], config=cfg)

    assert np.isclose(frame.ofi_l1[0], 0.0)
    assert np.isclose(frame.ofi_l1[1], 3.0)
    assert np.isclose(frame.ofi_l1[2], -4.0)
    assert np.isclose(frame.ofi_l1[3], 0.0)
    dt_idx = frame.feature_names.index("dt_sec")
    assert np.isclose(frame.features[3, dt_idx], 0.0)


def test_feature_scaler_and_frame_persistence(tmp_path) -> None:
    snaps, trades = _synthetic_stream(n=40, top_k=2)
    frame = extract_causal_features(snaps, trades=trades, config=FeatureConfig(top_k=2))
    assert np.all(np.isfinite(frame.features))

    saved_frame = frame.save(tmp_path / "frame.npz")
    reloaded = frame.load(saved_frame)
    assert np.array_equal(reloaded.features, frame.features)
    assert reloaded.feature_names == frame.feature_names

    scaler = CausalFeatureScaler(clip_z=5.0).fit(frame.features[:25])
    scaled = scaler.transform(frame.features)
    assert np.all(scaled <= 5.0) and np.all(scaled >= -5.0)

    scaler_path = scaler.save(tmp_path / "scaler.npz")
    scaler2 = CausalFeatureScaler.load(scaler_path)
    assert np.allclose(scaler.transform(frame.features), scaler2.transform(frame.features))


def test_forward_targets_respect_segment_boundaries_and_estimators() -> None:
    snaps, trades = _synthetic_stream(n=80, top_k=2, step_ms=500, segment_break_at=40)
    frame = extract_causal_features(snaps, trades=trades, config=FeatureConfig(top_k=2))

    for est in ("rv", "bpv"):
        t_cfg = TargetConfig(horizons_sec=(1.0, 2.0), volatility_estimator=est)
        targets, valid = compute_forward_targets(frame, config=t_cfg)
        assert targets.shape == (len(frame), 2, 2)
        # Rows within 2.0s of segment 0 end (index 39) or segment 1 end (index 79) must be invalid
        assert not valid[39]
        assert not valid[38]
        assert not valid[79]
        assert valid[0]
        assert np.all(np.isfinite(targets[valid]))
        assert np.all(np.isnan(targets[~valid]))
