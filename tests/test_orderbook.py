"""Unit tests for L2 order-book state machine, gap handling, crossed books, and ingestion."""

from __future__ import annotations

from types import SimpleNamespace
import numpy as np
import pytest

from neural_sde.data.ingestion import (
    BookEvent,
    ParquetEventWriter,
    TradeEvent,
    cryptofeed_book_to_event,
    cryptofeed_trade_to_event,
    load_book_events,
    load_trade_events,
)
from neural_sde.data.orderbook import OrderBookState, reconstruct_snapshots


def _make_snapshot(
    ts_ns: int,
    seq: int | None,
    bids: tuple[tuple[float, float], ...] = ((100.0, 2.0), (99.5, 5.0)),
    asks: tuple[tuple[float, float], ...] = ((100.5, 3.0), (101.0, 4.0)),
) -> BookEvent:
    return BookEvent(
        exchange="BINANCE_FUTURES",
        symbol="BTC-USDT-PERP",
        exchange_ts_ns=ts_ns,
        local_recv_ts_ns=ts_ns + 1000,
        is_snapshot=True,
        bids=bids,
        asks=asks,
        sequence_id=seq,
    )


def _make_diff(
    ts_ns: int,
    seq: int | None,
    bids: tuple[tuple[float, float], ...] = (),
    asks: tuple[tuple[float, float], ...] = (),
) -> BookEvent:
    return BookEvent(
        exchange="BINANCE_FUTURES",
        symbol="BTC-USDT-PERP",
        exchange_ts_ns=ts_ns,
        local_recv_ts_ns=ts_ns + 1000,
        is_snapshot=False,
        bids=bids,
        asks=asks,
        sequence_id=seq,
    )


def test_snapshot_and_diff_sync_and_removal() -> None:
    book = OrderBookState(top_k=3)

    # Diff before initial snapshot is ignored
    assert book.apply_event(_make_diff(1_000_000_000, seq=1, bids=((100.0, 1.0),))) is None
    assert not book.is_synced

    snap0 = book.apply_event(_make_snapshot(2_000_000_000, seq=10))
    assert snap0 is not None
    assert snap0.segment_id == 0
    assert snap0.best_bid == 100.0
    assert snap0.best_ask == 100.5
    assert snap0.bid_sizes[2] == 0.0  # padded deeper level

    # Remove top bid and add a better ask
    snap1 = book.apply_event(
        _make_diff(2_100_000_000, seq=11, bids=((100.0, 0.0),), asks=((100.25, 1.5),))
    )
    assert snap1 is not None
    assert snap1.segment_id == 0
    assert snap1.best_bid == 99.5
    assert snap1.best_ask == 100.25
    assert np.isclose(snap1.ask_sizes[0], 1.5)


def test_sequence_gap_resets_and_increments_segment() -> None:
    book = OrderBookState(top_k=2, require_contiguous_seq=True)
    s0 = book.apply_event(_make_snapshot(1_000_000_000, seq=100))
    assert s0 is not None and s0.segment_id == 0

    # Gap: jump from 100 -> 105
    assert book.apply_event(_make_diff(1_100_000_000, seq=105, bids=((100.1, 1.0),))) is None
    assert not book.is_synced

    # Subsequent diffs ignored until new snapshot
    assert book.apply_event(_make_diff(1_200_000_000, seq=106, bids=((100.2, 1.0),))) is None

    # Fresh snapshot recovers on next segment_id
    s1 = book.apply_event(_make_snapshot(1_300_000_000, seq=200))
    assert s1 is not None
    assert s1.segment_id == 1


def test_crossed_book_rejected_and_increments_segment() -> None:
    book = OrderBookState(top_k=2, drop_crossed=True)
    s0 = book.apply_event(_make_snapshot(1_000_000_000, seq=1))
    assert s0 is not None and s0.segment_id == 0

    # Cross the book: bid 101.0 >= ask 100.5
    assert book.apply_event(_make_diff(1_100_000_000, seq=2, bids=((101.0, 2.0),))) is None
    assert not book.is_synced

    # Recovery snapshot gets new segment
    s1 = book.apply_event(_make_snapshot(1_200_000_000, seq=3))
    assert s1 is not None
    assert s1.segment_id == 1


def test_coalesce_same_timestamp_keeps_latest_state() -> None:
    events = [
        _make_snapshot(1_000_000_000, seq=1),
        _make_diff(1_100_000_000, seq=2, bids=((100.1, 4.0),)),
        _make_diff(1_100_000_000, seq=3, bids=((100.2, 6.0),)),
    ]
    snaps = reconstruct_snapshots(events, top_k=2, coalesce_same_ts=True)
    assert len(snaps) == 2
    assert snaps[-1].best_bid == 100.2
    assert np.isclose(snaps[-1].bid_sizes[0], 6.0)


def test_cryptofeed_adapters_and_parquet_roundtrip(tmp_path) -> None:
    fake_book = SimpleNamespace(
        exchange="BINANCE_FUTURES",
        symbol="BTC-USDT-PERP",
        timestamp=1_700_000_000.125,
        sequence_number=42,
        delta=None,
        book=SimpleNamespace(bids={100.0: 2.0}, asks={100.5: 3.0}),
    )
    fake_trade = SimpleNamespace(
        exchange="BINANCE_FUTURES",
        symbol="BTC-USDT-PERP",
        timestamp=1_700_000_000.250,
        price=100.5,
        amount=0.75,
        side="buy",
        id="t-1",
    )

    b_ev = cryptofeed_book_to_event(fake_book, receipt_timestamp=1_700_000_000.130)
    t_ev = cryptofeed_trade_to_event(fake_trade, receipt_timestamp=1_700_000_000.255)
    assert b_ev.is_snapshot and b_ev.sequence_id == 42
    assert t_ev.side == 1 and np.isclose(t_ev.size, 0.75)

    pytest.importorskip("pyarrow")
    with ParquetEventWriter(tmp_path, flush_every_events=10) as writer:
        writer.write_book(b_ev)
        writer.write_trade(t_ev)

    loaded_books = load_book_events(tmp_path)
    loaded_trades = load_trade_events(tmp_path)
    assert loaded_books == [b_ev]
    assert loaded_trades == [t_ev]
