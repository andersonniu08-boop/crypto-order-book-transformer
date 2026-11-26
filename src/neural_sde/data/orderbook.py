"""L2 order-book state machine, sequence-gap detection, and top-K snapshot extraction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from neural_sde.data.ingestion import BookEvent


@dataclass(frozen=True, slots=True)
class L2Snapshot:
    """Validated top-K L2 order-book snapshot at a single irregular timestamp."""

    exchange_ts_ns: int
    local_recv_ts_ns: int
    segment_id: int
    bid_prices: np.ndarray  # [K], float64, descending
    bid_sizes: np.ndarray   # [K], float64, >= 0
    ask_prices: np.ndarray  # [K], float64, ascending
    ask_sizes: np.ndarray   # [K], float64, >= 0

    @property
    def best_bid(self) -> float:
        return float(self.bid_prices[0])

    @property
    def best_ask(self) -> float:
        return float(self.ask_prices[0])

    @property
    def mid_price(self) -> float:
        return 0.5 * (self.best_bid + self.best_ask)

    @property
    def spread(self) -> float:
        return self.best_ask - self.best_bid


class OrderBookState:
    """Stateful L2 book reconstructor usable for both offline replay and live streaming.

    Invariants enforced:
    - Incremental diffs are rejected until a valid snapshot has synced the book.
    - Sequence-ID gaps (or regressions) invalidate the book and increment `segment_id`
      so downstream windows never cross a discontinuity.
    - Crossed books (`best_bid >= best_ask`) are dropped and trigger a segment reset.
    """

    def __init__(
        self,
        top_k: int = 10,
        drop_crossed: bool = True,
        require_contiguous_seq: bool = True,
    ) -> None:
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        self.top_k = int(top_k)
        self.drop_crossed = bool(drop_crossed)
        self.require_contiguous_seq = bool(require_contiguous_seq)

        self._bids: dict[float, float] = {}
        self._asks: dict[float, float] = {}
        self._segment_id: int = 0
        self._has_emitted: bool = False
        self._synced: bool = False
        self._last_seq_id: int | None = None
        self._last_exchange_ts_ns: int | None = None

    @property
    def segment_id(self) -> int:
        return self._segment_id

    @property
    def is_synced(self) -> bool:
        return self._synced

    def _invalidate(self) -> None:
        """Clear book state and advance segment boundary on discontinuity."""
        self._bids.clear()
        self._asks.clear()
        self._synced = False
        self._last_seq_id = None
        if self._has_emitted:
            self._segment_id += 1

    def _apply_side_updates(
        self,
        book_side: dict[float, float],
        updates: tuple[tuple[float, float], ...],
    ) -> None:
        for price, size in updates:
            if price <= 0.0:
                continue
            if size <= 0.0:
                book_side.pop(price, None)
            else:
                book_side[price] = size

    def apply_event(self, event: BookEvent) -> L2Snapshot | None:
        """Apply one normalized `BookEvent` and return a validated `L2Snapshot` or `None`."""
        # Reject out-of-order exchange timestamps as a stream discontinuity.
        if (
            self._synced
            and self._last_exchange_ts_ns is not None
            and event.exchange_ts_ns < self._last_exchange_ts_ns
        ):
            self._invalidate()
            if not event.is_snapshot:
                return None

        if event.is_snapshot:
            if self._has_emitted and self._synced:
                # A fresh snapshot mid-stream signals a resync/reconnect boundary.
                self._segment_id += 1
            self._bids.clear()
            self._asks.clear()
            self._apply_side_updates(self._bids, event.bids)
            self._apply_side_updates(self._asks, event.asks)
            self._synced = True
            self._last_seq_id = event.sequence_id
        else:
            if not self._synced:
                return None

            if event.sequence_id is not None and self._last_seq_id is not None:
                if event.sequence_id <= self._last_seq_id:
                    # Stale or duplicate diff
                    return None
                if self.require_contiguous_seq and event.sequence_id != self._last_seq_id + 1:
                    self._invalidate()
                    return None

            self._apply_side_updates(self._bids, event.bids)
            self._apply_side_updates(self._asks, event.asks)
            if event.sequence_id is not None:
                self._last_seq_id = event.sequence_id

        if not self._bids or not self._asks:
            return None

        sorted_bids = sorted(self._bids.items(), key=lambda kv: kv[0], reverse=True)
        sorted_asks = sorted(self._asks.items(), key=lambda kv: kv[0])

        best_bid = sorted_bids[0][0]
        best_ask = sorted_asks[0][0]
        if best_bid >= best_ask:
            if self.drop_crossed:
                self._invalidate()
                return None

        bid_prices = np.empty(self.top_k, dtype=np.float64)
        bid_sizes = np.zeros(self.top_k, dtype=np.float64)
        ask_prices = np.empty(self.top_k, dtype=np.float64)
        ask_sizes = np.zeros(self.top_k, dtype=np.float64)

        n_bids = min(len(sorted_bids), self.top_k)
        for i in range(n_bids):
            bid_prices[i], bid_sizes[i] = sorted_bids[i]
        if n_bids < self.top_k:
            bid_prices[n_bids:] = sorted_bids[n_bids - 1][0]

        n_asks = min(len(sorted_asks), self.top_k)
        for i in range(n_asks):
            ask_prices[i], ask_sizes[i] = sorted_asks[i]
        if n_asks < self.top_k:
            ask_prices[n_asks:] = sorted_asks[n_asks - 1][0]

        self._last_exchange_ts_ns = event.exchange_ts_ns
        self._has_emitted = True

        return L2Snapshot(
            exchange_ts_ns=event.exchange_ts_ns,
            local_recv_ts_ns=event.local_recv_ts_ns,
            segment_id=self._segment_id,
            bid_prices=bid_prices,
            bid_sizes=bid_sizes,
            ask_prices=ask_prices,
            ask_sizes=ask_sizes,
        )


def reconstruct_snapshots(
    events: Iterable[BookEvent],
    top_k: int = 10,
    drop_crossed: bool = True,
    require_contiguous_seq: bool = True,
    coalesce_same_ts: bool = True,
) -> list[L2Snapshot]:
    """Reconstruct validated top-K snapshots from a stream of `BookEvent`s.

    When `coalesce_same_ts=True`, consecutive snapshots with identical
    `(segment_id, exchange_ts_ns)` collapse to the final state at that timestamp.
    """
    book = OrderBookState(
        top_k=top_k,
        drop_crossed=drop_crossed,
        require_contiguous_seq=require_contiguous_seq,
    )
    snapshots: list[L2Snapshot] = []
    for event in events:
        snap = book.apply_event(event)
        if snap is None:
            continue
        if (
            coalesce_same_ts
            and snapshots
            and snapshots[-1].segment_id == snap.segment_id
            and snapshots[-1].exchange_ts_ns == snap.exchange_ts_ns
        ):
            snapshots[-1] = snap
        else:
            snapshots.append(snap)
    return snapshots
