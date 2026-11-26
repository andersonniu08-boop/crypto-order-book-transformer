"""Unified cryptofeed ingestion and partitioned Parquet storage for L2 books and trades.

Both live streaming and historical Parquet replay emit the exact same normalized
`BookEvent` and `TradeEvent` dataclasses so downstream book reconstruction,
feature extraction, and future live inference share zero schema skew.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import time
from typing import Any, Callable, Iterable, Sequence

BookCallback = Callable[["BookEvent"], None]
TradeCallback = Callable[["TradeEvent"], None]


@dataclass(frozen=True, slots=True)
class BookEvent:
    """Normalized L2 order-book snapshot or incremental diff."""

    exchange: str
    symbol: str
    exchange_ts_ns: int
    local_recv_ts_ns: int
    is_snapshot: bool
    bids: tuple[tuple[float, float], ...]
    asks: tuple[tuple[float, float], ...]
    sequence_id: int | None = None


@dataclass(frozen=True, slots=True)
class TradeEvent:
    """Normalized executed trade tick (`side`: +1 buy aggressor, -1 sell aggressor)."""

    exchange: str
    symbol: str
    exchange_ts_ns: int
    local_recv_ts_ns: int
    price: float
    size: float
    side: int
    trade_id: str | None = None


def _seconds_to_ns(ts: float | int | None, fallback_ns: int) -> int:
    if ts is None:
        return fallback_ns
    return int(round(float(ts) * 1_000_000_000))


def _normalize_side(raw_side: Any) -> int:
    if isinstance(raw_side, (int, float)):
        return 1 if raw_side >= 0 else -1
    text = str(raw_side).strip().lower()
    if text in {"buy", "bid", "b", "1", "+1"}:
        return 1
    if text in {"sell", "ask", "s", "-1"}:
        return -1
    raise ValueError(f"Unrecognized trade aggressor side: {raw_side!r}")


def _extract_levels(side_book: Any, max_depth: int | None = None) -> tuple[tuple[float, float], ...]:
    """Convert cryptofeed book mapping or sequence of pairs into float tuples."""
    if side_book is None:
        return ()
    if hasattr(side_book, "to_dict"):
        items = side_book.to_dict().items()
    elif isinstance(side_book, dict):
        items = side_book.items()
    else:
        items = side_book

    levels = [(float(price), float(size)) for price, size in items]
    if max_depth is not None and len(levels) > max_depth:
        levels = levels[:max_depth]
    return tuple(levels)


def cryptofeed_book_to_event(
    book: Any,
    receipt_timestamp: float | None = None,
    max_depth: int | None = None,
) -> BookEvent:
    """Convert a `cryptofeed.types.OrderBook` callback payload to `BookEvent`."""
    now_ns = time.time_ns()
    recv_ns = _seconds_to_ns(receipt_timestamp, fallback_ns=now_ns)
    exch_ns = _seconds_to_ns(getattr(book, "timestamp", None), fallback_ns=recv_ns)

    delta = getattr(book, "delta", None)
    is_snapshot = delta is None
    if is_snapshot:
        raw_bids = getattr(book.book, "bids", None) if hasattr(book, "book") else getattr(book, "bids", None)
        raw_asks = getattr(book.book, "asks", None) if hasattr(book, "book") else getattr(book, "asks", None)
        bids = _extract_levels(raw_bids, max_depth=max_depth)
        asks = _extract_levels(raw_asks, max_depth=max_depth)
    else:
        bids = _extract_levels(delta.get("bid") or delta.get("bids"), max_depth=None)
        asks = _extract_levels(delta.get("ask") or delta.get("asks"), max_depth=None)

    seq_raw = getattr(book, "sequence_number", None)
    seq_id = int(seq_raw) if seq_raw is not None else None

    return BookEvent(
        exchange=str(getattr(book, "exchange", "UNKNOWN")),
        symbol=str(getattr(book, "symbol", "UNKNOWN")),
        exchange_ts_ns=exch_ns,
        local_recv_ts_ns=recv_ns,
        is_snapshot=is_snapshot,
        bids=bids,
        asks=asks,
        sequence_id=seq_id,
    )


def cryptofeed_trade_to_event(
    trade: Any,
    receipt_timestamp: float | None = None,
) -> TradeEvent:
    """Convert a `cryptofeed.types.Trade` callback payload to `TradeEvent`."""
    now_ns = time.time_ns()
    recv_ns = _seconds_to_ns(receipt_timestamp, fallback_ns=now_ns)
    exch_ns = _seconds_to_ns(getattr(trade, "timestamp", None), fallback_ns=recv_ns)

    raw_id = getattr(trade, "id", None)
    return TradeEvent(
        exchange=str(getattr(trade, "exchange", "UNKNOWN")),
        symbol=str(getattr(trade, "symbol", "UNKNOWN")),
        exchange_ts_ns=exch_ns,
        local_recv_ts_ns=recv_ns,
        price=float(trade.price),
        size=float(trade.amount),
        side=_normalize_side(trade.side),
        trade_id=str(raw_id) if raw_id is not None else None,
    )


def _require_pyarrow() -> tuple[Any, Any]:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError(
            "pyarrow is required for Parquet event storage. Install with `pip install pyarrow`."
        ) from exc
    return pa, pq


def _utc_day_str(ts_ns: int) -> str:
    return datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=timezone.utc).strftime("%Y-%m-%d")


class ParquetEventWriter:
    """Buffered writer persisting `BookEvent` and `TradeEvent` streams to partitioned Parquet.

    Partition layout: `{root_dir}/{exchange}/{symbol}/{YYYY-MM-DD}/books_*.parquet`
    and `trades_*.parquet`. Timestamps are stored strictly as `int64` nanoseconds.
    """

    def __init__(self, root_dir: str | Path, flush_every_events: int = 5000) -> None:
        self.root_dir = Path(root_dir)
        self.flush_every_events = max(1, int(flush_every_events))
        self._book_buf: list[BookEvent] = []
        self._trade_buf: list[TradeEvent] = []
        self._file_counter = 0

    def write_book(self, event: BookEvent) -> None:
        self._book_buf.append(event)
        if len(self._book_buf) >= self.flush_every_events:
            self.flush_books()

    def write_trade(self, event: TradeEvent) -> None:
        self._trade_buf.append(event)
        if len(self._trade_buf) >= self.flush_every_events:
            self.flush_trades()

    def flush_books(self) -> list[Path]:
        if not self._book_buf:
            return []
        pa, pq = _require_pyarrow()
        grouped: dict[tuple[str, str, str], list[BookEvent]] = {}
        for ev in self._book_buf:
            key = (ev.exchange, ev.symbol, _utc_day_str(ev.exchange_ts_ns))
            grouped.setdefault(key, []).append(ev)

        written: list[Path] = []
        schema = pa.schema(
            [
                ("exchange", pa.string()),
                ("symbol", pa.string()),
                ("exchange_ts_ns", pa.int64()),
                ("local_recv_ts_ns", pa.int64()),
                ("is_snapshot", pa.bool_()),
                ("sequence_id", pa.int64()),
                ("bid_prices", pa.list_(pa.float64())),
                ("bid_sizes", pa.list_(pa.float64())),
                ("ask_prices", pa.list_(pa.float64())),
                ("ask_sizes", pa.list_(pa.float64())),
            ]
        )

        for (exchange, symbol, day), events in grouped.items():
            out_dir = self.root_dir / exchange / symbol / day
            out_dir.mkdir(parents=True, exist_ok=True)
            self._file_counter += 1
            out_path = out_dir / f"books_{events[0].exchange_ts_ns}_{self._file_counter:06d}.parquet"
            table = pa.table(
                {
                    "exchange": [e.exchange for e in events],
                    "symbol": [e.symbol for e in events],
                    "exchange_ts_ns": [e.exchange_ts_ns for e in events],
                    "local_recv_ts_ns": [e.local_recv_ts_ns for e in events],
                    "is_snapshot": [e.is_snapshot for e in events],
                    "sequence_id": [e.sequence_id for e in events],
                    "bid_prices": [[p for p, _ in e.bids] for e in events],
                    "bid_sizes": [[s for _, s in e.bids] for e in events],
                    "ask_prices": [[p for p, _ in e.asks] for e in events],
                    "ask_sizes": [[s for _, s in e.asks] for e in events],
                },
                schema=schema,
            )
            pq.write_table(table, out_path, compression="snappy")
            written.append(out_path)

        self._book_buf.clear()
        return written

    def flush_trades(self) -> list[Path]:
        if not self._trade_buf:
            return []
        pa, pq = _require_pyarrow()
        grouped: dict[tuple[str, str, str], list[TradeEvent]] = {}
        for ev in self._trade_buf:
            key = (ev.exchange, ev.symbol, _utc_day_str(ev.exchange_ts_ns))
            grouped.setdefault(key, []).append(ev)

        written: list[Path] = []
        schema = pa.schema(
            [
                ("exchange", pa.string()),
                ("symbol", pa.string()),
                ("exchange_ts_ns", pa.int64()),
                ("local_recv_ts_ns", pa.int64()),
                ("price", pa.float64()),
                ("size", pa.float64()),
                ("side", pa.int8()),
                ("trade_id", pa.string()),
            ]
        )

        for (exchange, symbol, day), events in grouped.items():
            out_dir = self.root_dir / exchange / symbol / day
            out_dir.mkdir(parents=True, exist_ok=True)
            self._file_counter += 1
            out_path = out_dir / f"trades_{events[0].exchange_ts_ns}_{self._file_counter:06d}.parquet"
            table = pa.table(
                {
                    "exchange": [e.exchange for e in events],
                    "symbol": [e.symbol for e in events],
                    "exchange_ts_ns": [e.exchange_ts_ns for e in events],
                    "local_recv_ts_ns": [e.local_recv_ts_ns for e in events],
                    "price": [e.price for e in events],
                    "size": [e.size for e in events],
                    "side": [e.side for e in events],
                    "trade_id": [e.trade_id for e in events],
                },
                schema=schema,
            )
            pq.write_table(table, out_path, compression="snappy")
            written.append(out_path)

        self._trade_buf.clear()
        return written

    def flush_all(self) -> list[Path]:
        return self.flush_books() + self.flush_trades()

    def __enter__(self) -> ParquetEventWriter:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.flush_all()


def _resolve_parquet_files(path_or_dir: str | Path, prefix: str) -> list[Path]:
    target = Path(path_or_dir)
    if target.is_file():
        return [target]
    if not target.exists():
        return []
    return sorted(target.rglob(f"{prefix}*.parquet"))


def load_book_events(path_or_dir: str | Path) -> list[BookEvent]:
    """Load and chronologically sort normalized `BookEvent` records from Parquet."""
    _, pq = _require_pyarrow()
    files = _resolve_parquet_files(path_or_dir, prefix="books_")
    events: list[BookEvent] = []
    for file_path in files:
        rows = pq.read_table(file_path).to_pylist()
        for row in rows:
            bids = tuple(zip(row["bid_prices"], row["bid_sizes"]))
            asks = tuple(zip(row["ask_prices"], row["ask_sizes"]))
            events.append(
                BookEvent(
                    exchange=row["exchange"],
                    symbol=row["symbol"],
                    exchange_ts_ns=int(row["exchange_ts_ns"]),
                    local_recv_ts_ns=int(row["local_recv_ts_ns"]),
                    is_snapshot=bool(row["is_snapshot"]),
                    bids=bids,
                    asks=asks,
                    sequence_id=int(row["sequence_id"]) if row["sequence_id"] is not None else None,
                )
            )
    events.sort(key=lambda e: (e.exchange_ts_ns, e.local_recv_ts_ns))
    return events


def load_trade_events(path_or_dir: str | Path) -> list[TradeEvent]:
    """Load and chronologically sort normalized `TradeEvent` records from Parquet."""
    _, pq = _require_pyarrow()
    files = _resolve_parquet_files(path_or_dir, prefix="trades_")
    events: list[TradeEvent] = []
    for file_path in files:
        rows = pq.read_table(file_path).to_pylist()
        for row in rows:
            events.append(
                TradeEvent(
                    exchange=row["exchange"],
                    symbol=row["symbol"],
                    exchange_ts_ns=int(row["exchange_ts_ns"]),
                    local_recv_ts_ns=int(row["local_recv_ts_ns"]),
                    price=float(row["price"]),
                    size=float(row["size"]),
                    side=int(row["side"]),
                    trade_id=row["trade_id"],
                )
            )
    events.sort(key=lambda e: (e.exchange_ts_ns, e.local_recv_ts_ns))
    return events


class CryptofeedIngestor:
    """Thin `cryptofeed` live wrapper supporting pluggable recording or inference sinks."""

    def __init__(
        self,
        exchange: str,
        symbols: Sequence[str],
        on_book: BookCallback | None = None,
        on_trade: TradeCallback | None = None,
        max_depth: int = 20,
    ) -> None:
        self.exchange = exchange.upper()
        self.symbols = list(symbols)
        self.on_book = on_book
        self.on_trade = on_trade
        self.max_depth = int(max_depth)

    def _resolve_exchange_cls(self) -> Any:
        try:
            from cryptofeed import exchanges as cf_exchanges
        except ImportError as exc:
            raise ImportError(
                "cryptofeed is required for live ingestion. Install with `pip install neural-sde[ingest]`."
            ) from exc

        mapping = {
            "BINANCE": getattr(cf_exchanges, "Binance", None),
            "BINANCE_FUTURES": getattr(cf_exchanges, "BinanceFutures", None),
            "BYBIT": getattr(cf_exchanges, "Bybit", None),
            "OKX": getattr(cf_exchanges, "OKX", None),
            "COINBASE": getattr(cf_exchanges, "Coinbase", None),
        }
        cls = mapping.get(self.exchange)
        if cls is None:
            raise ValueError(
                f"Unsupported or unavailable cryptofeed exchange: {self.exchange!r}. "
                f"Expected one of {sorted(mapping.keys())}."
            )
        return cls

    def run(self) -> None:
        """Start the blocking cryptofeed event loop and dispatch normalized events."""
        try:
            from cryptofeed import FeedHandler
            from cryptofeed.defines import L2_BOOK, TRADES
        except ImportError as exc:
            raise ImportError(
                "cryptofeed is required for live ingestion. Install with `pip install neural-sde[ingest]`."
            ) from exc

        exchange_cls = self._resolve_exchange_cls()
        callbacks: dict[Any, list[Any]] = {}
        channels: list[Any] = []

        if self.on_book is not None:
            async def _handle_book(book: Any, receipt_timestamp: float) -> None:
                event = cryptofeed_book_to_event(book, receipt_timestamp, max_depth=self.max_depth)
                self.on_book(event)  # type: ignore[misc]

            channels.append(L2_BOOK)
            callbacks[L2_BOOK] = [_handle_book]

        if self.on_trade is not None:
            async def _handle_trade(trade: Any, receipt_timestamp: float) -> None:
                event = cryptofeed_trade_to_event(trade, receipt_timestamp)
                self.on_trade(event)  # type: ignore[misc]

            channels.append(TRADES)
            callbacks[TRADES] = [_handle_trade]

        if not channels:
            raise ValueError("Provide at least one callback (`on_book` or `on_trade`).")

        fh = FeedHandler()
        fh.add_feed(
            exchange_cls(
                symbols=self.symbols,
                channels=channels,
                callbacks=callbacks,
                max_depth=self.max_depth,
            )
        )
        fh.run()
