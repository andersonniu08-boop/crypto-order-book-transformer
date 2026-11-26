"""CLI entrypoint to record live exchange L2_BOOK + TRADES via cryptofeed to Parquet."""

from __future__ import annotations

import argparse
from pathlib import Path
import yaml

from neural_sde.data.ingestion import CryptofeedIngestor, ParquetEventWriter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Record live L2 order-book and trade feeds via cryptofeed.")
    parser.add_argument("--config", type=Path, default=Path("configs/data.yaml"), help="Path to data.yaml.")
    parser.add_argument("--exchange", type=str, default=None, help="Override exchange from config.")
    parser.add_argument("--symbols", type=str, nargs="*", default=None, help="Override symbols from config.")
    parser.add_argument("--raw-dir", type=Path, default=None, help="Override raw Parquet output directory.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with args.config.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)["ingestion"]

    exchange = args.exchange or cfg["exchange"]
    symbols = args.symbols or cfg["symbols"]
    raw_dir = args.raw_dir or Path(cfg["raw_dir"])
    max_depth = int(cfg.get("max_depth", 20))
    flush_every = int(cfg.get("flush_every_events", 5000))

    with ParquetEventWriter(root_dir=raw_dir, flush_every_events=flush_every) as writer:
        ingestor = CryptofeedIngestor(
            exchange=exchange,
            symbols=symbols,
            on_book=writer.write_book,
            on_trade=writer.write_trade,
            max_depth=max_depth,
        )
        try:
            ingestor.run()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
