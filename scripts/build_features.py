"""CLI entrypoint to build causal features (and optionally targets + walk-forward splits).

Supports `--inference-only` so the exact same preprocessing script can produce a
bare `FeatureFrame` `.npz` without forward targets or CV splits for inference.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import yaml

from neural_sde.data.features import (
    FeatureConfig,
    TargetConfig,
    compute_forward_targets,
    extract_causal_features,
)
from neural_sde.data.ingestion import load_book_events, load_trade_events
from neural_sde.data.orderbook import reconstruct_snapshots
from neural_sde.data.splits import purged_walk_forward_splits, save_splits


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build causal L2 microstructure features and optional targets.")
    parser.add_argument("--config", type=Path, default=Path("configs/data.yaml"), help="Path to data.yaml.")
    parser.add_argument("--raw-path", type=Path, required=True, help="Raw Parquet file or directory.")
    parser.add_argument("--output-stem", type=str, required=True, help="Output file stem (e.g. btcusdt_20261125).")
    parser.add_argument(
        "--inference-only",
        action="store_true",
        help="Extract only causal features without targets or walk-forward splits.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with args.config.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    book_events = load_book_events(args.raw_path)
    trade_events = load_trade_events(args.raw_path)

    ob_cfg = cfg["orderbook"]
    snapshots = reconstruct_snapshots(
        book_events,
        top_k=int(ob_cfg["top_k"]),
        drop_crossed=bool(ob_cfg["drop_crossed"]),
        coalesce_same_ts=bool(ob_cfg["coalesce_same_ts"]),
    )

    f_cfg = cfg["features"]
    feature_config = FeatureConfig(
        top_k=int(f_cfg["top_k"]),
        trade_windows_sec=tuple(float(w) for w in f_cfg["trade_windows_sec"]),
        rv_window_sec=float(f_cfg["rv_window_sec"]),
        eps_dt=float(f_cfg["eps_dt"]),
        eps_vol=float(f_cfg["eps_vol"]),
        eps_spread=float(f_cfg["eps_spread"]),
        clip_z=float(f_cfg["clip_z"]),
    )
    frame = extract_causal_features(snapshots, trades=trade_events, config=feature_config)

    processed_dir = Path(cfg["ingestion"]["processed_dir"])
    feat_path = frame.save(processed_dir / f"{args.output_stem}_features.npz")
    print(f"Saved causal FeatureFrame ({len(frame)} rows, {frame.features.shape[1]} dims) -> {feat_path}")

    if args.inference_only:
        return

    t_cfg = cfg["targets"]
    target_config = TargetConfig(
        horizons_sec=tuple(float(h) for h in t_cfg["horizons_sec"]),
        volatility_estimator=str(t_cfg["volatility_estimator"]),
        eps_sigma=float(t_cfg["eps_sigma"]),
        eps_ofi_scale=float(t_cfg["eps_ofi_scale"]),
        ofi_scale_window_sec=float(t_cfg["ofi_scale_window_sec"]),
    )
    targets, valid_mask = compute_forward_targets(frame, config=target_config)
    targets_path = processed_dir / f"{args.output_stem}_targets.npz"
    np.savez_compressed(
        targets_path,
        targets=targets,
        valid_mask=valid_mask,
        horizons_sec=np.asarray(target_config.horizons_sec, dtype=np.float32),
    )
    print(f"Saved targets ({int(valid_mask.sum())}/{len(frame)} valid anchors) -> {targets_path}")

    s_cfg = cfg["splits"]
    folds = purged_walk_forward_splits(
        timestamps_ns=frame.timestamps_ns,
        valid_mask=valid_mask,
        n_folds=int(s_cfg["n_folds"]),
        train_ratio=float(s_cfg["train_ratio"]),
        val_ratio=float(s_cfg["val_ratio"]),
        test_ratio=float(s_cfg["test_ratio"]),
        purge_sec=float(s_cfg["purge_sec"]),
        embargo_sec=float(s_cfg["embargo_sec"]),
    )
    splits_dir = Path(cfg["ingestion"]["splits_dir"])
    splits_path = save_splits(folds, splits_dir / f"{args.output_stem}_splits.npz")
    print(f"Saved {len(folds)} purged walk-forward folds -> {splits_path}")


if __name__ == "__main__":
    main()
