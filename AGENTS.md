# AGENTS.md — Neural SDE Crypto Microstructure Project

This file defines the architectural invariants, coding standards, and workflow rules for AI agents and contributors working in this repository.

## 1. Project Context
* **Goal:** Predict short-horizon mid-price volatility ($\sigma_{t, t+\Delta}$) and order-flow imbalance ($\text{OFI}_{t, t+\Delta}$) from irregular-time crypto L2 order-book and trade feeds.
* **Locked System Design:** `1A` (`cryptofeed` Open-Source `L2_BOOK` + `TRADES` → Partitioned Parquet & Live Stream) + `2A` (Compact Microstructure Features) + `3D` (Hybrid Continuous-Time Transformer + Latent Neural SDE) + `6A` (Offline PyTorch Research & Calibration).
* **Source of Truth:** Always read `DESIGN.md` before implementing or modifying modules. Do not deviate from the selected architecture without explicit user approval.

## 2. Repository Map
* `configs/` — YAML experiment configs (`data.yaml`, `model.yaml`, `train.yaml`). All hyperparameters must be config-driven, not hardcoded.
* `src/neural_sde/data/` — Exchange ingestion, L2 order-book state reconstruction, causal microstructure feature extraction, irregular-time PyTorch datasets, and purged walk-forward CV splits.
* `src/neural_sde/models/` — Continuous time embeddings, Hawkes-decay causal CT-Transformer, Conditional Latent SDE solver/head, and the end-to-end hybrid model.
* `src/neural_sde/losses/` — Composite ELBO (NLL + Girsanov KL), QLIKE, and empirical CRPS losses.
* `src/neural_sde/training/` — Training loop, checkpointing, gradient clipping, LR and KL-$\beta$ schedulers.
* `src/neural_sde/evaluation/` — Statistical & calibration metrics (QLIKE, CRPS, $R^2$, PIT) and market-regime stratification.
* `scripts/` — Thin CLI entrypoints calling `src/neural_sde/` modules.
* `tests/` — Unit and invariant tests using `pytest`.

## 3. Non-Negotiable ML & Quantitative Invariants
1. **Zero Lookahead / Data Leakage:**
   * All feature scalers, rolling volatility/OFI windows, and depth normalizers must be strictly causal (fit only on the training fold or computed backward-in-time).
   * Never use random train/val/test splits on time-series tick data. Always use purged and embargoed walk-forward splits (`src/neural_sde/data/splits.py`).
   * Verify that no training window's target horizon $[t, t+\Delta_{\max}]$ overlaps any validation/test timestamp.
2. **Order-Book & `cryptofeed` Ingestion Integrity:**
   * All historical recording and live streaming must flow through `cryptofeed` (`L2_BOOK` and `TRADES` channels) into a single normalized internal event schema (`ingestion.py` -> `orderbook.py`) to prevent train/live skew.
   * Never cross segment boundaries (`segment_id` increments on `cryptofeed` reconnects, sequence-ID gaps, or crossed books) when constructing historical context windows or forward targets.
   * Keep timestamps in integer nanoseconds (`int64`) in storage (`exchange_ts_ns` and `local_recv_ts_ns`); convert relative $\Delta t$ to `float32`/`float64` seconds only at feature/model boundaries.
3. **Numerical Stability for Neural SDEs:**
   * Guard against $\Delta t = 0$, negative variance, and `log(0)` with explicit positive floors ($\epsilon$).
   * Enforce positive bounded diffusion outputs (e.g., `softplus + sigma_min`) and gradient norm clipping.
   * SDE integration and KL accumulation should be tested for `NaN`/`Inf` safety across extreme synthetic spikes.
4. **Reproducibility:**
   * Seed Python, NumPy, and PyTorch deterministically in training and evaluation scripts.
   * Save resolved YAML configs alongside every model checkpoint and evaluation report.

## 4. Coding & Testing Conventions
* **Python Style:** Type-annotated Python 3.10+, clean modular functions/classes, docstrings stating tensor shapes (e.g., `[B, L, D]`, `[M, B, H]`) for every model forward pass and loss function.
* **Testing:** Every new module in `src/neural_sde/` must have corresponding unit tests in `tests/`. Specifically:
  * `test_orderbook.py` — snapshot/diff sync, gap detection, crossed-book rejection.
  * `test_features.py` — causal invariance (modifying future rows must not change past features).
  * `test_splits.py` — strict purge and embargo gap verification.
  * `test_model_shapes.py` — forward/backward pass with ragged/masked irregular batches and finite gradients.
  * `test_losses.py` — finite loss values, non-negative QLIKE/CRPS, and KL behavior.
* **Data Hygiene:** Never commit raw or processed market data (`data/raw/`, `data/processed/`, `data/splits/`) or model checkpoints to Git.

## 5. Agent Workflow Rules
* Before implementing any phase, verify the interfaces against `DESIGN.md`.
* Keep `scripts/` thin; all reusable logic belongs in `src/neural_sde/`.
* Run `pytest` after every code change and report exact pass/fail results.
* When proposing architectural or hyperparameter changes, document trade-offs clearly before editing.
