# Neural SDE + Continuous-Time Transformer for Crypto L2 Microstructure

> **Status:** Architecture & System Design Draft (Pending Review)  
> **Selected Configuration:** `1A` (Exchange L2/Trade Feeds) · `2A` (Compact Microstructure Features) · `3D` (Hybrid CT-Transformer + Latent SDE) · `6A` (Offline Research & Calibration)

---

## 1. System Overview & Objectives

This system predicts **short-horizon mid-price volatility** ($\sigma_{t, t+\Delta}$) and **order-flow imbalance** ($\text{OFI}_{t, t+\Delta}$) from irregular-time cryptocurrency Level-2 (L2) order-book updates and trade ticks.

Instead of forcing high-frequency order flow onto a fixed discrete grid or relying solely on point estimates, the architecture combines:
1. **Irregular wall-clock event processing** over real exchange L2 diffs and trades (`1A`, `2A`).
2. A **Causal Continuous-Time Transformer** encoder with continuous time embeddings and Hawkes-style decay biases to capture multi-scale historical order-flow context (`3D`).
3. A **Conditional Latent Neural SDE** head to roll forward stochastic latent trajectories over $[t, t+\Delta]$, yielding calibrated predictive distributions over both volatility and OFI (`3D`).
4. A **leakage-free offline research and calibration pipeline** built in PyTorch, evaluated with proper scoring rules and regime-stratified walk-forward validation (`6A`).

---

## 2. End-to-End Architecture

```mermaid
flowchart LR
    A["Exchange L2 + Trades\n(WS / Tardis Parquet)"] --> B["L2 Book Reconstructor\n(Gap & SeqID Checks)"]
    B --> C["Microstructure Extractor\n(Top-K, OFI, Micro-price, RV/BPV, dt)"]
    C --> D["Purged & Embargoed\nWalk-Forward Splits"]
    D --> E["Causal CT-Transformer\n(Fourier Time + Hawkes Decay)"]
    E --> F["Conditional Latent SDE\n(Euler-Maruyama / Heun Rollout)"]
    F --> G["Multi-Horizon Readout\n(log sigma, OFI Distributions)"]
    G --> H["Loss & Calibration\n(ELBO + QLIKE + CRPS)"]
    G --> I["Regime-Stratified Eval\n(Quiet / Cascade / Thin Book)"]
```

---

## 3. Data Ingestion & Order-Book Reconstruction (`1A` — `cryptofeed` OSS Pipeline)

### 3.1 Selected Source: `cryptofeed` Unified Open-Source Feed
We use Python's open-source **`cryptofeed`** library as the single unified ingestion layer for both **historical recording** and **live streaming**:
* **Channels:** Subscribe to `L2_BOOK` (incremental depth updates with automatic REST snapshot seeding) and `TRADES` (executed aggressor trades).
* **Supported Exchanges:** Exchange-agnostic normalized callbacks (defaulting to Binance USD-M Futures / Spot or Bybit Linear Perpetuals, easily extensible to OKX/Coinbase).
* **Zero Train/Live Schema Skew:** Both the continuous background recorder (writing partitioned Parquet files for `6A` offline training) and the live inference/monitoring stream emit the exact same normalized internal event schema (`BookEvent` / `TradeEvent`).

### 3.2 Book Reconstruction & Data Hygiene
* **Snapshot + Diff Synchronization:** Rely on `cryptofeed`'s built-in sequence-ID validation and REST depth snapshot synchronization to maintain the sorted bid/ask book, wrapped by our `orderbook.py` state tracker for top-$K$ extraction and invariant checks.
* **Gap & Out-of-Order Handling:** On `cryptofeed` reconnects, sequence gaps, or crossed books (`best_bid >= best_ask`), reset state cleanly and emit a `segment_id` increment so training/evaluation windows never span a discontinuity.
* **Timestamps:** Store both `exchange_ts_ns` (causal ordering) and `local_recv_ts_ns` (latency auditing) as `int64`. Model time-deltas $\Delta t_i$ are computed from `exchange_ts_ns` in seconds.
* **Storage Layout:** Partitioned Parquet files under `data/raw/{exchange}/{symbol}/{YYYY-MM-DD}/` (queryable via DuckDB/Polars, with optional QuestDB sink for time-series monitoring) and processed feature tables under `data/processed/`.

---

## 4. State Representation & Feature Engineering (`2A`)

### 4.1 Irregular Wall-Clock Indexing
Each retained event $i$ occurs at irregular timestamp $t_i$ with inter-arrival time $\Delta t_i = \max(t_i - t_{i-1}, \epsilon_t)$. Optional micro-coalescing (e.g., collapsing simultaneous updates with $\Delta t_i = 0$ at the same exchange timestamp) prevents zero-step numerical artifacts.

### 4.2 Feature Vector $x_i$ (Compact L2 + Microstructure)
For top-$K$ book levels ($K = 10$ default):
1. **Relative Price Levels (2K):** $(p^{\text{ask}}_{k,i} - m_i) / m_i \times 10^4$ and $(m_i - p^{\text{bid}}_{k,i}) / m_i \times 10^4$ in basis points, where $m_i = \frac{1}{2}(p^{\text{bid}}_{1,i} + p^{\text{ask}}_{1,i})$.
2. **Log Queue Volumes (2K):** $\log(1 + q^{\text{bid}}_{k,i})$ and $\log(1 + q^{\text{ask}}_{k,i})$.
3. **Multi-Level Order-Flow Imbalance ($\text{OFI}^{(1..K)}$):** Cont-Kukanov-Stoikov incremental bid/ask queue changes at each level $k \in \{1,\dots,K\}$ plus aggregated top-$K$ OFI.
4. **Instantaneous Book Geometry:**
   * Bid-ask spread in bps.
   * Micro-price deviation: $(p^{\text{micro}}_i - m_i) / \text{spread}_i$.
   * Level-1 and cumulative Top-$K$ queue imbalance: $(Q^{\text{bid}} - Q^{\text{ask}}) / (Q^{\text{bid}} + Q^{\text{ask}} + \epsilon)$.
   * Bid/ask depth slope across levels $1 \to K$.
5. **Trade & Volatility Context:**
   * Rolling short-window signed aggressor trade volume (e.g., 1s, 5s).
   * Rolling short-window Realized Volatility (RV) and Bipower Variation (BPV) of mid-price log-returns.
   * Inter-arrival features: $\Delta t_i$ and $\log(\Delta t_i + \epsilon_t)$.

### 4.3 Causal Normalization
* **Zero Leakage Rule:** Feature scaling parameters (robust median/IQR or winsorized z-score) are fit **strictly on the training fold** (or via causal EWMA statistics) and never computed over future timestamps.

---

## 5. Prediction Targets & Horizons

Given history up to time $t$, predict joint targets over future horizons $\Delta \in \{1\text{s}, 5\text{s}, 10\text{s}, 30\text{s}\}$ (configurable in `configs/data.yaml`):

1. **Short-Horizon Mid-Price Volatility:**
   $$y^{\sigma}_{t,\Delta} = \log\!\left(\sqrt{\sum_{t < \tau \le t+\Delta} r_\tau^2} + \epsilon_\sigma\right)$$
   where $r_\tau = \log(m_\tau / m_{\tau^-})$ are mid-price log-returns (with optional Bipower Variation variant to isolate continuous diffusive volatility from single-tick jumps).
2. **Short-Horizon Cumulative Order-Flow Imbalance:**
   $$y^{\text{ofi}}_{t,\Delta} = \frac{\sum_{t < \tau \le t+\Delta} \text{OFI}^{(1)}_\tau}{\bar{V}_{t} + \epsilon_v}$$
   normalized by trailing causal top-of-book depth/volume scale $\bar{V}_t$ so targets remain comparable across volatility regimes and price levels.

---

## 6. Model Architecture: Hybrid CT-Transformer + Latent SDE (`3D`)

### 6.1 Context Encoder: Causal Continuous-Time Transformer
Processes the historical irregular event window $\{(x_j, t_j)\}_{j=1}^{L}$ ending at $t = t_L$:
* **Input Projection:** Linear + LayerNorm + GELU mapping $x_j \in \mathbb{R}^{d_x} \to \mathbb{R}^{d_{\text{model}}}$, concatenated/summed with **Continuous Fourier Time Embeddings** $\phi(\Delta t_j)$ and $\phi(t_L - t_j)$.
* **Hawkes-Aware Causal Self-Attention:** Standard multi-head causal attention augmented with learnable per-head exponential time-decay biases:
  $$\text{Attn}_{h}(i, j) = \frac{q_{h,i}^\top k_{h,j}}{\sqrt{d_k}} - \alpha_h (t_i - t_j), \qquad \alpha_h = \text{softplus}(\tilde{\alpha}_h) > 0, \quad j \le i$$
  This lets different heads specialize in ultra-fast queue reactions (large $\alpha_h$) vs. slower regime context (small $\alpha_h$).
* **Context Extraction:** Final token representation $c_t \in \mathbb{R}^{d_c}$ summarizes the order-book regime and parameterizes the initial latent state $z_0 \sim \mathcal{N}(\mu_0(c_t), \text{diag}(\sigma_0^2(c_t)))$.

### 6.2 Forecast Head: Conditional Latent Neural SDE
Evolves latent state $z_s \in \mathbb{R}^{d_z}$ over normalized forecast time $s \in [0, 1]$ (corresponding to $[t, t+\Delta_{\max}]$):
$$\mathrm{d}z_s = f_\theta(z_s, s, c_t)\,\mathrm{d}s + g_\phi(z_s, s, c_t)\,\mathrm{d}W_s$$
* **Prior vs. Posterior SDE (Latent SDE Formulation):**
  * During training, a recognition/posterior drift $f_\psi^{\text{post}}(z_s, s, c_t, u_{\text{future}})$ shares diffusion $g_\phi$ with the prior drift $f_\theta^{\text{prior}}(z_s, s, c_t)$, giving a closed-form Girsanov KL divergence along the path:
    $$\text{KL}\!\left(q(z_{[0,1]}) \,\|\, p(z_{[0,1]} \mid c_t)\right) = \mathbb{E}_q\!\left[\int_0^1 \frac{1}{2} \left\| g_\phi^{-1} \left(f_\psi^{\text{post}} - f_\theta^{\text{prior}}\right) \right\|_2^2 \mathrm{d}s\right]$$
  * At inference, we sample $M$ Monte Carlo paths ($M = 32$ default) from the **prior SDE** conditioned only on $c_t$.
* **Numerical Stability:**
  * Diagonal diffusion with bounded positive activation ($\text{softplus} + \sigma_{\min}$) and Lipschitz-controlled MLP layers (`tanh` / `SiLU` + spectral norm or LayerNorm).
  * Fixed-step **Euler-Maruyama** (default, 10–20 steps over $\Delta_{\max}$) with direct backprop through solver for speed and exact gradients; optional Heun/Milstein or adjoint solver switch in `configs/model.yaml`.
* **Joint Readout Head:** Maps $z_{s_k}$ at each target horizon $s_k = \Delta_k / \Delta_{\max}$ to predictive parameters for $(\log \sigma_{t,\Delta_k}, \widetilde{\text{OFI}}_{t,\Delta_k})$.

---

## 7. Loss Functions, Training & Validation (`6A`)

### 7.1 Composite Training Objective
$$\mathcal{L} = \mathcal{L}_{\text{NLL}} + \beta(e)\,\mathcal{L}_{\text{KL}} + \lambda_{\text{qlike}}\,\mathcal{L}_{\text{QLIKE}} + \lambda_{\text{crps}}\,\mathcal{L}_{\text{CRPS}}$$
* **$\mathcal{L}_{\text{NLL}}$:** Gaussian / Student-t negative log-likelihood on $(\log \sigma, \widetilde{\text{OFI}})$ across horizons.
* **$\mathcal{L}_{\text{KL}}$:** Pathwise Girsanov KL + initial-state KL, scaled by cyclical/linear $\beta$-annealing to prevent posterior collapse.
* **$\mathcal{L}_{\text{QLIKE}}$:** Asymmetric Quasi-Likelihood loss on predicted variance $\hat{\sigma}^2 = \exp(2 \widehat{\log \sigma})$ vs. realized variance $\sigma^2$:
  $$\text{QLIKE}(\sigma^2, \hat{\sigma}^2) = \frac{\sigma^2}{\hat{\sigma}^2} - \log\!\left(\frac{\sigma^2}{\hat{\sigma}^2}\right) - 1$$
* **$\mathcal{L}_{\text{CRPS}}$:** Empirical Continuous Ranked Probability Score computed across the $M$ sampled SDE trajectories to directly calibrate predictive intervals and fat tails.

### 7.2 Leakage-Free Validation Strategy
* **Purged & Embargoed Walk-Forward CV:** Chronological train/val/test folds. Any training sample whose target window $[t, t+\Delta_{\max}]$ overlaps the validation start is **purged**, followed by an additional **embargo buffer** (e.g., $5\times\Delta_{\max}$ to $10\times\Delta_{\max}$) to eliminate microstructure autocorrelation leakage.
* **Training Hygiene:** AdamW with cosine LR decay, gradient norm clipping, NaN/Inf gradient skip & logging, fixed random seeds, and full config snapshotting per run.

---

## 8. Evaluation, Baselines & Regime Stratification

### 8.1 Core Metrics
* **Volatility:** QLIKE, $\log \sigma$ RMSE/MAE, Variance $R^2$.
* **OFI:** $R^2$, Huber/MAE, Directional Accuracy (sign of future OFI).
* **Probabilistic Calibration:** Empirical CRPS, 50%/90%/95% interval coverage, and Probability Integral Transform (PIT) uniformity.

### 8.2 Required Baselines (Ablation Ladder)
1. **Statistical Baseline:** HAR-RV / EWMA volatility + AR(1) OFI.
2. **Deterministic CT-Transformer:** Same encoder (`3D` without SDE head) + MLP/Gaussian readout.
3. **Full Hybrid CT-Transformer + Latent SDE (`3D`):** Quantifies the marginal gain of continuous-time stochastic dynamics on calibration and tail regimes.

### 8.3 Regime-Stratified Reporting
All metrics are reported globally and segmented by market regime (computed from realized market state):
1. **Low-Volatility Consolidation** (bottom volatility quartile, tight spread).
2. **High-Volatility Trend / Liquidation Cascade** (top volatility decile, elevated trade intensity).
3. **Thin-Book / Wide-Spread** (top spread decile, low top-$K$ depth).

---

## 9. Repository Layout & Implementation Phases

```text
Neural_SDE/
├── AGENTS.md                 # Agent rules, invariants, and workflow
├── DESIGN.md                 # This architecture & system design document
├── configs/                  # YAML configs for data, model, and training
├── data/                     # Raw exchange dumps, processed features, CV splits
├── src/neural_sde/
│   ├── data/                 # Ingestion, L2 book builder, features, dataset, splits
│   ├── models/               # Time encodings, CT-Transformer, Latent SDE, Hybrid model
│   ├── losses/               # ELBO, QLIKE, CRPS, composite objective
│   ├── training/             # Trainer loop and LR/KL schedulers
│   └── evaluation/           # Metrics, calibration, regime stratification
├── scripts/                  # CLI entrypoints (collect, features, train, evaluate)
├── tests/                    # Unit & invariant tests (book, features, splits, shapes, losses)
└── notebooks/                # Exploratory analysis & calibration plots
```

### Proposed Build Order (After Design Approval)
1. **Phase 1 — Data & L2 Book Pipeline:** Ingestion (`ingestion.py`), L2 book state machine (`orderbook.py`), microstructure features (`features.py`), and unit tests.
2. **Phase 2 — Splits & Dataset:** Purged walk-forward splitter (`splits.py`) and irregular-time ragged PyTorch Dataset/collate (`dataset.py`).
3. **Phase 3 — Hybrid Model (`3D`):** Time encodings (`time_encoding.py`), Hawkes CT-Transformer (`ct_transformer.py`), Conditional Latent SDE (`latent_sde.py`), and `hybrid_model.py`.
4. **Phase 4 — Losses, Training & Baselines:** `objectives.py`, `trainer.py`, `schedulers.py`, plus HAR-RV/deterministic ablations.
5. **Phase 5 — Calibration & Regime Evaluation:** `metrics.py`, `regimes.py`, and CLI scripts under `scripts/`.
