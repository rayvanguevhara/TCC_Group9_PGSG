# TCC Group 9 — Component-Wise Gradient Staleness & PGSG-Adam (Graph WaveNet)

Clean, modular Phase 2 experimental codebase for the Cloud Computing Technology (TCC) Group 9 paper:
**"Component-Wise Gradient Staleness in Asynchronous Graph WaveNet Training for Traffic Forecasting"**.

## Repository Structure

```text
TCC_Group9_PGSG/
├── configs/
│   ├── datasets.json            # METR-LA & PEMS-BAY dataset and preprocessing specs
│   └── experiment_matrix.json   # Full Phase 2 protocol (schedules, diagnostics, methods, tuning)
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── preprocess.py        # Leak-free chronological split & input-speed-only z-score scaling
│   │   └── loader.py            # Scaler, double-transition supports, batch loader, masked metrics
│   ├── models/
│   │   ├── __init__.py
│   │   └── gwnet.py             # Dead-param-free Graph WaveNet with functional grouping & intermediates
│   ├── schedules/               # (Phase 2) Fixed-delay FIFO & stochastic worker-delay schedules
│   ├── optimizers/              # (Phase 2) Server-side Adam, PGSG-Adam, Adam-GA & baselines
│   └── diagnostics/             # (Phase 2) CS, RGE, Functional Drift (Eqs. 12-13b), PD, GAP, counterfactuals
├── scripts/                     # CLI entrypoints for preprocessing, training, diagnostics, analysis
├── notebooks/                   # Cloud GPU (Colab / Kaggle) execution & plotting notebooks
├── tests/
│   └── test_foundation.py       # Foundation contract & numerical verification suite
├── .gitignore
├── requirements.txt
└── README.md
```

## Core Architecture & Protocol Guarantees

### 1. Preprocessing Invariants (`src/data/preprocess.py`)
- **Datasets**: `METR-LA` (207 sensors) and `PEMS-BAY` (325 sensors), chronological `70% / 10% / 20%` split, `12 -> 12` sequence window.
- **Leak-free z-score scaling**: Mean and standard deviation are computed strictly on `x_train[..., 0]` and applied **only** to input speed channel `x[..., 0]` across train/val/test.
- **Exact missing-value preservation**: `time_in_day` (`x[..., 1]`) and all target tensors `y` are saved in original scale (mph) without round-trip normalization so missing readings (`0.0`) remain bit-exact `0.0`.

### 2. Graph WaveNet & Functional Parameter Partition (`src/models/gwnet.py`)
- 8 layers (`4 blocks × 2 layers`, dilations `[1, 2, 1, 2, 1, 2, 1, 2]`, `receptive_field = 13`), `hidden_dim = 32` (`residual_channels = dilation_channels = 32`), `skip_channels = 256`, `end_channels = 512`, `kernel_size = 2`, diffusion order `K = 2`, `node_emb_dim = 10`, `dropout = 0.3`, adaptive adjacency + `doubletransition` predefined supports.
- **Single internal temporal padding**: Causal left-padding (`12 -> 13`) is performed exclusively inside `gwnet.forward()`. Do not apply external `F.pad` outside the model.
- **Dead-parameter fixes**:
  1. `self.residual_convs` is initialized **only** when `not (gcn_bool and supports is not None)`, eliminating the 8,448 unused parameters in the original reference code.
  2. `self.skip_convs[i]` is applied **after** `gconv[i] + residual + bn[i]` (matching Wu et al., IJCAI 2019 Fig. 2), ensuring the final layer `gconv[7]` (7,200 params) and `bn[7]` (64 params) receive gradients and all 8 G3 layers remain active in diagnostics (`0` zero-gradient parameters).
- **Diagnostics hook**: `gwnet.forward(x, return_intermediates=True)` returns `(output, intermediates)` where `intermediates` contains detached tensors `adp`, `g2_inputs`, `g2_outputs`, `g3_inputs`, and `g3_outputs` for Functional Drift diagnostics (Eqs. 12–13b).

| Parameter Group | Modules | METR-LA (207) | PEMS-BAY (325) |
| :--- | :--- | ---: | ---: |
| **G1** (Adaptive Graph Structure) | `nodevec1`, `nodevec2` | 4,140 | 6,500 |
| **G2** (Temporal Feature Extraction) | `filter_convs`, `gate_convs` | 33,280 | 33,280 |
| **G3** (Graph-Conv Transformation) | `gconv[i].mlp` | 57,600 | 57,600 |
| **C** (Control Set) | `start_conv`, `skip_convs`, `bn`, `end_conv_1`, `end_conv_2` | 205,932 | 205,932 |
| **Total Active Parameters** | Disjoint & Exhaustive (Eqs. 5a–5b) | **300,952** | **303,312** |

## Quickstart & Verification

```bash
# Install dependencies (for local CPU or cloud GPU environments)
pip install -r requirements.txt

# Run foundation verification suite
pytest -v tests/test_foundation.py
```

### Preprocess Raw Datasets

```bash
python -m src.data.preprocess \
  --dataset METR-LA \
  --h5-path data/raw/metr-la.h5 \
  --output-dir data/processed/METR-LA
```
