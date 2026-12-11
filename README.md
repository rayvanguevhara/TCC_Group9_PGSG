# Component-Wise Gradient Staleness in Asynchronous Graph WaveNet: Functional-Drift Diagnostics for Traffic Forecasting

Official codebase, statistical analysis suite, publication figures, and IEEE manuscript for **Cloud Computing Technology (TCC) Group 9** (Department of Statistics, Institut Teknologi Sepuluh Nopember).

- **Course Topic:** Topic 2 — Data Parallelism (Synchronous vs. Asynchronous Parameter Server Training)
- **Paper (`8` pages excl. References):** [`paper/TCC_Group9_GraphWaveNet_Staleness_IEEE.pdf`](paper/TCC_Group9_GraphWaveNet_Staleness_IEEE.pdf) | [`paper/TCC_Group9_GraphWaveNet_Staleness_IEEE.docx`](paper/TCC_Group9_GraphWaveNet_Staleness_IEEE.docx)
- **Full Raw Logs, Diagnostics & `.pt` Checkpoints (Google Drive):** [Raw Experiment Artifacts](https://drive.google.com/drive/folders/1qQlr720ECwovzdqkxdCCZVVU2BonOckH?usp=sharing)

---

## 1. Team Members (Group 9)

| Name | NRP | Affiliation | Email | ORCID |
| :--- | :--- | :--- | :--- | :--- |
| Hieronimus Bryant Eiffel Christabelle | `5052231003` | Dept. of Statistics, ITS | `bryanteiffel05@gmail.com` | [0009-0007-4410-4249](https://orcid.org/0009-0007-4410-4249) |
| Muhammad Rayvan Guevhara Pinardhi | `5052231029` | Dept. of Statistics, ITS | `rayvanguevhara@gmail.com` | [0009-0007-5962-5047](https://orcid.org/0009-0007-5962-5047) |
| Rekha Oktaviano | `5052231004` | Dept. of Statistics, ITS | `rekhaoktaviano1510@gmail.com` | [0009-0005-6280-5052](https://orcid.org/0009-0005-6280-5052) |
| M Shah Aquilla Febryano | `5052231043` | Dept. of Statistics, ITS | `shahfebryano5@gmail.com` | [0009-0004-9569-7273](https://orcid.org/0009-0004-9569-7273) |

---

## 2. Repository Structure

```text
TCC_Group9_PGSG/
├── configs/
│   ├── datasets.json                  # METR-LA & PEMS-BAY benchmark specs & parameter counts
│   └── experiment_matrix.json         # Final protocol: schedules, diagnostics, tuned methods, seeds
├── src/
│   ├── data/                          # Leak-free preprocessing, double-transition supports, masked MAE
│   │   ├── models/gwnet.py                # 8-layer Graph WaveNet with disjoint {G1, G2, G3, C} partition
│   ├── schedules/                     # Fixed-delay FIFO (W=tau+1) & event-driven W=4 lognormal simulator
│   ├── optimizers/server_adam.py      # Server Adam (t=s+1), PGSG-Adam, Staleness-Aware, DASGD, Adam-GA
│   └── diagnostics/                   # Non-mutating CS, RGE, Functional Drift (FD/DP), PD, GAP & LMM prep
├── scripts/
│   ├── run_sim.py                     # Unified simulator CLI (RQ1/RQ2 diagnostics & RQ3 benchmarks)
│   ├── run_tune.py                    # 20-epoch FP32 reference tuning CLI (12 trials/method on METR-LA)
│   ├── run_kaggle_async.py            # Physical multi-process Parameter Server (torch.multiprocessing)
│   ├── modal_run_pems_bay.py          # Modal Cloud L4 runner for PEMS-BAY RQ3 subset
│   ├── run_rq3_metr_la_tau8_seed123.bat # Local RTX 3050 batch runner (18 METR-LA fixed tau=8 runs)
│   ├── analyze_rq1_lmm.py             # RQ1 LMM mixed-effects contrasts & automatic GROUP_TIE selector
│   ├── run_analysis_all.py            # Master integrity audit, LMM/Spearman/t-test & table/Excel exporter
│   ├── generate_fig1.py               # Generates IEEE Fig. 1 (300 DPI PNG + PDF)
│   └── generate_figures.py            # Generates IEEE Fig. 2–5 (300 DPI PNG + PDF)
├── notebooks/
│   ├── colab_runner.ipynb             # Google Colab Pro L4 single-GPU sweep orchestrator
│   ├── kaggle_2xt4.ipynb              # Kaggle 2xT4 Stage A & Stage B physical multi-process notebook
│   ├── kaggle_pems_bay_rq3_tau8.ipynb # Kaggle 2xT4 PEMS-BAY RQ3 fixed tau=8 notebook (seeds 1–2)
│   └── kaggle_pems_bay_rq3_w4.ipynb   # Kaggle 2xT4 PEMS-BAY RQ3 completion & W=4 notebook (seed 3)
├── results/
│   ├── tables/                        # Tracked CSV/MD/TEX summary tables & Rekap_Hasil_TCC_Kelompok9.xlsx
│   ├── figures/                       # Tracked 300 DPI IEEE figures (fig1–fig5.{png,pdf}) & captions.md
│   └── README.md                      # Artifact guide & Google Drive raw-log link
├── paper/
│   ├── TCC_Group9_GraphWaveNet_Staleness_IEEE.pdf   # Final IEEE PDF (8 pages excl. References)
│   └── TCC_Group9_GraphWaveNet_Staleness_IEEE.docx  # Final editable IEEE Word source
├── tests/                             # Unit & contract test suite (pytest)
├── requirements.txt
├── LICENSE                            # MIT License (2026)
└── .gitignore
```

---

## 3. Setup & Environment Verification

```bash
git clone https://github.com/rayvanguevhara/TCC_Group9_PGSG.git
cd TCC_Group9_PGSG
python -m venv .venv
# Linux/macOS: source .venv/bin/activate | Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest -v tests/
```

> **Note:** On CUDA GPUs, install a PyTorch build matching your CUDA driver (`cu128` / `cu130`). `modal>=0.64.0` is only needed if invoking `scripts/modal_run_pems_bay.py`.

---

## 4. Datasets, Seeds, and Verified Hardware Manifests

### Official Dataset Sources (Not Committed to Git)
Both benchmarks come from Li et al. ([DCRNN GitHub](https://github.com/liyaguang/DCRNN) | [Official DCRNN Google Drive](https://drive.google.com/drive/folders/10FOTa6HXPqX8Pf5WRoRwcFnW9BrNZEIX)):
- **METR-LA** (`207` sensors, `34,272` 5-min steps, Mar–Jun 2012): place `metr-la.h5` and `adj_mx.pkl` in `data/raw/`.
- **PEMS-BAY** (`325` sensors, `52,116` 5-min steps, Jan–May 2017): place `pems-bay.h5` and `adj_mx_bay.pkl` in `data/raw/`.

```bash
python -m src.data.preprocess --dataset METR-LA  --h5-path data/raw/metr-la.h5  --output-dir data/processed/METR-LA
python -m src.data.preprocess --dataset PEMS-BAY --h5-path data/raw/pems-bay.h5 --output-dir data/processed/PEMS-BAY
```

### Seed Budget (`163` Full 100-Epoch Runs + `60` Short Tuning Trials)
- **RQ1 & RQ2 (`70` sim runs):** METR-LA & PEMS-BAY across `fixed tau in {0, 1, 2, 4, 8, 16}` and `event_driven_w4`, **5 seeds (`1, 2, 3, 4, 5`)**.
- **Hyperparameter Tuning (`60` short runs):** `5` tunable methods x `12` trials (`20` epochs, FP32) on METR-LA, **seed `1`**.
- **RQ3 & Ablations (`78` new + `18` reused from RQ1/RQ2 = `96` comparison slots):** `7` async schemes (`tau=8`, `W=4`) + `2` `tau=0` ablations across METR-LA & PEMS-BAY, **3 matched seeds (`1, 2, 3`)**.
- **Physical Cloud Stage A & B (`15` real 2xT4 runs):** `Sync BSP`, `Plain Async`, and `PGSG-Adam` on METR-LA (`W = 4` heterogeneous workers), **5 seeds (`1, 2, 3, 4, 5`)**.

### Executed Hardware & Runtime Manifests (`results/tables/hw_manifests_summary.csv`)

| Platform | GPU (VRAM), CPU & RAM | OS, Python, PyTorch & CUDA | Executed Scope |
| :--- | :--- | :--- | :--- |
| **Google Colab Pro** | `1x NVIDIA L4` (`22.0 GB`), `12` vCPUs, `53.0 GB` | `Linux 6.6.159+`, Python `3.13.16/18`, PyTorch `2.14.1+cu130`, CUDA `13.0` | RQ1/RQ2 5-seed sweeps & RQ3 simulation subset |
| **Kaggle Cloud** | `2x Tesla T4` (`14.6 GB/GPU`), `4` vCPUs, `31.3 GB` | `Linux 6.18.55+`, Python `3.13.16`, PyTorch `2.11.0+cu130`, CUDA `13.0` | RQ1/RQ3 simulation subsets + **all `15` physical Stage A/B runs** |
| **Modal Cloud** | `1x NVIDIA L4` (`22.0 GB`), containerized vCPU | `Linux 4.19.0-gvisor`, PyTorch `2.15.0+cu132`, CUDA `13.2` | PEMS-BAY RQ3 subset (`seeds 2–3`) |
| **Local Workstation** | `1x RTX 3050 Laptop` (`4.0 GB`), `12` CPUs, `15.7 GB` | `Windows 10`, Python `3.11.18`, PyTorch `2.11.0+cu128`, CUDA `12.8` | Tuning (`60` trials) + METR-LA sim (incl. `18` RQ3 `tau=8` runs) |

---

## 5. Exact Commands to Reproduce Tables & Figures

### A. Quick Reproduction from Downloaded Raw Logs (All Tables `I–VI` & Figures `1–5`)
Download the raw logs archive from [Google Drive](https://drive.google.com/drive/folders/1qQlr720ECwovzdqkxdCCZVVU2BonOckH?usp=sharing) and extract `rq1_rq2/`, `tuning/`, `rq3/`, `stage_a/`, and `stage_b/` into `results/raw_logs/`, then run:

```bash
# Re-run full integrity audit, LMM/Spearman/paired t-tests, and export results/tables/*
python scripts/run_analysis_all.py --results-dir results/raw_logs --tables-dir results/tables

# Re-generate all 5 IEEE publication figures (300 DPI PNG + PDF) in results/figures/
python scripts/generate_fig1.py --figures-dir results/figures
python scripts/generate_figures.py --results-dir results/raw_logs --tables-dir results/tables --figures-dir results/figures
```

**Mapping of Manuscript Artifacts to Reproduction Scripts/Outputs:**
- **`TABLE I` (Related Work Synthesis):** Conceptual literature synthesis in `paper/`.
- **`TABLE II` (Dataset Splits & Tensors):** Verified by `src/data/preprocess.py` & `configs/datasets.json`.
- **`TABLE III` (Compute Manifests & Run Matrix):** Generated into `results/tables/hw_manifests_summary.csv` & `results/tables/audit_summary.csv` by `scripts/run_analysis_all.py`.
- **`TABLE IV` (RQ1/RQ2 Sweep + Mixed-Effects & Spearman):** Generated into `results/tables/rq1_rq2_summary.csv`, `rq1_lmm_summary.csv`, `rq1_diagnostics_by_tau_group.csv`, and `rq2_lmm_and_spearman.csv` by `scripts/run_analysis_all.py` (and standalone LMM check via `scripts/analyze_rq1_lmm.py`).
- **`TABLE V` (RQ3 Optimizer Evaluation & Ablations):** Generated into `results/tables/rq3_metr_la.csv`, `rq3_pems_bay.csv`, and `results/tables/rq3_stat_tests.csv` by `scripts/run_analysis_all.py`.
- **`TABLE VI` (Physical Kaggle 2xT4 Stage A vs. Stage B):** Generated into `results/tables/stage_a_vs_stage_b.csv` by `scripts/run_analysis_all.py`.
- **`Fig. 1` (Framework Architecture):** Generated by `scripts/generate_fig1.py`.
- **`Fig. 2`–`Fig. 5` (RQ1 Diagnostics, RQ2 Drift/Spearman, RQ3 Comparison, Physical 2xT4 Validation):** Generated by `scripts/generate_figures.py`.

### B. Full End-to-End Experimental Re-Execution (From Scratch)

1. **RQ1 & RQ2 Diagnostic Sweep (`70` runs; e.g., `notebooks/colab_runner.ipynb`):**
   ```bash
   # Fixed-delay FIFO (repeat for tau in 0 1 2 4 8 16, seed in 1 2 3 4 5, dataset in METR-LA PEMS-BAY)
   python -u scripts/run_sim.py --dataset METR-LA --data_dir data/processed/METR-LA --adj_path data/raw/adj_mx.pkl      --output_dir results/raw_logs/rq1_rq2 --method sync_adam --schedule fixed --tau 0 --seed 1 --epochs 100      --enable_diagnostics --n_diag_events 200 --amp --resume

   # Event-driven heterogeneous W=4 sweep (repeat for seed in 1 2 3 4 5, dataset in METR-LA PEMS-BAY)
   python -u scripts/run_sim.py --dataset METR-LA --data_dir data/processed/METR-LA --adj_path data/raw/adj_mx.pkl      --output_dir results/raw_logs/rq1_rq2 --method plain_async_adam --schedule event_driven_w4      --speed_ratios 1.0,0.85,0.70,0.55 --seed 1 --epochs 100 --amp --resume

   # Verify RQ1 Holm-corrected LMM contrasts & GROUP_TIE decision ('none')
   python scripts/analyze_rq1_lmm.py --results_dir results/raw_logs/rq1_rq2 --dataset ALL --output_dir results/tables
   ```

2. **Reference Hyperparameter Tuning (`60` short FP32 trials on METR-LA, `seed=1`):**
   ```bash
   # Repeat for method in global_exp_adam pgsg_adam async_const_mult sync_const_mult dasgd
   python -u scripts/run_tune.py --data_dir data/processed/METR-LA --adj_path data/raw/adj_mx.pkl      --output_dir results/raw_logs/tuning --method pgsg_adam --num_trials 12 --epochs 20 --seed 1      --speed_ratios 1.0,0.85,0.70,0.55 --group_tie none
   ```

3. **RQ3 & Ablations (`78` runs across `seeds 1–3` on METR-LA & PEMS-BAY):**
   ```bash
   # Example: PGSG-Adam with tuned lambdas (0.4, 0.05, 0.1) under event_driven_w4 (or --schedule fixed --tau 8)
   python -u scripts/run_sim.py --dataset METR-LA --data_dir data/processed/METR-LA --adj_path data/raw/adj_mx.pkl      --output_dir results/raw_logs/rq3 --method pgsg_adam --schedule event_driven_w4      --speed_ratios 1.0,0.85,0.70,0.55 --seed 1 --epochs 100      --lambda_g1 0.4 --lambda_g2 0.05 --lambda_g3 0.1 --const_g1 1.0 --const_g2 1.0 --const_g3 1.0 --amp --resume
   ```
   Cloud/batch orchestrators used for RQ3 splits: `scripts/run_rq3_metr_la_tau8_seed123.bat`, `scripts/modal_run_pems_bay.py` (`modal run scripts/modal_run_pems_bay.py`), `notebooks/kaggle_pems_bay_rq3_tau8.ipynb`, and `notebooks/kaggle_pems_bay_rq3_w4.ipynb`.

4. **Physical Multi-Process Cloud Validation (`15` runs on Kaggle `2xT4`, `notebooks/kaggle_2xt4.ipynb`):**
   ```bash
   # Stage A (sync_bsp, plain_async) & Stage B (pgsg_adam), seeds 1..5, W=4 heterogeneous slowdowns [1.0,1.18,1.43,1.82]
   python -u scripts/run_kaggle_async.py --dataset METR-LA --data_dir data/processed/METR-LA --adj_path data/raw/adj_mx.pkl      --output_dir results/raw_logs/stage_b --method pgsg_adam --num_workers 4 --seed 1 --epochs 100      --worker_slowdown 1.0,1.18,1.43,1.82 --lambda_g1 0.4 --lambda_g2 0.05 --lambda_g3 0.1 --target_val_mae 2.9246
   ```

---

## 6. License & Generative AI Disclosure

- Licensed under the [MIT License](LICENSE).
- **AI Disclosure:** During paper and repository preparation, AI coding/writing assistants (OpenAI ChatGPT, Google Gemini, Anthropic Claude) were used for literature organization, outlining, language refinement, and audit/plotting script engineering. All experimental runs, statistical tests, and citations were computed deterministically in Python/PyTorch and verified by the authors.
