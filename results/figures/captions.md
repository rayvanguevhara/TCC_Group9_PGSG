# Official IEEE Figure Captions (`Fig. 2–5`)

> Note: `Fig. 1` remains the system architecture and parameter-grouping diagram already embedded in `02_Output/Paper Project Tcc Kelompok 9 (results).docx` (Section III-A). All numerical values below are verified directly against `02_Output/tables/Rekap_Hasil_TCC_Kelompok9.xlsx` and `06_Experiment_Evidence/results/`.

---

### **Fig. 2** (`fig2_rq1_component_diagnostics.{png,pdf}`)
**Caption:**
> **Fig. 2.** Component-wise gradient-staleness diagnostics across fixed delay levels ($\tau \in \{0, 1, 2, 4, 8, 16\}$) and stochastic heterogeneous execution ($W = 4$, $\mathbb{E}[\tau] \approx 3$) for Graph WaveNet functional groups ($G_1$: adaptive adjacency, $G_2$: temporal gated TCN, $G_3$: graph convolution MLP) on METR-LA (solid lines, filled circles) and PEMS-BAY (dashed lines, open squares), averaged over $N_{\mathrm{ev}} = 200$ diagnostic events across 5 random seeds per configuration ($n_{\mathrm{obs}} = 29{,}513$ for $\tau > 0$). **(a)** Gradient cosine similarity ($CS_k$). **(b)** Relative gradient error ($RGE_k$). **(c)** Normalized functional drift ($FD_k$, logarithmic scale; $FD_k = 0$ at $\tau = 0$ omitted), showing that $G_1$ exhibits approximately $10\times$–$13\times$ smaller normalized functional drift than $G_2$ and $G_3$ despite worse gradient-space misalignment ($p_{\mathrm{Holm}} \le 1.88 \times 10^{-114}$ across all group pairs in mixed-effects contrasts). **(d)** One-step counterfactual validation-loss impact ($\Delta\mathcal{L}_k^{\mathrm{val}}$ in $10^{-3}\;\mathrm{mph}$), confirming significantly higher per-step loss degradation for $G_2$ and $G_3$ than $G_1$ ($p_{\mathrm{Holm}} \le 5.38 \times 10^{-40}$).

---

### **Fig. 3** (`fig3_rq2_drift_and_degradation.{png,pdf}`)
**Caption:**
> **Fig. 3.** Relationship between functional drift, parameter displacement, and forecasting accuracy degradation under asynchronous training (RQ2). **(a)** Trajectory of group-wise mean parameter displacement ($PD_k$) versus mean functional drift ($FD_k$) on log–log axes across $\tau \in \{1, 2, 4, 8, 16\}$ and stochastic $W = 4$ (stars), illustrating that comparable parameter displacements produce substantially larger functional output perturbations in $G_2$ and $G_3$ than in $G_1$. **(b)** Run-level Spearman rank correlation across all 60 asynchronous runs in the `rq1_rq2` suite ($n = 30$ METR-LA, $n = 30$ PEMS-BAY) between run-mean functional drift ($\overline{FD}_{G_1,G_2,G_3}$) and matched-seed test MAE degradation ($\Delta\mathrm{Test\;MAE}$ relative to synchronous $\tau = 0$), yielding $\rho = +0.9697$ ($p = 1.10 \times 10^{-18}$) on METR-LA, $\rho = +0.9511$ ($p = 8.21 \times 10^{-16}$) on PEMS-BAY, and $\rho = +0.9296$ ($p = 8.10 \times 10^{-27}$) pooled.

---

### **Fig. 4** (`fig4_rq3_optimizer_comparison.{png,pdf}`)
**Caption:**
> **Fig. 4.** Optimizer and ablation comparison across seven asynchronous update schemes under fixed high staleness ($\tau = 8$, solid blue) and heterogeneous stochastic delay ($W = 4$, hatched orange) over $n = 3$ matched random seeds (`seeds 1–3`), with Synchronous Adam ($\tau = 0$) shown as a dashed horizontal reference line (mean $\pm$ 1 SD error bars). **(a)** METR-LA Test MAE (Sync = $3.03\;\mathrm{mph}$): under $W = 4$, `PGSG-Adam` improves significantly over Plain Asynchronous Adam ($3.16$ vs. $3.20\;\mathrm{mph}$, $-1.28\%$, $p_{\mathrm{Holm}} = 0.0251$), whereas `Adam-GA` ($3.10\;\mathrm{mph}$) and `Staleness-Aware` ($3.11\;\mathrm{mph}$) achieve the strongest accuracy overall. **(b)** PEMS-BAY Test MAE (Sync = $1.58\;\mathrm{mph}$). **(c)–(d)** Late-stage validation volatility $SD_{10}(\mathrm{MAE}_{\mathrm{val}})$ over the final 10 epochs on METR-LA (Sync = $0.024$) and PEMS-BAY (Sync = $0.013$), showing that inverse-linear staleness scaling (`Staleness-Aware`) and parameter-wise displacement scaling (`Adam-GA`) provide the lowest late-epoch volatility under both schedules.

---

### **Fig. 5** (`fig5_cloud_stageA_vs_stageB.{png,pdf}`)
**Caption:**
> **Fig. 5.** Physical multi-process Parameter Server cloud validation on Kaggle $2\times\text{NVIDIA Tesla T4}$ ($W = 4$ heterogeneous worker speeds with slowdown factors $[1.0, 1.18, 1.43, 1.82]$, METR-LA, $n = 5$ seeds; Stage A vs. Stage B). **(a)** Total 100-epoch wall-clock runtime (mean $\pm$ SD hours) and barrier idle fraction: eliminating the $21.7\%$ synchronous BSP barrier idle time yields wall-clock speedups of $1.66\times$ for Plain Async ($2.78\;\mathrm{h}$) and $1.69\times$ for PGSG-Adam ($2.73\;\mathrm{h}$) relative to Sync BSP ($4.61\;\mathrm{h}$; $p_{\mathrm{Holm}} = 1.51 \times 10^{-4}$). **(b)** Test MAE (mean $\pm$ SD), server update throughput ($\mathrm{upd/s}$), and number of seeds reaching the $1.05\times\mathrm{MAE}_{\mathrm{val,sync}}$ target (`5/5` for Sync BSP vs. `2/5` Plain Async and `3/5` PGSG-Adam; $p = 0.634$ between async methods). **(c)** Empirical packet-staleness histogram aggregated over $187{,}500$ updates per async method (log scale), exhibiting a sharp mode at $\tau = 3$ ($\approx 97.1\%$ combined; $\text{mean } \tau = 2.984$, $p_{50} = p_{95} = 3$) and an OS scheduling tail extending to $\tau = 15$.
