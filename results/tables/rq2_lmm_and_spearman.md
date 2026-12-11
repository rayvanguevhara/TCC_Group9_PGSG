| analysis | model_or_scope | n_obs | optimizer | converged | llf | aic | lrt_vs_prev | df_diff | p_value | r2_marginal | r2_conditional | stat_value | note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| RQ2a_MixedLM | M0 (baseline: tau + logPD + logGAP + group + dataset) | 29513 | lbfgsb_exact_nested_ml | True | -39897.8367 | 79815.6734 | -- | -- | -- | 0.0155 | 0.3847 | 0.0572 | VIFs: tau=3.75, PD=9.96, GAP=7.32, FD_perp=1.00 |
| RQ2a_MixedLM | M1 (M0 + FD_perp) vs M0 | 29513 | lbfgsb_exact_nested_ml | True | -39897.2066 | 79816.4131 | 1.2603 | 1.0000 | 0.2616 | 0.0155 | 0.3846 | 0.0163 | beta(FD_perp)=+0.0163, se=0.0146, p=2.614e-01 |
| RQ2a_MixedLM | M2 (M1 + FD_perp x group) vs M1 | 29513 | lbfgsb_exact_nested_ml | True | -39889.4894 | 79804.9789 | 15.4343 | 2.0000 | 0.0004 | 0.0155 | 0.3844 | -0.0276 | beta(G1)=-0.0276, int_G2=+0.1286, int_G3=+0.0310 |
| RQ2a_Robustness | M1_raw (M0 + log_FD_z) vs M0 | 29513 | lbfgsb_exact_nested_ml | True | -39888.8062 | 79799.6124 | 18.0610 | 1.0000 | 0.0000 | 0.0166 | 0.3853 | 0.0566 | beta(log_FD_z)=+0.0566, se=0.0133 |
| RQ2b_Spearman | ALL (n=60) \| Overall Mean FD | 60 | -- | True | -- | -- | -- | -- | 0.0000 | -- | -- | 0.9296 | Spearman rho(mean Overall Mean FD, delta_test_MAE vs sync) = +0.9296 |
| RQ2b_Spearman | ALL (n=60) \| FD_G1 (DP) | 60 | -- | True | -- | -- | -- | -- | 0.0000 | -- | -- | 0.9171 | Spearman rho(mean FD_G1 (DP), delta_test_MAE vs sync) = +0.9171 |
| RQ2b_Spearman | ALL (n=60) \| FD_G2 | 60 | -- | True | -- | -- | -- | -- | 0.0000 | -- | -- | 0.9336 | Spearman rho(mean FD_G2, delta_test_MAE vs sync) = +0.9336 |
| RQ2b_Spearman | ALL (n=60) \| FD_G3 | 60 | -- | True | -- | -- | -- | -- | 0.0000 | -- | -- | 0.9220 | Spearman rho(mean FD_G3, delta_test_MAE vs sync) = +0.9220 |
| RQ2b_Spearman | METR-LA (n=30) \| Overall Mean FD | 30 | -- | True | -- | -- | -- | -- | 0.0000 | -- | -- | 0.9697 | Spearman rho(mean Overall Mean FD, delta_test_MAE vs sync) = +0.9697 |
| RQ2b_Spearman | METR-LA (n=30) \| FD_G1 (DP) | 30 | -- | True | -- | -- | -- | -- | 0.0000 | -- | -- | 0.9662 | Spearman rho(mean FD_G1 (DP), delta_test_MAE vs sync) = +0.9662 |
| RQ2b_Spearman | METR-LA (n=30) \| FD_G2 | 30 | -- | True | -- | -- | -- | -- | 0.0000 | -- | -- | 0.9729 | Spearman rho(mean FD_G2, delta_test_MAE vs sync) = +0.9729 |
| RQ2b_Spearman | METR-LA (n=30) \| FD_G3 | 30 | -- | True | -- | -- | -- | -- | 0.0000 | -- | -- | 0.9640 | Spearman rho(mean FD_G3, delta_test_MAE vs sync) = +0.9640 |
| RQ2b_Spearman | PEMS-BAY (n=30) \| Overall Mean FD | 30 | -- | True | -- | -- | -- | -- | 0.0000 | -- | -- | 0.9511 | Spearman rho(mean Overall Mean FD, delta_test_MAE vs sync) = +0.9511 |
| RQ2b_Spearman | PEMS-BAY (n=30) \| FD_G1 (DP) | 30 | -- | True | -- | -- | -- | -- | 0.0000 | -- | -- | 0.8977 | Spearman rho(mean FD_G1 (DP), delta_test_MAE vs sync) = +0.8977 |
| RQ2b_Spearman | PEMS-BAY (n=30) \| FD_G2 | 30 | -- | True | -- | -- | -- | -- | 0.0000 | -- | -- | 0.9506 | Spearman rho(mean FD_G2, delta_test_MAE vs sync) = +0.9506 |
| RQ2b_Spearman | PEMS-BAY (n=30) \| FD_G3 | 30 | -- | True | -- | -- | -- | -- | 0.0000 | -- | -- | 0.9475 | Spearman rho(mean FD_G3, delta_test_MAE vs sync) = +0.9475 |
