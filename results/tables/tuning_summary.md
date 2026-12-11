| method | method_label | schedule | num_trials | epochs_per_trial | best_trial_idx | best_val_mae | mean_trial_val_mae | worst_trial_val_mae | lambda_g1 | lambda_g2 | lambda_g3 | const_g1 | const_g2 | const_g3 | dasgd_w | total_tuning_wall_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| global_exp_adam | Global Exp-Adam | event_driven_w4 | 12 | 20 | 3 | 3.1985 | 3.2559 | 3.3204 | 0.1091 | 0.1091 | 0.1091 | 1.0000 | 1.0000 | 1.0000 | -- | 13013.8413 |
| pgsg_adam | PGSG-Adam | event_driven_w4 | 12 | 20 | 6 | 3.2021 | 3.2650 | 3.3394 | 0.4000 | 0.0500 | 0.1000 | 1.0000 | 1.0000 | 1.0000 | -- | 13205.6204 |
| dasgd | DASGD | event_driven_w4 | 12 | 20 | 4 | 3.1486 | 3.2209 | 3.3104 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 5.0000 | 13103.1088 |
| async_const_mult | Async Const-Mult | event_driven_w4 | 12 | 20 | 3 | 3.2105 | 3.2784 | 3.3616 | 0.2000 | 0.2000 | 0.2000 | 0.5488 | 0.5488 | 0.5488 | -- | 13244.4222 |
| sync_const_mult | Sync Const-Mult | fixed_tau0 | 12 | 20 | 10 | 2.8804 | 2.9023 | 2.9191 | 0.0250 | 0.0500 | 0.2000 | 0.9277 | 0.8607 | 0.5488 | -- | 13039.2796 |
