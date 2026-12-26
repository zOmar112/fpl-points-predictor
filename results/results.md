# Evaluation Results

Test seasons: `2022-23, 2023-24, 2024-25, 2025-26`.
Predictors compared on identical player-gameweek rows: `Last5Baseline`, `FullPipeline` (`expected_points_total`), and `NoMinutesModel` (`minutes_roll_5`).

## Main Evaluation: Active Rows (Previous 5-Match Minutes > 0)

Rows evaluated (identical across all three predictors): **60,247**.

### Overall RMSE and MAE

| predictor | n | rmse | mae |
| --- | --- | --- | --- |
| Last5Baseline | 60247 | 2.8255 | 1.8801 |
| FullPipeline | 60247 | 2.6503 | 1.7667 |
| NoMinutesModel | 60247 | 2.7570 | 1.9210 |

### RMSE and MAE by Season

| predictor | season | n | rmse | mae |
| --- | --- | --- | --- | --- |
| Last5Baseline | 2022-23 | 14453 | 2.8408 | 1.8959 |
| Last5Baseline | 2023-24 | 15163 | 2.8424 | 1.8624 |
| Last5Baseline | 2024-25 | 15466 | 2.7123 | 1.7847 |
| Last5Baseline | 2025-26 | 15165 | 2.9058 | 1.9801 |
| FullPipeline | 2022-23 | 14453 | 2.7037 | 1.8089 |
| FullPipeline | 2023-24 | 15163 | 2.6807 | 1.7423 |
| FullPipeline | 2024-25 | 15466 | 2.5463 | 1.6917 |
| FullPipeline | 2025-26 | 15165 | 2.6721 | 1.8275 |
| NoMinutesModel | 2022-23 | 14453 | 2.8021 | 1.9471 |
| NoMinutesModel | 2023-24 | 15163 | 2.7796 | 1.9105 |
| NoMinutesModel | 2024-25 | 15466 | 2.6487 | 1.8443 |
| NoMinutesModel | 2025-26 | 15165 | 2.7990 | 1.9848 |

### RMSE and MAE by Position

| predictor | position | n | rmse | mae |
| --- | --- | --- | --- | --- |
| Last5Baseline | GK | 3832 | 2.9150 | 2.1586 |
| Last5Baseline | DEF | 21081 | 2.8172 | 1.9207 |
| Last5Baseline | MID | 28119 | 2.7360 | 1.7649 |
| Last5Baseline | FWD | 7215 | 3.1284 | 2.0628 |
| FullPipeline | GK | 3832 | 2.7642 | 2.0032 |
| FullPipeline | DEF | 21081 | 2.6288 | 1.7810 |
| FullPipeline | MID | 28119 | 2.5562 | 1.6534 |
| FullPipeline | FWD | 7215 | 2.9897 | 2.0410 |
| NoMinutesModel | GK | 3832 | 2.8956 | 2.2383 |
| NoMinutesModel | DEF | 21081 | 2.7312 | 1.9270 |
| NoMinutesModel | MID | 28119 | 2.6560 | 1.8077 |
| NoMinutesModel | FWD | 7215 | 3.1191 | 2.1766 |

### RMSE and MAE by Actual Points Bucket

| predictor | bucket | n | rmse | mae |
| --- | --- | --- | --- | --- |
| Last5Baseline | 0 | 20449 | 1.9176 | 1.3210 |
| Last5Baseline | 1-2 | 25760 | 1.8303 | 1.3093 |
| Last5Baseline | 3-4 | 4551 | 2.0098 | 1.5992 |
| Last5Baseline | 5+ | 9487 | 5.6336 | 4.7700 |
| FullPipeline | 0 | 20449 | 1.6848 | 1.3209 |
| FullPipeline | 1-2 | 25760 | 1.4160 | 1.0968 |
| FullPipeline | 3-4 | 4551 | 1.4141 | 1.0951 |
| FullPipeline | 5+ | 9487 | 5.6642 | 4.8689 |
| NoMinutesModel | 0 | 20449 | 1.9933 | 1.6822 |
| NoMinutesModel | 1-2 | 25760 | 1.6045 | 1.1744 |
| NoMinutesModel | 3-4 | 4551 | 1.5909 | 1.2715 |
| NoMinutesModel | 5+ | 9487 | 5.6127 | 4.7742 |

### Bias (Mean Predicted vs Mean Actual) by Position

| predictor | position | n | mean_pred | mean_actual | bias |
| --- | --- | --- | --- | --- | --- |
| Last5Baseline | GK | 3832 | 2.7147 | 2.5736 | 0.1412 |
| Last5Baseline | DEF | 21081 | 1.9147 | 1.8541 | 0.0606 |
| Last5Baseline | MID | 28119 | 2.1559 | 2.0991 | 0.0568 |
| Last5Baseline | FWD | 7215 | 2.3981 | 2.3281 | 0.0700 |
| FullPipeline | GK | 3832 | 2.5768 | 2.5736 | 0.0032 |
| FullPipeline | DEF | 21081 | 1.8134 | 1.8541 | -0.0408 |
| FullPipeline | MID | 28119 | 2.1801 | 2.0991 | 0.0810 |
| FullPipeline | FWD | 7215 | 2.4946 | 2.3281 | 0.1666 |
| NoMinutesModel | GK | 3832 | 2.8207 | 2.5736 | 0.2471 |
| NoMinutesModel | DEF | 21081 | 2.0124 | 1.8541 | 0.1583 |
| NoMinutesModel | MID | 28119 | 2.3711 | 2.0991 | 0.2720 |
| NoMinutesModel | FWD | 7215 | 2.6558 | 2.3281 | 0.3277 |

### Bias (Mean Predicted vs Mean Actual) by Season

| predictor | season | n | mean_pred | mean_actual | bias |
| --- | --- | --- | --- | --- | --- |
| Last5Baseline | 2022-23 | 14453 | 2.2002 | 2.1232 | 0.0770 |
| Last5Baseline | 2023-24 | 15163 | 2.0601 | 1.9951 | 0.0649 |
| Last5Baseline | 2024-25 | 15466 | 2.0280 | 1.9683 | 0.0598 |
| Last5Baseline | 2025-26 | 15165 | 2.2612 | 2.2019 | 0.0593 |
| FullPipeline | 2022-23 | 14453 | 2.1379 | 2.1232 | 0.0147 |
| FullPipeline | 2023-24 | 15163 | 2.0041 | 1.9951 | 0.0090 |
| FullPipeline | 2024-25 | 15466 | 2.0534 | 1.9683 | 0.0852 |
| FullPipeline | 2025-26 | 15165 | 2.2656 | 2.2019 | 0.0637 |
| NoMinutesModel | 2022-23 | 14453 | 2.3505 | 2.1232 | 0.2274 |
| NoMinutesModel | 2023-24 | 15163 | 2.2096 | 1.9951 | 0.2144 |
| NoMinutesModel | 2024-25 | 15466 | 2.2419 | 1.9683 | 0.2736 |
| NoMinutesModel | 2025-26 | 15165 | 2.4345 | 2.2019 | 0.2326 |

### Ranking & Captaincy Metrics (Per Gameweek Averages)

| predictor | gameweeks | mean_gw_spearman_60plus | precision_at_10 | captain_regret_per_gw |
| --- | --- | --- | --- | --- |
| Last5Baseline | 151 | 0.1800 | 0.1252 | 11.1854 |
| FullPipeline | 151 | 0.2056 | 0.1318 | 12.2384 |
| NoMinutesModel | 151 | 0.1775 | 0.1311 | 11.8477 |

### Block Bootstrap Over Gameweeks (RMSE Difference, 95% CI)

Negative `rmse_diff` means the first predictor has lower (better) RMSE than the second.

| comparison | rmse_diff | ci_95_low | ci_95_high | n_blocks | n_bootstrap |
| --- | --- | --- | --- | --- | --- |
| FullPipeline - Last5Baseline | -0.1752 | -0.1915 | -0.1574 | 151 | 1000 |
| NoMinutesModel - Last5Baseline | -0.0685 | -0.0835 | -0.0516 | 151 | 1000 |
| FullPipeline - NoMinutesModel | -0.1067 | -0.1155 | -0.0983 | 151 | 1000 |

### Block Bootstrap Over Gameweeks: FullPipeline - Last5Baseline (Ranking, Captain Regret, 5+ Bucket RMSE, 95% CI)

| metric | diff_full_minus_baseline | ci_95_low | ci_95_high | n_blocks | n_bootstrap |
| --- | --- | --- | --- | --- | --- |
| mean_gw_spearman_60plus | 0.0256 | 0.0090 | 0.0413 | 151 | 1000 |
| precision_at_10 | 0.0066 | -0.0093 | 0.0212 | 151 | 1000 |
| captain_regret_per_gw | 1.0530 | 0.0129 | 2.0861 | 151 | 1000 |
| bucket_5plus_rmse | 0.0306 | -0.0152 | 0.0750 | 151 | 1000 |

## Secondary Evaluation: All Rows

Rows evaluated (identical across all three predictors): **108,828**.

### Overall RMSE and MAE

| predictor | n | rmse | mae |
| --- | --- | --- | --- |
| Last5Baseline | 108828 | 2.1286 | 1.0693 |
| FullPipeline | 108828 | 1.9995 | 1.0415 |
| NoMinutesModel | 108828 | 2.0783 | 1.0925 |

### RMSE and MAE by Season

| predictor | season | n | rmse | mae |
| --- | --- | --- | --- | --- |
| Last5Baseline | 2022-23 | 24613 | 2.2039 | 1.1428 |
| Last5Baseline | 2023-24 | 28444 | 2.1058 | 1.0230 |
| Last5Baseline | 2024-25 | 26704 | 2.0877 | 1.0611 |
| Last5Baseline | 2025-26 | 29067 | 2.1232 | 1.0599 |
| FullPipeline | 2022-23 | 24613 | 2.1013 | 1.1379 |
| FullPipeline | 2023-24 | 28444 | 1.9886 | 0.9929 |
| FullPipeline | 2024-25 | 26704 | 1.9620 | 1.0341 |
| FullPipeline | 2025-26 | 29067 | 1.9555 | 1.0141 |
| NoMinutesModel | 2022-23 | 24613 | 2.1746 | 1.1728 |
| NoMinutesModel | 2023-24 | 28444 | 2.0606 | 1.0485 |
| NoMinutesModel | 2024-25 | 26704 | 2.0398 | 1.0956 |
| NoMinutesModel | 2025-26 | 29067 | 2.0468 | 1.0645 |

### RMSE and MAE by Position

| predictor | position | n | rmse | mae |
| --- | --- | --- | --- | --- |
| Last5Baseline | GK | 12009 | 1.6975 | 0.7242 |
| Last5Baseline | DEF | 36212 | 2.1808 | 1.1513 |
| Last5Baseline | MID | 47884 | 2.1167 | 1.0604 |
| Last5Baseline | FWD | 12723 | 2.3744 | 1.1948 |
| FullPipeline | GK | 12009 | 1.6153 | 0.7212 |
| FullPipeline | DEF | 36212 | 2.0377 | 1.1015 |
| FullPipeline | MID | 47884 | 1.9802 | 1.0282 |
| FullPipeline | FWD | 12723 | 2.2715 | 1.2228 |
| NoMinutesModel | GK | 12009 | 1.6868 | 0.7494 |
| NoMinutesModel | DEF | 36212 | 2.1162 | 1.1563 |
| NoMinutesModel | MID | 47884 | 2.0560 | 1.0858 |
| NoMinutesModel | FWD | 12723 | 2.3675 | 1.2595 |

### RMSE and MAE by Actual Points Bucket

| predictor | bucket | n | rmse | mae |
| --- | --- | --- | --- | --- |
| Last5Baseline | 0 | 67370 | 1.0568 | 0.4014 |
| Last5Baseline | 1-2 | 27159 | 1.8021 | 1.2995 |
| Last5Baseline | 3-4 | 4648 | 2.0494 | 1.6366 |
| Last5Baseline | 5+ | 9651 | 5.6689 | 4.8101 |
| FullPipeline | 0 | 67370 | 0.9375 | 0.4634 |
| FullPipeline | 1-2 | 27159 | 1.3966 | 1.0868 |
| FullPipeline | 3-4 | 4648 | 1.4724 | 1.1376 |
| FullPipeline | 5+ | 9651 | 5.6935 | 4.9028 |
| NoMinutesModel | 0 | 67370 | 1.0985 | 0.5120 |
| NoMinutesModel | 1-2 | 27159 | 1.5848 | 1.1715 |
| NoMinutesModel | 3-4 | 4648 | 1.6500 | 1.3156 |
| NoMinutesModel | 5+ | 9651 | 5.6484 | 4.8143 |

### Bias (Mean Predicted vs Mean Actual) by Position

| predictor | position | n | mean_pred | mean_actual | bias |
| --- | --- | --- | --- | --- | --- |
| Last5Baseline | GK | 12009 | 0.8660 | 0.8557 | 0.0103 |
| Last5Baseline | DEF | 36212 | 1.1146 | 1.1114 | 0.0032 |
| Last5Baseline | MID | 47884 | 1.2660 | 1.2567 | 0.0093 |
| Last5Baseline | FWD | 12723 | 1.3599 | 1.3449 | 0.0150 |
| FullPipeline | GK | 12009 | 0.8718 | 0.8557 | 0.0162 |
| FullPipeline | DEF | 36212 | 1.0951 | 1.1114 | -0.0163 |
| FullPipeline | MID | 47884 | 1.3201 | 1.2567 | 0.0635 |
| FullPipeline | FWD | 12723 | 1.4637 | 1.3449 | 0.1188 |
| NoMinutesModel | GK | 12009 | 0.9001 | 0.8557 | 0.0444 |
| NoMinutesModel | DEF | 36212 | 1.1731 | 1.1114 | 0.0617 |
| NoMinutesModel | MID | 47884 | 1.3926 | 1.2567 | 0.1359 |
| NoMinutesModel | FWD | 12723 | 1.5063 | 1.3449 | 0.1614 |

### Bias (Mean Predicted vs Mean Actual) by Season

| predictor | season | n | mean_pred | mean_actual | bias |
| --- | --- | --- | --- | --- | --- |
| Last5Baseline | 2022-23 | 24613 | 1.2919 | 1.2752 | 0.0167 |
| Last5Baseline | 2023-24 | 28444 | 1.0981 | 1.0931 | 0.0050 |
| Last5Baseline | 2024-25 | 26704 | 1.1746 | 1.1672 | 0.0074 |
| Last5Baseline | 2025-26 | 29067 | 1.1797 | 1.1752 | 0.0045 |
| FullPipeline | 2022-23 | 24613 | 1.3100 | 1.2752 | 0.0348 |
| FullPipeline | 2023-24 | 28444 | 1.1095 | 1.0931 | 0.0164 |
| FullPipeline | 2024-25 | 26704 | 1.2217 | 1.1672 | 0.0545 |
| FullPipeline | 2025-26 | 29067 | 1.2226 | 1.1752 | 0.0474 |
| NoMinutesModel | 2022-23 | 24613 | 1.3803 | 1.2752 | 0.1050 |
| NoMinutesModel | 2023-24 | 28444 | 1.1779 | 1.0931 | 0.0848 |
| NoMinutesModel | 2024-25 | 26704 | 1.2984 | 1.1672 | 0.1312 |
| NoMinutesModel | 2025-26 | 29067 | 1.2726 | 1.1752 | 0.0974 |

### Ranking & Captaincy Metrics (Per Gameweek Averages)

| predictor | gameweeks | mean_gw_spearman_60plus | precision_at_10 | captain_regret_per_gw |
| --- | --- | --- | --- | --- |
| Last5Baseline | 151 | 0.1800 | 0.1252 | 11.1854 |
| FullPipeline | 151 | 0.2056 | 0.1305 | 12.2384 |
| NoMinutesModel | 151 | 0.1775 | 0.1298 | 11.8477 |

### Block Bootstrap Over Gameweeks (RMSE Difference, 95% CI)

Negative `rmse_diff` means the first predictor has lower (better) RMSE than the second.

| comparison | rmse_diff | ci_95_low | ci_95_high | n_blocks | n_bootstrap |
| --- | --- | --- | --- | --- | --- |
| FullPipeline - Last5Baseline | -0.1291 | -0.1409 | -0.1161 | 151 | 1000 |
| NoMinutesModel - Last5Baseline | -0.0503 | -0.0613 | -0.0380 | 151 | 1000 |
| FullPipeline - NoMinutesModel | -0.0788 | -0.0854 | -0.0726 | 151 | 1000 |

### Block Bootstrap Over Gameweeks: FullPipeline - Last5Baseline (Ranking, Captain Regret, 5+ Bucket RMSE, 95% CI)

| metric | diff_full_minus_baseline | ci_95_low | ci_95_high | n_blocks | n_bootstrap |
| --- | --- | --- | --- | --- | --- |
| mean_gw_spearman_60plus | 0.0256 | 0.0090 | 0.0413 | 151 | 1000 |
| precision_at_10 | 0.0053 | -0.0106 | 0.0199 | 151 | 1000 |
| captain_regret_per_gw | 1.0530 | 0.0129 | 2.0861 | 151 | 1000 |
| bucket_5plus_rmse | 0.0246 | -0.0195 | 0.0682 | 151 | 1000 |
