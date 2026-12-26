# Defensive Contribution Calibration & Event Model Summary

Selected defensive contribution model for `data/expected_points.parquet` (lower overall log loss): **DirectClassifier**.

## Event Predictions vs Actuals per Position (All Rows vs Active Rows)

| sample | position | n_fixtures | pred_goals | actual_goals | pred_assists | actual_assists | pred_cs | actual_cs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all_rows | GK | 12500 | 0.0000 | 0.0000 | 0.0022 | 0.0018 | 0.0550 | 0.0587 |
| all_rows | DEF | 37673 | 0.0166 | 0.0141 | 0.0224 | 0.0226 | 0.0722 | 0.0800 |
| all_rows | MID | 49825 | 0.0590 | 0.0484 | 0.0542 | 0.0500 | 0.0719 | 0.0775 |
| all_rows | FWD | 13272 | 0.1123 | 0.1041 | 0.0688 | 0.0418 | 0.0608 | 0.0704 |
| active_rows | GK | 3935 | 0.0000 | 0.0000 | 0.0068 | 0.0056 | 0.1649 | 0.1779 |
| active_rows | DEF | 21672 | 0.0277 | 0.0240 | 0.0373 | 0.0384 | 0.1206 | 0.1350 |
| active_rows | MID | 28913 | 0.0973 | 0.0817 | 0.0903 | 0.0842 | 0.1204 | 0.1317 |
| active_rows | FWD | 7439 | 0.1904 | 0.1820 | 0.1167 | 0.0727 | 0.1053 | 0.1234 |

## 2025-26 Defensive Contribution Model Comparison (Identical Rows)

| group | model | n | log_loss | brier_score | ece_10_buckets | mean_pred_prob | actual_freq |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DEF | PoissonTail | 9505 | 0.3274 | 0.0712 | 0.0475 | 0.0373 | 0.0848 |
| DEF | DirectClassifier | 9505 | 0.2332 | 0.0686 | 0.0170 | 0.0836 | 0.0848 |
| DEF | BaseRateBaseline | 9505 | 0.2906 | 0.0776 | 0.0081 | 0.0855 | 0.0848 |
| MID+FWD | PoissonTail | 16214 | 0.1616 | 0.0318 | 0.0244 | 0.0118 | 0.0361 |
| MID+FWD | DirectClassifier | 16214 | 0.1181 | 0.0314 | 0.0079 | 0.0318 | 0.0361 |
| MID+FWD | BaseRateBaseline | 16214 | 0.1556 | 0.0348 | 0.0050 | 0.0341 | 0.0361 |
| ALL_DC | PoissonTail | 25719 | 0.2229 | 0.0464 | 0.0329 | 0.0212 | 0.0541 |
| ALL_DC | DirectClassifier | 25719 | 0.1606 | 0.0451 | 0.0117 | 0.0510 | 0.0541 |
| ALL_DC | BaseRateBaseline | 25719 | 0.2055 | 0.0507 | 0.0042 | 0.0531 | 0.0541 |

## 2025-26 Defensive Contribution 10-Bucket Calibration (DEF and MID+FWD)

| group | model | bucket | n | mean_pred_prob | actual_freq | abs_diff |
| --- | --- | --- | --- | --- | --- | --- |
| DEF | PoissonTail | 1 | 951 | 0.0000 | 0.0032 | 0.0032 |
| DEF | PoissonTail | 2 | 950 | 0.0000 | 0.0021 | 0.0021 |
| DEF | PoissonTail | 3 | 951 | 0.0000 | 0.0021 | 0.0021 |
| DEF | PoissonTail | 4 | 950 | 0.0000 | 0.0063 | 0.0063 |
| DEF | PoissonTail | 5 | 951 | 0.0000 | 0.0221 | 0.0221 |
| DEF | PoissonTail | 6 | 950 | 0.0000 | 0.0474 | 0.0473 |
| DEF | PoissonTail | 7 | 950 | 0.0027 | 0.0747 | 0.0720 |
| DEF | PoissonTail | 8 | 951 | 0.0352 | 0.1483 | 0.1130 |
| DEF | PoissonTail | 9 | 950 | 0.1033 | 0.2284 | 0.1251 |
| DEF | PoissonTail | 10 | 951 | 0.2312 | 0.3134 | 0.0821 |
| DEF | DirectClassifier | 1 | 951 | 0.0026 | 0.0105 | 0.0079 |
| DEF | DirectClassifier | 2 | 950 | 0.0043 | 0.0042 | 0.0001 |
| DEF | DirectClassifier | 3 | 951 | 0.0047 | 0.0021 | 0.0026 |
| DEF | DirectClassifier | 4 | 950 | 0.0062 | 0.0084 | 0.0022 |
| DEF | DirectClassifier | 5 | 951 | 0.0130 | 0.0263 | 0.0133 |
| DEF | DirectClassifier | 6 | 950 | 0.0280 | 0.0432 | 0.0151 |
| DEF | DirectClassifier | 7 | 950 | 0.0629 | 0.0895 | 0.0265 |
| DEF | DirectClassifier | 8 | 951 | 0.1344 | 0.1598 | 0.0254 |
| DEF | DirectClassifier | 9 | 950 | 0.2192 | 0.2126 | 0.0066 |
| DEF | DirectClassifier | 10 | 951 | 0.3609 | 0.2913 | 0.0696 |
| MID+FWD | PoissonTail | 1 | 1622 | 0.0000 | 0.0000 | 0.0000 |
| MID+FWD | PoissonTail | 2 | 1621 | 0.0000 | 0.0000 | 0.0000 |
| MID+FWD | PoissonTail | 3 | 1621 | 0.0000 | 0.0000 | 0.0000 |
| MID+FWD | PoissonTail | 4 | 1622 | 0.0000 | 0.0012 | 0.0012 |
| MID+FWD | PoissonTail | 5 | 1621 | 0.0000 | 0.0012 | 0.0012 |
| MID+FWD | PoissonTail | 6 | 1621 | 0.0000 | 0.0099 | 0.0099 |
| MID+FWD | PoissonTail | 7 | 1622 | 0.0000 | 0.0154 | 0.0154 |
| MID+FWD | PoissonTail | 8 | 1621 | 0.0005 | 0.0382 | 0.0378 |
| MID+FWD | PoissonTail | 9 | 1621 | 0.0094 | 0.0814 | 0.0721 |
| MID+FWD | PoissonTail | 10 | 1622 | 0.1078 | 0.2139 | 0.1062 |
| MID+FWD | DirectClassifier | 1 | 1622 | 0.0006 | 0.0006 | 0.0000 |
| MID+FWD | DirectClassifier | 2 | 1621 | 0.0007 | 0.0000 | 0.0007 |
| MID+FWD | DirectClassifier | 3 | 1621 | 0.0008 | 0.0012 | 0.0004 |
| MID+FWD | DirectClassifier | 4 | 1622 | 0.0010 | 0.0025 | 0.0015 |
| MID+FWD | DirectClassifier | 5 | 1621 | 0.0015 | 0.0012 | 0.0003 |
| MID+FWD | DirectClassifier | 6 | 1621 | 0.0029 | 0.0086 | 0.0058 |
| MID+FWD | DirectClassifier | 7 | 1622 | 0.0092 | 0.0271 | 0.0180 |
| MID+FWD | DirectClassifier | 8 | 1621 | 0.0255 | 0.0370 | 0.0115 |
| MID+FWD | DirectClassifier | 9 | 1621 | 0.0614 | 0.0851 | 0.0238 |
| MID+FWD | DirectClassifier | 10 | 1622 | 0.2149 | 0.1979 | 0.0170 |
