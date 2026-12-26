# Other Points Coverage & Model Results

`other_points = total_points - (appearance + goals + assists + clean_sheets + 2025-26 defensive_contribution)`.
This gap captures bonus, goals conceded, saves, cards, own goals, and penalties.

## Coverage: Implied Core Points vs Total Points by Season and Position

| season | position | n_fixtures | mean_core_pts | mean_total_pts | mean_other_pts_gap |
| --- | --- | --- | --- | --- | --- |
| 2021-22 | GK | 2910 | 0.8168 | 0.9361 | 0.1192 |
| 2021-22 | DEF | 8620 | 1.3755 | 1.2260 | -0.1495 |
| 2021-22 | MID | 10519 | 1.2886 | 1.3170 | 0.0283 |
| 2021-22 | FWD | 3398 | 1.1722 | 1.2563 | 0.0842 |
| 2022-23 | GK | 2791 | 0.8484 | 0.9961 | 0.1476 |
| 2022-23 | DEF | 9183 | 1.2324 | 1.0828 | -0.1496 |
| 2022-23 | MID | 11418 | 1.2565 | 1.2761 | 0.0196 |
| 2022-23 | FWD | 3113 | 1.3196 | 1.4231 | 0.1034 |
| 2023-24 | GK | 3413 | 0.6335 | 0.7255 | 0.0920 |
| 2023-24 | DEF | 9611 | 1.1578 | 0.9674 | -0.1904 |
| 2023-24 | MID | 12847 | 1.1512 | 1.1647 | 0.0135 |
| 2023-24 | FWD | 3854 | 1.0991 | 1.1764 | 0.0773 |
| 2024-25 | GK | 2869 | 0.7877 | 0.8874 | 0.0997 |
| 2024-25 | DEF | 9146 | 1.1860 | 1.0069 | -0.1791 |
| 2024-25 | MID | 12250 | 1.2445 | 1.2616 | 0.0171 |
| 2024-25 | FWD | 3018 | 1.2104 | 1.3519 | 0.1415 |
| 2025-26 | GK | 3427 | 0.6744 | 0.7482 | 0.0738 |
| 2025-26 | DEF | 9733 | 1.3808 | 1.2368 | -0.1439 |
| 2025-26 | MID | 13310 | 1.1435 | 1.1702 | 0.0267 |
| 2025-26 | FWD | 3287 | 1.1853 | 1.2875 | 0.1022 |

## Other Points Model: Mean Predicted vs Mean Actual per Position (Test Seasons)

| sample | position | n_fixtures | mean_pred_other_pts | mean_actual_other_pts | diff |
| --- | --- | --- | --- | --- | --- |
| all_rows | GK | 12500 | 0.1176 | 0.1012 | 0.0164 |
| all_rows | DEF | 37673 | -0.1627 | -0.1657 | 0.0030 |
| all_rows | MID | 49825 | 0.0272 | 0.0193 | 0.0079 |
| all_rows | FWD | 13272 | 0.1073 | 0.1042 | 0.0031 |
| active_rows | GK | 3935 | 0.3561 | 0.3083 | 0.0479 |
| active_rows | DEF | 21672 | -0.2630 | -0.2744 | 0.0114 |
| active_rows | MID | 28913 | 0.0475 | 0.0338 | 0.0137 |
| active_rows | FWD | 7439 | 0.1848 | 0.1831 | 0.0017 |
