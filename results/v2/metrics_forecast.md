## Side experiment (not churn): next-24h hourly session volume
hours 697; test = last 140 h; windows train/val/test 296/47/117
mean sessions per hour: train 8.43, test 2.95
| model | MAE | RMSE |
|---|---|---|
| Same hour yesterday | 1.64 | 2.14 |
| PatchTST (small) | 1.42 | 1.85 |
