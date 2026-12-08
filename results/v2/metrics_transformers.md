## Sequence length ([0h, 24h) events per player), n=1161
min 1, median 2, mean 2.20, p90 4, max 9
players per length: {1: 499, 2: 299, 3: 168, 4: 96, 5: 49, 6: 30, 7: 11, 8: 8, 9: 1}

## Main: n=1161, churn rate 0.683, 5x5 CV, seed 42
| model | ROC-AUC | PR-AUC churn | PR-AUC retained | macro-F1 |
|---|---|---|---|---|
| Majority class | 0.500 ± 0.000 | 0.683 ± 0.002 | 0.317 ± 0.002 | 0.406 ± 0.001 |
| LogReg, session count only | 0.699 ± 0.029 | 0.798 ± 0.020 | 0.483 ± 0.035 | 0.638 ± 0.023 |
| FT-Transformer | 0.693 ± 0.036 | 0.807 ± 0.028 | 0.498 ± 0.042 | 0.625 ± 0.038 |
| Event-sequence Transformer | 0.699 ± 0.040 | 0.814 ± 0.030 | 0.517 ± 0.054 | 0.630 ± 0.051 |

## Confusion matrices (mean over repeats): retained->retained, retained->churn, churn->retained, churn->churn
Majority class: 0.0, 368.0, 0.0, 793.0
LogReg, session count only: 176.8, 191.2, 163.4, 629.6
FT-Transformer: 208.4, 159.6, 230.8, 562.2
Event-sequence Transformer: 201.2, 166.8, 206.8, 586.2

## Paired difference vs "LogReg, session count only" (same 25 folds)
FT-Transformer roc_auc: -0.006 ± 0.023, higher in 13/25 folds
FT-Transformer pr_auc: +0.010 ± 0.020, higher in 15/25 folds
FT-Transformer macro_f1: -0.014 ± 0.036, higher in 8/25 folds
Event-sequence Transformer roc_auc: -0.000 ± 0.025, higher in 16/25 folds
Event-sequence Transformer pr_auc: +0.016 ± 0.018, higher in 21/25 folds
Event-sequence Transformer macro_f1: -0.008 ± 0.046, higher in 10/25 folds

## Temporal split: train install_day < 71 (n=925), test >= 71 (n=236)
| model | ROC-AUC | PR-AUC churn | PR-AUC retained | macro-F1 |
|---|---|---|---|---|
| Majority class | 0.500 | 0.754 | 0.246 | 0.430 |
| LogReg, session count only | 0.700 | 0.844 | 0.415 | 0.653 |
| FT-Transformer | 0.662 | 0.845 | 0.379 | 0.596 |
| Event-sequence Transformer | 0.666 | 0.831 | 0.424 | 0.578 |

## Sanity: shuffled labels, FT-Transformer: ROC-AUC 0.501 ± 0.032

trainable parameters: {'FT-Transformer': 19585, 'Event-sequence Transformer': 17985}
