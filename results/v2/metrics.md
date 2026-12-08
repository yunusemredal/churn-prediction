## Main: n=1161, churn rate 0.683 (PR-AUC no-skill: churn 0.683, retained 0.317), 5x5 CV, seed 42
| model | ROC-AUC | PR-AUC churn | PR-AUC retained | macro-F1 |
|---|---|---|---|---|
| Majority class | 0.500 ± 0.000 | 0.683 ± 0.002 | 0.317 ± 0.002 | 0.406 ± 0.001 |
| LogReg, session count only | 0.699 ± 0.029 | 0.798 ± 0.020 | 0.483 ± 0.035 | 0.638 ± 0.023 |
| LogReg, plain | 0.689 ± 0.030 | 0.810 ± 0.025 | 0.500 ± 0.036 | 0.638 ± 0.022 |
| LogReg, class weight | 0.691 ± 0.029 | 0.811 ± 0.024 | 0.503 ± 0.037 | 0.637 ± 0.023 |
| LogReg, SMOTE | 0.687 ± 0.029 | 0.808 ± 0.023 | 0.501 ± 0.038 | 0.636 ± 0.027 |
| SVM (RBF), plain | 0.684 ± 0.028 | 0.794 ± 0.020 | 0.502 ± 0.033 | 0.632 ± 0.024 |
| SVM (RBF), class weight | 0.699 ± 0.026 | 0.814 ± 0.023 | 0.510 ± 0.043 | 0.645 ± 0.027 |
| SVM (RBF), SMOTE | 0.691 ± 0.026 | 0.809 ± 0.021 | 0.498 ± 0.038 | 0.630 ± 0.028 |
| Random Forest, plain | 0.696 ± 0.027 | 0.816 ± 0.028 | 0.511 ± 0.033 | 0.648 ± 0.029 |
| Random Forest, class weight | 0.694 ± 0.028 | 0.814 ± 0.029 | 0.508 ± 0.034 | 0.643 ± 0.027 |
| Random Forest, SMOTE | 0.686 ± 0.031 | 0.810 ± 0.029 | 0.498 ± 0.035 | 0.629 ± 0.029 |
| MLP (16), plain | 0.640 ± 0.031 | 0.778 ± 0.021 | 0.432 ± 0.038 | 0.607 ± 0.033 |
| MLP (16), SMOTE | 0.633 ± 0.026 | 0.775 ± 0.017 | 0.430 ± 0.032 | 0.604 ± 0.026 |

## Confusion matrices (mean over repeats): retained->retained, retained->churn, churn->retained, churn->churn
Majority class: 0.0, 368.0, 0.0, 793.0
LogReg, session count only: 176.8, 191.2, 163.4, 629.6
LogReg, plain: 197.4, 170.6, 200.8, 592.2
LogReg, class weight: 194.0, 174.0, 194.2, 598.8
LogReg, SMOTE: 196.8, 171.2, 200.6, 592.4
SVM (RBF), plain: 193.6, 174.4, 199.8, 593.2
SVM (RBF), class weight: 220.8, 147.2, 227.8, 565.2
SVM (RBF), SMOTE: 204.8, 163.2, 221.2, 571.8
Random Forest, plain: 214.8, 153.2, 214.8, 578.2
Random Forest, class weight: 209.2, 158.8, 212.6, 580.4
Random Forest, SMOTE: 204.8, 163.2, 224.6, 568.4
MLP (16), plain: 181.0, 187.0, 213.0, 580.0
MLP (16), SMOTE: 168.6, 199.4, 196.6, 596.4

## Paired ROC-AUC difference vs "LogReg, session count only" (same 25 folds)
LogReg, plain: -0.010 ± 0.021, higher in 9/25 folds
LogReg, class weight: -0.007 ± 0.020, higher in 12/25 folds
LogReg, SMOTE: -0.012 ± 0.023, higher in 6/25 folds
SVM (RBF), plain: -0.015 ± 0.022, higher in 6/25 folds
SVM (RBF), class weight: -0.000 ± 0.015, higher in 13/25 folds
SVM (RBF), SMOTE: -0.008 ± 0.020, higher in 10/25 folds
Random Forest, plain: -0.003 ± 0.019, higher in 13/25 folds
Random Forest, class weight: -0.005 ± 0.019, higher in 13/25 folds
Random Forest, SMOTE: -0.012 ± 0.023, higher in 9/25 folds
MLP (16), plain: -0.059 ± 0.031, higher in 1/25 folds
MLP (16), SMOTE: -0.066 ± 0.033, higher in 0/25 folds

highest mean ROC-AUC (picked after seeing the main results): SVM (RBF), class weight

## Sensitivity: empty-hour players removed, n=708, churn rate 0.668
| model | ROC-AUC | PR-AUC churn | PR-AUC retained | macro-F1 |
|---|---|---|---|---|
| Majority class | 0.500 ± 0.000 | 0.668 ± 0.001 | 0.332 ± 0.001 | 0.401 ± 0.000 |
| LogReg, session count only | 0.701 ± 0.041 | 0.790 ± 0.025 | 0.507 ± 0.051 | 0.636 ± 0.041 |
| SVM (RBF), class weight | 0.693 ± 0.042 | 0.796 ± 0.038 | 0.536 ± 0.057 | 0.630 ± 0.038 |

## Temporal split: train install_day < 71 (n=925, churn 0.665), test >= 71 (n=236, churn 0.754)
| model | ROC-AUC | PR-AUC churn | PR-AUC retained | macro-F1 |
|---|---|---|---|---|
| Majority class | 0.500 | 0.754 | 0.246 | 0.430 |
| LogReg, session count only | 0.700 | 0.844 | 0.415 | 0.653 |
| LogReg, plain | 0.649 | 0.835 | 0.363 | 0.600 |
| LogReg, class weight | 0.655 | 0.839 | 0.367 | 0.585 |
| LogReg, SMOTE | 0.659 | 0.835 | 0.373 | 0.605 |
| SVM (RBF), plain | 0.690 | 0.853 | 0.422 | 0.668 |
| SVM (RBF), class weight | 0.688 | 0.839 | 0.410 | 0.610 |
| SVM (RBF), SMOTE | 0.672 | 0.836 | 0.399 | 0.568 |
| Random Forest, plain | 0.638 | 0.822 | 0.366 | 0.527 |
| Random Forest, class weight | 0.627 | 0.819 | 0.362 | 0.530 |
| Random Forest, SMOTE | 0.613 | 0.811 | 0.341 | 0.514 |
| MLP (16), plain | 0.631 | 0.827 | 0.367 | 0.629 |
| MLP (16), SMOTE | 0.617 | 0.804 | 0.354 | 0.603 |

## Sanity: shuffled labels, SVM (RBF), class weight: ROC-AUC 0.495 ± 0.035
