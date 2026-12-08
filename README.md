# Early Churn Prediction in a Mobile Game

Can a player's first 24 hours tell us whether they will be gone on days 2 and 3? The data comes from a production mobile game, used with permission. It is anonymised for this work and is **not shared**.

**Main finding:** there is a real but modest signal (ROC-AUC about 0.70), and it comes almost entirely from one number: how many sessions the player had on day one. A logistic regression on that single count was not beaten on ROC-AUC by any of the larger models, including two Transformers.

## Setup

**Windows**, counted in hours from each player's install:

| | |
|---|---|
| Observation (features) | `[0h, 24h)` |
| Label | `[24h, 72h)`: `churn = 1` if there is no install or session record |

**Who is included.** The exports cover about 29 continuous days.

| Step | Players |
|---|---|
| All players | 1486 |
| Excluded: installed before the continuous coverage | 285 |
| Excluded: 72h window runs past the end of the data | 40 |
| **Main experiment** | **1161** (793 churned, 368 retained; churn rate 0.683) |

Some hours inside the coverage have no events at all. The raw export folder was checked and these are hours with no traffic, not missing files. As a sensitivity run, the players whose label window touches such an hour were removed (708 remain).

**Features** (one row per player): day-one session count, local install hour, time of day, organic flag, device type, country, language, connection type, ATT status, tracking-limited flag. The session counters from the export are never used, and a test checks that changing anything after hour 24 leaves the features untouched.

**Evaluation**
- One row per player; 5×5 repeated stratified cross-validation, fixed seed. Mean ± std over 25 folds.
- One-hot encoding, scaling and SMOTE are fitted on training folds only.
- The decision threshold is chosen by an inner cross-validation on the training fold, maximising macro-F1.
- Churn is the positive class. No-skill PR-AUC equals the class share: 0.683 for churn, 0.317 for retained.
- Hyperparameters were fixed up front; none were tuned.

**Shuffled-label check:** with labels permuted, ROC-AUC falls to chance: 0.495 ± 0.035 for the SVM and 0.501 ± 0.032 for the FT-Transformer.

## Results

### Cross-validation (1161 players)

| Model | ROC-AUC | PR-AUC churn | PR-AUC retained | Macro-F1 |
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
| FT-Transformer | 0.693 ± 0.036 | 0.807 ± 0.028 | 0.498 ± 0.042 | 0.625 ± 0.038 |
| Event-sequence Transformer | 0.699 ± 0.040 | 0.814 ± 0.030 | 0.517 ± 0.054 | 0.630 ± 0.051 |

![Classical models compared on ROC-AUC, PR-AUC and macro-F1](results/v2/model_comparison.png)

![ROC and precision-recall curves: SVM with class weight against the session-count baseline](results/v2/roc_pr_curves.png)

- No model beat the session-count baseline on ROC-AUC. Some add a little PR-AUC, within the fold-to-fold spread.
- Neither SMOTE nor class weighting changed the picture.

![Out-of-fold confusion matrices of the classical models](results/v2/confusion_matrices.png)

**Sensitivity run** (708 players, churn rate 0.668):

| Model | ROC-AUC | PR-AUC churn | PR-AUC retained | Macro-F1 |
|---|---|---|---|---|
| Majority class | 0.500 ± 0.000 | 0.668 ± 0.001 | 0.332 ± 0.001 | 0.401 ± 0.000 |
| LogReg, session count only | 0.701 ± 0.041 | 0.790 ± 0.025 | 0.507 ± 0.051 | 0.636 ± 0.041 |
| SVM (RBF), class weight | 0.693 ± 0.042 | 0.796 ± 0.038 | 0.536 ± 0.057 | 0.630 ± 0.038 |

### Temporal split

Train on players who installed earlier, test on the latest ones (925 train, 236 test; churn rate in test 0.754). This is a single split, so there is no spread.

| Model | ROC-AUC | PR-AUC churn | PR-AUC retained | Macro-F1 |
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
| FT-Transformer | 0.662 | 0.845 | 0.379 | 0.596 |
| Event-sequence Transformer | 0.666 | 0.831 | 0.424 | 0.578 |

## What the Transformers taught me

Two small Transformers (2 layers, 4 heads, width 32, early stopping on a validation split taken from the training fold) were run under the same protocol:

- an **FT-Transformer** on the player table, and
- an **event-sequence Transformer** on the raw day-one events (type, connection, time since install, gap, local hour), with padding masked.

Neither beat the baseline on ROC-AUC or macro-F1, and both fell below it on ROC-AUC in the temporal split. A likely reason is that there is very little sequence to model: the median player has **2 events** on day one, and 499 of 1161 have just one. That explanation was not tested separately.

A side experiment, **exploratory only and not a churn result** (one temporal split, one seed): a small PatchTST forecasting hourly session volume for the next 24 hours had MAE 1.42 and RMSE 1.85, against 1.64 and 2.14 for "same hour yesterday".

## Limitations

- One game, iOS only.
- About 29 days of coverage and 1161 players.
- The label looks only at days 2–3, so it is a proxy for D3 retention, not long-term churn.
- The "best" classical model (SVM with class weight) was picked after seeing the results.
- No statistical significance tests; the 25 folds are not independent.
- Traffic drops sharply partway through the coverage.

## Reproducing

**The data is not in this repository, so the experiments cannot be run as they are.** The code shows exactly what was done. Python 3.10:

```bash
python -m venv .venv
.venv/Scripts/activate            # Linux/macOS: source .venv/bin/activate
pip install -r v2/requirements.txt

python v2/anonymize.py --raw "<folder with raw hourly exports>"
python v2/build_players.py        # player table, exclusions, class ratio
python -m pytest v2               # feature-window and evaluation tests
python v2/train.py                # classical models and plots
python v2/deep.py                 # Transformers
python v2/forecast.py             # exploratory forecast
```

Columns of the anonymised table are listed in [`v2/data/README.md`](v2/data/README.md). Full outputs are in [`results/v2/`](results/v2/).

## License

MIT, see [LICENSE](LICENSE). The license covers the code only; the original dataset remains the property of its owner.
