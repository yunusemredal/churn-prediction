# 🎮 Early Churn Prediction in a Mobile Game

**English** | [Türkçe](#türkçe)

[![Python 3.10](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3-ee4c2c.svg)](https://pytorch.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4-f7931e.svg)](https://scikit-learn.org/)
[![imbalanced-learn](https://img.shields.io/badge/imbalanced--learn-SMOTE-9cf.svg)](https://imbalanced-learn.org/)
[![Tests](https://img.shields.io/badge/tests-17%20passing-brightgreen.svg)](v2/)
[![License: MIT](https://img.shields.io/badge/License-MIT-lightgrey.svg)](LICENSE)

> 🎯 **Question:** Can a player's first 24 hours tell us whether they will be gone on days 2 and 3? The data comes from a production mobile game, used with permission. It is anonymised for this work and is **not shared**.  
> 📊 **Data:** 1161 players, about 29 days of hourly event exports, iOS  
> 🧠 **Models:** Logistic Regression, SVM, Random Forest, MLP, FT-Transformer, event-sequence Transformer

💡 **Main finding:** there is a real but modest signal (ROC-AUC about 0.70), and it comes almost entirely from one number: how many sessions the player had on day one. A logistic regression on that single count was not beaten on ROC-AUC by any of the larger models, including two Transformers.

## 🏗️ Setup

```mermaid
flowchart LR
    A["Raw hourly exports"] --> B["anonymize.py<br/>pseudonyms, relative time"]
    B --> C["build_players.py<br/>day-one features, day 2-3 label"]
    C --> D["train.py<br/>baselines + classical models"]
    C --> E["deep.py<br/>FT-Transformer + sequence Transformer"]
    D --> F["5x5 player-level CV<br/>+ temporal split"]
    E --> F
    F --> G["results/v2"]
```

### ⏳ Time windows

Counted in hours from each player's install:

| | |
|---|---|
| Observation (features) | `[0h, 24h)` |
| Label | `[24h, 72h)`: `churn = 1` if there is no install or session record |

### 👥 Who is included

The exports cover about 29 continuous days.

| Step | Players |
|---|---|
| All players | 1486 |
| Excluded: installed before the continuous coverage | 285 |
| Excluded: 72h window runs past the end of the data | 40 |
| **Main experiment** | **1161** (793 churned, 368 retained; churn rate 0.683) |

Some hours inside the coverage have no events at all. The raw export folder was checked and these are hours with no traffic, not missing files. As a sensitivity run, the players whose label window touches such an hour were removed (708 remain).

### 🧩 Features

One row per player: day-one session count, local install hour, time of day, organic flag, device type, country, language, connection type, ATT status, tracking-limited flag. The session counters from the export are never used, and a test checks that changing anything after hour 24 leaves the features untouched.

### ⚖️ Evaluation

- One row per player; 5×5 repeated stratified cross-validation, fixed seed. Mean ± std over 25 folds.
- One-hot encoding, scaling and SMOTE are fitted on training folds only.
- The decision threshold is chosen by an inner cross-validation on the training fold, maximising macro-F1.
- Churn is the positive class. No-skill PR-AUC equals the class share: 0.683 for churn, 0.317 for retained.
- Hyperparameters were fixed up front; none were tuned.

> 🔀 **Shuffled-label check:** with labels permuted, ROC-AUC falls to chance: 0.495 ± 0.035 for the SVM and 0.501 ± 0.032 for the FT-Transformer.

## 📈 Results

### 🔁 Cross-validation (1161 players)

| Model | ROC-AUC | PR-AUC churn | PR-AUC retained | Macro-F1 |
|---|---|---|---|---|
| Majority class | 0.500 ± 0.000 | 0.683 ± 0.002 | 0.317 ± 0.002 | 0.406 ± 0.001 |
| **LogReg, session count only** ⭐ | 0.699 ± 0.029 | 0.798 ± 0.020 | 0.483 ± 0.035 | 0.638 ± 0.023 |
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

#### 🧪 Sensitivity run (708 players, churn rate 0.668)

| Model | ROC-AUC | PR-AUC churn | PR-AUC retained | Macro-F1 |
|---|---|---|---|---|
| Majority class | 0.500 ± 0.000 | 0.668 ± 0.001 | 0.332 ± 0.001 | 0.401 ± 0.000 |
| **LogReg, session count only** ⭐ | 0.701 ± 0.041 | 0.790 ± 0.025 | 0.507 ± 0.051 | 0.636 ± 0.041 |
| SVM (RBF), class weight | 0.693 ± 0.042 | 0.796 ± 0.038 | 0.536 ± 0.057 | 0.630 ± 0.038 |

### ⏱️ Temporal split

Train on players who installed earlier, test on the latest ones (925 train, 236 test; churn rate in test 0.754). This is a single split, so there is no spread.

| Model | ROC-AUC | PR-AUC churn | PR-AUC retained | Macro-F1 |
|---|---|---|---|---|
| Majority class | 0.500 | 0.754 | 0.246 | 0.430 |
| **LogReg, session count only** ⭐ | 0.700 | 0.844 | 0.415 | 0.653 |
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

## 🤖 What the Transformers taught me

Two small Transformers (2 layers, 4 heads, width 32, early stopping on a validation split taken from the training fold) were run under the same protocol:

- an **FT-Transformer** on the player table, and
- an **event-sequence Transformer** on the raw day-one events (type, connection, time since install, gap, local hour), with padding masked.

Neither beat the baseline on ROC-AUC or macro-F1, and both fell below it on ROC-AUC in the temporal split. A likely reason is that there is very little sequence to model: the median player has **2 events** on day one, and 499 of 1161 have just one. That explanation was not tested separately.

> 🔭 A side experiment, **exploratory only and not a churn result** (one temporal split, one seed): a small PatchTST forecasting hourly session volume for the next 24 hours had MAE 1.42 and RMSE 1.85, against 1.64 and 2.14 for "same hour yesterday".

## ⚠️ Limitations

- One game, iOS only.
- About 29 days of coverage and 1161 players.
- The label looks only at days 2–3, so it is a proxy for D3 retention, not long-term churn.
- The "best" classical model (SVM with class weight) was picked after seeing the results.
- No statistical significance tests; the 25 folds are not independent.
- Traffic drops sharply partway through the coverage.

## 🔁 Reproducing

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

## 📄 License

MIT, see [LICENSE](LICENSE). The license covers the code only; the original dataset remains the property of its owner.

---

<a name="türkçe"></a>

# 🎮 Mobil Oyunda Erken Oyuncu Kaybı (Churn) Tahmini

[English](#-early-churn-prediction-in-a-mobile-game) | **Türkçe**

[![Python 3.10](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3-ee4c2c.svg)](https://pytorch.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4-f7931e.svg)](https://scikit-learn.org/)
[![imbalanced-learn](https://img.shields.io/badge/imbalanced--learn-SMOTE-9cf.svg)](https://imbalanced-learn.org/)
[![Tests](https://img.shields.io/badge/tests-17%20passing-brightgreen.svg)](v2/)
[![License: MIT](https://img.shields.io/badge/License-MIT-lightgrey.svg)](LICENSE)

> 🎯 **Soru:** Bir oyuncunun ilk 24 saati, 2. ve 3. günlerde oyunu bırakıp bırakmayacağını söyleyebilir mi? Veri, yayında olan bir mobil oyundan izinle alındı. Bu çalışma için anonimleştirildi ve **paylaşılmıyor**.  
> 📊 **Veri:** 1161 oyuncu, yaklaşık 29 günlük saatlik olay kayıtları, iOS  
> 🧠 **Modeller:** Lojistik Regresyon, SVM, Random Forest, MLP, FT-Transformer, olay dizisi Transformer'ı

💡 **Ana bulgu:** gerçek ama orta düzeyde bir sinyal var (ROC-AUC yaklaşık 0,70) ve neredeyse tamamı tek bir sayıdan geliyor: oyuncunun ilk gündeki oturum sayısı. Yalnızca bu sayıyı kullanan lojistik regresyon, iki Transformer dahil daha büyük modellerin hiçbiri tarafından ROC-AUC'de geçilemedi.

## 🏗️ Kurulum

```mermaid
flowchart LR
    A["Saatlik ham kayıtlar"] --> B["anonymize.py<br/>takma ad, göreli zaman"]
    B --> C["build_players.py<br/>ilk gün özellikleri, 2-3. gün etiketi"]
    C --> D["train.py<br/>referanslar + klasik modeller"]
    C --> E["deep.py<br/>FT-Transformer + dizi Transformer"]
    D --> F["5x5 oyuncu bazlı CV<br/>+ zamana göre bölme"]
    E --> F
    F --> G["results/v2"]
```

### ⏳ Zaman pencereleri

Her oyuncunun kurulum anından itibaren saat olarak:

| | |
|---|---|
| Gözlem (özellikler) | `[0, 24) saat` |
| Etiket | `[24, 72) saat`: bu aralıkta kurulum ya da oturum kaydı yoksa `churn = 1` |

### 👥 Kimler dahil

Dışa aktarımlar yaklaşık 29 kesintisiz günü kapsıyor.

| Adım | Oyuncu |
|---|---|
| Tüm oyuncular | 1486 |
| Çıkarılan: kesintisiz kapsamdan önce kurmuş | 285 |
| Çıkarılan: 72 saatlik pencere verinin sonunu aşıyor | 40 |
| **Ana deney** | **1161** (793 ayrılan, 368 kalan; churn oranı 0,683) |

Kapsam içinde hiç olay olmayan saatler var. Ham dışa aktarım klasörü kontrol edildi: bunlar eksik dosya değil, trafiğin olmadığı saatler. Duyarlılık denemesi olarak etiket penceresi böyle bir saate denk gelen oyuncular çıkarıldı (708 oyuncu kaldı).

### 🧩 Özellikler

Oyuncu başına tek satır: ilk gün oturum sayısı, yerel kurulum saati, günün dilimi, organik kurulum bayrağı, cihaz tipi, ülke, dil, bağlantı tipi, ATT durumu, takip sınırlaması bayrağı. Dışa aktarımdaki oturum sayaçları hiç kullanılmıyor; bir test, 24. saatten sonraki herhangi bir değişikliğin özellikleri etkilemediğini doğruluyor.

### ⚖️ Değerlendirme

- Oyuncu başına tek satır; 5×5 tekrarlı tabakalı çapraz doğrulama, sabit seed. 25 katmanın ortalaması ± standart sapma.
- One-hot kodlama, ölçekleme ve SMOTE yalnızca eğitim katmanlarında öğreniliyor.
- Karar eşiği, eğitim katmanı içinde iç çapraz doğrulamayla macro-F1'i en yükseğe çıkaracak şekilde seçiliyor.
- Pozitif sınıf churn. Beceri gerektirmeyen PR-AUC sınıf oranına eşit: churn için 0,683, kalan için 0,317.
- Hiperparametreler baştan sabitlendi; ayar yapılmadı.

> 🔀 **Karışık etiket kontrolü:** etiketler rastgele karıştırıldığında ROC-AUC şans düzeyine iniyor: SVM için 0,495 ± 0,035, FT-Transformer için 0,501 ± 0,032.

## 📈 Sonuçlar

### 🔁 Çapraz doğrulama (1161 oyuncu)

| Model | ROC-AUC | PR-AUC churn | PR-AUC kalan | Macro-F1 |
|---|---|---|---|---|
| Çoğunluk sınıfı | 0.500 ± 0.000 | 0.683 ± 0.002 | 0.317 ± 0.002 | 0.406 ± 0.001 |
| **LogReg, yalnızca oturum sayısı** ⭐ | 0.699 ± 0.029 | 0.798 ± 0.020 | 0.483 ± 0.035 | 0.638 ± 0.023 |
| LogReg, düz | 0.689 ± 0.030 | 0.810 ± 0.025 | 0.500 ± 0.036 | 0.638 ± 0.022 |
| LogReg, sınıf ağırlığı | 0.691 ± 0.029 | 0.811 ± 0.024 | 0.503 ± 0.037 | 0.637 ± 0.023 |
| LogReg, SMOTE | 0.687 ± 0.029 | 0.808 ± 0.023 | 0.501 ± 0.038 | 0.636 ± 0.027 |
| SVM (RBF), düz | 0.684 ± 0.028 | 0.794 ± 0.020 | 0.502 ± 0.033 | 0.632 ± 0.024 |
| SVM (RBF), sınıf ağırlığı | 0.699 ± 0.026 | 0.814 ± 0.023 | 0.510 ± 0.043 | 0.645 ± 0.027 |
| SVM (RBF), SMOTE | 0.691 ± 0.026 | 0.809 ± 0.021 | 0.498 ± 0.038 | 0.630 ± 0.028 |
| Random Forest, düz | 0.696 ± 0.027 | 0.816 ± 0.028 | 0.511 ± 0.033 | 0.648 ± 0.029 |
| Random Forest, sınıf ağırlığı | 0.694 ± 0.028 | 0.814 ± 0.029 | 0.508 ± 0.034 | 0.643 ± 0.027 |
| Random Forest, SMOTE | 0.686 ± 0.031 | 0.810 ± 0.029 | 0.498 ± 0.035 | 0.629 ± 0.029 |
| MLP (16), düz | 0.640 ± 0.031 | 0.778 ± 0.021 | 0.432 ± 0.038 | 0.607 ± 0.033 |
| MLP (16), SMOTE | 0.633 ± 0.026 | 0.775 ± 0.017 | 0.430 ± 0.032 | 0.604 ± 0.026 |
| FT-Transformer | 0.693 ± 0.036 | 0.807 ± 0.028 | 0.498 ± 0.042 | 0.625 ± 0.038 |
| Olay dizisi Transformer'ı | 0.699 ± 0.040 | 0.814 ± 0.030 | 0.517 ± 0.054 | 0.630 ± 0.051 |

- Hiçbir model ROC-AUC'de oturum sayısı referansını geçemedi. Bazıları PR-AUC'ye biraz katkı yapıyor, ama bu katmanlar arası oynama payının içinde.
- Ne SMOTE ne sınıf ağırlığı tabloyu değiştirdi.
- Grafikler İngilizce bölümde.

#### 🧪 Duyarlılık denemesi (708 oyuncu, churn oranı 0,668)

| Model | ROC-AUC | PR-AUC churn | PR-AUC kalan | Macro-F1 |
|---|---|---|---|---|
| Çoğunluk sınıfı | 0.500 ± 0.000 | 0.668 ± 0.001 | 0.332 ± 0.001 | 0.401 ± 0.000 |
| **LogReg, yalnızca oturum sayısı** ⭐ | 0.701 ± 0.041 | 0.790 ± 0.025 | 0.507 ± 0.051 | 0.636 ± 0.041 |
| SVM (RBF), sınıf ağırlığı | 0.693 ± 0.042 | 0.796 ± 0.038 | 0.536 ± 0.057 | 0.630 ± 0.038 |

### ⏱️ Zamana göre bölme

Önce kuran oyuncularla eğitim, en son kuranlarla test (925 eğitim, 236 test; testte churn oranı 0,754). Tek bölme olduğu için sapma verilmiyor.

| Model | ROC-AUC | PR-AUC churn | PR-AUC kalan | Macro-F1 |
|---|---|---|---|---|
| Çoğunluk sınıfı | 0.500 | 0.754 | 0.246 | 0.430 |
| **LogReg, yalnızca oturum sayısı** ⭐ | 0.700 | 0.844 | 0.415 | 0.653 |
| LogReg, düz | 0.649 | 0.835 | 0.363 | 0.600 |
| LogReg, sınıf ağırlığı | 0.655 | 0.839 | 0.367 | 0.585 |
| LogReg, SMOTE | 0.659 | 0.835 | 0.373 | 0.605 |
| SVM (RBF), düz | 0.690 | 0.853 | 0.422 | 0.668 |
| SVM (RBF), sınıf ağırlığı | 0.688 | 0.839 | 0.410 | 0.610 |
| SVM (RBF), SMOTE | 0.672 | 0.836 | 0.399 | 0.568 |
| Random Forest, düz | 0.638 | 0.822 | 0.366 | 0.527 |
| Random Forest, sınıf ağırlığı | 0.627 | 0.819 | 0.362 | 0.530 |
| Random Forest, SMOTE | 0.613 | 0.811 | 0.341 | 0.514 |
| MLP (16), düz | 0.631 | 0.827 | 0.367 | 0.629 |
| MLP (16), SMOTE | 0.617 | 0.804 | 0.354 | 0.603 |
| FT-Transformer | 0.662 | 0.845 | 0.379 | 0.596 |
| Olay dizisi Transformer'ı | 0.666 | 0.831 | 0.424 | 0.578 |

## 🤖 Transformer'lardan öğrendiklerim

İki küçük Transformer (2 katman, 4 attention başlığı, genişlik 32, eğitim katmanından ayrılan doğrulama setiyle erken durdurma) aynı protokolle koşuldu:

- oyuncu tablosu üzerinde bir **FT-Transformer**, ve
- ilk günün ham olayları üzerinde (olay tipi, bağlantı, kurulumdan geçen süre, olaylar arası boşluk, yerel saat) dolgu maskeli bir **olay dizisi Transformer'ı**.

İkisi de ROC-AUC ve macro-F1'de referansı geçemedi; zamana göre bölmede ikisi de ROC-AUC'de referansın altında kaldı. Muhtemel sebep, modellenecek dizinin çok kısa olması: ortanca oyuncunun ilk günde **2 olayı** var, 1161 oyuncunun 499'unun ise yalnızca bir olayı. Bu açıklama ayrıca test edilmedi.

> 🔭 Bir yan deney, **yalnızca keşif amaçlı ve churn sonucu değil** (tek zamansal bölme, tek seed): sonraki 24 saatin saatlik oturum hacmini tahmin eden küçük bir PatchTST, MAE 1,42 ve RMSE 1,85 verdi; "dünün aynı saati" yöntemi 1,64 ve 2,14.

## ⚠️ Sınırlamalar

- Tek oyun, yalnızca iOS.
- Yaklaşık 29 günlük kapsam ve 1161 oyuncu.
- Etiket yalnızca 2.–3. günlere bakıyor; uzun vadeli churn değil, D3 tutundurma için bir vekil.
- "En iyi" klasik model (sınıf ağırlıklı SVM) sonuçlar görüldükten sonra seçildi.
- İstatistiksel anlamlılık testi yok; 25 katman birbirinden bağımsız değil.
- Kapsamın ortasında trafik belirgin biçimde düşüyor.

## 🔁 Yeniden üretme

**Veri bu depoda olmadığı için deneyler olduğu gibi çalıştırılamaz.** Kod, ne yapıldığını birebir gösteriyor. Komutlar İngilizce bölümdeki "🔁 Reproducing" başlığında; anonim tablonun sütunları [`v2/data/README.md`](v2/data/README.md) dosyasında, tüm çıktılar [`results/v2/`](results/v2/) klasöründe.

## 📄 Lisans

MIT, bkz. [LICENSE](LICENSE). Lisans yalnızca kodu kapsar; orijinal veri setinin hakları sahibine aittir.
