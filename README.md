# Multimodal CTR Prediction

**A multimodal recommendation project on MicroLens-1M x2, covering item-embedding learning, CTR modeling, and temporal interaction modeling.**

This repository presents the experiments developed for the **Multimodal CTR Prediction** benchmark associated with the WWW 2025 EReL@MIR workshop. It documents the progression from the provided DIN baseline to learned multimodal item embeddings, a custom CTR model, two successive upgrades, and the final prediction file.

> **Best project result: validation AUC = 0.876344 (0.8763).** This is the result measured on the validation split by the saved notebooks for the final Upgrade 2 configuration (B2). It is a result of the experiments in this repository, **not an official CodaBench hidden-test score or leaderboard placement**. The supplied project archive includes the final test predictions but does not include an official CodaBench evaluation receipt for them.

---

## Contents

- [Project overview](#1-project-overview)
- [Benchmark tasks](#2-benchmark-tasks)
- [Dataset and evaluation](#3-dataset-and-evaluation)
- [Experimental progression](#4-experimental-progression)
- [Initial experiments](#5-initial-experiments)
- [Upgrade 1](#6-upgrade-1-v2-embeddings-and-enriched-ctr-model)
- [Upgrade 2 — final solution](#7-upgrade-2--clean-embeddings-and-time-aware-ctr-model)
- [Final test predictions](#8-final-test-predictions)
- [Repository structure](#9-repository-structure)
- [Environment and reproduction](#10-environment-and-reproduction)
- [Limitations and reproducibility notes](#11-limitations-and-reproducibility-notes)
- [References](#12-references)

## Graphical abstract

The diagram summarizes the project's end-to-end workflow: MicroLens data and user histories, multimodal item-embedding learning, candidate-aware and time-aware CTR prediction, and the final Upgrade 2 result.

![Graphical abstract — Multimodal CTR Prediction](assets/graphical_abstract.png)

## Project presentation

Watch this short presentation for an overview of the project, including the overall approach, modeling choices, and evaluation results.

[▶ Watch the project presentation](https://drive.google.com/file/d/1TXOa3R04UNIXgwlmkiehff4s5atsPqsJ/view?usp=sharing)

## 1. Project overview

The goal is to estimate the click-through probability (**pCTR**) of candidate items shown to a user. The project explores two complementary ways to improve recommendation quality:

1. **Improve item representations** by learning 128-dimensional embeddings from multimodal item content and user interaction histories.
2. **Improve CTR prediction** with a neural model that combines candidate-item information with the user's history, including order and temporal-gap signals.

The final approach follows a cascaded design. The item-embedding encoder is trained separately and exports 128-D item vectors. A separate CTR model then consumes those vectors and predicts one click probability for each candidate row. The two models are not jointly trained end-to-end.

## 2. Benchmark tasks

The benchmark describes three participation settings:

- **Task 1 — Multimodal Item Embedding:** learn 128-D item representations from multimodal content and user historical interactions. The learned vectors replace the supplied item embeddings and are evaluated with the fixed downstream CTR model.
- **Task 2 — Multimodal CTR Prediction:** keep the provided item embeddings and develop a custom neural CTR model using the supplied click data.
- **Task 1 & 2 — Cascaded optimization:** improve both parts using two separate models: an item-embedding model followed by a CTR prediction model.

The project explored all three settings. The strongest result came from the cascaded Task 1 & 2 path, after the two upgrades described below.

## 3. Dataset and evaluation

### 3.1 Dataset

The experiments use **MicroLens-1M x2**. The supplied data includes candidate impressions, user histories, item metadata, and multimodal item features.

| File | Role in the experiments |
|---|---|
| `train.parquet` | Training candidate rows, click labels, timestamps, and user histories |
| `valid.parquet` | Labeled validation candidate rows |
| `test_unlabeled.parquet` | Test candidate rows for which pCTR predictions are generated |
| `item_info.parquet` | Item IDs, tag slots, and the supplied 128-D item embeddings |
| `item_raw_feature.parquet` | Item titles and tags, BERT text vectors (768-D), and CLIP-RN50 image vectors (1,024-D) |

The item catalogue contains **91,718 rows**, including the padding item at index `0`. The supplied item embeddings are 128-dimensional. The padding row is kept as a zero vector when custom embeddings are exported.

### 3.2 Split statistics recorded in the notebooks

| Split | Candidate rows | Impressions | Users | Click rate |
|---|---:|---:|---:|---:|
| Train | 6,155,540 | 1,231,108 | 900,000 | 20.0% |
| Validation | 340,220 | 68,044 | 50,000 | 20.0% |
| Test | 343,025 | 68,605 | 50,000 | Labels hidden |

Each labeled impression contains five candidate rows and exactly one positive click. Therefore, five candidate rows correspond to one impression. The validation and test users are unseen during training: the split is **user-disjoint**, not chronological. Histories contain timestamped interactions, ordered from oldest to most recent and left-padded to a maximum length of 50. The average number of non-padding history items is approximately 11.2; the median is 8.

### 3.3 Metrics

- **ROC AUC:** the primary benchmark metric, calculated over the labeled validation candidate rows.
- **LogLoss:** a complementary measure of probability quality.
- **Top-1 per impression:** the percentage of five-candidate impressions for which the positive item receives the highest predicted score. This is an additional project diagnostic; it is not the primary benchmark metric.

The notebooks estimate the validation AUC standard error at approximately **0.0012**. Most configurations use one random seed, so small differences should be interpreted cautiously.

## 4. Experimental progression

The following values are **validation AUCs reported by the project's notebooks**. They are not CodaBench leaderboard scores.

| Milestone | Configuration | Validation AUC |
|---|---|---:|
| Baseline | DIN with organizer-provided embeddings | **0.760208** |
| Task 1 | Learned v1 multimodal embeddings + DIN | **0.784177** |
| Task 2 | Custom CTR model + provided embeddings | **0.760192** |
| First Task 1 & 2 | Learned v1 embeddings + custom CTR model | **0.792958** |
| Upgrade 1 | v2 hybrid embeddings + enriched CTR model | **0.810466** |
| **Upgrade 2 — final** | **Clean hybrid embeddings + temporal features + candidate-conditioned Transformer + EMA** | **0.876344** |

The final Upgrade 2 configuration improves validation AUC by approximately **+0.1161** over the reproduced DIN baseline and **+0.0659** over Upgrade 1.

### Validation AUC comparison

This figure compares the validation results across the main project milestones.

![Validation AUC comparison across project milestones](assets/validation_auc_comparison.png)

## 5. Initial experiments

### 5.1 Data inspection and baseline analysis

The first notebooks inspect the Parquet schemas and verify how the benchmark examples are organized. The checks include:

- five candidates and one positive click for every labeled impression;
- candidate items are not present in their own input histories in the checked records;
- history timestamps do not exceed the corresponding impression timestamp in the checked records;
- train, validation, and test users are separated by the supplied user-disjoint split;
- the order and length of the histories are inspected before sequence modeling.

The supplied item embeddings and item click statistics are also explored to establish initial reference points.

### 5.2 Official DIN baseline

The first model reproduces the provided **Deep Interest Network (DIN)** baseline using **FuxiCTR** and the organizer-provided 128-D item embeddings.

| Metric | Baseline result |
|---|---:|
| Validation AUC | **0.760208** |
| Validation LogLoss | 0.4279 |
| Best epoch | 3 |

This provides the reference against which the later embedding and CTR-model experiments are compared.

### 5.3 Task 1 — first learned multimodal embeddings (v1)

The first embedding encoder learns 128-D item vectors from:

- BERT text embeddings (768 dimensions);
- CLIP-RN50 image embeddings (1,024 dimensions);
- user interaction histories from the training split.

Separate text and image branches are projected and fused into normalized 128-D item representations. The encoder is trained with a next-item objective: a representation of the preceding history is used to identify the next item from the catalogue. The encoder is not trained on validation or test labels.

A history-to-candidate cosine-similarity proxy is used for a quick embedding-space comparison. On this proxy, the v1 vectors reach **0.6101 AUC** and **33.36% Top-1**, compared with **0.5477 AUC** and **25.15% Top-1** for the supplied embeddings. This proxy is a diagnostic and should not be confused with the downstream CTR validation AUC.

The learned vectors are then evaluated with the same DIN setup used for the baseline:

- **Validation AUC:** 0.784177
- **Validation LogLoss:** 0.413063
- **Gain over baseline:** +0.023969 AUC

### 5.4 Task 2 — custom CTR model with supplied embeddings

Task 2 keeps the organizer-provided item embeddings and replaces the DIN implementation with a custom PyTorch CTR model. The item representation combines a learned item-ID embedding, a projection of the supplied content vector, tag embeddings, and learned representations of likes/views levels.

A candidate-aware attention module compares each candidate with the items in the user's history and creates a candidate-specific interest representation. The prediction head combines the candidate representation, history-interest representation, their interaction, history summaries, and optional content-similarity statistics.

Several variants are tested, including listwise ranking loss and explicit content similarities. These experiments do **not** improve on the reproduced DIN baseline: the best Task 2 result remains approximately **0.7602 validation AUC**. Removing the binary classification loss worsens both AUC and probability calibration. This negative result motivates the later emphasis on improving the item embeddings.

### 5.5 First combined Task 1 & 2 model

The first combined model uses the v1 learned item embeddings with the custom CTR architecture. The best variant adds content-similarity signals between each candidate and the user's history.

- **Validation AUC:** 0.792958
- **Validation LogLoss:** approximately 0.4076
- **Top-1 per impression:** approximately 53.13%

This shows that the custom CTR model becomes more effective when paired with improved item representations.

## 6. Upgrade 1: v2 embeddings and enriched CTR model

Upgrade 1 improves both the item-embedding encoder and the downstream CTR predictor.

### 6.1 v2 item embeddings

The v2 encoder keeps separate BERT and CLIP branches and adds item tags. A two-layer causal Transformer with four attention heads models the ordered interaction history. Compared with the first encoder, the training procedure predicts next items at multiple history positions instead of sampling only one target per history.

Two item-vector variants are evaluated:

- **Content-only:** built from multimodal content and sequence context.
- **Hybrid:** combines content-derived information with a trainable 128-D item-ID component.

The hybrid vectors perform better in the downstream CTR evaluation.

### 6.2 Enriched CTR model

The CTR model extends the earlier candidate-aware attention architecture with:

- a history-position embedding measured relative to the most recent interaction;
- candidate similarities to the most recent history item and to the three most recent items;
- a reduced learning rate for the item-ID embedding (`lr_id × 0.3`) to reduce overfitting.

The best configuration is **C. enriched model, item-ID learning-rate factor × 0.3**:

| Metric | Upgrade 1 result |
|---|---:|
| Validation AUC | **0.810466** |
| Validation LogLoss | 0.393343 |
| Top-1 per impression | 56.38% |
| Best epoch | 4 |

This is the result referred to as **Upgrade 1** in this repository.

## 7. Upgrade 2 — clean embeddings and time-aware CTR model

Upgrade 2 is the final and strongest version. It first rebuilds the item embeddings using a stricter history-selection procedure, then trains a time-aware CTR model on those embeddings.

### 7.1 Clean-history embedding training

The embedding experiments identified a possible training-time leakage path: when a user has multiple training impressions, a later history can contain the item clicked in an earlier impression of that same user.

The notebook measures this pattern on 30,000 multi-impression training users:

- clicked candidates found in a later history: **41,653 / 41,653 (100%)**;
- non-clicked candidates found in a later history: **0 / 166,612 (0%)**.

To guard against this issue when training the item encoder, the clean-embedding experiment uses only the history from each user's **first training impression**. This produces **900,000 clean histories**. The clean content-only and clean hybrid encoders are trained separately; the clean hybrid embeddings are selected for the final CTR model.

### 7.2 Time-aware CTR architecture

The final CTR model retains candidate-aware DIN-style attention and adds three main components:

1. **Temporal-gap features:** for each history interaction, the log-transformed elapsed time in hours between that interaction and the current candidate impression. The prediction head also receives the time since the most recent interaction and the average history delay.
2. **Candidate-conditioned Transformer:** the candidate item is appended to the history sequence and processed by a two-layer Transformer with four attention heads. The candidate-token output is passed to the prediction head.
3. **EMA weight smoothing:** an exponential moving average of model weights is maintained with decay **0.999**. At evaluation time, the raw and EMA-smoothed weights are compared and the better validation checkpoint is retained.

The CTR predictor is a single neural model trained with binary cross-entropy and AdamW. It is not an ensemble.

### 7.3 Upgrade 2 controlled experiments

| Experiment | Configuration | Validation AUC | LogLoss | Top-1 | Selected weights |
|---|---|---:|---:|---:|---|
| A1 | Previous v2 hybrid embeddings | 0.810465 | 0.393343 | 56.39% | Raw |
| A2 | Clean content-only embeddings | 0.805682 | 0.397204 | 55.31% | Raw |
| A3 | Clean hybrid embeddings | 0.814860 | 0.389813 | 57.06% | Raw |
| B1 | Clean hybrid + time gaps + EMA | 0.874306 | 0.336849 | 66.49% | Raw |
| **B2** | **Clean hybrid + time gaps + Transformer + EMA** | **0.876344** | **0.334103** | **66.84%** | **EMA** |

B2 is the best configuration. It was selected at **epoch 8** using the EMA-smoothed weights. The addition of temporal-gap signals accounts for most of the increase, while the candidate-conditioned Transformer provides a further improvement over B1.

### Upgrade 2 experiment figure

The figure below shows the controlled A1–B2 comparisons from the Upgrade 2 notebook.

![Upgrade 2 controlled experiments and final model](assets/upgrade2_ablation.png)

## 8. Final test predictions

The selected Upgrade 2 B2 model generates predictions for all **343,025** test candidate rows. The final prediction file follows the benchmark submission schema:

```text
ID,Task1&2
```

The notebook checks that the output:

- contains the expected `ID` and `Task1&2` columns;
- contains exactly 343,025 rows;
- preserves test-row order, with IDs from `0` to `343,024`;
- contains no missing values;
- contains probabilities within the interval `[0, 1]`.

The supplied final files are:

```text
Upgrade/submission/prediction_upgrade.zip
Upgrade/submission/prediction.csv
```

The archive contains the prediction CSV and its ZIP file. 

## 9. Repository structure

The following tree reflects the structure in the supplied project archive. The directory spelling `mmCTR_Upgrade_Noteooks` is preserved as it appears in that archive.

```text
Multimodal-CTR-Prediction/
├── README.md
├── .gitignore
├── GITHUB_UPLOAD_CHECKLIST.md
│
├── assets/
│   ├── graphical_abstract.png
│   ├── validation_auc_comparison.png
│   └── upgrade2_ablation.png
│
├── Notebooks/
│   ├── Multimodal_CTR_Prediction_01_setup_and_data.ipynb
│   ├── Multimodal_CTR_Prediction_02_eda_baseline_reading.ipynb
│   ├── Multimodal_CTR_Prediction_03_baseline_DIN.ipynb
│   ├── Multimodal_CTR_Prediction_04_task1_embeddings.ipynb
│   ├── Multimodal_CTR_Prediction_05_task1_evaluation_DIN.ipynb
│   ├── Multimodal_CTR_Prediction_06_task2_modele_CTR.ipynb
│   ├── Multimodal_CTR_Prediction_06b_task2_regularisation.ipynb
│   └── Multimodal_CTR_Prediction_07_task12_combinaison.ipynb
│
├── mmCTR_Upgrade_Noteooks/
│   ├── upgrade 1/
│   │   ├── mmCTR_Prediction_Upgrade1_embeddings_v2.ipynb
│   │   └── mmCTR_Prediction_Upgrade1_task12_v2.ipynb
│   └── Upgrade 2/
│       ├── mmCTR_Prediction_Upgrade2_embeddings_propres.ipynb
│       └── mmCTR_Prediction_Upgrade2_modele_final.ipynb
│
├── embeddings/
│   ├── task1_texte_image.npy
│   ├── task1_v2_contenu.npy
│   └── task1_v2_hybride.npy
│
├── results/
│   ├── baseline/
│   ├── figures/
│   ├── task1/
│   ├── task2/
│   └── task12/
│
└── Upgrade/
    ├── embeddings/
    ├── results/
    └── submission/
```

The project also includes the generated Upgrade embedding files under `Upgrade/embeddings/` and the selected experiment summaries/figures under the `results/` folders.

## 10. Environment and reproduction

### 10.1 Environment recorded by the notebooks

The setup notebook records the following execution environment:

- Google Colab;
- NVIDIA Tesla T4 GPU (approximately 15 GB GPU memory);
- Python 3.13.16;
- PyTorch 2.14.1+cu130;
- FuxiCTR 2.3.10 for the official DIN baseline and Task 1 downstream DIN evaluation;
- approximately 12 GB of host RAM.

The custom embedding encoders and CTR predictors are implemented in PyTorch. FuxiCTR is used for the DIN baseline experiments.

### 10.2 Dataset setup

The original Parquet dataset is not included in this GitHub project. Download the **MicroLens-1M x2** data from the [MicroLens MM-CTR dataset page](https://recsys.westlake.edu.cn/MicroLens_1M_MMCTR/) and make the following files available to the notebooks:

```text
data/
└── MicroLens_1M_x2/
    ├── train.parquet
    ├── valid.parquet
    ├── test_unlabeled.parquet
    ├── item_info.parquet
    └── item_raw_feature.parquet
```

### 10.3 Project path and helper module

The notebooks were authored for Google Colab and mount Google Drive. Their saved project path is:

```python
PROJECT_DIR = "/content/drive/MyDrive/mmctr"
```

Update `PROJECT_DIR` and the data-search paths if your Drive folder uses a different location.

**Important:** The helper module is included in this repository at
`src/mmctr_utils.py`. The notebooks import it as
`mmctr_utils`. Make sure that the `src/` directory is
available on Python's module search path when running
the notebooks.


### 10.4 Notebook execution order

1. `Notebooks/01` — environment setup and data inspection.
2. `Notebooks/02` — exploratory data analysis and baseline review.
3. `Notebooks/03` — reproduce the DIN baseline.
4. `Notebooks/04` and `Notebooks/05` — learn and evaluate the first multimodal item embeddings (Task 1).
5. `Notebooks/06` and `Notebooks/06b` — custom CTR model and regularization experiments (Task 2).
6. `Notebooks/07` — first combined Task 1 & 2 model.
7. `mmCTR_Upgrade_Noteooks/upgrade 1/` — v2 embedding encoder and enriched CTR model.
8. `mmCTR_Upgrade_Noteooks/Upgrade 2/` — clean embedding training and final time-aware CTR model.

The uploaded snapshot contains **12 notebooks**. All **101 code cells** have saved execution counts, and no notebook cell stores an error output in the supplied snapshot. This confirms that the archive contains executed notebook outputs; it does not mean the notebooks were re-run from a fresh environment during preparation of this README.

## 11. Limitations and reproducibility notes

- **Validation, not leaderboard:** 0.876344 is the best validation AUC found in the saved experiments. No official hidden-test score or CodaBench leaderboard result is claimed for this project.
- **Single-seed experiments:** most configurations use one random seed. The notebooks estimate an AUC standard error of about 0.0012, so very small differences should not be over-interpreted.
- **Repeated validation-based selection:** the validation set is evaluated repeatedly across model and feature experiments. The best validation result is therefore a model-selection result, not an untouched final test estimate.
- **External dataset:** the original MicroLens Parquet data is not redistributed with this repository.
- **External feature dependency:** the learned representations depend on the supplied BERT text and CLIP-RN50 image features used during feature extraction.

## 12. References

- **Official challenge description:** [WWW 2025 EReL@MIR — Multimodal CTR Prediction Challenge](https://erel-mir.github.io/challenge/mmctr-track2/)
- **CodaBench competition portal:** [Competition 5372](https://www.codabench.org/competitions/5372/)
- **Dataset:** [MicroLens-1M MM-CTR](https://recsys.westlake.edu.cn/MicroLens_1M_MMCTR/)
- **Baseline framework:** [FuxiCTR](https://github.com/reczoo/FuxiCTR)

---

*This repository records the project implementation, experiments, validation results, and final test prediction artifact. The reported AUC values are results from the project's own notebook experiments.*
