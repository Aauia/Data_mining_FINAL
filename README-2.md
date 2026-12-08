# Home Credit Default Risk — Predicting Loan Default

**Data Mining · Final Project** · Project type: **classification** (binary, imbalanced)

**Team:** Nurtaza Ayaulym, Abduokhapova Ayaulym

**Dataset:** [Home Credit Default Risk (Kaggle)](https://www.kaggle.com/competitions/home-credit-default-risk/data): `application_train.csv` + `bureau.csv`

---

## Goal

Predict, at application time, whether a Home Credit client will have payment difficulties (`TARGET = 1`), using application-form data and aggregated credit-bureau history. The project covers the full data-mining cycle: preprocessing, EDA with statistical tests, feature engineering and selection, PCA, a baseline plus four models, tuning, evaluation, interpretation and error analysis.

## Results at a glance

| | Value |
|---|---|
| Records / features | 73,769 applications · 120 features (the full Kaggle file has 307,511 rows) |
| Default rate | 8.01 % (imbalance 11.5 : 1) |
| Final model | Logistic Regression, `C = 1.0`, `class_weight="balanced"`, 57 selected features |
| Test ROC-AUC / PR-AUC | **0.749 / 0.233** (random model: 0.50 / 0.080) |
| Max-F1 threshold (0.687) | precision 0.25 · recall 0.37 · F1 0.30 |
| Riskiest 10 % of clients | contain 33 % of all defaulters (3.3× the average rate) |

Validation ROC-AUC of all models: Gradient Boosting 0.754, **Logistic Regression 0.751**, Random Forest 0.746, Baseline (LR on `EXT_MEAN`) 0.717, Decision Tree 0.713, random baseline 0.496. Gradient Boosting leads by only 0.002 (within noise, CV std ≈ 0.006) and overfits, so the less over-fitted Logistic Regression was selected by a rule fixed before testing.

## Repository contents

| File | Description |
|---|---|
| `Home_Credit_Default_Risk_final.ipynb` | Full, reproducible notebook (Parts 1–3) |
| `README.md` | This file |
| `data/` | Put the Kaggle CSV files here (not included in the repository) |
| `outputs/` | Created by the notebook: figures, result tables, final model |

## How to run

1. **Install the dependencies** (Python 3.10+):
   ```bash
   pip install numpy pandas scipy scikit-learn matplotlib seaborn joblib kaggle lightgbm imbalanced-learn
   ```
2. **Get the data.** Do one of the following:
   - Download `application_train.csv` and `bureau.csv` from the [competition page](https://www.kaggle.com/competitions/home-credit-default-risk/data) and put them in `./data/`.
   - Or set up a Kaggle API token (`~/.kaggle/kaggle.json`), accept the competition rules on Kaggle once, and run the notebook. The loader downloads the files automatically.
   - To use another folder, set the environment variable `HC_DATA_DIR`.
3. **Run everything:** *Kernel → Restart & Run All* (in Colab: *Runtime → Restart and run all*). All randomness is seeded (`SEED = 42`), so results are reproducible. Random Forest and permutation importance are the slowest steps; lower `SAMPLE_TUNE` to speed up tuning.
4. **Outputs** are written to `./outputs/`:
   - `figures/` — all plots (missing values, outliers, EDA, PCA, tuning curves, ROC/PR curves, confusion matrices, importance, error analysis)
   - `model_comparison_validation.csv`, `ablation_results.csv`, `permutation_importance.csv`, `test_risk_deciles.csv`
   - `final_model_summary.json` and `final_model.joblib` (preprocessor + selected features + model + thresholds)
   - `part3_*.csv` — post-hoc experiment tables

## Notebook structure

| Part | Content |
|---|---|
| 1.1–1.2 | Problem definition, objectives, research questions, dataset description |
| 1.3 | Preprocessing: duplicates, anomalies (`DAYS_EMPLOYED = 365243`), missing values, outliers, encoding, scaling, transformations, aggregation, sampling |
| 1.4 | EDA: summary statistics, distributions, correlations, 10+ plots, 8 conclusions, t-test / Mann–Whitney / ANOVA / χ² |
| 1.5 | Bureau aggregation, 60/20/20 split, 12 engineered features, 3-stage feature selection (248 → 57 columns), PCA |
| 2.1–2.5 | Baselines, 4 models (LR, Decision Tree, Random Forest, Gradient Boosting), tuning, comparison, overfitting check, ablation |
| 2.6–2.10 | Final model selection, single test evaluation, interpretation, error analysis, answers to RQs, limitations, future work |
| 3 | Post-hoc analysis (does not change the final model): threshold trade-off, class-imbalance strategies, LightGBM |

## Methodology notes

- **No leakage.** Imputation, scaling, encoding, outlier caps and feature selection are fitted on the training split only. The rule that drops columns with more than 60 % missing values is checked on the training split and gives the same list.
- **Validation vs test.** Hyper-parameters, the final model and the decision threshold are chosen on the validation set. The test set is used once for the final model (section 2.7). Part 3 only reports test results for choices made on validation.
- **Imbalance.** All models use `class_weight="balanced"`. Part 3 compares this with no weighting, √-weighting, undersampling and SMOTE; balanced weighting is best on validation and SMOTE is worst.

## Research questions — short answers

1. **RQ1 – main drivers:** external scores, loan structure (credit amount vs annuity), age, education, employment group, gender. Credit-to-income alone is weak.
2. **RQ2 – engineered features:** small gain (−0.004 validation AUC without them); 10 of 12 survive selection.
3. **RQ3 – baseline vs models:** +0.03–0.04 AUC over the one-feature rule; ensembles are not meaningfully better than Logistic Regression.
4. **RQ4 – bureau history:** no measurable gain in this data (only 30 % of clients have a bureau record).

## Limitations

The loaded file has 73,769 of 307,511 rows, and behavioural tables (previous applications, instalments, card balances) are not used. The 5 : 1 cost ratio is an assumption, there is no time-based validation, scores are not calibrated probabilities, and no fairness audit was run. See section 2.10 of the notebook and the project report.

## Team contributions

| Member | Contribution |
|---|---|
| Nurtaza Ayaulym | Problem definition, data loading, preprocessing, EDA and statistical tests, feature engineering |
| Abduokhapova Ayaulym | Feature selection and PCA, baselines and models, tuning, evaluation, interpretation, error analysis, post-hoc experiments |
| Both | Research questions, final model choice, report and presentation |
