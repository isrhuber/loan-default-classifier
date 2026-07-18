# Loan Default Risk — End-to-End ML Pipeline

Credit-risk classification on LendingClub's public loan book (2.26M loans,
2007–2018, $34B originated): leakage-safe feature engineering, out-of-time
validation, and a decision-threshold analysis framed in expected dollars.

**Author:** Ian S. Huber · [Portfolio](https://isrhuber.github.io/portfolio/)

![Threshold analysis](assets/threshold.png)

## Results

| Metric | Value |
|---|---|
| Modeling table | 673,369 completed-term loans · 14.8% default rate |
| Validation | out-of-time: train 2007–2014, test 2015 vintage |
| Baseline logistic regression (numpy IRLS) | **0.685 test AUC** (0.683 train — no overfit) |
| Calibration drift | predicted 13.0% vs actual 14.9% on 2015 |
| Loan economics (realized) | Fully Paid **+14.2%** · Charged Off **−37.5%** of principal |
| Best policy | approve PD < 0.22 → 88% approval → **$250.4M vs $243.7M** approve-all |

## The two traps this pipeline handles explicitly

1. **Leakage** — most of the 145 columns are observed *after* origination
   (payments, recoveries, last-payment dates). Features are an **allowlist**
   of origination-time fields only: application + credit-bureau pull.
2. **Censoring** — loans issued near the dataset's end haven't had time to
   default; completed ones from recent vintages skew toward early defaults.
   Only vintages whose full term elapsed are kept (36-mo ≤ 2015, 60-mo ≤ 2013).

![EDA](assets/eda.png)

## Data

`accepted` loans file from the LendingClub dataset on Kaggle (search
"lending club"). Save as `../lending_project_data/loan.csv` or adjust the
path in `src/01_prep.py`. Not committed (~1.2GB).

## Structure

    src/01_prep.py       labelable loans, leakage-safe features, censoring fix
    src/02_explore.py    EDA: default rates by grade/DTI/purpose/vintage
    src/03_baseline.py   numpy logistic regression (IRLS), out-of-time AUC
    src/04_models.py     sklearn gradient boosting comparison
    src/05_threshold.py  expected-loss vs approval-rate policy analysis
    assets/              curated figures embedded above
    data/, output/       not committed — rebuilt by the pipeline

## Setup

    pip install -r requirements.txt
    python src/01_prep.py && python src/02_explore.py && python src/03_baseline.py
    python src/04_models.py && python src/05_threshold.py test_predictions_gbm.csv
