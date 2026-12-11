# Who buys the concert ticket? Presale purchase prediction

Kaggle challenge of the Machine Learning course (MSc DSBA, ESSEC x CentraleSupélec), November 2026.
Team "ColdPlay" (Gabriel B. and Corentin Palasi): **3rd of 15 teams, private leaderboard F1 0.856**.

**This branch (`corentin-logistic-regression`) contains my part of the project: the code in this branch was written by me,
Corentin Palasi.** It has not been merged into `main`, which holds the team's first commit.

## Problem
Every user gets 5 concert offers during a 7-day presale. For each (user, concert) pair, predict whether the user buys
at least one ticket. Inputs: a CSV of 30,000 training offers (profile, price, venue, page visits, travel searches)
and a nested JSON of 551,901 music-app listening events. Metric: F1.

## Approach
1. **Flatten the JSON** (accounts, sessions, tracks) into one row per track played.
2. **Feature engineering** (81 model features), the same functions applied to train and test:
   listening affinity per user and concert artist, recency-weighted scores, rank of the artist among the user's 5 offers,
   genre match, price versus usual spend, home to venue distance, travel search matching the concert city and date.
   Missing histories are kept as information, not filled with 0.
3. **Validation**: 5-fold `StratifiedGroupKFold` grouped by user, because test users never appear in train.
4. **Models**: logistic regression, random forest and LightGBM, each with and without the listening features,
   then the F1-maximising threshold on out-of-fold predictions.

## Results (5-fold CV, grouped by user)

| Model | Features | ROC-AUC | F1 |
|---|---|---|---|
| Logistic regression | CSV only | 0.730 | 0.577 |
| Random forest | CSV only | 0.734 | 0.579 |
| LightGBM | CSV only | 0.744 | 0.586 |
| Logistic regression | CSV + listening | 0.945 | 0.816 |
| Random forest | CSV + listening | 0.946 | 0.822 |
| **LightGBM** | **CSV + listening** | **0.959** | **0.842** |

What drives purchases:
- Artist affinity dominates: users buy 73% of the time for their favourite of the 5 artists, 7% for their 5th.
- Users with no listening history buy about 50% of the time versus 31% for active accounts, so blanks must not become zeros.
- A travel search helps only when both the city and the date match the concert (73% purchase rate).

## Repository
```
run_all_functions.ipynb   the whole analysis, step by step
First_Model_test_logistic_regression.ipynb   first baseline (logistic regression)
src/                      one module per step: data_loading, music_features, recency_features,
                          csv_features, behaviour_features, preprocessing, models, evaluation, eda, pipeline
```
The competition data (`train.csv`, `test.csv`, `music_app.json`) is not included. Put it at the root to re-run.

## Stack
Python, pandas, numpy, scikit-learn, LightGBM, matplotlib.
