# Kaggle Playground S6E11 — Predicting Credit Card Fraud

Tabular binary classification: predict the probability that a credit card
transaction is fraudulent. Metric is **ROC AUC**.

- Competition: https://www.kaggle.com/competitions/playground-series-s6e11
- Train: 699,960 rows × 26 columns, fraud rate ~1.67% (synthetic data, anonymised columns)
- Test: 299,984 rows
- Submission: `id,is_fraud` (fraud probability per test id)
- Prize: Kaggle merchandise for the top 3 (no cash prize)

## Approach

LightGBM gradient-boosted trees, 5-fold stratified cross-validation,
early stopping on validation AUC, test predictions averaged over folds.

Class imbalance (~1.67% fraud) is handled with
`scale_pos_weight = negatives / positives` (≈ 59), so the model does not
collapse to predicting everything as non-fraud.

## Results

| Model | OOF ROC AUC | Public LB |
|---|---|---|
| LightGBM 5-fold (baseline) | 0.94398 | 0.94442 |

## Files

- `train.py` — the full training pipeline (CV, LightGBM, submission writer)
- `requirements.txt` — Python dependencies
- `data/` — **not in the repo** (download from the competition page)
- `output/` — **not in the repo** (generated: `submission.csv`, `oof.csv`, `cv_summary.json`, `feature_importance.csv`)

## Reproduce

```bash
# 1. Join the competition and download train.csv / test.csv into data/
#    https://www.kaggle.com/competitions/playground-series-s6e11/data
# 2. Install dependencies
python -m venv .venv && .venv/bin/pip install -r requirements.txt
# 3. Train (5-fold CV) and write output/submission.csv
.venv/bin/python train.py --data data --out output --folds 5
# 4. Upload output/submission.csv to the competition
```

## Notes

- The visible test set is synthetic; the score is computed on the hidden
  test labels by Kaggle.
- No identity/face verification is required for this competition — a
  registered Kaggle account is enough.
