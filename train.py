#!/usr/bin/env python3
"""
Kaggle Playground Series S6E11 — Predicting Credit Card Fraud
Tabular binary classification, metric ROC AUC.
Train: 699,960 rows x 26 cols, fraud rate ~1.67% (synthetic, anonymised columns).
Test: 299,984 rows. Submission: id,is_fraud (probability).

Approach: LightGBM, 5-fold Stratified CV, early stopping on validation AUC,
scale_pos_weight for the class imbalance, test predictions averaged over folds.

Usage:
    python train.py [--data DIR] [--out DIR] [--folds N] [--seed N]
Defaults: --data ./data  --out ./output  --folds 5  --seed 42

Outputs (in --out):
    submission.csv        id,is_fraud  (ready to upload to Kaggle)
    oof.csv               id,is_fraud,oof_pred
    cv_summary.json       per-fold + mean OOF ROC AUC, params, row counts
    feature_importance.csv  gain-based importance (mean over folds)
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

import lightgbm as lgb

TARGET = "is_fraud"
ID_COL = "id"

LGB_PARAMS = {
    "objective": "binary",
    "metric": "auc",
    "boosting_type": "gbdt",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_data_in_leaf": 100,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l1": 0.0,
    "lambda_l2": 5.0,
    "verbosity": -1,
    "n_jobs": -1,
    "seed": 42,
}


def load_data(data_dir):
    train_path = os.path.join(data_dir, "train.csv")
    test_path = os.path.join(data_dir, "test.csv")
    if not os.path.exists(train_path):
        sys.exit(f"train.csv not found in {data_dir}. Download the data from "
                 "https://www.kaggle.com/competitions/playground-series-s6e11/data "
                 "and place train.csv / test.csv in the data directory.")
    if not os.path.exists(test_path):
        sys.exit(f"test.csv not found in {data_dir}.")
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    print(f"train {train.shape} | test {test.shape}")
    print(f"fraud rate in train: {train[TARGET].mean():.4f} "
          f"({int(train[TARGET].sum())} positives / {len(train)} rows)")
    return train, test


def prepare(train, test):
    """Feature columns = everything except id and target.
    Object/category columns are cast to pandas 'category' for LightGBM."""
    features = [c for c in train.columns if c not in (ID_COL, TARGET)]
    for col in features:
        # pandas 3.x reads text columns as `str` dtype (not `object`),
        # which LightGBM rejects — cast any string-like column to category.
        if (train[col].dtype == object
                or str(train[col].dtype) == "category"
                or pd.api.types.is_string_dtype(train[col].dtype)):
            train[col] = train[col].astype("category")
            if col in test.columns:
                test[col] = test[col].astype("category")
    return features


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="output")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    train, test = load_data(args.data)
    features = prepare(train, test)
    print(f"{len(features)} features: {features}")

    X = train[features]
    y = train[TARGET].values
    X_test = test[features]

    # Class imbalance: ~1.67% fraud -> weight positives so the model
    # does not collapse to predicting everything as non-fraud.
    neg, pos = int((y == 0).sum()), int((y == 1).sum())
    spw = neg / max(pos, 1)
    print(f"scale_pos_weight = {spw:.2f} (neg={neg}, pos={pos})")

    params = dict(LGB_PARAMS)
    params["seed"] = args.seed
    params["scale_pos_weight"] = spw

    oof = np.zeros(len(train))
    test_pred = np.zeros(len(test))
    importances = np.zeros(len(features))
    fold_aucs = []

    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y)):
        X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
        y_tr, y_va = y[tr_idx], y[va_idx]
        dtrain = lgb.Dataset(X_tr, label=y_tr)
        dval = lgb.Dataset(X_va, label=y_va)
        model = lgb.train(
            params, dtrain, num_boost_round=2000,
            valid_sets=[dval],
            callbacks=[lgb.early_stopping(100, verbose=False)],
        )
        va_pred = model.predict(X_va, num_iteration=model.best_iteration)
        auc = roc_auc_score(y_va, va_pred)
        fold_aucs.append(auc)
        oof[va_idx] = va_pred
        test_pred += model.predict(X_test, num_iteration=model.best_iteration) / args.folds
        importances += model.feature_importance(importance_type="gain") / args.folds
        print(f"fold {fold + 1}/{args.folds}: val AUC = {auc:.5f} "
              f"(best_iter={model.best_iteration})")

    oof_auc = roc_auc_score(y, oof)
    print(f"\nOOF ROC AUC = {oof_auc:.5f}  (mean fold AUC = {np.mean(fold_aucs):.5f} "
          f"+/- {np.std(fold_aucs):.5f})")
    print(f"elapsed {time.time() - t0:.0f}s")

    # Submission: id + fraud probability, same row order as test.csv.
    submission = pd.DataFrame({ID_COL: test[ID_COL], TARGET: test_pred})
    sub_path = os.path.join(args.out, "submission.csv")
    submission.to_csv(sub_path, index=False)
    print(f"wrote {sub_path} ({len(submission)} rows)")

    oof_df = pd.DataFrame({ID_COL: train[ID_COL], TARGET: y, "oof_pred": oof})
    oof_df.to_csv(os.path.join(args.out, "oof.csv"), index=False)

    imp = (pd.DataFrame({"feature": features, "gain": importances})
           .sort_values("gain", ascending=False))
    imp.to_csv(os.path.join(args.out, "feature_importance.csv"), index=False)
    print("top 10 features by gain:")
    print(imp.head(10).to_string(index=False))

    summary = {
        "competition": "playground-series-s6e11",
        "metric": "roc_auc",
        "model": "LightGBM",
        "folds": args.folds,
        "seed": args.seed,
        "scale_pos_weight": spw,
        "train_rows": len(train),
        "test_rows": len(test),
        "fraud_rate": float(train[TARGET].mean()),
        "fold_aucs": [float(a) for a in fold_aucs],
        "oof_auc": float(oof_auc),
        "params": {k: v for k, v in params.items() if k != "seed"},
    }
    with open(os.path.join(args.out, "cv_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("wrote cv_summary.json")


if __name__ == "__main__":
    main()
