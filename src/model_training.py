"""
Phase 3 & 4: Model Training & Evaluation
UFC Fight Outcome Predictor -- Chimaev vs Strickland
"""

import numpy as np
import pandas as pd
import pickle
import os

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    precision_score, recall_score, confusion_matrix
)
import xgboost as xgb

from feature_engineering import build_feature_matrix


def time_based_split(df: pd.DataFrame, X: np.ndarray, y: np.ndarray,
                     split_date: str = "2024-01-01"):
    """
    Split data by time: train on fights before split_date, test on after.
    Prevents future data leaking into past predictions.
    """
    split_dt = pd.to_datetime(split_date)
    train_mask = df["date"] < split_dt
    test_mask = df["date"] >= split_dt

    X_train, X_test = X[train_mask], X[test_mask]
    y_train, y_test = y[train_mask], y[test_mask]

    print(f"\nTime-based split at {split_date}")
    print(f"   Train: {X_train.shape[0]} fights (before {split_date})")
    print(f"   Test:  {X_test.shape[0]} fights ({split_date} onwards)")
    print(f"   Train target: {y_train.mean():.1%} red wins")
    print(f"   Test target:  {y_test.mean():.1%} red wins")

    return X_train, X_test, y_train, y_test, train_mask, test_mask


def build_models(X_train: np.ndarray, y_train: np.ndarray):
    """
    Build and return a dict of fitted models.
    Only Random Forest + XGBoost (no scaling needed).
    """
    print(f"\n{'=' * 60}")
    print("PHASE 3: MODEL TRAINING")
    print(f"{'=' * 60}")

    pos_weight = (1 - y_train.mean()) / y_train.mean()
    models = {}

    # 1. Random Forest
    print("\n[1/2] Training Random Forest...")
    rf = RandomForestClassifier(
        n_estimators=500,
        max_depth=12,
        min_samples_split=10,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)
    models["Random Forest"] = {"model": rf}
    print("   Done")

    # 2. XGBoost
    print("[2/2] Training XGBoost...")
    xgb_model = xgb.XGBClassifier(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        scale_pos_weight=pos_weight,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
        verbosity=0
    )
    xgb_model.fit(X_train, y_train)
    models["XGBoost"] = {"model": xgb_model}
    print("   Done")

    return models


def evaluate_models(models: dict, X_train, X_test, y_train, y_test,
                    feature_cols: list, output_path: str = "outputs"):
    """
    Evaluate all models and print comparison table.
    """
    print(f"\n{'=' * 60}")
    print("PHASE 4: MODEL EVALUATION")
    print(f"{'=' * 60}")

    baseline_acc = y_test.mean()
    print(f"\nBaseline (always predict red): {baseline_acc:.1%}")

    results = {}
    best_model_name = None
    best_auc = 0

    for name, model_dict in models.items():
        model = model_dict["model"]

        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv,
                                    scoring="roc_auc")

        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)

        results[name] = {
            "accuracy": acc,
            "f1": f1,
            "roc_auc": auc,
            "precision": prec,
            "recall": rec,
            "cv_auc_mean": cv_scores.mean(),
            "cv_auc_std": cv_scores.std(),
            "y_pred": y_pred,
            "y_prob": y_prob,
        }

        if auc > best_auc:
            best_auc = auc
            best_model_name = name

    # Print results table
    print(f"\n{'Model':<25} {'Acc':>7} {'F1':>7} {'AUC':>7} {'Prec':>7} "
          f"{'Rec':>7} {'CV AUC':>12}")
    print("-" * 80)
    print(f"{'Baseline (always red)':<25} {baseline_acc:>6.1%} {'--':>7} {'--':>7} "
          f"{'--':>7} {'--':>7} {'--':>12}")
    for name, r in results.items():
        marker = " *" if name == best_model_name else ""
        print(f"{name:<25} {r['accuracy']:>6.1%} {r['f1']:>6.3f} "
              f"{r['roc_auc']:>6.3f} {r['precision']:>6.3f} {r['recall']:>6.3f} "
              f"{r['cv_auc_mean']:>5.3f}+-{r['cv_auc_std']:.3f}{marker}")

    print(f"\n>> Best model: {best_model_name} (AUC: {best_auc:.3f})")

    # Confusion matrix for best model
    best_pred = results[best_model_name]["y_pred"]
    cm = confusion_matrix(y_test, best_pred)
    print(f"\nConfusion Matrix ({best_model_name}):")
    print(f"                  Predicted Blue  Predicted Red")
    print(f"   Actual Blue     {cm[0][0]:>10}    {cm[0][1]:>10}")
    print(f"   Actual Red      {cm[1][0]:>10}    {cm[1][1]:>10}")

    # Feature importance
    best_model = models[best_model_name]["model"]
    if hasattr(best_model, "feature_importances_"):
        importances = best_model.feature_importances_
        feat_imp = pd.DataFrame({
            "feature": feature_cols,
            "importance": importances
        }).sort_values("importance", ascending=False)

        print(f"\nTop 10 Features ({best_model_name}):")
        for i, (_, row) in enumerate(feat_imp.head(10).iterrows(), 1):
            bar = "#" * int(row["importance"] / feat_imp["importance"].max() * 25)
            print(f"   {i:2d}. {row['feature']:<35} {row['importance']:.4f} {bar}")

    # Save best model
    os.makedirs(f"{output_path}/model", exist_ok=True)
    model_path = f"{output_path}/model/best_model.pkl"
    with open(model_path, "wb") as f:
        pickle.dump({
            "model": models[best_model_name],
            "model_name": best_model_name,
            "feature_cols": feature_cols,
            "results": {k: {kk: vv for kk, vv in v.items()
                            if kk not in ["y_pred", "y_prob"]}
                        for k, v in results.items()},
        }, f)
    print(f"\nBest model saved to {model_path}")

    return results, best_model_name, models


def run_training_pipeline(data_path: str = ".", output_path: str = "outputs"):
    """Full training pipeline."""
    df, X, y, feature_cols = build_feature_matrix(data_path)

    X_train, X_test, y_train, y_test, train_mask, test_mask = time_based_split(df, X, y)

    models = build_models(X_train, y_train)

    results, best_name, models = evaluate_models(
        models, X_train, X_test, y_train, y_test, feature_cols, output_path
    )

    return df, X, y, feature_cols, models, results, best_name


if __name__ == "__main__":
    run_training_pipeline()
