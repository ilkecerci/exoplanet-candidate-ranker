"""Step 3: Train and evaluate a baseline and a gradient boosting model, then save the better one."""
import json
import sqlite3
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, classification_report,
                             confusion_matrix, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

DB_PATH = Path("data/koi.db")
MODEL_DIR = Path("models")
SEED = 42

FEATURES = ["koi_period", "koi_duration", "koi_depth", "koi_prad", "koi_teq", "koi_insol",
            "koi_model_snr", "koi_impact", "koi_steff", "koi_slogg", "koi_srad", "koi_kepmag"]
# Strongly right-skewed positive quantities: the linear baseline sees them on a log scale
SKEWED = ["koi_period", "koi_duration", "koi_depth", "koi_prad", "koi_teq", "koi_insol",
          "koi_model_snr"]


def make_baseline():
    other = [f for f in FEATURES if f not in SKEWED]
    preprocess = ColumnTransformer([
        ("log", make_pipeline(SimpleImputer(strategy="median"), FunctionTransformer(np.log1p)), SKEWED),
        ("plain", SimpleImputer(strategy="median"), other),
    ])
    return Pipeline([
        ("prep", preprocess),
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])


def make_gbm():
    # Trees need no scaling or log transform, and LightGBM handles missing values natively
    return LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31,
                          random_state=SEED, verbose=-1)


if __name__ == "__main__":
    with sqlite3.connect(DB_PATH) as con:
        df = pd.read_sql("SELECT * FROM training_set", con)
    X, y = df[FEATURES], df["label"]

    print("Missing values per feature (%):")
    print((X.isna().mean() * 100).round(1).sort_values(ascending=False).to_string(), "\n")

    # The test set is set aside now and used exactly once, at the end
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    models = {"logistic_regression": make_baseline(), "lightgbm": make_gbm()}
    cv_results = {}
    print("5-fold cross-validation on the training set:")
    for name, model in models.items():
        s = cross_validate(model, X_train, y_train, cv=cv, scoring=["roc_auc", "average_precision"])
        cv_results[name] = {"roc_auc": s["test_roc_auc"].mean(), "pr_auc": s["test_average_precision"].mean()}
        print(f"  {name:20s} ROC-AUC {s['test_roc_auc'].mean():.3f} ± {s['test_roc_auc'].std():.3f}   "
              f"PR-AUC {s['test_average_precision'].mean():.3f} ± {s['test_average_precision'].std():.3f}")

    best_name = max(cv_results, key=lambda n: cv_results[n]["pr_auc"])
    print(f"\nSelected by cross-validated PR-AUC: {best_name}\n")

    test_results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_test)[:, 1]
        test_results[name] = {"roc_auc": roc_auc_score(y_test, proba),
                              "pr_auc": average_precision_score(y_test, proba)}
        print(f"=== {name} on the held-out test set ===")
        print(f"ROC-AUC {test_results[name]['roc_auc']:.3f}   PR-AUC {test_results[name]['pr_auc']:.3f}")
        pred = (proba >= 0.5).astype(int)
        print(classification_report(y_test, pred, target_names=["false positive", "confirmed"], digits=3))
        print("Confusion matrix [[TN FP] [FN TP]]:\n", confusion_matrix(y_test, pred), "\n")

    gbm = models["lightgbm"]
    importance = pd.Series(gbm.booster_.feature_importance(importance_type="gain"), index=FEATURES)
    print("LightGBM feature importance (share of total gain):")
    print((importance / importance.sum()).sort_values(ascending=False).round(3).to_string())

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(models[best_name], MODEL_DIR / "model.joblib")
    meta = {"model": best_name, "features": FEATURES, "trained_on": str(date.today()),
            "n_train": len(X_train), "n_test": len(X_test),
            "cv": cv_results, "test": test_results}
    (MODEL_DIR / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"\nSaved {best_name} to {MODEL_DIR / 'model.joblib'}")