"""Task 0: baseline training and retraining of a binary classification model."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
MODELS_DIR = REPO_ROOT / "models"
REPORTS_DIR = REPO_ROOT / "reports"

REFERENCE_DATA = DATA_DIR / "reference" / "reference_data.csv"
ORIGINAL_TEST_DATA = DATA_DIR / "current" / "current_data_original.csv"
BASELINE_MODEL = MODELS_DIR / "baseline_model.joblib"
RETRAINED_MODEL = MODELS_DIR / "retrained_model.joblib"
BASELINE_METRICS = REPORTS_DIR / "baseline_metrics.json"
RETRAIN_METRICS = REPORTS_DIR / "retrain_metrics.json"

FEATURE_NAMES = [f"feature_{i}" for i in range(1, 9)]
TARGET_NAME = "target"

DATASET_KWARGS = {
    "n_samples": 5000,
    "n_features": 8,
    "n_informative": 5,
    "n_redundant": 2,
    "n_repeated": 0,
    "n_classes": 2,
    "class_sep": 1.0,
    "weights": [0.7, 0.3],
    "random_state": 42,
}
MODEL_KWARGS = {
    "n_estimators": 200,
    "max_depth": 12,
    "class_weight": "balanced",
    "random_state": 42,
    "n_jobs": -1,
}
TEST_SIZE = 0.2
RANDOM_STATE = 42


def evaluate(model, x_test, y_test):
    y_pred = model.predict(x_test)
    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
    }


def split_frame(x, y):
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    train = pd.concat([x_train, y_train], axis=1)
    test = pd.concat([x_test, y_test], axis=1)
    return train, test


def write_metrics(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload["generated_at"] = datetime.now(timezone.utc).isoformat()
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def run_baseline():
    x, y = make_classification(**DATASET_KWARGS)
    x = pd.DataFrame(x, columns=FEATURE_NAMES)
    y = pd.Series(y, name=TARGET_NAME)

    train, test = split_frame(x, y)
    model = RandomForestClassifier(**MODEL_KWARGS)
    model.fit(train[FEATURE_NAMES], train[TARGET_NAME])
    metrics = evaluate(model, test[FEATURE_NAMES], test[TARGET_NAME])

    for directory in (REFERENCE_DATA.parent, ORIGINAL_TEST_DATA.parent, MODELS_DIR):
        directory.mkdir(parents=True, exist_ok=True)

    train.to_csv(REFERENCE_DATA, index=False, encoding="utf-8")
    test.to_csv(ORIGINAL_TEST_DATA, index=False, encoding="utf-8")
    joblib.dump(model, BASELINE_MODEL)

    write_metrics(
        BASELINE_METRICS,
        {
            "mode": "baseline",
            "dataset": {**{k: v for k, v in DATASET_KWARGS.items()}, "test_size": TEST_SIZE},
            "model": MODEL_KWARGS,
            "features": FEATURE_NAMES,
            "target": TARGET_NAME,
            "n_train": int(len(train)),
            "n_test": int(len(test)),
            "train_pos_rate": float(train[TARGET_NAME].mean()),
            "test_pos_rate": float(test[TARGET_NAME].mean()),
            "feature_importance": {
                name: float(value)
                for name, value in zip(FEATURE_NAMES, model.feature_importances_)
            },
            "metrics": metrics,
            "artifacts": {
                "model": str(BASELINE_MODEL.relative_to(REPO_ROOT)),
                "train_data": str(REFERENCE_DATA.relative_to(REPO_ROOT)),
                "original_test_data": str(ORIGINAL_TEST_DATA.relative_to(REPO_ROOT)),
            },
        },
    )

    print(f"[baseline] dataset: {len(x)} rows x {len(FEATURE_NAMES)} features")
    print(f"[baseline] train/test: {len(train)}/{len(test)}")
    print(f"[baseline] model   : {BASELINE_MODEL}")
    print(f"[baseline] metrics : {BASELINE_METRICS}")
    print(f"[baseline] metrics : {json.dumps(metrics, indent=2)}")


def run_retrain(input_csv, reference_test_dir):
    input_path = Path(input_csv)
    if not input_path.exists():
        raise FileNotFoundError(f"Retrain dataset not found: {input_path}")

    df = pd.read_csv(input_path)
    missing = [c for c in FEATURE_NAMES + [TARGET_NAME] if c not in df.columns]
    if missing:
        raise ValueError(f"Input {input_path} is missing columns: {missing}")

    train, test = split_frame(df[FEATURE_NAMES], df[TARGET_NAME])
    model = RandomForestClassifier(**MODEL_KWARGS)
    model.fit(train[FEATURE_NAMES], train[TARGET_NAME])
    metrics = evaluate(model, test[FEATURE_NAMES], test[TARGET_NAME])

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, RETRAINED_MODEL)

    # Original test split is never rewritten; retrain output goes to separate files.
    retrained_test = reference_test_dir / "retrained_test_data.csv"
    retrained_test.parent.mkdir(parents=True, exist_ok=True)
    test.to_csv(retrained_test, index=False, encoding="utf-8")

    write_metrics(
        RETRAIN_METRICS,
        {
            "mode": "retrain",
            "input_data": str(input_path),
            "n_samples": int(len(df)),
            "n_train": int(len(train)),
            "n_test": int(len(test)),
            "train_pos_rate": float(train[TARGET_NAME].mean()),
            "test_pos_rate": float(test[TARGET_NAME].mean()),
            "model": MODEL_KWARGS,
            "metrics": metrics,
            "baseline_metrics_file": str(BASELINE_METRICS.relative_to(REPO_ROOT)),
            "artifacts": {
                "model": str(RETRAINED_MODEL.relative_to(REPO_ROOT)),
                "retrained_test_data": str(retrained_test.relative_to(REPO_ROOT)),
                "original_test_data_untouched": str(ORIGINAL_TEST_DATA.relative_to(REPO_ROOT)),
            },
        },
    )

    print(f"[retrain] input   : {input_path} ({len(df)} rows)")
    print(f"[retrain] train/test: {len(train)}/{len(test)}")
    print(f"[retrain] model   : {RETRAINED_MODEL}")
    print(f"[retrain] metrics : {RETRAIN_METRICS}")
    print(f"[retrain] metrics : {json.dumps(metrics, indent=2)}")


def main():
    parser = argparse.ArgumentParser(description="Train or retrain the classification model.")
    parser.add_argument("--mode", choices=["baseline", "retrain"], default="baseline")
    parser.add_argument(
        "--input",
        default=str(DATA_DIR / "current" / "current_data.csv"),
        help="CSV with features and target used in retrain mode",
    )
    parser.add_argument(
        "--reference-test-dir",
        default=str(REPO_ROOT / "data" / "retrain"),
        help="Directory for the retrain test split (kept apart from the original test set)",
    )
    args = parser.parse_args()

    if args.mode == "baseline":
        run_baseline()
    else:
        run_retrain(args.input, Path(args.reference_test_dir))


if __name__ == "__main__":
    main()
