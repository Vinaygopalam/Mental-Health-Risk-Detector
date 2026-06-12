"""Train and evaluate classifiers for mental health risk detection."""
from __future__ import annotations

import argparse
import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder

from preprocess import preprocess_series

ROOT_DIR = Path(__file__).resolve().parent
DATASET_DIR = ROOT_DIR / "dataset"
MODELS_DIR = ROOT_DIR / "models"
BEST_MODEL_PATH = MODELS_DIR / "best_model.pkl"
METRICS_PATH = MODELS_DIR / "model_metrics.json"
COMPARISON_PATH = MODELS_DIR / "model_comparison.csv"

TEXT_COLUMN_CANDIDATES = ["text", "post", "content", "message", "comment", "clean_text", "sentence"]
LABEL_COLUMN_CANDIDATES = ["label", "target", "class", "category", "sentiment", "risk"]


@dataclass
class ModelResult:
    name: str
    estimator: Any
    accuracy: float
    precision: float
    recall: float
    f1: float
    confusion_matrix: list[list[int]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train mental health risk classifiers.")
    parser.add_argument(
        "--dataset",
        type=str,
        default=str(DATASET_DIR),
        help="Path to a CSV dataset file or a directory containing one CSV file.",
    )
    parser.add_argument("--text-column", type=str, default=None, help="Name of the text column.")
    parser.add_argument("--label-column", type=str, default=None, help="Name of the label column.")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test split size.")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def resolve_dataset_path(dataset_path: Path) -> Path:
    if dataset_path.is_file():
        return dataset_path

    csv_files = sorted(dataset_path.glob("*.csv"))
    if len(csv_files) == 1:
        return csv_files[0]

    if not csv_files:
        raise FileNotFoundError(
            f"No CSV file found in {dataset_path}. Download the Kaggle Reddit mental health dataset and place the CSV in the dataset folder."
        )

    raise FileNotFoundError(
        f"Multiple CSV files found in {dataset_path}. Pass the dataset file explicitly with --dataset."
    )


def to_project_relative_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT_DIR))
    except ValueError:
        return str(path)


def detect_columns(dataframe: pd.DataFrame, text_column: str | None, label_column: str | None) -> tuple[str, str]:
    columns = list(dataframe.columns)

    if text_column and label_column:
        return text_column, label_column

    lower_map = {column.lower(): column for column in columns}

    if text_column is None:
        for candidate in TEXT_COLUMN_CANDIDATES:
            if candidate in lower_map:
                text_column = lower_map[candidate]
                break

    if label_column is None:
        for candidate in LABEL_COLUMN_CANDIDATES:
            if candidate in lower_map:
                label_column = lower_map[candidate]
                break

    if text_column is None or label_column is None:
        raise ValueError(
            "Could not automatically detect the text and label columns. Use --text-column and --label-column to specify them."
        )

    return text_column, label_column


def build_pipeline(estimator: Any) -> Pipeline:
    return Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer(max_features=12000, ngram_range=(1, 2), min_df=2, max_df=0.95)),
            ("model", estimator),
        ]
    )


def evaluate_model(name: str, pipeline: Pipeline, x_train: pd.Series, x_test: pd.Series, y_train: pd.Series, y_test: pd.Series) -> ModelResult:
    pipeline.fit(x_train, y_train)
    predictions = pipeline.predict(x_test)
    average = "weighted"

    return ModelResult(
        name=name,
        estimator=pipeline,
        accuracy=float(accuracy_score(y_test, predictions)),
        precision=float(precision_score(y_test, predictions, average=average, zero_division=0)),
        recall=float(recall_score(y_test, predictions, average=average, zero_division=0)),
        f1=float(f1_score(y_test, predictions, average=average, zero_division=0)),
        confusion_matrix=confusion_matrix(y_test, predictions).tolist(),
    )


def train_models(x_train: pd.Series, x_test: pd.Series, y_train: np.ndarray, y_test: np.ndarray) -> list[ModelResult]:
    model_specs = [
        ("Logistic Regression", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)),
        ("Multinomial Naive Bayes", MultinomialNB()),
        (
            "SVM",
            CalibratedClassifierCV(
                estimator=SVC(kernel="linear", class_weight="balanced", random_state=42),
                ensemble=False,
            ),
        ),
    ]

    results: list[ModelResult] = []
    for name, estimator in model_specs:
        pipeline = build_pipeline(estimator)
        results.append(evaluate_model(name, pipeline, x_train, x_test, y_train, y_test))
    return results


def prepare_dataset(dataset_path: Path, text_column: str | None, label_column: str | None) -> tuple[pd.DataFrame, str, str]:
    resolved_path = resolve_dataset_path(dataset_path)
    dataframe = pd.read_csv(resolved_path)
    detected_text_column, detected_label_column = detect_columns(dataframe, text_column, label_column)

    cleaned = dataframe[[detected_text_column, detected_label_column]].dropna().copy()
    cleaned[detected_text_column] = cleaned[detected_text_column].astype(str)
    cleaned[detected_label_column] = cleaned[detected_label_column].astype(str)
    cleaned = cleaned[cleaned[detected_text_column].str.strip().astype(bool)]
    cleaned = cleaned[cleaned[detected_label_column].str.strip().astype(bool)]
    cleaned = cleaned.drop_duplicates(subset=[detected_text_column, detected_label_column]).reset_index(drop=True)
    if cleaned.empty:
        raise ValueError("The dataset is empty after preprocessing. Check the CSV columns and values.")

    return cleaned, detected_text_column, detected_label_column


def save_outputs(
    best_result: ModelResult,
    all_results: list[ModelResult],
    label_encoder: LabelEncoder,
    text_column: str,
    label_column: str,
    dataset_path: Path,
) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    dataset_display_path = to_project_relative_path(dataset_path)

    artifact = {
        "model_name": best_result.name,
        "model": best_result.estimator,
        "label_encoder": label_encoder,
        "text_column": text_column,
        "label_column": label_column,
        "dataset_path": dataset_display_path,
        "preprocessing_steps": ["lowercase", "punctuation_removal", "stopword_removal", "tokenization", "lemmatization"],
    }

    with BEST_MODEL_PATH.open("wb") as file_handle:
        pickle.dump(artifact, file_handle)

    comparison_rows = [
        {
            "model": result.name,
            "accuracy": result.accuracy,
            "precision": result.precision,
            "recall": result.recall,
            "f1_score": result.f1,
        }
        for result in all_results
    ]
    comparison_frame = pd.DataFrame(comparison_rows).sort_values(by="f1_score", ascending=False)
    comparison_frame.to_csv(COMPARISON_PATH, index=False)

    metrics_payload = {
        "dataset_path": dataset_display_path,
        "text_column": text_column,
        "label_column": label_column,
        "best_model": best_result.name,
        "labels": label_encoder.classes_.tolist(),
        "models": [
            {
                "name": result.name,
                "accuracy": result.accuracy,
                "precision": result.precision,
                "recall": result.recall,
                "f1_score": result.f1,
                "confusion_matrix": result.confusion_matrix,
            }
            for result in all_results
        ],
    }
    METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    dataset_path = Path(args.dataset)
    cleaned, text_column, label_column = prepare_dataset(dataset_path, args.text_column, args.label_column)

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(cleaned[label_column])
    x_train_raw, x_test_raw, y_train, y_test = train_test_split(
        cleaned[text_column],
        y,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=y,
    )

    x_train = preprocess_series(x_train_raw)
    x_test = preprocess_series(x_test_raw)

    results = train_models(x_train, x_test, y_train, y_test)
    best_result = max(results, key=lambda result: result.f1)
    save_outputs(best_result, results, label_encoder, text_column, label_column, resolve_dataset_path(dataset_path))

    print("Training complete.")
    print(f"Split: {len(x_train)} train / {len(x_test)} test ({args.test_size:.0%} test)")
    print(f"Best model: {best_result.name}")
    for result in results:
        print(
            f"{result.name}: accuracy={result.accuracy:.4f}, precision={result.precision:.4f}, recall={result.recall:.4f}, f1={result.f1:.4f}"
        )
    print(f"Saved model artifact to {BEST_MODEL_PATH}")
    print(f"Saved comparison metrics to {COMPARISON_PATH}")


if __name__ == "__main__":
    main()
