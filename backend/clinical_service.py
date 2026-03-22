from __future__ import annotations

import csv
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
CLINICAL_DIR = BASE_DIR / "data" / "clinical"
ARFF_PATH = CLINICAL_DIR / "ThoraricSurgery.arff"
CSV_PATH = CLINICAL_DIR / "thoracic_surgery_data.csv"
MODEL_PATH = BASE_DIR / "artifacts" / "thoracic_surgery_model.pkl"

FEATURE_DEFINITIONS = [
    {"name": "DGN", "label": "诊断分组", "type": "categorical", "options": ["DGN1", "DGN2", "DGN3", "DGN4", "DGN5", "DGN6", "DGN8"]},
    {"name": "PRE4", "label": "FVC", "type": "numeric", "default": 3.2},
    {"name": "PRE5", "label": "FEV1", "type": "numeric", "default": 2.6},
    {"name": "PRE6", "label": "术前疼痛评分", "type": "categorical", "options": ["PRZ0", "PRZ1", "PRZ2"]},
    {"name": "PRE7", "label": "血痰", "type": "boolean"},
    {"name": "PRE8", "label": "呼吸困难", "type": "boolean"},
    {"name": "PRE9", "label": "咳嗽", "type": "boolean"},
    {"name": "PRE10", "label": "发热", "type": "boolean"},
    {"name": "PRE11", "label": "心血管风险", "type": "boolean"},
    {"name": "PRE14", "label": "肿瘤大小分组", "type": "categorical", "options": ["OC11", "OC12", "OC13", "OC14"]},
    {"name": "PRE17", "label": "糖尿病", "type": "boolean"},
    {"name": "PRE19", "label": "肌无力", "type": "boolean"},
    {"name": "PRE25", "label": "吸烟", "type": "boolean"},
    {"name": "PRE30", "label": "哮喘", "type": "boolean"},
    {"name": "PRE32", "label": "术前体重下降", "type": "boolean"},
    {"name": "AGE", "label": "年龄", "type": "numeric", "default": 60},
]
TARGET_NAME = "Risk1Yr"


def sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -40, 40)))


def parse_arff_to_csv(force: bool = False) -> Path:
    if CSV_PATH.exists() and not force:
        return CSV_PATH

    attributes: list[str] = []
    rows: list[list[str]] = []
    in_data = False
    for line in ARFF_PATH.read_text().splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("%"):
            continue
        if stripped.lower().startswith("@attribute"):
            parts = stripped.split(maxsplit=2)
            attributes.append(parts[1])
        elif stripped.lower() == "@data":
            in_data = True
        elif in_data:
            rows.append([item.strip() for item in stripped.split(",")])

    with CSV_PATH.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(attributes)
        writer.writerows(rows)
    return CSV_PATH


def load_dataset() -> list[dict[str, str]]:
    parse_arff_to_csv()
    with CSV_PATH.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _feature_columns() -> list[str]:
    return [item["name"] for item in FEATURE_DEFINITIONS]


def _encode_value(value: Any, feature: dict[str, Any], categories: dict[str, list[str]]) -> list[float]:
    if feature["type"] == "numeric":
        return [float(value)]
    if feature["type"] == "boolean":
        return [1.0 if str(value).upper() in {"T", "TRUE", "1", "YES"} else 0.0]
    return [1.0 if value == option else 0.0 for option in categories[feature["name"]]]


def prepare_training_data() -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    rows = load_dataset()
    categories = {
        feature["name"]: feature.get("options", sorted({row[feature["name"]] for row in rows}))
        for feature in FEATURE_DEFINITIONS
        if feature["type"] == "categorical"
    }

    feature_names: list[str] = []
    encoded_rows: list[list[float]] = []
    labels: list[int] = []

    for feature in FEATURE_DEFINITIONS:
        if feature["type"] == "categorical":
            feature_names.extend(f"{feature['name']}={option}" for option in categories[feature["name"]])
        else:
            feature_names.append(feature["name"])

    for row in rows:
        encoded: list[float] = []
        for feature in FEATURE_DEFINITIONS:
            encoded.extend(_encode_value(row[feature["name"]], feature, categories))
        encoded_rows.append(encoded)
        labels.append(1 if row[TARGET_NAME] == "T" else 0)

    return np.array(encoded_rows, dtype=np.float32), np.array(labels, dtype=np.int32), {"categories": categories, "feature_names": feature_names}


def train_test_split_local(features: np.ndarray, labels: np.ndarray, test_size: float = 0.2) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(42)
    train_indices: list[int] = []
    test_indices: list[int] = []
    for target in (0, 1):
        indices = np.where(labels == target)[0]
        rng.shuffle(indices)
        split_at = max(1, int(len(indices) * test_size))
        test_indices.extend(indices[:split_at].tolist())
        train_indices.extend(indices[split_at:].tolist())
    rng.shuffle(train_indices)
    rng.shuffle(test_indices)
    return features[train_indices], features[test_indices], labels[train_indices], labels[test_indices]


def standardize(train_features: np.ndarray, test_features: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean = train_features.mean(axis=0)
    std = train_features.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    return (train_features - mean) / std, (test_features - mean) / std, mean, std


def fit_logistic_regression(features: np.ndarray, labels: np.ndarray, epochs: int = 1200, learning_rate: float = 0.05) -> tuple[np.ndarray, float]:
    weights = np.zeros(features.shape[1], dtype=np.float32)
    bias = 0.0
    sample_count = float(len(features))
    positive_count = max(float(labels.sum()), 1.0)
    negative_count = max(sample_count - positive_count, 1.0)
    class_weights = np.where(labels == 1, sample_count / (2 * positive_count), sample_count / (2 * negative_count))

    for _ in range(epochs):
        logits = features @ weights + bias
        predictions = sigmoid(logits)
        errors = (predictions - labels) * class_weights
        grad_w = (features.T @ errors) / sample_count + 1e-4 * weights
        grad_b = float(errors.mean())
        weights -= learning_rate * grad_w
        bias -= learning_rate * grad_b
    return weights, bias


def train_indicator_model(force: bool = False) -> dict[str, Any]:
    if MODEL_PATH.exists() and not force:
        return load_indicator_model()["metrics"]

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    features, labels, metadata = prepare_training_data()
    x_train, x_test, y_train, y_test = train_test_split_local(features, labels)
    x_train_scaled, x_test_scaled, mean, std = standardize(x_train, x_test)
    weights, bias = fit_logistic_regression(x_train_scaled, y_train.astype(np.float32))
    probabilities = sigmoid(x_test_scaled @ weights + bias)
    predictions = (probabilities >= 0.5).astype(np.int32)
    metrics = {
        "accuracy": round(float((predictions == y_test).mean()), 4),
        "train_samples": int(len(x_train)),
        "test_samples": int(len(x_test)),
        "positive_samples": int(labels.sum()),
        "negative_samples": int((labels == 0).sum()),
        "source_csv": str(CSV_PATH),
    }
    with MODEL_PATH.open("wb") as handle:
        pickle.dump(
            {
                "weights": weights,
                "bias": bias,
                "mean": mean,
                "std": std,
                "metrics": metrics,
                **metadata,
            },
            handle,
        )
    return metrics


def load_indicator_model() -> dict[str, Any]:
    if not MODEL_PATH.exists():
        train_indicator_model()
    with MODEL_PATH.open("rb") as handle:
        return pickle.load(handle)


def predict_indicator(payload: dict[str, Any]) -> dict[str, Any]:
    model = load_indicator_model()
    encoded: list[float] = []
    for feature in FEATURE_DEFINITIONS:
        value = payload.get(feature["name"], feature.get("default", feature.get("options", [False])[0]))
        if feature["type"] == "boolean":
            value = "T" if value in {True, "T", "true", "1", 1, "YES", "yes"} else "F"
        encoded.extend(_encode_value(value, feature, model["categories"]))

    feature_vector = np.array(encoded, dtype=np.float32)
    scaled = (feature_vector - model["mean"]) / model["std"]
    probability = float(sigmoid(scaled @ model["weights"] + model["bias"]))
    contributions = scaled * model["weights"]
    top_indices = np.argsort(np.abs(contributions))[-5:][::-1]
    explanation = [
        {
            "feature": model["feature_names"][int(index)],
            "impact": round(float(contributions[int(index)]), 4),
        }
        for index in top_indices
    ]
    return {
        "label": "高风险" if probability >= 0.5 else "低风险",
        "probability": round(probability, 4),
        "confidence": round(probability if probability >= 0.5 else 1 - probability, 4),
        "top_factors": explanation,
        "model_metrics": model["metrics"],
    }


def clinical_dashboard_data() -> dict[str, Any]:
    rows = load_dataset()
    ages = [int(float(row["AGE"])) for row in rows]
    positives = sum(1 for row in rows if row[TARGET_NAME] == "T")
    negatives = len(rows) - positives
    smoking_positive = sum(1 for row in rows if row["PRE25"] == "T" and row[TARGET_NAME] == "T")
    smoking_total = sum(1 for row in rows if row["PRE25"] == "T")
    buckets = {"<50": 0, "50-59": 0, "60-69": 0, "70+": 0}
    for age in ages:
        if age < 50:
            buckets["<50"] += 1
        elif age < 60:
            buckets["50-59"] += 1
        elif age < 70:
            buckets["60-69"] += 1
        else:
            buckets["70+"] += 1
    diagnosis_counts: dict[str, int] = {}
    for row in rows:
        diagnosis_counts[row["DGN"]] = diagnosis_counts.get(row["DGN"], 0) + 1
    return {
        "dataset_size": len(rows),
        "risk_distribution": [
            {"label": "一年内高风险", "value": positives},
            {"label": "一年内低风险", "value": negatives},
        ],
        "age_distribution": [{"label": label, "value": value} for label, value in buckets.items()],
        "diagnosis_distribution": [{"label": key, "value": value} for key, value in sorted(diagnosis_counts.items())],
        "smoking_positive_rate": round(smoking_positive / smoking_total, 4) if smoking_total else 0.0,
    }


def save_dataset_preview() -> None:
    parse_arff_to_csv(force=True)


if __name__ == "__main__":
    save_dataset_preview()
    print(json.dumps({"csv_path": str(CSV_PATH), "metrics": train_indicator_model(force=True)}, ensure_ascii=False, indent=2))
