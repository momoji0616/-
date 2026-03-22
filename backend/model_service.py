from __future__ import annotations

import base64
import csv
import io
import pickle
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
LUNA_DIR = DATA_DIR / "luna16-7"
ARTIFACT_DIR = BASE_DIR / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "luna_patch_model.pkl"
PATCH_SIZE = 48
MODEL_IMAGE_SIZE = 32
SERIES_LIMIT = 6
NEGATIVE_RATIO = 5
MAX_NEGATIVES_PER_SERIES = 140
HU_MIN = -1000
HU_MAX = 400

TYPE_MAP = {
    "MET_SHORT": np.int16,
    "MET_USHORT": np.uint16,
    "MET_CHAR": np.int8,
    "MET_UCHAR": np.uint8,
    "MET_FLOAT": np.float32,
}


@dataclass
class MetaImage:
    volume: np.ndarray
    origin: np.ndarray
    spacing: np.ndarray


@dataclass
class ModelBundle:
    weights: np.ndarray
    bias: float
    mean: np.ndarray
    std: np.ndarray
    metrics: dict[str, Any]


def parse_mhd(mhd_path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw_line in mhd_path.read_text().splitlines():
        line = raw_line.strip()
        if not line or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip()
    return values


def parse_mhd_text(mhd_text: str) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw_line in mhd_text.splitlines():
        line = raw_line.strip()
        if not line or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip()
    return values


def load_meta_image(series_dir: Path, uid: str) -> MetaImage:
    mhd_path = series_dir / f"{uid}.mhd"
    header = parse_mhd(mhd_path)
    dim = [int(v) for v in header["DimSize"].split()]
    dtype = TYPE_MAP[header["ElementType"]]
    raw_path = series_dir / header["ElementDataFile"]
    volume = np.fromfile(raw_path, dtype=dtype).reshape((dim[2], dim[1], dim[0]))
    origin = np.array([float(v) for v in header["Offset"].split()], dtype=np.float32)
    spacing = np.array([float(v) for v in header["ElementSpacing"].split()], dtype=np.float32)
    return MetaImage(volume=volume.astype(np.float32), origin=origin, spacing=spacing)


def load_uploaded_meta_image(mhd_bytes: bytes, raw_bytes: bytes) -> MetaImage:
    header = parse_mhd_text(mhd_bytes.decode("utf-8", errors="ignore"))
    dim = [int(v) for v in header["DimSize"].split()]
    dtype = TYPE_MAP[header["ElementType"]]
    expected_size = dim[0] * dim[1] * dim[2]
    volume = np.frombuffer(raw_bytes, dtype=dtype, count=expected_size)
    if volume.size != expected_size:
        raise ValueError("raw 文件大小与 mhd 头信息不匹配。")
    volume = volume.reshape((dim[2], dim[1], dim[0])).astype(np.float32)
    origin = np.array([float(v) for v in header.get("Offset", "0 0 0").split()], dtype=np.float32)
    spacing = np.array([float(v) for v in header.get("ElementSpacing", "1 1 1").split()], dtype=np.float32)
    return MetaImage(volume=volume, origin=origin, spacing=spacing)


def ensure_series_extracted(uid: str) -> Path:
    series_dir = LUNA_DIR / f"{uid}.mhd"
    if (series_dir / f"{uid}.mhd").exists() and (series_dir / f"{uid}.raw").exists():
        return series_dir

    zip_path = LUNA_DIR / f"{uid}.mhd.zip"
    if not zip_path.exists():
        raise FileNotFoundError(f"Missing archive for series {uid}")

    series_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(series_dir)
    return series_dir


def world_to_voxel(coord: tuple[float, float, float], origin: np.ndarray, spacing: np.ndarray) -> np.ndarray:
    return np.rint((np.array(coord, dtype=np.float32) - origin) / spacing).astype(int)


def extract_patch(volume: np.ndarray, center_xyz: np.ndarray, patch_size: int = PATCH_SIZE) -> np.ndarray | None:
    half = patch_size // 2
    x_idx, y_idx, z_idx = center_xyz.tolist()
    if z_idx < 0 or z_idx >= volume.shape[0]:
        return None

    y_start = y_idx - half
    y_end = y_idx + half
    x_start = x_idx - half
    x_end = x_idx + half
    if y_start < 0 or x_start < 0 or y_end > volume.shape[1] or x_end > volume.shape[2]:
        return None

    patch = volume[z_idx, y_start:y_end, x_start:x_end]
    return patch if patch.shape == (patch_size, patch_size) else None


def hu_to_uint8(patch: np.ndarray) -> np.ndarray:
    clipped = np.clip(patch, HU_MIN, HU_MAX)
    return ((clipped - HU_MIN) / (HU_MAX - HU_MIN) * 255).astype(np.uint8)


def resize_patch(patch: np.ndarray) -> np.ndarray:
    image = Image.fromarray(hu_to_uint8(patch), mode="L")
    resized = image.resize((MODEL_IMAGE_SIZE, MODEL_IMAGE_SIZE), Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.float32) / 255.0


def patch_to_features(patch: np.ndarray) -> np.ndarray:
    resized = resize_patch(patch)
    center = resized[8:24, 8:24]
    stats = np.array(
        [
            resized.mean(),
            resized.std(),
            center.mean(),
            center.std(),
            resized.max(),
            resized.min(),
        ],
        dtype=np.float32,
    )
    return np.concatenate([resized.flatten(), stats])


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -40, 40)))


def train_test_split_local(
    features: np.ndarray,
    labels: np.ndarray,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(random_state)
    train_indices: list[int] = []
    test_indices: list[int] = []
    for label in (0, 1):
        label_indices = np.where(labels == label)[0]
        rng.shuffle(label_indices)
        split_at = max(1, int(len(label_indices) * test_size))
        test_indices.extend(label_indices[:split_at].tolist())
        train_indices.extend(label_indices[split_at:].tolist())
    rng.shuffle(train_indices)
    rng.shuffle(test_indices)
    return features[train_indices], features[test_indices], labels[train_indices], labels[test_indices]


def standardize_features(
    train_features: np.ndarray,
    test_features: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean = train_features.mean(axis=0)
    std = train_features.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    return (train_features - mean) / std, (test_features - mean) / std, mean, std


def fit_logistic_regression(
    features: np.ndarray,
    labels: np.ndarray,
    epochs: int = 900,
    learning_rate: float = 0.08,
    regularization: float = 1e-4,
) -> tuple[np.ndarray, float]:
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
        gradient_w = (features.T @ errors) / sample_count + regularization * weights
        gradient_b = float(errors.mean())
        weights -= learning_rate * gradient_w
        bias -= learning_rate * gradient_b
    return weights, bias


def predict_probabilities(features: np.ndarray, weights: np.ndarray, bias: float) -> np.ndarray:
    return sigmoid(features @ weights + bias)


def build_training_dataset() -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    annotation_rows = load_rows(DATA_DIR / "annotations.csv")
    candidate_rows = load_rows(DATA_DIR / "candidates_V2.csv")

    positives_by_uid: dict[str, list[dict[str, str]]] = {}
    for row in annotation_rows:
        uid = row["seriesuid"]
        if (LUNA_DIR / f"{uid}.mhd.zip").exists() or (LUNA_DIR / f"{uid}.mhd").exists():
            positives_by_uid.setdefault(uid, []).append(row)

    chosen_series = sorted(positives_by_uid.items(), key=lambda item: len(item[1]), reverse=True)[:SERIES_LIMIT]
    chosen_uids = {uid for uid, _ in chosen_series}

    negatives_by_uid: dict[str, list[dict[str, str]]] = {}
    for row in candidate_rows:
        if row["seriesuid"] not in chosen_uids or row["class"] != "0":
            continue
        negatives_by_uid.setdefault(row["seriesuid"], []).append(row)

    features: list[np.ndarray] = []
    labels: list[int] = []
    series_stats: dict[str, dict[str, int]] = {}
    shifts = [-3, 0, 3]

    for uid, positive_rows in chosen_series:
        series_dir = ensure_series_extracted(uid)
        meta = load_meta_image(series_dir, uid)
        series_stats[uid] = {"positive": 0, "negative": 0}

        for row in positive_rows:
            center = world_to_voxel(
                (float(row["coordX"]), float(row["coordY"]), float(row["coordZ"])),
                meta.origin,
                meta.spacing,
            )
            for dx in shifts:
                for dy in shifts:
                    patch = extract_patch(meta.volume, center + np.array([dx, dy, 0]))
                    if patch is None:
                        continue
                    features.append(patch_to_features(patch))
                    labels.append(1)
                    series_stats[uid]["positive"] += 1

        negative_rows = negatives_by_uid.get(uid, [])
        max_negatives = min(
            len(negative_rows),
            max(len(positive_rows) * NEGATIVE_RATIO * len(shifts) ** 2, MAX_NEGATIVES_PER_SERIES),
        )
        for row in negative_rows[:max_negatives]:
            center = world_to_voxel(
                (float(row["coordX"]), float(row["coordY"]), float(row["coordZ"])),
                meta.origin,
                meta.spacing,
            )
            patch = extract_patch(meta.volume, center)
            if patch is None:
                continue
            features.append(patch_to_features(patch))
            labels.append(0)
            series_stats[uid]["negative"] += 1

    if not features:
        raise RuntimeError("No training samples could be generated from backend/data.")

    used_series_stats = {
        uid: stats
        for uid, stats in series_stats.items()
        if stats["positive"] > 0 or stats["negative"] > 0
    }
    metadata = {
        "series_count": len(used_series_stats),
        "series_stats": used_series_stats,
        "patch_size": PATCH_SIZE,
        "image_size": MODEL_IMAGE_SIZE,
    }
    return np.vstack(features), np.array(labels, dtype=np.int32), metadata


def train_and_save_model(force: bool = False) -> dict[str, Any]:
    if MODEL_PATH.exists() and not force:
        return load_model_bundle().metrics

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    features, labels, metadata = build_training_dataset()
    x_train, x_test, y_train, y_test = train_test_split_local(features, labels, test_size=0.2, random_state=42)
    x_train_scaled, x_test_scaled, mean, std = standardize_features(x_train, x_test)
    weights, bias = fit_logistic_regression(x_train_scaled, y_train.astype(np.float32))
    probabilities = predict_probabilities(x_test_scaled, weights, bias)
    predictions = (probabilities >= 0.5).astype(np.int32)
    accuracy = float((predictions == y_test).mean())

    metrics = {
        "accuracy": round(accuracy, 4),
        "train_samples": int(len(x_train)),
        "test_samples": int(len(x_test)),
        "positive_samples": int(labels.sum()),
        "negative_samples": int((labels == 0).sum()),
        **metadata,
    }
    with MODEL_PATH.open("wb") as handle:
        pickle.dump(
            {
                "weights": weights,
                "bias": bias,
                "mean": mean,
                "std": std,
                "metrics": metrics,
            },
            handle,
        )
    return metrics


def load_model_bundle() -> ModelBundle:
    if not MODEL_PATH.exists():
        train_and_save_model()
    with MODEL_PATH.open("rb") as handle:
        payload = pickle.load(handle)
    return ModelBundle(
        weights=np.array(payload["weights"], dtype=np.float32),
        bias=float(payload["bias"]),
        mean=np.array(payload["mean"], dtype=np.float32),
        std=np.array(payload["std"], dtype=np.float32),
        metrics=payload["metrics"],
    )


def image_bytes_to_patch(image_bytes: bytes) -> np.ndarray:
    image = Image.open(io.BytesIO(image_bytes)).convert("L")
    resized = image.resize((PATCH_SIZE, PATCH_SIZE), Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.float32)


def grayscale_png_data(array: np.ndarray, size: tuple[int, int] = (256, 256)) -> str:
    image = Image.fromarray(np.clip(array, 0, 255).astype(np.uint8), mode="L").resize(size)
    return to_data_url(image)


def to_data_url(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return f"data:image/png;base64,{base64.b64encode(buffer.getvalue()).decode('utf-8')}"


def make_heatmap(resized_input: np.ndarray, weights: np.ndarray) -> str:
    weight_map = weights[: MODEL_IMAGE_SIZE * MODEL_IMAGE_SIZE].reshape(MODEL_IMAGE_SIZE, MODEL_IMAGE_SIZE)
    score_map = resized_input * weight_map
    score_map -= score_map.min()
    if score_map.max() > 0:
        score_map /= score_map.max()
    rgba = np.zeros((MODEL_IMAGE_SIZE, MODEL_IMAGE_SIZE, 4), dtype=np.uint8)
    rgba[..., 0] = (score_map * 255).astype(np.uint8)
    rgba[..., 1] = (score_map * 120).astype(np.uint8)
    rgba[..., 3] = (score_map * 180).astype(np.uint8)
    heatmap = Image.fromarray(rgba, mode="RGBA").resize((256, 256), Image.Resampling.NEAREST)
    return to_data_url(heatmap)


def make_preview(patch: np.ndarray) -> str:
    return grayscale_png_data(patch)


def render_slice(slice_array: np.ndarray) -> str:
    return grayscale_png_data(hu_to_uint8(slice_array), size=(320, 320))


def scan_volume_for_nodule(volume: np.ndarray, bundle: ModelBundle) -> dict[str, Any]:
    z_count, y_count, x_count = volume.shape
    z_margin = max(4, PATCH_SIZE // 4)
    valid_z_start = min(z_margin, max(0, z_count // 3))
    valid_z_end = max(valid_z_start + 1, z_count - z_margin)
    z_candidates = np.linspace(valid_z_start, valid_z_end - 1, num=min(18, valid_z_end - valid_z_start), dtype=int)

    best_probability = -1.0
    best_patch: np.ndarray | None = None
    best_resized: np.ndarray | None = None
    best_z = z_count // 2
    best_x = x_count // 2
    best_y = y_count // 2

    stride = PATCH_SIZE // 2
    for z_idx in np.unique(z_candidates):
        for y_start in range(0, y_count - PATCH_SIZE + 1, stride):
            for x_start in range(0, x_count - PATCH_SIZE + 1, stride):
                patch = volume[z_idx, y_start:y_start + PATCH_SIZE, x_start:x_start + PATCH_SIZE]
                if patch.shape != (PATCH_SIZE, PATCH_SIZE):
                    continue
                features = patch_to_features(patch)
                scaled_features = (features - bundle.mean) / bundle.std
                probability = float(
                    predict_probabilities(scaled_features.reshape(1, -1), bundle.weights, bundle.bias)[0]
                )
                if probability > best_probability:
                    best_probability = probability
                    best_patch = patch
                    best_resized = resize_patch(patch)
                    best_z = z_idx
                    best_x = x_start + PATCH_SIZE // 2
                    best_y = y_start + PATCH_SIZE // 2

    if best_patch is None or best_resized is None:
        raise RuntimeError("未能从上传的 CT 中提取可用 patch。")

    slice_uint8 = hu_to_uint8(volume[best_z])
    overlay = np.stack([slice_uint8, slice_uint8, slice_uint8], axis=-1)
    half = PATCH_SIZE // 2
    x0 = max(0, best_x - half)
    x1 = min(x_count, best_x + half)
    y0 = max(0, best_y - half)
    y1 = min(y_count, best_y + half)
    overlay[y0:y1, [x0, max(x0, x1 - 1)], :] = np.array([255, 90, 60], dtype=np.uint8)
    overlay[[y0, max(y0, y1 - 1)], x0:x1, :] = np.array([255, 90, 60], dtype=np.uint8)

    slice_image = Image.fromarray(overlay, mode="RGB").resize((320, 320))
    slice_buffer = io.BytesIO()
    slice_image.save(slice_buffer, format="PNG")
    slice_data_url = f"data:image/png;base64,{base64.b64encode(slice_buffer.getvalue()).decode('utf-8')}"

    return {
        "label": "疑似结节" if best_probability >= 0.5 else "未见明显结节",
        "probability": round(best_probability, 4),
        "confidence": round(best_probability if best_probability >= 0.5 else 1 - best_probability, 4),
        "preview_image": make_preview(best_patch),
        "heatmap_image": make_heatmap(best_resized, bundle.weights),
        "slice_image": slice_data_url,
        "slice_index": int(best_z),
        "patch_center": {"x": int(best_x), "y": int(best_y)},
        "model_metrics": bundle.metrics,
    }


def predict_image(image_bytes: bytes) -> dict[str, Any]:
    bundle = load_model_bundle()
    patch = image_bytes_to_patch(image_bytes)
    features = patch_to_features(patch)
    scaled_features = (features - bundle.mean) / bundle.std
    probability = float(predict_probabilities(scaled_features.reshape(1, -1), bundle.weights, bundle.bias)[0])
    resized = np.asarray(
        Image.fromarray(np.clip(patch, 0, 255).astype(np.uint8), mode="L").resize(
            (MODEL_IMAGE_SIZE, MODEL_IMAGE_SIZE), Image.Resampling.BILINEAR
        ),
        dtype=np.float32,
    ) / 255.0
    return {
        "label": "疑似结节" if probability >= 0.5 else "未见明显结节",
        "probability": round(probability, 4),
        "confidence": round(probability if probability >= 0.5 else 1 - probability, 4),
        "preview_image": make_preview(patch),
        "heatmap_image": make_heatmap(resized, bundle.weights),
        "model_metrics": bundle.metrics,
    }


def predict_volume(mhd_bytes: bytes, raw_bytes: bytes) -> dict[str, Any]:
    bundle = load_model_bundle()
    meta = load_uploaded_meta_image(mhd_bytes, raw_bytes)
    return scan_volume_for_nodule(meta.volume, bundle)
