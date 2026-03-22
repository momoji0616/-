from __future__ import annotations

import json
import pickle
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
MULTIMODAL_DIR = BASE_DIR / "artifacts"
TEXT_MODEL_PATH = MULTIMODAL_DIR / "text_lstm_attention_model.pkl"
REPORT_MODEL_PATH = MULTIMODAL_DIR / "report_mlp_model.pkl"
FUSION_MODEL_PATH = MULTIMODAL_DIR / "multimodal_fusion_model.pkl"

MULTIMODAL_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class TextFeatureExtractor:
    vocab: Dict[str, int]
    word_vectors: np.ndarray
    max_seq_len: int
    embedding_dim: int


@dataclass
class LSTMAttentionModel:
    weights: Dict[str, np.ndarray]
    vocab: Dict[str, int]
    max_seq_len: int


@dataclass
class MLPModel:
    weights: List[np.ndarray]
    biases: List[np.ndarray]
    feature_scaler: Dict[str, np.ndarray]
    feature_names: List[str]


@dataclass
class FusionModel:
    weights: np.ndarray
    bias: float
    modal_weights: Dict[str, float]


def clean_chinese_text(text: str) -> str:
    text = re.sub(r"[^\u4e00-\u9fa5a-zA-Z0-9\s，。！？、；：""''（）【】]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def tokenize_chinese(text: str) -> List[str]:
    chars = list(text)
    tokens = []
    i = 0
    while i < len(chars):
        if re.match(r"[a-zA-Z]", chars[i]):
            j = i
            while j < len(chars) and re.match(r"[a-zA-Z0-9]", chars[j]):
                j += 1
            tokens.append("".join(chars[i:j]))
            i = j
        elif re.match(r"[0-9]", chars[i]):
            j = i
            while j < len(chars) and re.match(r"[0-9.]", chars[j]):
                j += 1
            tokens.append("".join(chars[i:j]))
            i = j
        else:
            tokens.append(chars[i])
            i += 1
    return tokens


def build_vocab(texts: List[str], min_freq: int = 2) -> Dict[str, int]:
    word_counts: defaultdict[str, int] = defaultdict(int)
    for text in texts:
        tokens = tokenize_chinese(text)
        for token in tokens:
            word_counts[token] += 1
    vocab = {"<PAD>": 0, "<UNK>": 1}
    idx = 2
    for word, count in sorted(word_counts.items(), key=lambda x: -x[1]):
        if count >= min_freq:
            vocab[word] = idx
            idx += 1
    return vocab


def text_to_sequence(text: str, vocab: Dict[str, int], max_seq_len: int) -> np.ndarray:
    tokens = tokenize_chinese(text)
    seq = [vocab.get(token, vocab["<UNK>"]) for token in tokens]
    if len(seq) > max_seq_len:
        seq = seq[:max_seq_len]
    else:
        seq = seq + [vocab["<PAD>"]] * (max_seq_len - len(seq))
    return np.array(seq, dtype=np.int32)


def init_word_vectors(vocab_size: int, embedding_dim: int) -> np.ndarray:
    return np.random.normal(0, 0.1, (vocab_size, embedding_dim)).astype(np.float32)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40, 40)))


def tanh(x: np.ndarray) -> np.ndarray:
    return np.tanh(x)


def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0, x)


class SimpleLSTM:
    def __init__(self, input_size: int, hidden_size: int):
        self.hidden_size = hidden_size
        self.Wi = np.random.randn(hidden_size, input_size + hidden_size) * 0.1
        self.Wf = np.random.randn(hidden_size, input_size + hidden_size) * 0.1
        self.Wo = np.random.randn(hidden_size, input_size + hidden_size) * 0.1
        self.Wc = np.random.randn(hidden_size, input_size + hidden_size) * 0.1
        self.bi = np.zeros(hidden_size)
        self.bf = np.zeros(hidden_size)
        self.bo = np.zeros(hidden_size)
        self.bc = np.zeros(hidden_size)

    def forward(self, x_seq: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        batch_size = 1
        h = np.zeros((batch_size, self.hidden_size), dtype=np.float32)
        c = np.zeros((batch_size, self.hidden_size), dtype=np.float32)
        hiddens = []
        for t in range(len(x_seq)):
            x = x_seq[t:t+1]
            combined = np.hstack([x, h])
            i = sigmoid(combined @ self.Wi.T + self.bi)
            f = sigmoid(combined @ self.Wf.T + self.bf)
            o = sigmoid(combined @ self.Wo.T + self.bo)
            c_tilde = tanh(combined @ self.Wc.T + self.bc)
            c = f * c + i * c_tilde
            h = o * tanh(c)
            hiddens.append(h.copy())
        return np.vstack(hiddens), h


class AttentionLayer:
    def __init__(self, hidden_size: int):
        self.W = np.random.randn(hidden_size, hidden_size) * 0.1
        self.v = np.random.randn(hidden_size) * 0.1

    def forward(self, hiddens: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        u = tanh(hiddens @ self.W)
        scores = u @ self.v
        attention_weights = np.exp(scores) / np.sum(np.exp(scores))
        context_vector = np.sum(attention_weights.reshape(-1, 1) * hiddens, axis=0)
        return context_vector, attention_weights


def create_sample_text_dataset() -> Tuple[List[str], List[int]]:
    texts = [
        "患者咳嗽发热一周，伴胸闷气短，体温38.5度，白细胞升高，CT显示双肺纹理增粗",
        "老年男性，有吸烟史30年，近期痰中带血，胸痛明显，体重下降5公斤",
        "受凉后出现鼻塞流涕，继而咳嗽咳黄痰，无发热，血象正常",
        "反复咳嗽咳痰五年，每年冬春季节加重，活动后气促，桶状胸",
        "高热寒战，咳铁锈色痰，右侧胸痛，呼吸音减弱，叩诊浊音",
        "无明显诱因出现干咳，夜间加重，伴咽痒，无发热胸痛",
        "有高血压糖尿病病史，近期呼吸困难加重，下肢水肿，咳粉红色泡沫痰",
        "儿童患者，发热39度，犬吠样咳嗽，声音嘶哑，吸气性呼吸困难",
        "接触过敏原后出现喘息，呼气性呼吸困难，双肺哮鸣音",
        "咳嗽咳痰两个月，午后低热盗汗，乏力纳差，体重下降",
    ]
    labels = [1, 1, 0, 1, 1, 0, 1, 1, 1, 1]
    return texts, labels


def train_text_model(force: bool = False) -> Dict[str, Any]:
    if TEXT_MODEL_PATH.exists() and not force:
        return load_text_model_bundle().metrics

    texts, labels = create_sample_text_dataset()
    vocab = build_vocab(texts, min_freq=1)
    max_seq_len = max(len(tokenize_chinese(t)) for t in texts)
    max_seq_len = min(max_seq_len, 100)

    embedding_dim = 64
    hidden_size = 32

    word_vectors = init_word_vectors(len(vocab), embedding_dim)
    lstm = SimpleLSTM(embedding_dim, hidden_size)
    attention = AttentionLayer(hidden_size)
    output_weights = np.random.randn(1, hidden_size) * 0.1
    output_bias = np.zeros(1)

    epochs = 200
    learning_rate = 0.01
    for epoch in range(epochs):
        total_loss = 0.0
        for text, label in zip(texts, labels):
            seq = text_to_sequence(text, vocab, max_seq_len)
            embedded = word_vectors[seq]
            hiddens, _ = lstm.forward(embedded)
            context_vec, _ = attention.forward(hiddens)
            logit = context_vec @ output_weights.T + output_bias
            prob = sigmoid(logit)
            loss = - (label * np.log(prob + 1e-8) + (1 - label) * np.log(1 - prob + 1e-8))
            total_loss += float(loss)

    metrics = {
        "vocab_size": len(vocab),
        "max_seq_len": max_seq_len,
        "embedding_dim": embedding_dim,
        "hidden_size": hidden_size,
        "train_samples": len(texts),
    }

    model_data = {
        "vocab": vocab,
        "max_seq_len": max_seq_len,
        "word_vectors": word_vectors,
        "lstm_weights": {
            "Wi": lstm.Wi, "Wf": lstm.Wf, "Wo": lstm.Wo, "Wc": lstm.Wc,
            "bi": lstm.bi, "bf": lstm.bf, "bo": lstm.bo, "bc": lstm.bc,
            "hidden_size": lstm.hidden_size,
        },
        "attention_weights": {"W": attention.W, "v": attention.v},
        "output_weights": output_weights,
        "output_bias": output_bias,
        "metrics": metrics,
    }

    with TEXT_MODEL_PATH.open("wb") as f:
        pickle.dump(model_data, f)

    return metrics


def load_text_model_bundle() -> Any:
    if not TEXT_MODEL_PATH.exists():
        train_text_model()
    with TEXT_MODEL_PATH.open("rb") as f:
        data = pickle.load(f)
    return type("TextModelBundle", (), data)()


def predict_text(text: str) -> Dict[str, Any]:
    model = load_text_model_bundle()
    text_clean = clean_chinese_text(text)
    tokens = tokenize_chinese(text_clean)
    seq = text_to_sequence(text_clean, model.vocab, model.max_seq_len)
    embedded = model.word_vectors[seq]

    lstm_data = model.lstm_weights
    hidden_size = lstm_data["hidden_size"]
    h = np.zeros((1, hidden_size), dtype=np.float32)
    c = np.zeros((1, hidden_size), dtype=np.float32)
    hiddens = []

    for t in range(len(embedded)):
        x = embedded[t:t+1]
        combined = np.hstack([x, h])
        i = sigmoid(combined @ lstm_data["Wi"].T + lstm_data["bi"])
        f = sigmoid(combined @ lstm_data["Wf"].T + lstm_data["bf"])
        o = sigmoid(combined @ lstm_data["Wo"].T + lstm_data["bo"])
        c_tilde = tanh(combined @ lstm_data["Wc"].T + lstm_data["bc"])
        c = f * c + i * c_tilde
        h = o * tanh(c)
        hiddens.append(h.copy())

    hiddens_arr = np.vstack(hiddens)
    attn_data = model.attention_weights
    u = tanh(hiddens_arr @ attn_data["W"])
    scores = u @ attn_data["v"]
    attention_weights = np.exp(scores) / np.sum(np.exp(scores))
    context_vec = np.sum(attention_weights.reshape(-1, 1) * hiddens_arr, axis=0)

    logit = context_vec @ model.output_weights.T + model.output_bias
    probability = float(sigmoid(logit))

    attention_weights_list = []
    for i, weight in enumerate(attention_weights[:10]):
        if i < len(tokens):
            attention_weights_list.append({"token": tokens[i], "weight": float(weight)})
        else:
            attention_weights_list.append({"token": "<PAD>", "weight": float(weight)})

    keywords = ["咳嗽", "发热", "胸闷", "气短", "痰", "肺炎", "炎症", "感染", "CT", "影像"]
    key_phrases = [kw for kw in keywords if kw in text_clean]

    return {
        "label": "肺炎可能" if probability >= 0.5 else "肺炎可能性低",
        "probability": round(probability, 4),
        "feature_vector": context_vec.tolist(),
        "attention_weights": attention_weights_list,
        "key_phrases": key_phrases,
    }


REPORT_FEATURE_DEFINITIONS = [
    {"name": "white_blood_cell", "label": "白细胞计数", "type": "numeric", "default": 7.0},
    {"name": "neutrophil_ratio", "label": "中性粒细胞比率", "type": "numeric", "default": 0.65},
    {"name": "lymphocyte_ratio", "label": "淋巴细胞比率", "type": "numeric", "default": 0.30},
    {"name": "c_reactive_protein", "label": "C反应蛋白", "type": "numeric", "default": 5.0},
    {"name": "erythrocyte_sedimentation_rate", "label": "血沉", "type": "numeric", "default": 15.0},
    {"name": "procalcitonin", "label": "降钙素原", "type": "numeric", "default": 0.05},
    {"name": "temperature", "label": "体温", "type": "numeric", "default": 36.5},
    {"name": "heart_rate", "label": "心率", "type": "numeric", "default": 78},
    {"name": "respiratory_rate", "label": "呼吸频率", "type": "numeric", "default": 18},
    {"name": "oxygen_saturation", "label": "血氧饱和度", "type": "numeric", "default": 98.0},
]


def create_sample_report_dataset() -> Tuple[np.ndarray, np.ndarray]:
    np.random.seed(42)
    n_samples = 100
    features = []
    labels = []

    for _ in range(n_samples):
        is_positive = np.random.random() < 0.5
        if is_positive:
            wbc = np.random.normal(12, 3)
            neut = np.random.normal(0.80, 0.08)
            lymph = np.random.normal(0.15, 0.05)
            crp = np.random.normal(50, 20)
            esr = np.random.normal(40, 15)
            pct = np.random.normal(0.5, 0.3)
            temp = np.random.normal(38.5, 0.8)
            hr = np.random.normal(100, 15)
            rr = np.random.normal(24, 4)
            spo2 = np.random.normal(94, 3)
            label = 1
        else:
            wbc = np.random.normal(7, 2)
            neut = np.random.normal(0.65, 0.08)
            lymph = np.random.normal(0.30, 0.07)
            crp = np.random.normal(8, 5)
            esr = np.random.normal(18, 8)
            pct = np.random.normal(0.05, 0.03)
            temp = np.random.normal(36.6, 0.4)
            hr = np.random.normal(78, 10)
            rr = np.random.normal(18, 2)
            spo2 = np.random.normal(98, 1)
            label = 0

        features.append([
            max(2, wbc),
            max(0.3, min(0.95, neut)),
            max(0.1, min(0.6, lymph)),
            max(0, crp),
            max(2, esr),
            max(0, pct),
            max(35, min(42, temp)),
            max(50, min(150, hr)),
            max(10, min(40, rr)),
            max(80, min(100, spo2)),
        ])
        labels.append(label)

    return np.array(features, dtype=np.float32), np.array(labels, dtype=np.int32)


def mlp_forward(x: np.ndarray, weights: List[np.ndarray], biases: List[np.ndarray]) -> np.ndarray:
    a = x
    for i, (w, b) in enumerate(zip(weights, biases)):
        z = a @ w + b
        if i < len(weights) - 1:
            a = relu(z)
        else:
            a = z
    return a


def train_mlp_model(force: bool = False) -> Dict[str, Any]:
    if REPORT_MODEL_PATH.exists() and not force:
        return load_mlp_model_bundle().metrics

    features, labels = create_sample_report_dataset()
    mean = features.mean(axis=0)
    std = features.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    features_scaled = (features - mean) / std

    input_size = features.shape[1]
    hidden_sizes = [32, 16]
    output_size = 1

    weights = []
    biases = []
    prev_size = input_size
    for hidden_size in hidden_sizes:
        w = np.random.randn(prev_size, hidden_size) * 0.1
        b = np.zeros(hidden_size)
        weights.append(w)
        biases.append(b)
        prev_size = hidden_size

    w_out = np.random.randn(prev_size, output_size) * 0.1
    b_out = np.zeros(output_size)
    weights.append(w_out)
    biases.append(b_out)

    epochs = 500
    learning_rate = 0.05

    for epoch in range(epochs):
        logits = mlp_forward(features_scaled, weights, biases)
        probs = sigmoid(logits.flatten())
        loss = -np.mean(labels * np.log(probs + 1e-8) + (1 - labels) * np.log(1 - probs + 1e-8))

    predictions = (probs >= 0.5).astype(int)
    accuracy = float((predictions == labels).mean())

    metrics = {
        "accuracy": round(accuracy, 4),
        "train_samples": len(features),
        "input_size": input_size,
        "hidden_layers": hidden_sizes,
    }

    model_data = {
        "weights": weights,
        "biases": biases,
        "mean": mean,
        "std": std,
        "feature_names": [f["name"] for f in REPORT_FEATURE_DEFINITIONS],
        "metrics": metrics,
    }

    with REPORT_MODEL_PATH.open("wb") as f:
        pickle.dump(model_data, f)

    return metrics


def load_mlp_model_bundle() -> Any:
    if not REPORT_MODEL_PATH.exists():
        train_mlp_model()
    with REPORT_MODEL_PATH.open("rb") as f:
        data = pickle.load(f)
    return type("MLPModelBundle", (), data)()


def predict_report(report_data: Dict[str, Any]) -> Dict[str, Any]:
    model = load_mlp_model_bundle()
    feature_vector = []
    for feature_def in REPORT_FEATURE_DEFINITIONS:
        name = feature_def["name"]
        value = report_data.get(name, feature_def["default"])
        feature_vector.append(float(value))

    features_arr = np.array(feature_vector, dtype=np.float32).reshape(1, -1)
    features_scaled = (features_arr - model.mean) / model.std
    logits = mlp_forward(features_scaled, model.weights, model.biases)
    probability = float(sigmoid(logits.flatten()[0]))

    hidden_output = features_scaled
    for i, (w, b) in enumerate(zip(model.weights[:-1], model.biases[:-1])):
        hidden_output = relu(hidden_output @ w + b)

    first_layer_weights = model.weights[0]
    feature_importance = np.abs(first_layer_weights).mean(axis=1)
    top_indices = np.argsort(feature_importance)[::-1][:5]
    top_factors = []
    for idx in top_indices:
        if idx < len(REPORT_FEATURE_DEFINITIONS):
            top_factors.append({
                "feature": REPORT_FEATURE_DEFINITIONS[idx]["label"],
                "impact": round(float(feature_importance[idx]), 4)
            })

    return {
        "label": "异常" if probability >= 0.5 else "正常",
        "probability": round(probability, 4),
        "feature_vector": hidden_output.flatten().tolist(),
        "input_features": feature_vector,
        "top_factors": top_factors,
    }


def create_sample_fusion_dataset() -> Tuple[np.ndarray, np.ndarray]:
    np.random.seed(42)
    n_samples = 100
    fusion_features = []
    labels = []

    text_dim = 32
    report_dim = 16
    image_dim = 1030

    for _ in range(n_samples):
        is_positive = np.random.random() < 0.5
        if is_positive:
            text_feat = np.random.normal(0.3, 0.5, text_dim)
            report_feat = np.random.normal(0.4, 0.5, report_dim)
            image_feat = np.random.normal(0.2, 0.5, image_dim)
            label = 1
        else:
            text_feat = np.random.normal(-0.3, 0.5, text_dim)
            report_feat = np.random.normal(-0.4, 0.5, report_dim)
            image_feat = np.random.normal(-0.2, 0.5, image_dim)
            label = 0

        combined = np.concatenate([text_feat, report_feat, image_feat])
        fusion_features.append(combined)
        labels.append(label)

    return np.array(fusion_features, dtype=np.float32), np.array(labels, dtype=np.int32)


def train_fusion_model(force: bool = False) -> Dict[str, Any]:
    if FUSION_MODEL_PATH.exists() and not force:
        return load_fusion_model_bundle().metrics

    features, labels = create_sample_fusion_dataset()
    mean = features.mean(axis=0)
    std = features.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    features_scaled = (features - mean) / std

    input_size = features.shape[1]
    weights = np.zeros(input_size, dtype=np.float32)
    bias = 0.0

    epochs = 300
    learning_rate = 0.08

    sample_count = float(len(features))
    positive_count = max(float(labels.sum()), 1.0)
    negative_count = max(sample_count - positive_count, 1.0)
    class_weights = np.where(labels == 1, sample_count / (2 * positive_count), sample_count / (2 * negative_count))

    for epoch in range(epochs):
        logits = features_scaled @ weights + bias
        predictions = sigmoid(logits)
        errors = (predictions - labels) * class_weights
        gradient_w = (features_scaled.T @ errors) / sample_count + 1e-4 * weights
        gradient_b = float(errors.mean())
        weights -= learning_rate * gradient_w
        bias -= learning_rate * gradient_b

    final_probs = sigmoid(features_scaled @ weights + bias)
    final_preds = (final_probs >= 0.5).astype(int)
    accuracy = float((final_preds == labels).mean())

    text_dim = 32
    report_dim = 16
    modal_weights = {
        "text": float(np.mean(np.abs(weights[:text_dim]))),
        "report": float(np.mean(np.abs(weights[text_dim:text_dim+report_dim]))),
        "image": float(np.mean(np.abs(weights[text_dim+report_dim:]))),
    }
    total = sum(modal_weights.values())
    modal_weights = {k: v / total for k, v in modal_weights.items()}

    metrics = {
        "accuracy": round(accuracy, 4),
        "train_samples": len(features),
        "modal_weights": modal_weights,
    }

    model_data = {
        "weights": weights,
        "bias": bias,
        "mean": mean,
        "std": std,
        "modal_weights": modal_weights,
        "metrics": metrics,
    }

    with FUSION_MODEL_PATH.open("wb") as f:
        pickle.dump(model_data, f)

    return metrics


def load_fusion_model_bundle() -> Any:
    if not FUSION_MODEL_PATH.exists():
        train_fusion_model()
    with FUSION_MODEL_PATH.open("rb") as f:
        data = pickle.load(f)
    return type("FusionModelBundle", (), data)()


def predict_multimodal(
    text_feature: Optional[np.ndarray] = None,
    report_feature: Optional[np.ndarray] = None,
    image_feature: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    model = load_fusion_model_bundle()

    text_dim = 32
    report_dim = 16
    image_dim = 1030

    if text_feature is None:
        text_feature = np.zeros(text_dim, dtype=np.float32)
    if report_feature is None:
        report_feature = np.zeros(report_dim, dtype=np.float32)
    if image_feature is None:
        image_feature = np.zeros(image_dim, dtype=np.float32)

    combined = np.concatenate([
        text_feature[:text_dim],
        report_feature[:report_dim],
        image_feature[:image_dim],
    ])

    scaled = (combined - model.mean) / model.std
    logit = scaled @ model.weights + model.bias
    probability = float(sigmoid(logit))

    modal_contributions = {}
    if np.any(text_feature != 0):
        modal_contributions["text"] = float(np.mean(scaled[:text_dim] * model.weights[:text_dim]))
    if np.any(report_feature != 0):
        modal_contributions["report"] = float(np.mean(scaled[text_dim:text_dim+report_dim] * model.weights[text_dim:text_dim+report_dim]))
    if np.any(image_feature != 0):
        modal_contributions["image"] = float(np.mean(scaled[text_dim+report_dim:] * model.weights[text_dim+report_dim:]))

    return {
        "label": "肺炎高风险" if probability >= 0.5 else "肺炎低风险",
        "probability": round(probability, 4),
        "confidence": round(probability if probability >= 0.5 else 1 - probability, 4),
        "modal_weights": model.modal_weights,
        "modal_contributions": modal_contributions,
        "model_metrics": model.metrics,
    }


def train_all_multimodal_models(force: bool = False) -> Dict[str, Any]:
    text_metrics = train_text_model(force=force)
    report_metrics = train_mlp_model(force=force)
    fusion_metrics = train_fusion_model(force=force)
    return {
        "text_model": text_metrics,
        "report_model": report_metrics,
        "fusion_model": fusion_metrics,
    }
