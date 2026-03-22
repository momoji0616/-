from __future__ import annotations

import json
from contextlib import asynccontextmanager
from typing import Any, Dict, List

import numpy as np
from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from ai_service import ask_deepseek, ask_deepseek_with_context
from auth_dependencies import get_current_user, seed_default_admin
from clinical_service import (
    FEATURE_DEFINITIONS,
    clinical_dashboard_data,
    load_indicator_model,
    predict_indicator,
    save_dataset_preview,
    train_indicator_model,
)
from database import execute, fetch_all, fetch_one, init_db, utc_now
from model_service import MODEL_PATH, load_model_bundle, predict_volume, train_and_save_model
from multimodal_service import (
    REPORT_FEATURE_DEFINITIONS,
    load_text_model_bundle,
    load_mlp_model_bundle,
    load_fusion_model_bundle,
    predict_text,
    predict_report,
    predict_multimodal,
    train_all_multimodal_models,
)
from schemas import (
    ClinicalPredictPayload,
    ConsultPayload,
    LoginPayload,
    RegisterPayload,
    TextPredictPayload,
    ReportPredictPayload,
    MultimodalPredictPayload,
)
from security import create_token, hash_password, verify_password


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup logic
    print("Starting up...")
    try:
        init_db()
        seed_default_admin()
        save_dataset_preview()
        try:
            train_indicator_model(force=False)
            print("Clinical model loaded successfully")
        except Exception as e:
            print(f"Warning: Failed to load clinical model: {e}")
        try:
            train_all_multimodal_models(force=False)
            print("Multimodal models loaded successfully")
        except Exception as e:
            print(f"Warning: Failed to load multimodal models: {e}")
    except Exception as e:
        print(f"Error during startup: {e}")
    yield
    # Shutdown logic
    print("Shutting down...")


app = FastAPI(title="Lung Nodule System", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def health() -> Dict[str, Any]:
    clinical_ready = load_indicator_model()["metrics"]
    image_ready = MODEL_PATH.exists()
    return {
        "status": "ok",
        "clinical_model": clinical_ready,
        "image_model_ready": image_ready,
    }


@app.post("/auth/register")
def register(payload: RegisterPayload) -> Dict[str, Any]:
    existing = fetch_one("SELECT id FROM users WHERE username = %s", (payload.username,))
    if existing:
        raise HTTPException(status_code=409, detail="用户名已存在。")
    user_id = execute(
        "INSERT INTO users (username, password_hash, full_name, role, created_at) VALUES (%s, %s, %s, %s, %s)",
        (payload.username, hash_password(payload.password), payload.full_name, "user", utc_now()),
    )
    token = create_token(user_id, payload.username)
    return {
        "token": token,
        "user": {"id": user_id, "username": payload.username, "full_name": payload.full_name, "role": "user"},
    }


@app.post("/auth/login")
def login(payload: LoginPayload) -> Dict[str, Any]:
    user = fetch_one("SELECT * FROM users WHERE username = %s", (payload.username,))
    success = bool(user and verify_password(payload.password, user["password_hash"]))
    execute(
        "INSERT INTO login_audit (user_id, username, success, created_at) VALUES (%s, %s, %s, %s)",
        (user["id"] if user else None, payload.username, 1 if success else 0, utc_now()),
    )
    if not success:
        raise HTTPException(status_code=401, detail="用户名或密码错误。")
    token = create_token(user["id"], user["username"])
    return {
        "token": token,
        "user": {"id": user["id"], "username": user["username"], "full_name": user["full_name"], "role": user["role"]},
    }


@app.get("/auth/me")
def me(current_user: Dict[str, Any] = Depends(get_current_user)) -> Dict[str, Any]:
    return current_user


@app.get("/dashboard/summary")
def dashboard_summary(current_user: Dict[str, Any] = Depends(get_current_user)) -> Dict[str, Any]:
    user_count = fetch_one("SELECT COUNT(*) AS count FROM users")["count"]
    consult_count = fetch_one("SELECT COUNT(*) AS count FROM consult_messages")["count"]
    clinical_count = fetch_one("SELECT COUNT(*) AS count FROM clinical_predictions")["count"]
    image_count = fetch_one("SELECT COUNT(*) AS count FROM image_predictions")["count"]
    recent_consults = fetch_all(
        "SELECT question, provider, created_at FROM consult_messages ORDER BY id DESC LIMIT 5"
    )
    recent_predictions = fetch_all(
        "SELECT prediction_label, probability, created_at FROM clinical_predictions ORDER BY id DESC LIMIT 5"
    )
    return {
        "stats": {
            "users": user_count,
            "consults": consult_count,
            "clinical_predictions": clinical_count,
            "image_predictions": image_count,
        },
        "clinical_dataset": clinical_dashboard_data(),
        "image_model": load_model_bundle().metrics if MODEL_PATH.exists() else {"ready": False},
        "recent_consults": recent_consults,
        "recent_predictions": recent_predictions,
        "current_user": current_user,
    }


@app.get("/clinical/features")
def clinical_features() -> Dict[str, Any]:
    return {"features": FEATURE_DEFINITIONS, "model_metrics": load_indicator_model()["metrics"]}


@app.post("/clinical/train")
def clinical_train(force: bool = False, current_user: Dict[str, Any] = Depends(get_current_user)) -> Dict[str, Any]:
    metrics = train_indicator_model(force=force)
    return {"message": "结构化指标模型训练完成", "metrics": metrics, "operator": current_user["username"]}


@app.post("/clinical/predict")
def clinical_predict(payload: ClinicalPredictPayload, current_user: Dict[str, Any] = Depends(get_current_user)) -> Dict[str, Any]:
    result = predict_indicator(payload.values)
    execute(
        "INSERT INTO clinical_predictions (user_id, payload_json, prediction_label, probability, created_at) VALUES (%s, %s, %s, %s, %s)",
        (current_user["id"], json.dumps(payload.values, ensure_ascii=False), result["label"], result["probability"], utc_now()),
    )
    return result


@app.post("/ai/chat")
def ai_chat(payload: ConsultPayload, current_user: Dict[str, Any] = Depends(get_current_user)) -> Dict[str, Any]:
    response = ask_deepseek_with_context(payload.question, current_user["id"], payload.session_id)
    execute(
        "INSERT INTO consult_messages (user_id, session_id, question, answer, provider, created_at) VALUES (%s, %s, %s, %s, %s, %s)",
        (current_user["id"], response["session_id"], payload.question, response["answer"], response["provider"], utc_now()),
    )
    return response


@app.get("/ai/history")
def ai_history(current_user: Dict[str, Any] = Depends(get_current_user)) -> List[Dict[str, Any]]:
    return fetch_all(
        "SELECT id, session_id, question, answer, provider, created_at FROM consult_messages WHERE user_id = %s ORDER BY id DESC LIMIT 20",
        (current_user["id"],),
    )


@app.get("/ai/sessions")
def ai_sessions(current_user: Dict[str, Any] = Depends(get_current_user)) -> List[Dict[str, Any]]:
    """Get user's conversation sessions"""
    return fetch_all(
        "SELECT session_id, title, created_at, updated_at FROM conversation_sessions WHERE user_id = %s AND is_active = 1 ORDER BY updated_at DESC LIMIT 10",
        (current_user["id"],),
    )


@app.post("/ai/sessions/{session_id}/close")
def close_session(session_id: str, current_user: Dict[str, Any] = Depends(get_current_user)) -> Dict[str, Any]:
    """Close a conversation session"""
    execute(
        "UPDATE conversation_sessions SET is_active = 0 WHERE session_id = %s AND user_id = %s",
        (session_id, current_user["id"])
    )
    return {"message": "会话已关闭"}


@app.get("/ai/knowledge/search")
def search_knowledge(q: str) -> List[Dict[str, Any]]:
    """Search medical knowledge base"""
    from ai_service import search_medical_knowledge
    return search_medical_knowledge(q)


@app.get("/image/model-info")
def image_model_info() -> Dict[str, Any]:
    if not MODEL_PATH.exists():
        return {"ready": False}
    return {"ready": True, "metrics": load_model_bundle().metrics}


@app.post("/image/train")
def image_train(force: bool = False, current_user: Dict[str, Any] = Depends(get_current_user)) -> Dict[str, Any]:
    metrics = train_and_save_model(force=force)
    return {"message": "影像模型训练完成", "metrics": metrics, "operator": current_user["username"]}


@app.post("/image/predict")
async def image_predict(
    mhd_file: UploadFile = File(...),
    raw_file: UploadFile = File(...),
    current_user: Dict[str, Any] = Depends(get_current_user),
) -> Dict[str, Any]:
    if not mhd_file.filename.lower().endswith(".mhd") or not raw_file.filename.lower().endswith(".raw"):
        raise HTTPException(status_code=400, detail="请上传一对 .mhd 和 .raw 文件。")
    mhd_bytes = await mhd_file.read()
    raw_bytes = await raw_file.read()
    if not mhd_bytes or not raw_bytes:
        raise HTTPException(status_code=400, detail="上传文件为空。")
    result = predict_volume(mhd_bytes, raw_bytes)
    execute(
        "INSERT INTO image_predictions (user_id, file_name, prediction_label, probability, slice_index, metadata_json, created_at) VALUES (%s, %s, %s, %s, %s, %s, %s)",
        (
            current_user["id"],
            mhd_file.filename,
            result["label"],
            result["probability"],
            result["slice_index"],
            json.dumps({"patch_center": result["patch_center"]}, ensure_ascii=False),
            utc_now(),
        ),
    )
    return result


@app.get("/multimodal/features")
def multimodal_features() -> Dict[str, Any]:
    """Get multimodal features definitions"""
    return {
        "text_features": {"description": "既往病史文本特征"},
        "report_features": REPORT_FEATURE_DEFINITIONS,
        "image_features": {"description": "CT影像特征"},
    }


@app.post("/multimodal/train")
def multimodal_train(force: bool = False, current_user: Dict[str, Any] = Depends(get_current_user)) -> Dict[str, Any]:
    """Train all multimodal models"""
    metrics = train_all_multimodal_models(force=force)
    return {"message": "多模态模型训练完成", "metrics": metrics, "operator": current_user["username"]}


@app.get("/multimodal/text/model-info")
def text_model_info() -> Dict[str, Any]:
    """Get text model information"""
    try:
        model = load_text_model_bundle()
        return {"ready": True, "metrics": model.metrics}
    except Exception:
        return {"ready": False}


@app.post("/multimodal/text/predict")
def text_predict(payload: TextPredictPayload, current_user: Dict[str, Any] = Depends(get_current_user)) -> Dict[str, Any]:
    """Predict from medical history text"""
    result = predict_text(payload.text)
    attention_weights_clean = [
        {"token": item["token"], "weight": float(item["weight"])}
        for item in result["attention_weights"]
    ]
    execute(
        "INSERT INTO text_predictions (user_id, input_text, prediction_label, probability, metadata_json, created_at) VALUES (%s, %s, %s, %s, %s, %s)",
        (
            current_user["id"],
            payload.text,
            result["label"],
            result["probability"],
            json.dumps({"attention_weights": attention_weights_clean, "key_phrases": result["key_phrases"]}, ensure_ascii=False),
            utc_now(),
        ),
    )
    return result


@app.get("/multimodal/report/model-info")
def report_model_info() -> Dict[str, Any]:
    """Get report model information"""
    try:
        model = load_mlp_model_bundle()
        return {"ready": True, "metrics": model.metrics}
    except Exception:
        return {"ready": False}


@app.post("/multimodal/report/predict")
def report_predict(payload: ReportPredictPayload, current_user: Dict[str, Any] = Depends(get_current_user)) -> Dict[str, Any]:
    """Predict from lab report data"""
    result = predict_report(payload.values)
    execute(
        "INSERT INTO report_predictions (user_id, input_json, prediction_label, probability, metadata_json, created_at) VALUES (%s, %s, %s, %s, %s, %s)",
        (
            current_user["id"],
            json.dumps(payload.values, ensure_ascii=False),
            result["label"],
            result["probability"],
            json.dumps({"input_features": result["input_features"]}, ensure_ascii=False),
            utc_now(),
        ),
    )
    return result


@app.get("/multimodal/fusion/model-info")
def fusion_model_info() -> Dict[str, Any]:
    """Get fusion model information"""
    try:
        model = load_fusion_model_bundle()
        return {"ready": True, "metrics": model.metrics}
    except Exception:
        return {"ready": False}


@app.post("/multimodal/fusion/predict")
def fusion_predict(payload: MultimodalPredictPayload, current_user: Dict[str, Any] = Depends(get_current_user)) -> Dict[str, Any]:
    """Predict using multimodal fusion"""
    text_result = None
    report_result = None
    text_feature = None
    report_feature = None
    image_feature = None

    if payload.text:
        text_result = predict_text(payload.text)
        text_feature = text_result["feature_vector"]

    if payload.report_values:
        report_result = predict_report(payload.report_values)
        report_feature = report_result["feature_vector"]

    if payload.image_features:
        image_feature = np.array(payload.image_features, dtype=np.float32)

    result = predict_multimodal(text_feature, report_feature, image_feature)

    modal_predictions = {}
    if text_result:
        modal_predictions["text"] = {
            "label": text_result["label"],
            "probability": text_result["probability"]
        }
    if report_result:
        modal_predictions["lab"] = {
            "label": report_result["label"],
            "probability": report_result["probability"]
        }

    confidence_score = result.get("confidence", 0.5)
    if confidence_score >= 0.8:
        confidence_level = "高"
    elif confidence_score >= 0.5:
        confidence_level = "中"
    else:
        confidence_level = "低"

    modal_weights = {
        "clinical": 0.35,
        "text": result["modal_weights"].get("text", 0.25),
        "lab": result["modal_weights"].get("report", 0.20),
        "image": result["modal_weights"].get("image", 0.20),
    }
    total = sum(modal_weights.values())
    modal_weights = {k: v / total for k, v in modal_weights.items()}

    result["modal_weights"] = modal_weights
    result["modal_predictions"] = modal_predictions
    result["confidence_score"] = confidence_score
    result["confidence_level"] = confidence_level

    execute(
        "INSERT INTO multimodal_predictions (user_id, text_used, report_used, image_used, prediction_label, probability, metadata_json, created_at) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
        (
            current_user["id"],
            1 if payload.text else 0,
            1 if payload.report_values else 0,
            1 if payload.image_features else 0,
            result["label"],
            result["probability"],
            json.dumps({
                "modal_weights": result["modal_weights"],
                "modal_contributions": result.get("modal_contributions", {}),
            }, ensure_ascii=False),
            utc_now(),
        ),
    )
    return result


@app.get("/multimodal/dashboard")
def multimodal_dashboard(current_user: Dict[str, Any] = Depends(get_current_user)) -> Dict[str, Any]:
    """Get multimodal dashboard statistics"""
    text_count = fetch_one("SELECT COUNT(*) AS count FROM text_predictions")["count"]
    report_count = fetch_one("SELECT COUNT(*) AS count FROM report_predictions")["count"]
    multimodal_count = fetch_one("SELECT COUNT(*) AS count FROM multimodal_predictions")["count"]

    recent_text = fetch_all(
        "SELECT prediction_label, probability, created_at FROM text_predictions ORDER BY id DESC LIMIT 5"
    )
    recent_report = fetch_all(
        "SELECT prediction_label, probability, created_at FROM report_predictions ORDER BY id DESC LIMIT 5"
    )
    recent_multimodal = fetch_all(
        "SELECT prediction_label, probability, created_at FROM multimodal_predictions ORDER BY id DESC LIMIT 5"
    )

    return {
        "stats": {
            "text_predictions": text_count,
            "report_predictions": report_count,
            "multimodal_predictions": multimodal_count,
        },
        "recent_text": recent_text,
        "recent_report": recent_report,
        "recent_multimodal": recent_multimodal,
        "text_model": text_model_info(),
        "report_model": report_model_info(),
        "fusion_model": fusion_model_info(),
    }


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
