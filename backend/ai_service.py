from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv

# Load environment variables from .env file
env_path = Path(__file__).parent / ".env"
if env_path.exists():
    load_dotenv(env_path)

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1/chat/completions")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")

# Import database functions
from database import execute, fetch_all, fetch_one, utc_now


def _fallback_answer(question: str) -> str:
    lower_question = question.lower()
    if "结节" in question:
        return "肺结节是影像学上的描述，不等同于肺癌。通常需要结合结节大小、边缘、密度、随访时间和医生意见综合判断。"
    if "咳嗽" in question or "胸痛" in question or "呼吸" in question:
        return "持续咳嗽、胸痛、气促等症状需要结合病史、影像和肺功能检查判断，建议尽快线下呼吸科就诊。"
    if "ct" in lower_question or "影像" in question:
        return "胸部 CT 可用于发现结节、磨玻璃影和肺部感染灶，但最终诊断仍需医生结合临床资料。"
    return "当前系统还没有配置 DeepSeek API Key，已返回本地科普答案。你可以继续提问结节随访、CT 报告理解、肺功能指标等内容。"


def search_medical_knowledge(question: str) -> list[dict[str, Any]]:
    """Search medical knowledge base for relevant information"""
    # Extract keywords from question
    keywords = []
    common_keywords = [
        "结节", "磨玻璃", "GGO", "复查", "随访", "CT", "手术", "活检",
        "良性", "恶性", "肺癌", "咳嗽", "胸痛", "钙化", "消融", "戒烟"
    ]

    for keyword in common_keywords:
        if keyword in question:
            keywords.append(keyword)

    if not keywords:
        return []

    # Search knowledge base
    results = []
    for keyword in keywords:
        rows = fetch_all(
            "SELECT * FROM medical_knowledge WHERE keyword LIKE %s LIMIT 3",
            (f"%{keyword}%",)
        )
        results.extend(rows)

    # Remove duplicates
    seen_ids = set()
    unique_results = []
    for row in results:
        if row["id"] not in seen_ids:
            seen_ids.add(row["id"])
            unique_results.append(row)

    return unique_results[:3]  # Return top 3 results


def get_user_context(user_id: int) -> str:
    """Get user's recent prediction history for personalized advice"""
    # Get recent clinical predictions
    clinical = fetch_all(
        "SELECT prediction_label, probability, created_at FROM clinical_predictions WHERE user_id = %s ORDER BY id DESC LIMIT 3",
        (user_id,)
    )

    # Get recent image predictions
    image = fetch_all(
        "SELECT prediction_label, probability, created_at FROM image_predictions WHERE user_id = %s ORDER BY id DESC LIMIT 2",
        (user_id,)
    )

    context_parts = []

    if clinical:
        context_parts.append("用户最近的临床预测结果：")
        for pred in clinical:
            context_parts.append(f"- {pred['prediction_label']}（概率：{pred['probability']:.2%}）")

    if image:
        context_parts.append("用户最近的影像预测结果：")
        for pred in image:
            context_parts.append(f"- {pred['prediction_label']}（概率：{pred['probability']:.2%}）")

    return "\n".join(context_parts) if context_parts else ""


def get_or_create_session(user_id: int, session_id: Optional[str] = None) -> str:
    """Get existing session or create a new one"""
    if session_id:
        # Check if session exists and is active
        session = fetch_one(
            "SELECT * FROM conversation_sessions WHERE session_id = %s AND user_id = %s AND is_active = 1",
            (session_id, user_id)
        )
        if session:
            # Update session timestamp
            execute(
                "UPDATE conversation_sessions SET updated_at = %s WHERE session_id = %s",
                (utc_now(), session_id)
            )
            return session_id

    # Create new session
    new_session_id = str(uuid.uuid4())
    execute(
        "INSERT INTO conversation_sessions (user_id, session_id, title, created_at, updated_at, is_active) VALUES (%s, %s, %s, %s, %s, %s)",
        (user_id, new_session_id, "新对话", utc_now(), utc_now(), 1)
    )
    return new_session_id


def get_conversation_history(session_id: str, limit: int = 5) -> list[dict[str, str]]:
    """Get recent conversation history for context"""
    messages = fetch_all(
        "SELECT question, answer FROM consult_messages WHERE session_id = %s ORDER BY id DESC LIMIT %s",
        (session_id, limit)
    )

    # Reverse to get chronological order
    messages = list(reversed(messages))

    # Convert to chat format
    history = []
    for msg in messages:
        history.append({"role": "user", "content": msg["question"]})
        history.append({"role": "assistant", "content": msg["answer"]})

    return history


def build_enhanced_prompt(question: str, knowledge: list[dict[str, Any]], user_context: str) -> str:
    """Build enhanced system prompt with knowledge and context"""
    base_prompt = "你是肺部结节诊疗系统中的医学科普助手。你的职责是提供专业、准确、易懂的医学科普信息。"

    guidelines = """
回答要求：
1. 基于权威医学指南和文献
2. 语言简洁、通俗易懂
3. 不做确诊，强调需要医生综合判断
4. 提醒用户必要时线下就医
5. 如果涉及用户的预测结果，给出个性化建议
"""

    knowledge_text = ""
    if knowledge:
        knowledge_text = "\n\n相关医学知识参考：\n"
        for i, item in enumerate(knowledge, 1):
            knowledge_text += f"{i}. 【{item['category']}】{item['content']}"
            if item.get('reference'):
                knowledge_text += f"（参考：{item['reference']}）"
            knowledge_text += "\n"

    context_text = ""
    if user_context:
        context_text = f"\n\n用户背景信息：\n{user_context}\n"

    return base_prompt + guidelines + knowledge_text + context_text


def ask_deepseek_with_context(
    question: str,
    user_id: int,
    session_id: Optional[str] = None
) -> dict[str, Any]:
    """Ask DeepSeek with conversation context and knowledge base"""

    # Get or create session
    active_session_id = get_or_create_session(user_id, session_id)

    # Search knowledge base
    knowledge = search_medical_knowledge(question)

    # Get user context
    user_context = get_user_context(user_id)

    # Get conversation history
    history = get_conversation_history(active_session_id, limit=5)

    # Build enhanced system prompt
    system_prompt = build_enhanced_prompt(question, knowledge, user_context)

    # If no API key, use fallback
    if not DEEPSEEK_API_KEY:
        answer = _fallback_answer(question)
        if knowledge:
            answer += "\n\n相关知识：\n" + knowledge[0]["content"]
        return {
            "answer": answer,
            "provider": "local-fallback",
            "session_id": active_session_id,
            "knowledge_used": len(knowledge)
        }

    # Build messages with context
    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(history)  # Add conversation history
    messages.append({"role": "user", "content": question})

    payload = {
        "model": DEEPSEEK_MODEL,
        "messages": messages,
        "temperature": 0.3,
    }

    request = urllib.request.Request(
        DEEPSEEK_BASE_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            body = json.loads(response.read().decode("utf-8"))
            answer = body["choices"][0]["message"]["content"]
            return {
                "answer": answer,
                "provider": "deepseek",
                "session_id": active_session_id,
                "knowledge_used": len(knowledge),
                "context_messages": len(history)
            }
    except urllib.error.HTTPError as e:
        error_body = e.read().decode("utf-8") if e.fp else "No error details"
        print(f"DeepSeek API HTTP Error {e.code}: {error_body}")
        answer = _fallback_answer(question)
        if knowledge:
            answer += "\n\n相关知识：\n" + knowledge[0]["content"]
        return {
            "answer": answer,
            "provider": "local-fallback",
            "session_id": active_session_id,
            "knowledge_used": len(knowledge)
        }
    except (urllib.error.URLError, KeyError, IndexError, TimeoutError, json.JSONDecodeError) as e:
        print(f"DeepSeek API Error: {type(e).__name__}: {e}")
        answer = _fallback_answer(question)
        if knowledge:
            answer += "\n\n相关知识：\n" + knowledge[0]["content"]
        return {
            "answer": answer,
            "provider": "local-fallback",
            "session_id": active_session_id,
            "knowledge_used": len(knowledge)
        }


# Keep backward compatibility
def ask_deepseek(question: str) -> dict[str, str]:
    """Legacy function for backward compatibility"""
    if not DEEPSEEK_API_KEY:
        return {"answer": _fallback_answer(question), "provider": "local-fallback"}

    payload = {
        "model": DEEPSEEK_MODEL,
        "messages": [
            {
                "role": "system",
                "content": "你是肺部结节系统中的医学科普助手。回答要简洁、稳妥，不要做确诊，提醒用户必要时线下就医。",
            },
            {"role": "user", "content": question},
        ],
        "temperature": 0.3,
    }
    request = urllib.request.Request(
        DEEPSEEK_BASE_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            body = json.loads(response.read().decode("utf-8"))
            answer = body["choices"][0]["message"]["content"]
            return {"answer": answer, "provider": "deepseek"}
    except urllib.error.HTTPError as e:
        error_body = e.read().decode("utf-8") if e.fp else "No error details"
        print(f"DeepSeek API HTTP Error {e.code}: {error_body}")
        return {"answer": _fallback_answer(question), "provider": "local-fallback"}
    except (urllib.error.URLError, KeyError, IndexError, TimeoutError, json.JSONDecodeError) as e:
        print(f"DeepSeek API Error: {type(e).__name__}: {e}")
        return {"answer": _fallback_answer(question), "provider": "local-fallback"}
