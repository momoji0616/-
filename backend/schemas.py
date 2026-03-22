from __future__ import annotations

from typing import Any, Optional, Dict, List

from pydantic import BaseModel, Field


class RegisterPayload(BaseModel):
    username: str = Field(min_length=3, max_length=30)
    password: str = Field(min_length=6, max_length=128)
    full_name: str = Field(min_length=2, max_length=40)


class LoginPayload(BaseModel):
    username: str
    password: str


class ConsultPayload(BaseModel):
    question: str = Field(min_length=2, max_length=1000)
    session_id: Optional[str] = None


class ClinicalPredictPayload(BaseModel):
    values: Dict[str, Any]


class TextPredictPayload(BaseModel):
    text: str = Field(min_length=2, max_length=2000)


class ReportPredictPayload(BaseModel):
    values: Dict[str, Any]


class MultimodalPredictPayload(BaseModel):
    text: Optional[str] = None
    report_values: Optional[Dict[str, Any]] = None
    image_features: Optional[List[float]] = None
