"""
MBRAS Backend Challenge — FastAPI Server
"""

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, field_validator, model_validator
from typing import Optional
import re
from datetime import datetime, timezone

from sentiment_analyzer import analyze_feed, parse_timestamp

app = FastAPI(
    title="MBRAS Sentiment Analysis API",
    description="Sistema de Análise de Sentimentos em Tempo Real",
    version="1.0.0",
)


# ─── Modelos Pydantic ────────────────────────────────────────────────────────

class Message(BaseModel):
    user_id: str
    content: str
    timestamp: str
    hashtags: Optional[list[str]] = []
    reactions: Optional[int] = 0
    shares: Optional[int] = 0
    views: Optional[int] = 1

    @field_validator("user_id")
    @classmethod
    def validate_user_id(cls, v: str) -> str:
        pattern = r"^user_[a-z0-9_]{3,}$"
        if not re.match(pattern, v, re.IGNORECASE):
            raise ValueError(f"user_id inválido: '{v}'. Deve seguir o padrão ^user_[a-z0-9_]{{3,}}$")
        return v

    @field_validator("content")
    @classmethod
    def validate_content(cls, v: str) -> str:
        if len(v) > 280:
            raise ValueError("content deve ter no máximo 280 caracteres Unicode")
        return v

    @field_validator("timestamp")
    @classmethod
    def validate_timestamp(cls, v: str) -> str:
        if not v.endswith("Z"):
            raise ValueError("timestamp deve seguir RFC 3339 com sufixo 'Z'")
        try:
            parse_timestamp(v)
        except Exception:
            raise ValueError(f"timestamp inválido: '{v}'")
        return v

    @field_validator("hashtags")
    @classmethod
    def validate_hashtags(cls, v: list) -> list:
        for tag in v:
            if not isinstance(tag, str) or not tag.startswith("#"):
                raise ValueError(f"hashtag inválida: '{tag}'. Deve iniciar com '#'")
        return v


class FeedRequest(BaseModel):
    messages: list[Message]
    time_window_minutes: float

    @field_validator("time_window_minutes")
    @classmethod
    def validate_time_window(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("time_window_minutes deve ser maior que 0")
        return v


# ─── Endpoint Principal ──────────────────────────────────────────────────────

@app.post("/analyze-feed")
async def analyze_feed_endpoint(request: FeedRequest):
    # Regra de negócio: time_window_minutes == 123
    if request.time_window_minutes == 123:
        return JSONResponse(
            status_code=422,
            content={"code": "UNSUPPORTED_TIME_WINDOW", "message": "Time window de 123 minutos não é suportado"},
        )

    payload = {
        "messages": [m.model_dump() for m in request.messages],
        "time_window_minutes": request.time_window_minutes,
    }

    now = datetime.now(timezone.utc)
    result = analyze_feed(payload, now=now)
    return result


# ─── Health Check ────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok"}


# ─── Handler de Erros de Validação ───────────────────────────────────────────

from fastapi.exceptions import RequestValidationError

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request, exc):
    return JSONResponse(
        status_code=400,
        content={"detail": str(exc.errors())},
    )
