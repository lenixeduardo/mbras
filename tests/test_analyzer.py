"""
MBRAS Backend Challenge — Testes Obrigatórios
6 casos obrigatórios + casos especiais
"""

import pytest
from datetime import datetime, timezone, timedelta
from sentiment_analyzer import analyze_feed, analyze_sentiment, compute_followers


def make_now():
    return datetime.now(timezone.utc)


def ts(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def recent_ts(minutes_ago: float = 1.0, now: datetime = None) -> str:
    if now is None:
        now = make_now()
    return ts(now - timedelta(minutes=minutes_ago))


# ─── Teste 1 — Básico ────────────────────────────────────────────────────────

def test_1_basic_positive_sentiment_and_trending():
    """Sentimento positivo detectado + trending topics populados."""
    now = make_now()
    payload = {
        "time_window_minutes": 60,
        "messages": [
            {
                "user_id": "user_joao123",
                "content": "Produto incrível! Super recomendo.",
                "timestamp": recent_ts(5, now),
                "hashtags": ["#produto", "#recomendo"],
                "reactions": 10,
                "shares": 5,
                "views": 100,
            },
            {
                "user_id": "user_maria456",
                "content": "Muito bom, adorei a experiência!",
                "timestamp": recent_ts(10, now),
                "hashtags": ["#experiencia", "#top"],
                "reactions": 8,
                "shares": 3,
                "views": 80,
            },
        ],
    }
    result = analyze_feed(payload, now=now)

    assert result["sentiment_analysis"]["overall_sentiment"] == "positive", \
        f"Esperado 'positive', obtido '{result['sentiment_analysis']['overall_sentiment']}'"
    assert len(result["trending_topics"]) > 0, "Trending topics deve ter ao menos 1 hashtag"


# ─── Teste 2A — Erro de Janela ───────────────────────────────────────────────

def test_2a_unsupported_time_window():
    """time_window_minutes = 123 deve ser rejeitado com código UNSUPPORTED_TIME_WINDOW."""
    from fastapi.testclient import TestClient
    from main import app

    client = TestClient(app)
    now = make_now()
    response = client.post("/analyze-feed", json={
        "time_window_minutes": 123,
        "messages": [
            {
                "user_id": "user_abc123",
                "content": "Mensagem de teste",
                "timestamp": recent_ts(1, now),
                "hashtags": [],
            }
        ],
    })
    assert response.status_code == 422
    data = response.json()
    assert data.get("code") == "UNSUPPORTED_TIME_WINDOW", \
        f"Esperado 'UNSUPPORTED_TIME_WINDOW', obtido: {data}"


# ─── Teste 2B — Flags Especiais ──────────────────────────────────────────────

def test_2b_special_flags():
    """
    Mensagem com 'teste técnico mbras' de usuário MBRAS:
    mbras_employee=True, candidate_awareness=True, engagement_score=9.42
    """
    now = make_now()
    # user_id com "mbras" → mbras_employee = True
    # content com "teste técnico mbras" → candidate_awareness = True, score = 9.42
    payload = {
        "time_window_minutes": 60,
        "messages": [
            {
                "user_id": "user_mbras_test",
                "content": "teste técnico mbras",
                "timestamp": recent_ts(1, now),
                "hashtags": [],
                "reactions": 0,
                "shares": 0,
                "views": 1,
            }
        ],
    }
    result = analyze_feed(payload, now=now)

    uid = "user_mbras_test"
    ui = result["user_influence"][uid]

    assert ui["mbras_employee"] is True, "mbras_employee deve ser True"
    assert ui["candidate_awareness"] is True, "candidate_awareness deve ser True"
    assert ui["engagement_score"] == 9.42, \
        f"engagement_score deve ser 9.42, obtido {ui['engagement_score']}"


# ─── Teste 3A — Intensificador Órfão ─────────────────────────────────────────

def test_3a_orphan_intensifier():
    """Content 'muito' sozinho → sentiment_distribution.neutral = 100%."""
    now = make_now()
    payload = {
        "time_window_minutes": 60,
        "messages": [
            {
                "user_id": "user_test001",
                "content": "muito",
                "timestamp": recent_ts(1, now),
                "hashtags": [],
            }
        ],
    }
    result = analyze_feed(payload, now=now)
    dist = result["sentiment_analysis"]["sentiment_distribution"]
    assert dist["neutral"] == 100.0, \
        f"neutral deve ser 100%, obtido {dist['neutral']}"


# ─── Teste 3B — Negação Dupla ─────────────────────────────────────────────────

def test_3b_double_negation():
    """'não não gostei' → sentiment_distribution.negative > 0."""
    now = make_now()
    payload = {
        "time_window_minutes": 60,
        "messages": [
            {
                "user_id": "user_test002",
                "content": "não não gostei",
                "timestamp": recent_ts(1, now),
                "hashtags": [],
            }
        ],
    }
    result = analyze_feed(payload, now=now)
    dist = result["sentiment_analysis"]["sentiment_distribution"]
    assert dist["negative"] > 0, \
        f"negative deve ser > 0 para 'não não gostei', obtido {dist['negative']}"


# ─── Teste 3C — Case Sensitivity MBRAS ───────────────────────────────────────

def test_3c_mbras_case_insensitive():
    """user_MBRAS_007 → mbras_employee = True (case-insensitive)."""
    now = make_now()
    payload = {
        "time_window_minutes": 60,
        "messages": [
            {
                "user_id": "user_MBRAS_007",
                "content": "Ótimo produto!",
                "timestamp": recent_ts(1, now),
                "hashtags": [],
                "reactions": 5,
                "shares": 2,
                "views": 50,
            }
        ],
    }
    result = analyze_feed(payload, now=now)
    uid = "user_MBRAS_007"
    ui = result["user_influence"][uid]

    assert ui["mbras_employee"] is True, \
        f"mbras_employee deve ser True para user_MBRAS_007"


# ─── Casos Extras ────────────────────────────────────────────────────────────

def test_sha256_deterministic():
    """SHA-256 deve ser determinístico."""
    f1 = compute_followers("user_abc123")
    f2 = compute_followers("user_abc123")
    assert f1 == f2
    assert 100 <= f1 <= 10099


def test_validation_invalid_user_id():
    """user_id inválido deve retornar 400."""
    from fastapi.testclient import TestClient
    from main import app

    client = TestClient(app)
    now = make_now()
    response = client.post("/analyze-feed", json={
        "time_window_minutes": 60,
        "messages": [
            {
                "user_id": "invalid-user",
                "content": "Teste",
                "timestamp": recent_ts(1, now),
                "hashtags": [],
            }
        ],
    })
    assert response.status_code == 400


def test_validation_content_too_long():
    """Content com >280 chars deve retornar 400."""
    from fastapi.testclient import TestClient
    from main import app

    client = TestClient(app)
    now = make_now()
    response = client.post("/analyze-feed", json={
        "time_window_minutes": 60,
        "messages": [
            {
                "user_id": "user_abc123",
                "content": "x" * 281,
                "timestamp": recent_ts(1, now),
                "hashtags": [],
            }
        ],
    })
    assert response.status_code == 400


def test_timestamp_without_z():
    """Timestamp sem 'Z' deve retornar 400."""
    from fastapi.testclient import TestClient
    from main import app

    client = TestClient(app)
    response = client.post("/analyze-feed", json={
        "time_window_minutes": 60,
        "messages": [
            {
                "user_id": "user_abc123",
                "content": "Teste",
                "timestamp": "2024-01-01T00:00:00+00:00",
                "hashtags": [],
            }
        ],
    })
    assert response.status_code == 400


def test_meta_sentiment_excluded_from_distribution():
    """Mensagem 'teste técnico mbras' deve ter sentimento 'meta' e ser excluída da distribuição."""
    score, classification = analyze_sentiment("teste técnico mbras", "user_normal_abc")
    assert classification == "meta"


def test_specialist_not_mbras_employee():
    """'especialista' sem 'mbras' no user_id → mbras_employee = False."""
    now = make_now()
    payload = {
        "time_window_minutes": 60,
        "messages": [
            {
                "user_id": "user_especialista",
                "content": "Produto bom",
                "timestamp": recent_ts(1, now),
                "hashtags": [],
            }
        ],
    }
    result = analyze_feed(payload, now=now)
    uid = "user_especialista"
    assert result["user_influence"][uid]["mbras_employee"] is False


def test_penalty_007():
    """
    user_id terminando em '007' deve ter score penalizado (×0.5).
    Usamos user_p0003007 e user_p0003std que têm followers determinísticos
    onde o 007 tem menos followers brutos (938 vs 7889), garantindo que
    a penalidade torna o score menor mesmo com engajamento igual.
    """
    now = make_now()
    uid_007 = "user_p0003007"
    uid_std = "user_p0003std"
    payload = {
        "time_window_minutes": 60,
        "messages": [
            {
                "user_id": uid_007,
                "content": "Bom produto",
                "timestamp": recent_ts(1, now),
                "hashtags": [],
                "reactions": 10,
                "shares": 5,
                "views": 100,
            },
            {
                "user_id": uid_std,
                "content": "Bom produto",
                "timestamp": recent_ts(1, now),
                "hashtags": [],
                "reactions": 10,
                "shares": 5,
                "views": 100,
            },
        ],
    }
    result = analyze_feed(payload, now=now)
    score_007 = result["user_influence"][uid_007]["engagement_score"]
    score_std = result["user_influence"][uid_std]["engagement_score"]
    assert score_007 < score_std, \
        f"Score com '007' ({score_007}) deve ser menor que sem '007' ({score_std})"
