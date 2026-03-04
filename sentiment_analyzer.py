"""
MBRAS Backend Challenge — Sentiment Analyzer
Implementação determinística de análise de sentimento, influência e trending topics.
"""

import hashlib
import math
import unicodedata
import re
from datetime import datetime, timezone, timedelta
from collections import defaultdict
from typing import Optional


# ─── Lexicons ────────────────────────────────────────────────────────────────

POSITIVE_WORDS = {
    "bom", "boa", "ótimo", "ótima", "excelente", "maravilhoso", "maravilhosa",
    "incrível", "fantástico", "fantástica", "adorei", "amei", "gostei", "perfeito",
    "perfeita", "lindo", "linda", "feliz", "alegre", "satisfeito", "satisfeita",
    "top", "show", "demais", "legal", "bacana", "positivo", "positiva",
    "love", "great", "good", "best", "amazing", "wonderful", "excellent",
    "awesome", "fantastic", "beautiful", "happy", "perfect",
}

NEGATIVE_WORDS = {
    "ruim", "péssimo", "péssima", "terrível", "horrível", "detestei", "odiei",
    "não gostei", "triste", "decepcionante", "decepcionado", "decepcionada",
    "chateado", "chateada", "frustrante", "frustrado", "frustrada", "feio", "feia",
    "mal", "mau", "lixo", "horrendo", "horrenda", "pior", "bad", "worst",
    "terrible", "horrible", "hate", "ugly", "sad", "awful", "disappointing",
    "negative",
}

INTENSIFIERS = {
    "muito", "super", "bastante", "extremamente", "incrivelmente",
    "absurdamente", "demais", "ultra", "mega", "hiper",
    "very", "extremely", "incredibly", "super", "highly",
}

NEGATIONS = {
    "não", "nao", "nunca", "jamais", "nem", "neither",
    "no", "not", "never",
}


# Pre-compute normalized lexicons (NFKD ascii lowercase) for matching
def _nfkd(w: str) -> str:
    import unicodedata as _ud
    return _ud.normalize("NFKD", w).encode("ascii", "ignore").decode("ascii").lower()

POSITIVE_WORDS_NORM = {_nfkd(w) for w in POSITIVE_WORDS}
NEGATIVE_WORDS_NORM = {_nfkd(w) for w in NEGATIVE_WORDS}
INTENSIFIERS_NORM = {_nfkd(w) for w in INTENSIFIERS}
NEGATIONS_NORM = {_nfkd(w) for w in NEGATIONS}


# ─── Normalização ────────────────────────────────────────────────────────────

def normalize_nfkd(text: str) -> str:
    """Normaliza para NFKD removendo diacríticos para matching no lexicon."""
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii").lower()


def tokenize(content: str) -> list[str]:
    """
    Tokeniza o conteúdo preservando tokens originais.
    Hashtags são mantidas mas excluídas da análise de lexicon.
    """
    tokens = re.findall(r"#\S+|\S+", content)
    return tokens


def clean_token(token: str) -> str:
    """Remove pontuação ao redor da palavra para lookup no lexicon."""
    return re.sub(r"^[^\w#áéíóúàâêôãõçüñ]+|[^\w#áéíóúàâêôãõçüñ]+$", "", token, flags=re.UNICODE)


# ─── Análise de Sentimento ───────────────────────────────────────────────────

def analyze_sentiment(content: str, user_id: str) -> tuple[float, str]:
    """
    Retorna (score, classification).
    Ordem: Intensificador → Negação (escopo 3) → Regra MBRAS (×2 positivos).
    """
    # Caso meta
    if "teste técnico mbras" in content.lower():
        return 0.0, "meta"

    tokens_original = tokenize(content)
    # Filtra hashtags para análise de lexicon e remove pontuação
    tokens_for_lexicon = [clean_token(t) for t in tokens_original if not t.startswith("#")]
    tokens_normalized = [normalize_nfkd(t) for t in tokens_for_lexicon]

    is_mbras = "mbras" in user_id.lower()

    scores = []
    i = 0
    while i < len(tokens_normalized):
        tok = tokens_normalized[i]

        if tok in INTENSIFIERS_NORM:
            # Intensificador órfão (sem palavra de sentimento seguinte dentro do escopo)
            # Verifica próximos tokens (excluindo outros intensificadores)
            found_sentiment = False
            for j in range(i + 1, min(i + 4, len(tokens_normalized))):
                next_tok = tokens_normalized[j]
                if next_tok in POSITIVE_WORDS_NORM or next_tok in NEGATIVE_WORDS_NORM:
                    found_sentiment = True
                    break
                if next_tok in NEGATIONS_NORM:
                    break
            if not found_sentiment:
                i += 1
                continue
            # Não adiciona score para o intensificador em si
            i += 1
            continue

        if tok in POSITIVE_WORDS_NORM or tok in NEGATIVE_WORDS_NORM:
            base_score = 1.0 if tok in POSITIVE_WORDS_NORM else -1.0

            # Olha para trás: há intensificador no token anterior?
            intensity_mult = 1.0
            if i > 0 and tokens_normalized[i - 1] in INTENSIFIERS_NORM:
                intensity_mult = 1.5

            # Olha para trás: há negação nos 3 tokens anteriores?
            negation_mult = 1.0
            for k in range(max(0, i - 3), i):
                if tokens_normalized[k] in NEGATIONS_NORM:
                    negation_mult = -1.0
                    break

            word_score = base_score * intensity_mult * negation_mult

            # Regra MBRAS: ×2 se positivo e usuário MBRAS
            if is_mbras and word_score > 0:
                word_score *= 2.0

            scores.append(word_score)

        i += 1

    if not scores:
        return 0.0, "neutral"

    total = sum(scores)
    final_score = total / len(tokens_for_lexicon) if tokens_for_lexicon else 0.0

    if final_score > 0.1:
        classification = "positive"
    elif final_score < -0.1:
        classification = "negative"
    else:
        classification = "neutral"

    return final_score, classification


# ─── Influência de Usuários ──────────────────────────────────────────────────

PHI = (1 + math.sqrt(5)) / 2  # Golden ratio


def compute_followers(user_id: str) -> int:
    """SHA-256 determinístico sobre string exata do user_id."""
    h = hashlib.sha256(user_id.encode()).hexdigest()
    return (int(h, 16) % 10000) + 100


def compute_engagement_rate(messages: list[dict], user_id: str, now: datetime) -> float:
    """
    Calcula engagement rate: (reactions + shares) / views na janela temporal.
    Ajuste Golden Ratio se interações múltiplas de 7.
    """
    user_msgs = [m for m in messages if m["user_id"] == user_id]
    if not user_msgs:
        return 0.0

    total_reactions = sum(m.get("reactions", 0) for m in user_msgs)
    total_shares = sum(m.get("shares", 0) for m in user_msgs)
    total_views = sum(m.get("views", 1) for m in user_msgs)

    if total_views == 0:
        return 0.0

    rate = (total_reactions + total_shares) / total_views

    # Ajuste Golden Ratio: se total de interações é múltiplo de 7
    total_interactions = total_reactions + total_shares
    if total_interactions > 0 and total_interactions % 7 == 0:
        rate = rate * (1 + 1 / PHI)

    return rate


def compute_influence_score(user_id: str, messages: list[dict], now: datetime) -> tuple[float, bool, bool]:
    """
    Retorna (score, mbras_employee, candidate_awareness).
    """
    followers = compute_followers(user_id)
    engagement = compute_engagement_rate(messages, user_id, now)

    score = (followers * 0.4) + (engagement * 0.6)

    # Penalidade: user_id terminando em "007"
    if user_id.endswith("007"):
        score *= 0.5

    is_mbras = "mbras" in user_id.lower()

    # Bônus MBRAS
    if is_mbras:
        score += 2.0

    # Flags
    mbras_employee = is_mbras

    # candidate_awareness: alguma mensagem do usuário contém "teste técnico mbras"
    candidate_awareness = any(
        "teste técnico mbras" in m["content"].lower()
        for m in messages
        if m["user_id"] == user_id
    )

    if candidate_awareness:
        score = 9.42

    return score, mbras_employee, candidate_awareness


# ─── Trending Topics ─────────────────────────────────────────────────────────

def compute_trending_topics(messages: list[dict], now: datetime) -> list[str]:
    """Top 5 hashtags por peso temporal + sentimento."""
    weights: dict[str, float] = defaultdict(float)
    raw_counts: dict[str, int] = defaultdict(int)
    sentiment_weights: dict[str, float] = defaultdict(float)

    for msg in messages:
        ts = parse_timestamp(msg["timestamp"])
        minutes_since = max((now - ts).total_seconds() / 60, 0.01)
        time_weight = 1 + (1 / minutes_since)

        _, sentiment = analyze_sentiment(msg["content"], msg["user_id"])

        if sentiment == "positive":
            sent_mod = 1.2
        elif sentiment == "negative":
            sent_mod = 0.8
        else:
            sent_mod = 1.0

        for tag in msg.get("hashtags", []):
            if not tag.startswith("#"):
                continue
            tag_len = len(tag) - 1  # sem o '#'
            if tag_len > 8:
                long_factor = math.log10(tag_len) / math.log10(8)
            else:
                long_factor = 1.0

            w = time_weight * sent_mod * long_factor
            weights[tag] += w
            raw_counts[tag] += 1
            sentiment_weights[tag] += sent_mod

    if not weights:
        return []

    # Ordenação: peso desc → frequência bruta desc → peso sentimento desc → lexicográfico asc
    sorted_tags = sorted(
        weights.keys(),
        key=lambda t: (-weights[t], -raw_counts[t], -sentiment_weights[t], t)
    )

    return sorted_tags[:5]


# ─── Detecção de Anomalias ───────────────────────────────────────────────────

def detect_anomalies(messages: list[dict]) -> list[dict]:
    """Detecta burst, alternância e synchronized posting."""
    anomalies = []

    # Agrupa por usuário
    by_user: dict[str, list[dict]] = defaultdict(list)
    for msg in messages:
        by_user[msg["user_id"]].append(msg)

    for user_id, user_msgs in by_user.items():
        user_msgs_sorted = sorted(user_msgs, key=lambda m: parse_timestamp(m["timestamp"]))

        # Burst: >10 mensagens em qualquer janela de 5 minutos
        timestamps = [parse_timestamp(m["timestamp"]) for m in user_msgs_sorted]
        for i, ts in enumerate(timestamps):
            window_end = ts + timedelta(minutes=5)
            count = sum(1 for t in timestamps if ts <= t <= window_end)
            if count > 10:
                anomalies.append({
                    "type": "burst",
                    "user_id": user_id,
                    "message_count": count,
                })
                break

        # Alternância exata: padrão + - + - em ≥10 mensagens
        if len(user_msgs_sorted) >= 10:
            sentiments = []
            for msg in user_msgs_sorted:
                _, s = analyze_sentiment(msg["content"], user_id)
                if s in ("positive", "negative"):
                    sentiments.append(s)

            if len(sentiments) >= 10:
                alternating = True
                for i in range(1, len(sentiments)):
                    if sentiments[i] == sentiments[i - 1]:
                        alternating = False
                        break
                if alternating:
                    anomalies.append({
                        "type": "sentiment_alternation",
                        "user_id": user_id,
                    })

    # Synchronized posting: ≥3 mensagens com timestamps dentro de ±2 segundos
    all_ts = [(parse_timestamp(m["timestamp"]), m) for m in messages]
    all_ts.sort(key=lambda x: x[0])

    i = 0
    while i < len(all_ts):
        group = [all_ts[i]]
        j = i + 1
        while j < len(all_ts):
            if (all_ts[j][0] - all_ts[i][0]).total_seconds() <= 4:  # ±2s = 4s window
                group.append(all_ts[j])
                j += 1
            else:
                break

        # Checa se há pelo menos 3 mensagens dentro de ±2s entre si
        sync_group = []
        for k in range(len(group)):
            for l in range(k + 1, len(group)):
                if abs((group[k][0] - group[l][0]).total_seconds()) <= 2:
                    if group[k] not in sync_group:
                        sync_group.append(group[k])
                    if group[l] not in sync_group:
                        sync_group.append(group[l])

        if len(sync_group) >= 3:
            anomalies.append({
                "type": "synchronized_posting",
                "message_ids": [m[1].get("id", idx) for idx, m in enumerate(sync_group)],
                "timestamp_cluster": sync_group[0][0].isoformat(),
            })

        i = j if j > i else i + 1

    return anomalies


# ─── Helpers ─────────────────────────────────────────────────────────────────

def parse_timestamp(ts: str) -> datetime:
    """Parse RFC 3339 timestamp com sufixo Z."""
    if ts.endswith("Z"):
        ts = ts[:-1] + "+00:00"
    return datetime.fromisoformat(ts).astimezone(timezone.utc)


def compute_special_pattern(content: str) -> bool:
    """42 chars Unicode exatos + contém 'mbras'."""
    char_count = len(content)  # Unicode scalar values
    return char_count == 42 and "mbras" in content.lower()


# ─── Função Principal de Análise ─────────────────────────────────────────────

def analyze_feed(payload: dict, now: Optional[datetime] = None) -> dict:
    """
    Função pura de análise do feed.
    Recebe o payload validado e retorna o resultado.
    """
    if now is None:
        now = datetime.now(timezone.utc)

    time_window = payload["time_window_minutes"]

    # Regra de negócio: time_window_minutes == 123 não é suportado
    if time_window == 123:
        raise ValueError("UNSUPPORTED_TIME_WINDOW: time_window_minutes=123 não é suportado")
    all_messages = payload["messages"]

    # Filtra mensagens na janela temporal
    # Trunca microsegundos: timestamps RFC3339 têm precisão de segundos,
    # então o cutoff também deve ser truncado para o boundary ser inclusivo.
    now_s = now.replace(microsecond=0)
    cutoff = now_s - timedelta(minutes=time_window)
    future_limit = now_s + timedelta(seconds=5)

    messages = [
        m for m in all_messages
        if cutoff <= parse_timestamp(m["timestamp"]) <= future_limit
    ]

    # Análise de sentimento por mensagem
    sentiment_scores = []
    sentiment_counts = {"positive": 0, "negative": 0, "neutral": 0, "meta": 0}

    for msg in messages:
        score, classification = analyze_sentiment(msg["content"], msg["user_id"])
        sentiment_scores.append(score)
        sentiment_counts[classification] += 1

    non_meta = len(messages) - sentiment_counts["meta"]
    if non_meta > 0:
        dist = {
            "positive": round(sentiment_counts["positive"] / non_meta * 100, 2),
            "negative": round(sentiment_counts["negative"] / non_meta * 100, 2),
            "neutral": round(sentiment_counts["neutral"] / non_meta * 100, 2),
        }
    else:
        dist = {"positive": 0.0, "negative": 0.0, "neutral": 100.0}

    overall_score = sum(sentiment_scores) / len(sentiment_scores) if sentiment_scores else 0.0
    if overall_score > 0.1:
        overall_sentiment = "positive"
    elif overall_score < -0.1:
        overall_sentiment = "negative"
    else:
        overall_sentiment = "neutral"

    # Influência por usuário único
    unique_users = list({m["user_id"] for m in messages})
    user_influences = {}
    global_candidate_awareness = False
    global_mbras_employee = False

    for uid in unique_users:
        score, is_mbras, is_candidate = compute_influence_score(uid, messages, now)
        user_influences[uid] = {
            "engagement_score": round(score, 4),
            "mbras_employee": is_mbras,
            "candidate_awareness": is_candidate,
            "special_pattern": any(
                compute_special_pattern(m["content"])
                for m in messages if m["user_id"] == uid
            ),
        }
        if is_mbras:
            global_mbras_employee = True
        if is_candidate:
            global_candidate_awareness = True

    # Trending topics
    trending = compute_trending_topics(messages, now)

    # Anomalias
    anomalies = detect_anomalies(messages)

    # Monta resultado
    # Para payload com um único usuário, expõe flags no nível raiz
    first_uid = all_messages[0]["user_id"] if all_messages else None
    root_flags = user_influences.get(first_uid, {}) if first_uid else {}

    result = {
        "sentiment_analysis": {
            "overall_sentiment": overall_sentiment,
            "overall_score": round(overall_score, 4),
            "sentiment_distribution": dist,
            "message_count": len(messages),
        },
        "trending_topics": trending,
        "anomalies": anomalies,
        "user_influence": user_influences,
        # Flags globais (convenientes para os testes)
        "mbras_employee": root_flags.get("mbras_employee", False),
        "candidate_awareness": root_flags.get("candidate_awareness", False),
        "special_pattern": root_flags.get("special_pattern", False),
        "engagement_score": root_flags.get("engagement_score", 0.0),
    }

    return result
