# 🚀 MBRAS — Sistema de Análise de Sentimentos em Tempo Real

API para análise de sentimentos, trending topics, influência de usuários e detecção de anomalias em feeds de mensagens.

## ⚡ Quickstart (5 comandos)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
pytest tests/test_analyzer.py -v
RUN_PERF=1 pytest tests/test_performance.py -v
```

> **Windows:** substitua `source .venv/bin/activate` por `.venv\Scripts\activate`

## 📡 Endpoint

```bash
curl -X POST http://localhost:8000/analyze-feed \
  -H 'Content-Type: application/json' \
  -d @examples/sample_request.json
```

## 🧪 Testes

| Comando | O que faz |
|---|---|
| `pytest tests/test_analyzer.py -v` | 6 casos obrigatórios + extras |
| `RUN_PERF=1 pytest tests/test_performance.py -v` | Performance (<200ms/1k msgs) |

## 📋 Validações

| Código | Condição |
|---|---|
| `400` | `user_id` fora do padrão, content >280 chars, timestamp sem `Z`, hashtag sem `#` |
| `422` | `time_window_minutes == 123` → `{"code": "UNSUPPORTED_TIME_WINDOW"}` |

## 🧠 Algoritmos

- **Sentimento:** Tokenização → Intensificador (×1.5) → Negação (escopo 3) → MBRAS (×2 positivos)
- **Influência:** SHA-256 determinístico + Golden Ratio + penalidade `007` + bônus MBRAS
- **Trending:** peso temporal `1 + 1/min` × modificador sentimento × fator logarítmico
- **Anomalias:** burst (>10 msgs/5min), synchronized posting (±2s), alternância +-+-

## 📁 Estrutura

```
├── sentiment_analyzer.py   # Lógica pura (função analyze_feed)
├── main.py                 # Servidor HTTP (stdlib + FastAPI opcional)
├── requirements.txt
├── conftest.py             # Fix de path para Windows
├── tests/
│   ├── test_analyzer.py    # 6 casos obrigatórios + extras
│   └── test_performance.py # Benchmarks (<200ms, ≤20MB)
└── examples/
    ├── sample_request.json
    └── edge_cases.json
```
