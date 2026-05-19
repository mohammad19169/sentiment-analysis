"""Flask REST inference service.

Endpoints
---------
GET  /health         -> {"status": "ok"}
POST /predict        -> {"text": "..."}            returns label + score
POST /batch          -> {"texts": ["...", "..."]} returns list of predictions
GET  /metrics        -> Prometheus-style plaintext metrics
"""
from __future__ import annotations
import logging
import os
import time
from collections import Counter
from pathlib import Path

from flask import Flask, jsonify, request
from flask_cors import CORS

from .config import MODEL_DIR
from .models.baseline import load_pickle, predict_proba

log = logging.getLogger(__name__)
app = Flask(__name__)
CORS(app)


# -----------------------------------------------------------------------------
_REQUEST_COUNT: Counter[str] = Counter()
_LATENCY_SUM: dict[str, float] = {"predict": 0.0, "batch": 0.0}


def _get_default_model():
    """Try DistilBERT first, fall back to LR baseline."""
    bert_dir = Path(MODEL_DIR) / "distilbert-imdb"
    if bert_dir.exists():
        from .models.transformer import predict_transformer
        return ("distilbert", lambda t: predict_transformer(t, bert_dir))
    lr_path = Path(MODEL_DIR) / "lr.pkl"
    if lr_path.exists():
        pipe = load_pickle("lr")
        return ("lr", lambda t: predict_proba(pipe, t))
    return ("none", None)


MODEL_NAME, _PREDICT = _get_default_model()
log.info("Loaded model: %s", MODEL_NAME)


# -----------------------------------------------------------------------------
@app.get("/health")
def health():
    return jsonify({"status": "ok", "model": MODEL_NAME})


@app.post("/predict")
def predict():
    if _PREDICT is None:
        return jsonify({"error": "no model available — train one first"}), 503
    payload = request.get_json(force=True) or {}
    text = (payload.get("text") or "").strip()
    if not text:
        return jsonify({"error": "field 'text' is required"}), 400
    t0 = time.perf_counter()
    label_id, score = _PREDICT(text[:4_000])
    latency = (time.perf_counter() - t0) * 1000

    _REQUEST_COUNT["predict"] += 1
    _LATENCY_SUM["predict"]   += latency
    log.info("predict label=%d score=%.3f latency=%.1fms", label_id, score, latency)
    return jsonify({
        "label":      "positive" if label_id == 1 else "negative",
        "label_id":   int(label_id),
        "score":      float(score),
        "latency_ms": round(latency, 1),
        "model":      MODEL_NAME,
    })


@app.post("/batch")
def batch():
    if _PREDICT is None:
        return jsonify({"error": "no model available"}), 503
    payload = request.get_json(force=True) or {}
    texts = payload.get("texts") or []
    if not isinstance(texts, list) or not texts:
        return jsonify({"error": "field 'texts' must be a non-empty list"}), 400
    t0 = time.perf_counter()
    results = []
    for t in texts:
        label_id, score = _PREDICT(t[:4_000])
        results.append({
            "label": "positive" if label_id == 1 else "negative",
            "label_id": int(label_id),
            "score": float(score),
        })
    latency = (time.perf_counter() - t0) * 1000
    _REQUEST_COUNT["batch"] += 1
    _LATENCY_SUM["batch"]   += latency
    return jsonify({"results": results, "latency_ms": round(latency, 1),
                    "model": MODEL_NAME, "n": len(results)})


@app.get("/metrics")
def metrics():
    """Prometheus-style plain-text exposition."""
    lines = ["# HELP sa_requests_total Total requests per endpoint",
             "# TYPE sa_requests_total counter"]
    for k, v in _REQUEST_COUNT.items():
        lines.append(f'sa_requests_total{{endpoint="{k}"}} {v}')
    lines.append("# HELP sa_latency_sum_ms Cumulative latency in ms")
    lines.append("# TYPE sa_latency_sum_ms counter")
    for k, v in _LATENCY_SUM.items():
        lines.append(f'sa_latency_sum_ms{{endpoint="{k}"}} {v:.2f}')
    return ("\n".join(lines) + "\n", 200, {"Content-Type": "text/plain"})


# -----------------------------------------------------------------------------
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "8080")))
