"""SentiScan sarcasm detection service.

POST /sarcasm  {"texts": ["...", ...]}
-> {"predictions": [{"sarcasm": true, "confidence": 0.87}, ...]}
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import pipeline

MODEL_DIR = os.getenv("SARCASM_MODEL_DIR", "./sarcasm-model")
MAX_LEN = int(os.getenv("SARCASM_MAX_LEN", "128"))
BATCH = int(os.getenv("SARCASM_BATCH", "32"))

_clf = None


def _parse_scores(raw: Any) -> dict[str, float]:
    if isinstance(raw, list) and raw and isinstance(raw[0], list):
        raw = raw[0]
    return {str(item["label"]): float(item["score"]) for item in raw}


def _to_prediction(scores: dict[str, float]) -> dict[str, Any]:
    sarcastic_score = scores.get("sarcastic", scores.get("LABEL_1", 0.0))
    not_sarcastic_score = scores.get("not_sarcastic", scores.get("LABEL_0", 0.0))
    is_sarcastic = sarcastic_score > 0.5
    confidence = sarcastic_score if is_sarcastic else not_sarcastic_score
    return {"sarcasm": is_sarcastic, "confidence": round(confidence, 4)}


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _clf

    model_path = Path(MODEL_DIR)
    if not model_path.exists():
        raise RuntimeError(f"Model directory not found: {model_path.resolve()}")

    required_files = ("config.json", "model.safetensors", "tokenizer.json")
    missing = [name for name in required_files if not (model_path / name).exists()]
    if missing:
        raise RuntimeError(f"Model directory missing files: {', '.join(missing)}")

    _clf = pipeline(
        "text-classification",
        model=str(model_path),
        tokenizer=str(model_path),
        device=-1,
        top_k=None,
    )
    yield


app = FastAPI(title="SentiScan Sarcasm Service", lifespan=lifespan)


class SarcasmRequest(BaseModel):
    texts: list[str] = Field(default_factory=list)


@app.get("/")
async def root() -> dict[str, str]:
    return {"service": "sentiscan-sarcasm", "endpoints": "/health, /sarcasm"}


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok" if _clf is not None else "loading",
        "model": MODEL_DIR,
    }


@app.post("/sarcasm")
async def predict_sarcasm(body: SarcasmRequest) -> dict[str, Any]:
    if _clf is None:
        raise HTTPException(status_code=503, detail="Model is still loading")

    if not body.texts:
        return {"predictions": []}

    results = _clf(body.texts, truncation=True, max_length=MAX_LEN, batch_size=BATCH)
    predictions = [_to_prediction(_parse_scores(raw)) for raw in results]
    return {"predictions": predictions}
