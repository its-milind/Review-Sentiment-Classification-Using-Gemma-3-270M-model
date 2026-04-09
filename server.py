from __future__ import annotations

import os
from dataclasses import asdict
from pathlib import Path
from typing import Literal, Optional

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from src.gemma_sentiment import GemmaSentimentClassifier
from src.scrape import scrape_reviews


ROOT_DIR = Path(__file__).resolve().parent
INDEX_PATH = ROOT_DIR / "index.html"


app = FastAPI(title="Review Sentiment Analyzer", version="1.0")


class ScrapeRequest(BaseModel):
    url: str = Field(..., description="Amazon/Flipkart product URL or reviews URL")
    pages: int = Field(default=2, ge=1, le=10)
    max_reviews: int = Field(default=60, ge=10, le=400)
    use_selenium_fallback: bool = False
    selenium_headless: bool = True


class ReviewIn(BaseModel):
    title: Optional[str] = ""
    text: str


class PredictRequest(BaseModel):
    model_name_or_path: str = Field(default="google/gemma-3-270m")
    torch_dtype: Literal["fp32", "fp16", "bf16"] = "fp16"
    max_reviews: Optional[int] = Field(default=40, ge=1, le=200)
    reviews: list[ReviewIn]


_model_cache: dict[tuple[str, str], GemmaSentimentClassifier] = {}


def get_classifier(model_name_or_path: str, torch_dtype: str) -> GemmaSentimentClassifier:
    key = (model_name_or_path, torch_dtype)
    if key not in _model_cache:
        _model_cache[key] = GemmaSentimentClassifier(model_name_or_path, torch_dtype=torch_dtype)
    return _model_cache[key]


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    if not INDEX_PATH.exists():
        return "<h3>Missing index.html</h3>"
    return INDEX_PATH.read_text(encoding="utf-8")


@app.post("/api/scrape")
def api_scrape(req: ScrapeRequest) -> dict:
    try:
        res = scrape_reviews(
            req.url,
            pages=req.pages,
            max_reviews=req.max_reviews,
            use_selenium_fallback=req.use_selenium_fallback,
            selenium_headless=req.selenium_headless,
        )
        return {
            "reviews": [asdict(r) for r in res.reviews],
            "fetched_urls": res.fetched_urls,
            "warnings": res.warnings,
        }
    except ValueError as e:
        # Expected (unsupported URL, missing ASIN, etc.)
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Scrape error: {e}") from e


@app.post("/api/predict")
def api_predict(req: PredictRequest) -> dict:
    if not req.reviews:
        return {"predictions": []}

    try:
        clf = get_classifier(req.model_name_or_path, req.torch_dtype)
        limit = req.max_reviews if req.max_reviews is not None else len(req.reviews)
        limit = min(limit, len(req.reviews))

        predictions = []
        for i in range(limit):
            r = req.reviews[i]
            review_text = (str(r.title or "") + "\n" + str(r.text or "")).strip()
            pred = clf.predict(review_text)
            predictions.append(
                {
                    "index": i,
                    "label": pred.label,
                    "explanation": pred.explanation,
                    "raw_text": pred.raw_text,
                }
            )
        return {"predictions": predictions, "classified": limit}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Prediction error: {e}") from e


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run("server:app", host="0.0.0.0", port=port, reload=True)

