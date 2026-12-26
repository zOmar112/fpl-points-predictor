"""FastAPI service exposing trained ML FPL expected-points predictions."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Query

# Allow running via `uvicorn src.api:app` or `python src/api.py`.
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.predict import LIVE_SEASON, predict_next_gameweek_ml

app = FastAPI(
    title="FPL Points Predictor API",
    description="Time-aware ML predictions for Fantasy Premier League next-gameweek expected points.",
    version="0.1.0",
)

# Simple in-memory cache so repeated requests do not retrain the pipeline.
_CACHE: dict[str, Any] = {
    "gameweek": None,
    "df": None,
}


def _get_predictions(refresh: bool = False) -> tuple[int, pd.DataFrame]:
    if refresh or _CACHE["df"] is None:
        next_gw, df = predict_next_gameweek_ml(ROOT_DIR, top_n=0, force_refresh=refresh)
        _CACHE["gameweek"] = next_gw
        _CACHE["df"] = df
    return int(_CACHE["gameweek"]), _CACHE["df"]


def _df_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    clean = df.copy()
    # Replace NaN with None for valid JSON serialization.
    clean = clean.where(pd.notnull(clean), None)
    return clean.to_dict(orient="records")


@app.get("/health")
def health() -> dict[str, str]:
    """Health check endpoint."""
    return {"status": "ok", "season": LIVE_SEASON}


@app.get("/predictions")
def get_predictions(
    position: str | None = Query(default=None, pattern="^(GK|DEF|MID|FWD)$"),
    top: int = Query(default=20, ge=1, le=200),
    max_price: float | None = Query(default=None, gt=0.0),
    refresh: bool = Query(default=False),
) -> dict[str, Any]:
    """Return top N predicted players for the next gameweek, with optional filters."""
    next_gw, df = _get_predictions(refresh=refresh)
    sub = df.copy()
    if position is not None:
        sub = sub[sub["position"] == position]
    if max_price is not None:
        sub = sub[sub["now_cost_m"] <= max_price]

    sub = sub.head(top)
    return {
        "season": LIVE_SEASON,
        "gameweek": next_gw,
        "count": len(sub),
        "players": _df_records(sub),
    }


@app.get("/squad")
def get_squad(refresh: bool = Query(default=False)) -> dict[str, Any]:
    """Return top 2 GK, top 5 DEF, top 5 MID, top 5 FWD, and top 15 overall."""
    next_gw, df = _get_predictions(refresh=refresh)
    return {
        "season": LIVE_SEASON,
        "gameweek": next_gw,
        "top_gk": _df_records(df[df["position"] == "GK"].head(2)),
        "top_def": _df_records(df[df["position"] == "DEF"].head(5)),
        "top_mid": _df_records(df[df["position"] == "MID"].head(5)),
        "top_fwd": _df_records(df[df["position"] == "FWD"].head(5)),
        "top_15_overall": _df_records(df.head(15)),
    }


@app.get("/evaluation")
def get_evaluation() -> dict[str, str]:
    """Return the saved Stage 5 evaluation Markdown report."""
    results_path = ROOT_DIR / "results" / "results.md"
    if not results_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="results/results.md not found. Run `python src/evaluate.py` first.",
        )
    return {"results_markdown": results_path.read_text(encoding="utf-8")}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("src.api:app", host="127.0.0.1", port=8000, reload=False)
