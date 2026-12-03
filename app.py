"""Step 5: Serve the exoplanet candidate model and the candidate ranking as a REST API."""
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

DB_PATH = Path("data/koi.db")
MODEL_DIR = Path("models")

# Loaded once when the server starts, not on every request
model = joblib.load(MODEL_DIR / "model.joblib")
metadata = json.loads((MODEL_DIR / "metadata.json").read_text())
FEATURES = metadata["features"]
SCORE_NOTE = ("planet_score ranks candidates by how similar they are to confirmed planets; "
              "it is not a calibrated probability of being a planet.")

app = FastAPI(
    title="Exoplanet Candidate Ranker",
    description="Ranks unvetted Kepler planet candidates (KOIs) with a model trained on "
                "confirmed planets and known false positives.",
)


class KOIFeatures(BaseModel):
    """All 12 features are required: the model does not score candidates with missing data."""
    koi_period: float = Field(..., gt=0, description="Orbital period (days)")
    koi_duration: float = Field(..., gt=0, description="Transit duration (hours)")
    koi_depth: float = Field(..., ge=0, description="Transit depth (ppm)")
    koi_prad: float = Field(..., gt=0, description="Planet radius (Earth radii)")
    koi_teq: float = Field(..., gt=0, description="Equilibrium temperature (K)")
    koi_insol: float = Field(..., ge=0, description="Insolation flux (Earth = 1)")
    koi_model_snr: float = Field(..., ge=0, description="Transit signal-to-noise ratio")
    koi_impact: float = Field(..., ge=0, description="Impact parameter (> 1 means a grazing transit)")
    koi_steff: float = Field(..., gt=0, description="Stellar effective temperature (K)")
    koi_slogg: float = Field(..., description="Stellar surface gravity (log10 cm/s^2)")
    koi_srad: float = Field(..., gt=0, description="Stellar radius (Solar radii)")
    koi_kepmag: float = Field(..., description="Kepler-band magnitude")


class Prediction(BaseModel):
    planet_score: float
    model: str
    note: str = SCORE_NOTE


class Candidate(BaseModel):
    kepoi_name: str
    planet_score: float | None
    status: str  # "scored" or "insufficient_data"


def query(sql, params=()):
    """Run a read-only query; a new connection per request because SQLite connections
    must not be shared between the threads FastAPI uses."""
    with closing(sqlite3.connect(DB_PATH)) as con:
        con.row_factory = sqlite3.Row
        return [dict(row) for row in con.execute(sql, params)]


@app.get("/health")
def health():
    best = metadata["model"]
    return {"status": "ok", "model": best, "trained_on": metadata["trained_on"],
            "test_roc_auc": round(metadata["test"][best]["roc_auc"], 3)}


@app.post("/predict", response_model=Prediction)
def predict(koi: KOIFeatures):
    X = pd.DataFrame([koi.model_dump()])[FEATURES]  # same column order as in training
    score = float(model.predict_proba(X)[0, 1])
    return Prediction(planet_score=round(score, 4), model=metadata["model"])


# Must be defined before /candidates/{kepoi_name}, otherwise "top" would be read as a KOI name
@app.get("/candidates/top", response_model=list[Candidate])
def top_candidates(n: int = Query(10, ge=1, le=100, description="Number of candidates to return")):
    rows = query("SELECT kepoi_name, planet_score FROM candidate_scores "
                 "ORDER BY planet_score DESC LIMIT ?", (n,))
    return [Candidate(**row, status="scored") for row in rows]


@app.get("/candidates/{kepoi_name}", response_model=Candidate)
def get_candidate(kepoi_name: str):
    rows = query("SELECT kepoi_name, planet_score FROM candidate_scores WHERE kepoi_name = ?",
                 (kepoi_name,))
    if rows:
        return Candidate(**rows[0], status="scored")
    if query("SELECT 1 FROM candidates_insufficient_data WHERE kepoi_name = ?", (kepoi_name,)):
        return Candidate(kepoi_name=kepoi_name, planet_score=None, status="insufficient_data")
    raise HTTPException(status_code=404, detail=f"{kepoi_name} is not an unvetted KOI candidate")