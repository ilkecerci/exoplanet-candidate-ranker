"""Step 4: Score unvetted KOI candidates with the saved model and store the ranking."""
import json
import sqlite3
from pathlib import Path

import joblib
import pandas as pd

DB_PATH = Path("data/koi.db")
MODEL_DIR = Path("models")
RESULTS_DIR = Path("results")

if __name__ == "__main__":
    model = joblib.load(MODEL_DIR / "model.joblib")
    features = json.loads((MODEL_DIR / "metadata.json").read_text())["features"]

    with sqlite3.connect(DB_PATH) as con:
        cand = pd.read_sql("SELECT * FROM candidates", con)
        unscorable = pd.read_sql("SELECT kepoi_name, koi_period FROM candidates_insufficient_data", con)
        cand["planet_score"] = model.predict_proba(cand[features])[:, 1]
        ranked = cand.sort_values("planet_score", ascending=False).reset_index(drop=True)
        ranked[["kepoi_name", "planet_score"] + features].to_sql(
            "candidate_scores", con, if_exists="replace", index=False)

    RESULTS_DIR.mkdir(exist_ok=True)
    ranked[["kepoi_name", "planet_score"] + features].to_csv(
        RESULTS_DIR / "candidate_ranking.csv", index=False)

    print(f"Scored {len(ranked)} candidates\n")
    bins = pd.cut(ranked["planet_score"], [0, 0.1, 0.5, 0.9, 1.0], include_lowest=True)
    print("Score distribution:\n", bins.value_counts().sort_index().to_string(), "\n")

    print("Top 10 candidates:")
    print(ranked[["kepoi_name", "planet_score", "koi_prad", "koi_period", "koi_model_snr"]]
          .head(10).round(3).to_string(index=False), "\n")

    # Sanity check: candidates far too large to be planets should rank low
    giant = ranked["koi_prad"] > 20
    print(f"Candidates with radius > 20 Earth radii: {giant.sum()}, "
          f"median score {ranked.loc[giant, 'planet_score'].median():.3f}, "
          f"scored below 0.1: {(ranked.loc[giant, 'planet_score'] < 0.1).mean():.0%}")

    # Selection-bias check: among plausible sizes, does the score simply follow the radius?
    plausible = ranked[ranked["koi_prad"] <= 20]
    rho = plausible["planet_score"].corr(plausible["koi_prad"], method="spearman")
    print(f"Spearman correlation between score and radius (radius <= 20):{rho:.2f}")
    unscorable.to_csv(RESULTS_DIR / "candidates_insufficient_data.csv", index=False)
    print(f"Not scored because of missing features: {len(unscorable)} candidates "
          f"(saved to {RESULTS_DIR / 'candidates_insufficient_data.csv'})")