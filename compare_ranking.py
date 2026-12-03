"""Compare our ranking with NASA's koi_score (never used for training) and check the SNR dependence."""
import sqlite3
from pathlib import Path

import pandas as pd

DB_PATH = Path("data/koi.db")

QUERY = """
SELECT c.kepoi_name,
       c.planet_score,
       r.koi_score,
       c.koi_model_snr
FROM candidate_scores AS c
JOIN koi_raw AS r ON r.kepoi_name = c.kepoi_name
"""

if __name__ == "__main__":
    with sqlite3.connect(DB_PATH) as con:
        df = pd.read_sql(QUERY, con)

    both = df.dropna(subset=["koi_score"])
    rho_nasa = both["planet_score"].corr(both["koi_score"], method="spearman")
    rho_snr = df["planet_score"].corr(df["koi_model_snr"], method="spearman")
    print(f"Candidates with a koi_score: {len(both)} of {len(df)}")
    print(f"Spearman(planet_score, NASA koi_score): {rho_nasa:.2f}")
    print(f"Spearman(planet_score, signal-to-noise): {rho_snr:.2f}")

    # Where do the two rankings disagree most?
    both = both.assign(our_rank=both["planet_score"].rank(ascending=False),
                       nasa_rank=both["koi_score"].rank(ascending=False))
    both["gap"] = (both["our_rank"] - both["nasa_rank"]).abs()
    print("\nLargest disagreements:")
    print(both.sort_values("gap", ascending=False)
              [["kepoi_name", "planet_score", "koi_score", "koi_model_snr"]]
              .head(10).round(3).to_string(index=False))