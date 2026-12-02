"""Step 1: Download the Kepler KOI cumulative table via the NASA Exoplanet Archive TAP service."""
import sqlite3
from pathlib import Path
from urllib.parse import quote

import pandas as pd

TAP_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
DB_PATH = Path("data/koi.db")


def fetch_koi():
    query = "select * from cumulative"
    url = f"{TAP_URL}?query={quote(query)}&format=csv"
    # koi_quarters is a 32-character bit string (one flag per Kepler quarter), not a number:
    # reading it as text keeps leading zeros and avoids integer overflow
    return pd.read_csv(url, dtype={"koi_quarters": str})


if __name__ == "__main__":
    df = fetch_koi()
    DB_PATH.parent.mkdir(exist_ok=True)
    with sqlite3.connect(DB_PATH) as con:
        df.to_sql("koi_raw", con, if_exists="replace", index=False)
    print(f"Saved {len(df)} rows and {len(df.columns)} columns to {DB_PATH} (table: koi_raw)")