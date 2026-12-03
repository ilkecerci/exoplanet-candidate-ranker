"""Step 2: Create the feature views defined in sql/features.sql."""
import sqlite3
from pathlib import Path

DB_PATH = Path("data/koi.db")
SQL_PATH = Path("sql/features.sql")

if __name__ == "__main__":
    with sqlite3.connect(DB_PATH) as con:
        con.executescript(SQL_PATH.read_text(encoding="utf-8"))
        for view in ["training_set", "candidates"]:
            n = con.execute(f"SELECT COUNT(*) FROM {view}").fetchone()[0]
            print(f"{view}: {n} rows")
        print("Label counts:", con.execute(
            "SELECT label, COUNT(*) FROM training_set GROUP BY label").fetchall())