# Exoplanet Candidate Ranker

NASA's Kepler telescope flagged about 9,500 possible planets. Confirming each one takes scarce follow-up
observations, and 1,977 are still unconfirmed candidates. This project trains a model on planets that
were confirmed and signals that turned out to be false positives, then **ranks the unconfirmed candidates
by how much they resemble confirmed planets**, and serves the model and the ranking through a REST API
packaged with Docker.

![Unconfirmed Kepler candidates by orbital period and planet radius, coloured by planet_score](docs/candidates.png)

**Stack:** Python, SQL (SQLite), scikit-learn, LightGBM, FastAPI, pytest, Docker.
Data: [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/), Kepler Objects of Interest (KOI) cumulative table.

## Results at a glance

| Model | Cross-validated ROC-AUC | Cross-validated PR-AUC | Test ROC-AUC | Test PR-AUC |
|---|---|---|---|---|
| Logistic regression (baseline) | 0.919 | 0.853 | 0.913 | 0.840 |
| **LightGBM** | **0.977** | **0.959** | **0.978** | **0.960** |

PR-AUC of a random model would be about 0.37 (the share of confirmed planets in the training data).
On the held-out test set, LightGBM finds 509 of 549 confirmed planets and mistakes 68 of 917 false positives for planets.

- **1,873 candidates scored**, 104 reported as `insufficient_data` instead of being given a score.
- **Sanity check:** 93% of candidates too large to be planets (radius above 20 Earth radii) score below 0.1.
- **Independent check:** agreement with NASA's own `koi_score`, which the model never saw, is moderate (Spearman 0.32), because NASA's vetting also uses light-curve tests this model does not have. See [FINDINGS.md](FINDINGS.md).

## How it works

| Step | File | What it does |
|---|---|---|
| 1. Data | `fetch_data.py` | Downloads the KOI cumulative table with an SQL query to the archive's TAP service and stores it in SQLite (`data/koi.db`, table `koi_raw`). |
| 2. Features | `sql/features.sql`, `build_features.py` | Defines SQL views: `training_set` (confirmed = 1, false positive = 0), `candidates` and `candidates_insufficient_data`. Columns that leak the label are excluded here, with the reasons written in the file. |
| 3. Training | `train.py` | Compares a logistic regression baseline with LightGBM using 5-fold cross-validation, evaluates both once on a held-out test set (20%) and saves the better model with its metadata. |
| 4. Ranking | `score_candidates.py` | Scores unconfirmed candidates and stores the ranking in SQLite and in `results/candidate_ranking.csv`. |
| 5. Checks | `compare_ranking.py` | Joins the ranking with NASA's `koi_score` in SQL and measures agreement and dependence on signal strength. |
| 6. API | `app.py` | FastAPI service that scores new inputs and returns the stored ranking. |
| 7. Tests | `tests/test_api.py` | API contract, rejection of missing and impossible values, consistency between the API and the batch scores, and a model sanity check. |
| 8. Packaging | `Dockerfile` | Slim Python image with the API, model and database, running as a non-root user. |

### Data and labels

Each KOI is a periodic dip in a star's brightness that might be a planet passing in front of it.
The model uses 12 summary parameters: orbital period, transit duration and depth, planet radius,
equilibrium temperature, insolation, signal-to-noise ratio, impact parameter, stellar temperature,
surface gravity and radius, and Kepler magnitude.

Excluded because they leak the label: `koi_disposition` (the label), `koi_pdisposition` (Kepler's own
pipeline disposition), `koi_score`, the four false-positive flags, and `kepler_name` (only confirmed planets get a name).

Rows with missing values are excluded from training and scoring. In the labelled data, 257 of the 259 rows
missing a signal-to-noise ratio were false positives, so a model learned "missing data means false positive":
an artifact of how the catalog was processed, not physics. Details in [FINDINGS.md](FINDINGS.md).

## API

| Endpoint | Description |
|---|---|
| `GET /health` | Service status, model name, training date and test ROC-AUC |
| `POST /predict` | Score for the 12 features of a KOI. All fields are required, and physically impossible values (e.g. a negative period) are rejected with HTTP 422 |
| `GET /candidates/top?n=10` | The `n` highest-ranked candidates (1 to 100) |
| `GET /candidates/{kepoi_name}` | Score of one candidate, or status `insufficient_data` |

Interactive documentation: `http://127.0.0.1:8000/docs`

```bash
curl http://127.0.0.1:8000/candidates/top?n=3
curl http://127.0.0.1:8000/candidates/K00971.01
```

`planet_score` ranks candidates by similarity to confirmed planets. It is **not** a calibrated probability
that a candidate is a planet (see Limitations).

## Run it

Requirements: Python 3.11. Docker is optional.

```bash
conda create -n exo python=3.11 -y
conda activate exo
pip install -r requirements-dev.txt

python fetch_data.py         # download the KOI table into data/koi.db
python build_features.py     # create the SQL feature views
python train.py              # train, evaluate and save models/model.joblib
python score_candidates.py   # rank the candidates
python compare_ranking.py    # compare with NASA's koi_score

uvicorn app:app --reload     # API at http://127.0.0.1:8000
python -m pytest -v          # tests (need the database and the trained model)
```

### Docker

The image contains the API, the trained model and the database, so run the pipeline above first.

```bash
docker build -t exoplanet-ranker .
docker run --rm -p 8000:8000 exoplanet-ranker
```

Package versions in `requirements.txt` are pinned because the model is saved with joblib (pickle) and must be
loaded with the same scikit-learn and LightGBM versions it was trained with.

## Limitations

- **Selection bias:** confirmed planets are the ones that were easier to confirm. The score is unrelated to planet size among plausible candidates but clearly related to signal strength (Spearman 0.49), so weak-signal candidates may be ranked too low.
- **The score is a ranking, not a probability:** unconfirmed candidates come from a different distribution than the training data (many are hard cases), so probabilities are not calibrated for them.
- **Summary parameters only:** the model does not use light curves or the diagnostic tests NASA's vetting relies on.
- **Data snapshot:** results reflect the archive as downloaded on 3 December 2026; dispositions change as candidates are confirmed or rejected.
- **Tests depend on artifacts:** they need the database and trained model produced by the pipeline.

## Project structure

```
sql/features.sql          feature views and the list of excluded (leaking) columns
fetch_data.py             step 1: download data
build_features.py         step 2: create views
train.py                  step 3: train and evaluate
score_candidates.py       step 4: rank candidates
compare_ranking.py        step 5: compare with NASA's score
plot_candidates.py        figure for this README (docs/candidates.png)
app.py                    FastAPI service
tests/test_api.py         tests
models/                   trained model and metadata (metrics, features, training date)
Dockerfile                container image
FINDINGS.md               what the data and the model showed
```

## Acknowledgement

This research has made use of the NASA Exoplanet Archive, which is operated by the California Institute of
Technology, under contract with the National Aeronautics and Space Administration under the Exoplanet
Exploration Program. KOI cumulative table: [doi:10.26133/NEA4](https://doi.org/10.26133/NEA4).
