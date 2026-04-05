# Student Performance Prediction (ML)

Predict student performance class (**H**, **M**, **L**) from engagement features. This repo includes:

- **`Project.py`** — original interactive script (plots + multiple models).
- **FastAPI service** — REST API using **sklearn `Pipeline`s**, training in `ml/`, and **joblib-serialized** artifacts under `artifacts/` (joblib is the usual choice for sklearn models; it builds on pickle and handles NumPy arrays efficiently).

## Project layout

```
StudentPerformancePrediction-ML/
├── AI-Data.csv           # Dataset (keep locally; not required in git)
├── Project.py            # Legacy CLI / matplotlib workflow
├── app/
│   ├── main.py           # FastAPI app
│   ├── core/config.py    # Paths (project root, artifacts dir)
│   ├── schemas.py      # Pydantic request/response models
│   ├── routers/predict.py
│   └── services/predictor.py   # Load .pkl bundles, run inference
├── ml/
│   ├── constants.py      # Column drops + feature names (matches Project.py)
│   ├── pipeline_factory.py   # ColumnTransformer + classifier Pipelines
│   └── train.py          # Train, evaluate, write artifacts/*.pkl + manifest.json
├── artifacts/            # Generated: *.pkl (gitignored), .gitkeep tracked
└── requirements.txt
```

## Requirements

- Python 3.10+ recommended (tested with 3.13)
- Dependencies in `requirements.txt`

## Setup

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Train pipelines (writes joblib `.pkl` files)

From the **project root** (where `AI-Data.csv` lives):

```powershell
python -m ml.train --data AI-Data.csv --out artifacts
```

Train a single estimator:

```powershell
python -m ml.train --estimator random_forest --data AI-Data.csv --out artifacts
```

Available `--estimator` values: `decision_tree`, `random_forest`, `perceptron`, `logistic_regression`, `mlp`, or `all` (default).

## Run the API

```powershell
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

- Swagger UI: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- Health: `GET /api/v1/health`
- List models: `GET /api/v1/models`
- Predict: `POST /api/v1/predict?model=random_forest` with JSON body:

```json
{
  "raised_hands": 15,
  "visited_resources": 16,
  "discussion": 20,
  "student_absence_days": "Under-7"
}
```

`student_absence_days` must be `"Under-7"` or `"Above-7"`.

## Legacy script

```powershell
python Project.py
```

Use `MPLBACKEND=Agg` for headless plotting if you do not want plot windows.

## Models (API)

Training uses the same four input fields as the interactive test in `Project.py`: **raised hands**, **visited resources**, **discussion**, and **student absence days** (after dropping the other columns). The preprocessor one-hot encodes absence days and passes numeric columns through; the classifier step depends on `--estimator`.

## Data

Keep `AI-Data.csv` at the project root (or pass a full path to `python -m ml.train --data ...`). Do not commit sensitive data.
