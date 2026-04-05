"""
Train sklearn Pipelines and persist them with joblib (recommended for sklearn).

Usage (from project root):
  python -m ml.train --data AI-Data.csv --out artifacts
  python -m ml.train --estimator random_forest --data AI-Data.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from ml.constants import DROP_COLUMNS, FEATURE_COLUMNS, TARGET_COLUMN
from ml.pipeline_factory import build_model_pipeline


def load_xy(csv_path: Path):
    df = pd.read_csv(csv_path)
    df = df.drop(columns=DROP_COLUMNS, errors="ignore")
    missing = set(FEATURE_COLUMNS + [TARGET_COLUMN]) - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing columns: {sorted(missing)}")
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN].astype(str)
    return X, y


def train_one(
    estimator_name: str,
    X,
    y,
    test_size: float,
    random_state: int,
):
    le_y = LabelEncoder()
    y_enc = le_y.fit_transform(y)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_enc,
        test_size=test_size,
        random_state=random_state,
        stratify=y_enc,
    )
    pipeline = build_model_pipeline(estimator_name)
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    report = classification_report(
        y_test, y_pred, target_names=le_y.classes_, zero_division=0
    )
    return pipeline, le_y, report


def main():
    root = Path(__file__).resolve().parents[1]
    root_resolved = root.resolve()
    parser = argparse.ArgumentParser(description="Train and save ML pipelines.")
    parser.add_argument(
        "--data",
        type=Path,
        default=root / "AI-Data.csv",
        help="Path to AI-Data.csv",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=root / "artifacts",
        help="Directory for saved models",
    )
    parser.add_argument(
        "--estimator",
        type=str,
        default="all",
        help="decision_tree|random_forest|perceptron|logistic_regression|mlp|all",
    )
    parser.add_argument("--test-size", type=float, default=0.3)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    if not args.data.is_file():
        raise SystemExit(f"Data file not found: {args.data}")

    X, y = load_xy(args.data)
    out_dir = args.out.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    names = (
        [
            "decision_tree",
            "random_forest",
            "perceptron",
            "logistic_regression",
            "mlp",
        ]
        if args.estimator == "all"
        else [args.estimator]
    )

    manifest = {}
    for name in names:
        pipeline, le_y, report = train_one(
            name,
            X,
            y,
            test_size=args.test_size,
            random_state=args.random_state,
        )
        artifact = {
            "pipeline": pipeline,
            "target_encoder": le_y,
            "estimator_name": name,
            "feature_columns": FEATURE_COLUMNS,
            "target_column": TARGET_COLUMN,
        }
        out_path = (out_dir / f"{name}.pkl").resolve()
        joblib.dump(artifact, out_path)
        print(f"Saved {out_path}")
        print(report)
        manifest[name] = {"artifact": str(out_path.relative_to(root_resolved))}

    meta_path = out_dir / "manifest.json"
    meta_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {meta_path}")


if __name__ == "__main__":
    main()
