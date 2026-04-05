from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Perceptron
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

from ml.constants import FEATURE_COLUMNS

NUMERIC_FEATURES = ["raisedhands", "VisITedResources", "Discussion"]
CATEGORICAL_FEATURES = ["StudentAbsenceDays"]


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        verbose_feature_names_out=False,
    )


def get_estimator(name: str):
    name = name.lower().strip()
    estimators = {
        "decision_tree": DecisionTreeClassifier(random_state=42),
        "random_forest": RandomForestClassifier(
            n_estimators=100, random_state=42
        ),
        "perceptron": Perceptron(random_state=42),
        "logistic_regression": LogisticRegression(
            random_state=42, max_iter=1000
        ),
        "mlp": MLPClassifier(
            activation="logistic", random_state=42, max_iter=800
        ),
    }
    if name not in estimators:
        allowed = ", ".join(sorted(estimators))
        raise ValueError(f"Unknown estimator '{name}'. Choose one of: {allowed}")
    return estimators[name]


def build_model_pipeline(estimator_name: str) -> Pipeline:
    """Full sklearn Pipeline: preprocess numeric + one-hot categorical, then classify."""
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor()),
            ("classifier", get_estimator(estimator_name)),
        ]
    )


def dataframe_from_features(
    raised_hands: int,
    visited_resources: int,
    discussion: int,
    student_absence_days: str,
):
    """Build a single-row DataFrame with the column names the pipeline expects."""
    import pandas as pd

    return pd.DataFrame(
        [
            {
                "raisedhands": raised_hands,
                "VisITedResources": visited_resources,
                "Discussion": discussion,
                "StudentAbsenceDays": student_absence_days,
            }
        ],
        columns=FEATURE_COLUMNS,
    )
