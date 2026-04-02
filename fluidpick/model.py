from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Literal, Tuple

import numpy as np
import pandas as pd
from joblib import dump, load
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier


LabelMode = Literal["binary_hc_water", "multiclass_gas_oil_water"]


@dataclass(frozen=True)
class TrainedModel:
    pipeline: Pipeline
    classes_: List[str]
    label_mode: LabelMode


def _choose_label_mode(y: pd.Series) -> LabelMode:
    present = set([str(v) for v in y.unique() if v != "unknown"])
    if present.issuperset({"gas", "oil", "water"}):
        return "multiclass_gas_oil_water"
    return "binary_hc_water"


def _map_labels(y: pd.Series, label_mode: LabelMode) -> pd.Series:
    if label_mode == "multiclass_gas_oil_water":
        return y.where(y.isin(["gas", "oil", "water"]), other="unknown")
    # binary: map gas+oil -> hc
    y2 = y.copy()
    y2 = y2.replace({"gas": "hc", "oil": "hc", "water": "water"})
    return y2.where(y2.isin(["hc", "water"]), other="unknown")


def train_model(X: pd.DataFrame, y_raw: pd.Series) -> Tuple[TrainedModel, Dict]:
    label_mode = _choose_label_mode(y_raw)
    y = _map_labels(y_raw, label_mode)
    mask = y != "unknown"

    X_train = X.loc[mask].copy()
    y_train = y.loc[mask].copy()

    numeric_features = list(X_train.columns)
    pre = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            )
        ],
        remainder="drop",
    )

    clf = HistGradientBoostingClassifier(
        max_depth=6,
        learning_rate=0.08,
        max_iter=400,
        random_state=7,
    )

    pipe = Pipeline(steps=[("pre", pre), ("clf", clf)])
    pipe.fit(X_train, y_train)

    y_hat = pipe.predict(X_train)
    report = classification_report(y_train, y_hat, output_dict=True, zero_division=0)

    model = TrainedModel(pipeline=pipe, classes_=list(pipe.named_steps["clf"].classes_), label_mode=label_mode)
    info = {
        "label_mode": label_mode,
        "n_train_samples": int(len(X_train)),
        "classes": model.classes_,
        "train_classification_report": report,
    }
    return model, info


def predict_proba(model: TrainedModel, X: pd.DataFrame) -> pd.DataFrame:
    proba = model.pipeline.predict_proba(X)
    cols = [str(c) for c in model.pipeline.named_steps["clf"].classes_]
    return pd.DataFrame(proba, index=X.index, columns=cols)


def save_model(model: TrainedModel, path: str) -> None:
    dump(
        {
            "pipeline": model.pipeline,
            "classes_": model.classes_,
            "label_mode": model.label_mode,
        },
        path,
    )


def load_model(path: str) -> TrainedModel:
    d = load(path)
    return TrainedModel(pipeline=d["pipeline"], classes_=d["classes_"], label_mode=d["label_mode"])

