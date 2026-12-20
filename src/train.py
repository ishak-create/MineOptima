"""Entraînement reproductible sur AI4I."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

if __package__:
    from .features import build_features, FEATURE_COLUMNS, COLUMN_MAPPING
else:
    from features import build_features, FEATURE_COLUMNS, COLUMN_MAPPING

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models/failure_model.joblib"
DATA_PATH = ROOT / "data/ai4i2020.csv"
TARGET = "Machine failure"


def clean_data(raw):
    df = raw.rename(columns=COLUMN_MAPPING)[[*COLUMN_MAPPING.values(), TARGET]]
    df = df.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    valid = df[TARGET].isin([0, 1]) & (df.tool_wear_min >= 0)
    for key in list(COLUMN_MAPPING.values())[:-1]:
        valid &= df[key] > 0
    return df.loc[valid].drop_duplicates()


def train():
    raw = pd.read_csv(DATA_PATH)
    df = clean_data(raw)
    x, xt, y, yt = train_test_split(
        build_features(df), df[TARGET], test_size=0.2, random_state=42, stratify=df[TARGET]
    )
    candidates = {
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=12, class_weight="balanced", random_state=42, n_jobs=2
        ),
        "Régression logistique": make_pipeline(
            StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000)
        ),
    }
    models, metrics = {}, {}
    for name, estimator in candidates.items():
        # Corriger l'effet de la pondération sur les probabilités, sans toucher au test.
        model = CalibratedClassifierCV(estimator, cv=3, ensemble=False).fit(x, y)
        models[name] = model
        prob = model.predict_proba(xt)[:, 1]
        pred = prob >= 0.5
        metrics[name] = {
            "Précision": precision_score(yt, pred, zero_division=0),
            "Rappel": recall_score(yt, pred),
            "F1": f1_score(yt, pred),
            "ROC-AUC": roc_auc_score(yt, prob),
        }
    forest = models["Random Forest"].calibrated_classifiers_[0].estimator
    artifact = dict(models=models, metrics=metrics, features=FEATURE_COLUMNS,
                    median=x[list(COLUMN_MAPPING.values())].median().to_dict(),
                    importance=dict(zip(FEATURE_COLUMNS, forest.feature_importances_)),
                    rows=len(df), removed=len(raw)-len(df), test=len(yt), failures=int(yt.sum()))
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(artifact, MODEL_PATH, compress=3)
    print(pd.DataFrame(metrics).T.round(4))
    return artifact


if __name__ == "__main__":
    train()
