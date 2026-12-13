import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score

try:
    from src.features import build_features, FEATURE_COLUMNS
except ImportError:
    from features import build_features, FEATURE_COLUMNS


def train():
    # 1. Chargement des données
    data_path = os.path.join("data", "ai4i2020.csv")
    df = pd.read_csv(data_path)

    # 2. Préparation des entrées X (sans les ID ni les colonnes de fuite TWF/HDF/...)
    X = build_features(df)
    y = df["Machine failure"]

    # 3. Séparation Train / Test stratifiée
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 4. Entraînement du modèle Random Forest
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    # 5. Évaluation sur les données de test (jamais vues pendant l'entraînement)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    print("=== Rapport de Classification ===")
    print(classification_report(y_test, y_pred, target_names=["Normal (0)", "Panne (1)"]))
    print(f"Score ROC-AUC : {roc_auc_score(y_test, y_proba):.4f}\n")

    print("=== Importance des variables (Explicabilité) ===")
    importances = pd.Series(model.feature_importances_, index=FEATURE_COLUMNS)
    print(importances.sort_values(ascending=False).round(4))

    # 6. Sauvegarde du modèle entraîné
    os.makedirs("models", exist_ok=True)
    model_path = os.path.join("models", "failure_model.joblib")
    joblib.dump({"model": model, "features": FEATURE_COLUMNS}, model_path)
    print(f"\nModèle sauvegardé avec succès dans : {model_path}")


if __name__ == "__main__":
    train()
