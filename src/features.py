import numpy as np
import pandas as pd

# Correspondance entre les noms bruts du CSV et des noms propres pour l'API
COLUMN_MAPPING = {
    "Air temperature [K]": "air_temp_k",
    "Process temperature [K]": "process_temp_k",
    "Rotational speed [rpm]": "rotational_speed_rpm",
    "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min",
}

# Liste exacte des 8 variables d'entrée du modèle
FEATURE_COLUMNS = [
    "air_temp_k",
    "process_temp_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
    "temp_diff_k",
    "power_w",
    "overstrain_index",
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Nettoie les noms de colonnes et calcule les variables physiques."""
    data = df.copy()
    data = data.rename(columns=COLUMN_MAPPING)

    # 1. Écart thermique (K)
    data["temp_diff_k"] = data["process_temp_k"] - data["air_temp_k"]

    # 2. Puissance mécanique (Watts) = Couple (Nm) * Vitesse angulaire (rad/s)
    angular_velocity = data["rotational_speed_rpm"] * (2 * np.pi / 60)
    data["power_w"] = data["torque_nm"] * angular_velocity

    # 3. Indice de contrainte mécanique (Usure * Couple)
    data["overstrain_index"] = data["tool_wear_min"] * data["torque_nm"]

    return data[FEATURE_COLUMNS]
