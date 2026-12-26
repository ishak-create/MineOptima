"""Scénario synthétique partagé par le tableau de bord et la CLI."""
import numpy as np
import pandas as pd

from src.features import COLUMN_MAPPING, build_features
from src.optimizer import dispatch

SENSORS = dict(zip(COLUMN_MAPPING.values(), [
    "Air (K)", "Procédé (K)", "Vitesse (tr/min)", "Couple (Nm)", "Usure (min)"
]))
PROFILES = {
    "Normal": [300., 310., 1500., 42., 90.],
    "Dégradation": [301., 309., 1340., 55., 180.],
    "Critique": [302., 309., 1280., 62., 218.],
}
SITES = ["C1", "C2", "C3"]


def readings(site="C1", profile="Critique", sites=SITES):
    defaults = {
        "C1": PROFILES["Normal"],
        "C2": [298., 309., 1580., 38., 75.],
        "C3": [301., 311., 1460., 44., 120.],
    }
    frame = pd.DataFrame(
        [defaults.get(name, PROFILES["Normal"]) for name in sites],
        index=sites, columns=list(SENSORS))
    frame.loc[site] = PROFILES[profile]
    return frame


def assess(artifact, name, frame):
    """Sensibilité locale à la substitution d'un seul capteur par sa médiane."""
    x = frame[list(SENSORS)].astype(float)
    if not np.isfinite(x.values).all() or (x.iloc[:, :4] <= 0).any().any() or (x.tool_wear_min < 0).any():
        raise ValueError("Relevé invalide. Vérifiez les cinq capteurs.")
    variants = [x] + [x.assign(**{k: artifact["median"][k]}) for k in SENSORS]
    model = artifact["models"][name]
    probabilities = model.predict_proba(build_features(pd.concat(variants)))[:, 1]
    p = probabilities.reshape(len(variants), len(x))
    effects = pd.DataFrame((p[0] - p[1:]).T * 100, index=x.index, columns=list(SENSORS.values()))
    return p[0], effects


def routes(n, seed=42, sites=SITES):
    # Trois zones d'extraction, avec une variation propre à chaque camion.
    base = np.array([[2., 4., 6.], [4., 2., 4.], [5., 4., 2.]])
    if len(sites) > len(SITES):
        extra = np.full((3, len(sites) - len(SITES)), 4.)
        base = np.column_stack((base, extra))
    rng = np.random.default_rng(seed)
    variation = rng.uniform(-.5, .5, (n, len(SITES)))
    if len(sites) > len(SITES):
        variation = np.column_stack((
            variation, rng.uniform(-.5, .5, (n, len(sites) - len(SITES)))))
    return (base[np.arange(n) % 3, :len(sites)] + variation).round(2)


def simulate(artifact, name, frame, nominal, queues, n=18, seed=42, sites=SITES, **options):
    risk, effects = assess(artifact, name, frame)
    rates = np.asarray(nominal) * (1 - .9 * risk)
    distances = routes(n, seed, sites)
    classic, optimal = dispatch(distances, rates, queues, site_names=sites, **options)
    return risk, effects, rates, distances, classic, optimal
