"""Affectation binaire de camions à des places de file distinctes."""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


def dispatch(distances, rates, queues, alpha=1., beta=1., idle=6., consumption=2.,
             site_names=None):
    """Distances en km, cadences en camions/h, ralenti en L/h, trajet en L/km."""
    d = np.asarray(distances, dtype=float)
    r, q = np.asarray(rates, float), np.asarray(queues, float)
    if d.ndim != 2 or not d.size or r.shape != (d.shape[1],) or q.shape != r.shape:
        raise ValueError("Dimensions incompatibles ou flotte vide.")
    if site_names is None:
        site_names = [f"C{i+1}" for i in range(d.shape[1])]
    elif len(site_names) != d.shape[1]:
        raise ValueError("Le nombre de noms doit correspondre aux concasseurs.")
    values = np.r_[d.ravel(), r, q, alpha, beta, idle, consumption]
    if not np.isfinite(values).all() or (values < 0).any() or (q % 1).any():
        raise ValueError("Valeurs positives ou nulles et files entières requises.")
    if not alpha + beta:
        raise ValueError("Choisissez au moins un poids non nul.")
    active = np.flatnonzero(r > 0)
    if not active.size:
        raise ValueError("Aucun concasseur disponible. Départs suspendus.")

    n = len(d)
    sites = np.repeat(active, n)
    ranks = np.tile(np.arange(n), len(active))
    waits = (q[sites] + ranks) * 60 / r[sites]
    fuel = d[:, sites] * consumption + waits * idle / 60
    cost = alpha * waits + beta * fuel
    _, slots = linear_sum_assignment(cost)

    def plan(dest):
        # Les places d'une même file sont interchangeables entre les camions
        # affectés. On les ordonne par identifiant pour les deux stratégies.
        position = pd.Series(dest).groupby(dest).cumcount().to_numpy()
        wait = (q[dest] + position) * 60 / r[dest]
        km = d[np.arange(n), dest]
        liters = km * consumption + wait * idle / 60
        return pd.DataFrame({
            "Camion": [f"T{i+1:02}" for i in range(n)],
            "Destination": [site_names[j] for j in dest],
            "Distance (km)": km, "Attente (min)": wait,
            "Carburant (L)": liters, "CO₂ (kg)": liters * 2.68,
            "Coût": alpha * wait + beta * liters,
        })

    nearest = active[d[:, active].argmin(axis=1)]
    return plan(nearest), plan(sites[slots])
