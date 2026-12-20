"""Exécution sans interface depuis la racine avec python -m src.main."""
import argparse

import joblib

from simulator import PROFILES, SITES, readings, simulate
from src.train import MODEL_PATH


def main():
    parser = argparse.ArgumentParser(description="Simulation MineOptima")
    parser.add_argument("--camions", type=int, choices=range(1, 101), metavar="1..100", default=18)
    parser.add_argument("--profil", choices=PROFILES, default="Critique")
    parser.add_argument("--site", choices=SITES, default="C1")
    parser.add_argument("--alpha", type=float, default=1.)
    parser.add_argument("--beta", type=float, default=1.)
    parser.add_argument("--csv", help="Destination du plan optimisé")
    args = parser.parse_args()
    try:
        risk, _, rates, _, classic, optimal = simulate(
            joblib.load(MODEL_PATH), "Random Forest", readings(args.site, args.profil),
            [12]*3, [1, 0, 0], args.camions, alpha=args.alpha, beta=args.beta)
    except ValueError as exc:
        parser.error(str(exc))
    for site, probability, rate in zip(SITES, risk, rates):
        print(f"{site} | risque {probability:.1%} | {rate:.1f} camions/h")
    for label, plan in [("Classique", classic), ("MineOptima", optimal)]:
        print(label, plan.sum(numeric_only=True).round(2).to_string(), sep="\n")
    print(optimal.round(2).to_string(index=False))
    if args.csv:
        optimal.to_csv(args.csv, index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
