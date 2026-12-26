# MineOptima

Simulateur pédagogique de maintenance prédictive et d'affectation de camions à trois concasseurs. Le dépôt inclut les données AI4I, les deux modèles entraînés et le tableau de bord en français.

## Démarrage sous Windows

Depuis la racine du projet, avec Python 3.14 (version testée), créer l'environnement s'il n'existe pas encore.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Ouvrir l'adresse locale affichée par Streamlit. Le modèle est déjà entraîné. Utiliser uniquement un fichier joblib de confiance.

## Démonstration

1. Choisir C1 et le profil Normal avec 18 camions. Observer les destinations et l'attente cumulée.
2. Passer à Critique. Dans **Diagnostic et modèles**, repérer les capteurs dont la substitution par la médiane réduit le plus le risque.
3. Dans **Comparaison**, observer les kilomètres supplémentaires et l'évolution du carburant. Fixer α à zéro pour privilégier uniquement les litres. Les deux poids ne peuvent pas être nuls ensemble.
4. Régler une cadence à zéro pour fermer un site. Télécharger les affectations dans **Plan de transport**. Quand les trois sites ferment, les départs sont suspendus.

Le profil s'applique au site sélectionné. Les deux autres conservent leurs relevés de référence. Les paramètres de cadence et de file sont indépendants par site.

Dans le panneau latéral, **Ajouter un concasseur** crée un nouveau concasseur (C4, puis C5, etc.) avec des capteurs normaux, une cadence initiale de 12 camions/h et une file vide. Il est ajouté à la comparaison, aux cartes de statut et à l'affectation optimisée. Sa distance initiale est estimée à 4 km depuis chacune des trois zones, avec la même variation aléatoire que les autres trajets.

## Reproduire les résultats

```powershell
.\.venv\Scripts\python.exe -m src.train
.\.venv\Scripts\python.exe -m src.main --camions 18 --site C1 --profil Critique --alpha 1 --beta 1 --csv plan.csv
.\.venv\Scripts\python.exe -m unittest -v
```

L'entraînement remplace `models/failure_model.joblib`. La commande sans interface utilise Random Forest. Le notebook [Exploration ML](notebooks/01_exploration_ml.ipynb) s'ouvre dans un environnement Jupyter avec le même interpréteur. Jupyter est facultatif pour l'application.

### Modèles

Sur les 10 000 relevés du CSV fourni, 80 % servent à l'apprentissage et 20 % au test stratifié (graine 42, 68 pannes en test). Le nettoyage retire les doublons, valeurs manquantes, infinies et mesures physiquement invalides. Les cinq capteurs sont complétés par l'écart thermique, la puissance mécanique et le produit usure × couple. Les identifiants et la cible sont exclus. Les classes sont pondérées et la calibration sigmoïde utilise trois plis sur l'apprentissage.

| Modèle | Précision | Rappel | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: |
| Random Forest | 0,9074 | 0,7206 | 0,8033 | 0,9857 |
| Régression logistique | 0,5909 | 0,1912 | 0,2889 | 0,9376 |

Au seuil de 50 %, la forêt détecte 49 pannes sur 68. Le tableau distingue l'importance globale des variables de la variation locale du risque quand on remplace un capteur par sa médiane et recalcule les indicateurs physiques. Cette analyse de sensibilité ne démontre aucune causalité.

### Optimisation et limites

- Par défaut chaque site traite 12 camions/h et C1 a déjà un camion en file. La cadence simulée vaut `nominale × (1 − 0,9 × risque)`. Une cadence nominale nulle exclut le site.
- Les camions arrivent en une vague. Pour chaque site ouvert j, on crée une place par rang k de 0 à N−1. L'attente en minutes vaut `60 × (file initiale + k) / cadence`. Les trajets sont générés depuis trois zones avec une variation uniforme de ±0,5 km et une graine fixe. Ils influencent les litres sans modifier l'ordre d'arrivée.
- Le carburant vaut `distance × L/km + attente × L/h / 60`. Les hypothèses par défaut sont 2 L/km, 6 L/h au ralenti et 2,68 kg de CO₂ par litre.
- Chaque variable binaire associe un camion à une place. Chaque camion occupe exactement une place, chaque place accueille au plus un camion. SciPy résout cette affectation linéaire avec `linear_sum_assignment` en minimisant la somme des coûts `α × minutes + β × litres`. Les rangs sont réordonnés par numéro de camion à destination identique, sans changer le coût optimal. La gestion classique choisit le site ouvert le plus proche.
- Dans le scénario initial, l'attente passe de 553,20 à 337,60 minutes cumulées et le carburant de 126,90 à 125,26 L. Seul le coût pondéré est minimisé. Les gains individuels varient avec les paramètres.

AI4I décrit des observations synthétiques sans horizon temporel de prévision. La cadence, les émissions et les trajets sont des hypothèses pédagogiques. Une utilisation opérationnelle demanderait des données minières, une validation temporelle sur site et des règles de sécurité adaptées.
