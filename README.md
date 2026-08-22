# 🤖 Atelier Scikit-learn – Prédiction de l'état des capteurs IoT

## 📌 Contexte

Une entreprise possède plusieurs bâtiments équipés de capteurs IoT collectant température, humidité, pression, consommation énergétique, bâtiment, date et heure de mesure, ainsi qu'un **état** (`OK`, `ALERTE`, `ERREUR`). L'objectif de cet atelier est de construire un modèle de **Machine Learning** capable de prédire automatiquement l'état d'un capteur à partir de ses mesures.

Atelier réalisé dans le cadre du cours **Python pour ML et IA 2** – P1 IA, Orange Digital Center (ODC) .

## 🎯 Objectifs

Suivre le workflow classique du Machine Learning supervisé :

```
Dataset → Chargement → Exploration → Nettoyage → X / y → Train / Test →
Prétraitement → Modèle → fit() → predict() → Évaluation → Sauvegarde → Chargement → Réutilisation
```

## 🗂️ Structure du projet

```
atelier_scikit-learn_iot/
├── data/
│   └── mesures_capteurs.csv
├── notebooks/
│   └── atelier_scikit-learn_iot.ipynb
└── models/
    ├── modele_capteur.joblib
    └── modele_capteur.pkl
```

## 🧩 Contenu de l'atelier

| Partie | Sujet |
|---|---|
| 0 | Mise en place de l'environnement (structure, import des librairies, exploration initiale) |
| 1 | Gestion des doublons (détection et suppression) |
| 2 | Sélection de `y` (cible = `etat`) et `X` (caractéristiques = `temperature`, `humidite`, `pression`, `consommation`) — identification du type de problème ML |
| 3 | Découpage Train/Test (80/20, `random_state` fixé, `stratify` pour conserver les proportions de classes) |
| 4 | Gestion des valeurs manquantes avec `SimpleImputer` (stratégie médiane) |
| 5 | Mise à l'échelle avec `StandardScaler` |
| 6 | Entraînement et prédiction avec un modèle **KNN** (k=5) |
| 7 | Évaluation du modèle (Accuracy, matrice de confusion, rapport de classification, precision/recall/F1) |
| 8 | Sauvegarde du modèle (Joblib et Pickle) |
| 9 | Chargement et réutilisation du modèle sur une nouvelle mesure |
| 10 | Bonus – fonctionnalité additionnelle pertinente |

## 🔍 Type de problème

**Classification supervisée multi-classes** : prédire une variable catégorielle (`etat` ∈ {OK, ALERTE, ERREUR}) à partir de variables numériques continues.

## 🛠️ Pipeline de prétraitement

1. **Imputation** (`SimpleImputer`, stratégie = médiane) — robuste aux valeurs aberrantes, contrairement à la moyenne
2. **Standardisation** (`StandardScaler`) — nécessaire car KNN est un algorithme basé sur la distance : sans mise à l'échelle, les variables avec une plus grande amplitude (ex. consommation) domineraient le calcul de distance

⚠️ Les paramètres (médianes, moyennes/écarts-types) sont appris **uniquement sur `X_train`**, puis appliqués à `X_train` et `X_test` — afin d'éviter toute fuite de données (data leakage).

## 📊 Évaluation du modèle

- **Accuracy** : proportion de prédictions correctes — peut être trompeuse en cas de classes déséquilibrées (ex. beaucoup de `OK`, peu d'`ERREUR`)
- **Matrice de confusion** : détail des prédictions correctes/incorrectes par classe, visualisée avec Seaborn (`heatmap`)
- **Rapport de classification** : precision, recall, F1-score par classe
- **Precision** : à privilégier quand le coût des faux positifs est élevé
- **Recall** : à privilégier quand le coût des faux négatifs est élevé (ex. ne pas rater une `ERREUR`)
- **F1-score** : compromis entre precision et recall, utile en cas de classes déséquilibrées

## ▶️ Utilisation

```bash
pip install scikit-learn pandas seaborn matplotlib joblib jupyter
jupyter notebook notebooks/atelier_scikit-learn_iot.ipynb
```

## 💾 Sauvegarde et réutilisation du modèle

```python
import joblib
joblib.dump(modele, "models/modele_capteur.joblib")
modele_charge = joblib.load("models/modele_capteur.joblib")
modele_charge.predict(nouvelle_mesure)
```

## 📦 Livrable attendu

Dossier `atelier_scikit-learn_iot/` complet, poussé sur un dépôt public GitHub avec commits explicites au fur et à mesure.

## 👤 Auteure

**Rokhaya Coumba Diouf** – parcours IA (P1 IA) Orange Digital Center (ODC)
