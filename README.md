# Cote des voitures d'occasion : régression × sorties structurées

Projet du module d'IA (sujet n°10) : une application web qui estime le prix d'une voiture d'occasion **à partir d'une annonce rédigée en texte libre**.

- **IA générative : sorties structurées.** Un LLM (Gemini) transforme l'annonce en JSON conforme à un schéma (marque, modèle, année, kilométrage, boîte, carburant, cylindrée).
- **IA prédictive : régression.** Un modèle XGBoost, entraîné sur ~98 000 annonces britanniques, estime le prix à partir de ce JSON.

Si on retire l'une des deux notions, l'application ne fonctionne plus : sans le LLM, pas de passage du texte aux variables ; sans la régression, pas de prix.

```
annonce (texte libre) ──► LLM + schéma (src/extract.py) ──► JSON ──► régression (src/predict.py) ──► prix + fourchette
```

> **Auteurs :** ALIU Luan, DJUISSI DEYNOU Syntyche (groupe A)

---

## 1. Installation

Prérequis : Python 3.12 (recommandé).

```bash
git clone https://github.com/aliuluan/Projet_IA.git
cd DEPOT
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

**Clé d'API Gemini** (gratuite : https://aistudio.google.com/apikey). 

```bash
cp .env.example .env               # puis éditer .env et renseigner GEMINI_API_KEY
```

## 2. Lancer

| Quoi | Comment |
|---|---|
| Notebook de la régression | `jupyter notebook notebooks/01_regression.ipynb` |
| Notebook des sorties structurées | `jupyter notebook notebooks/02_sorties_structurees.ipynb` |
| Application web | _à compléter (`streamlit run app.py`)_ |

Le modèle entraîné est **versionné** (`models/`) : l'application et le notebook 02 le chargent sans réentraîner. Le notebook 01 ne sert qu'à le régénérer. Le notebook 02 fonctionne **sans clé API** : il relit alors les sorties du LLM enregistrées dans `resultats/`.

Les notebooks fonctionnent aussi dans **Google Colab** : la première cellule clone le dépôt.

## 3. Structure du dépôt

```
data/raw/                      CSV Kaggle (CC0)
data/annonces_annotees.json    34 annonces de test + 3 exemples few-shot, annotées à la main
models/                        modele_prix.joblib, metadonnees.json (générés par le notebook 01)
notebooks/                     01_regression, 02_sorties_structurees
resultats/                     sorties du LLM enregistrées (tableaux reproductibles sans clé)
src/predict.py                 chargement du modèle, predire_prix
src/extract.py                 schéma Pydantic, prompts, appel Gemini, évaluation
requirements.txt               versions figées
```

## 4. Données

| Jeu | Source | Licence |
|---|---|---|
| Annonces de voitures d'occasion (108 540 lignes, 97 676 après nettoyage) | [100,000 UK Used Car Data set](https://www.kaggle.com/datasets/adityadesai13/used-car-dataset-ford-and-mercedes) (Kaggle) | CC0 1.0 |
| Annonces en texte libre | rédigées par l'équipe (`data/annonces_annotees.json`) | à définir |

Prix en livres (£), kilométrage en **miles**, annonces britanniques d'environ 2020. Détails dans `data/README.md`.

## 5. Rôle de chaque notion

### Sorties structurées (`src/extract.py`)

Le LLM reçoit l'annonce et un schéma Pydantic (`Voiture`) imposé à l'API : listes fermées pour la marque, la boîte et le carburant, champs nullables pour ne rien inventer. Le schéma est vérifié contre les métadonnées du modèle de prix (`verifier_coherence_schema`), pour que les deux parties restent alignées.

### Régression (`src/predict.py`)

Pipeline scikit-learn : one-hot sur les catégories, XGBoost entraîné sur `log(prix)` (`TransformedTargetRegressor`, métriques calculées en £). `predire_prix` complète les champs facultatifs manquants, **refuse** si marque, modèle, année ou kilométrage manquent, avertit hors du domaine d'entraînement, et renvoie une fourchette à 80 % calculée sur le jeu de test.

## 6. Expériences et résultats

> Les chiffres de la partie A proviennent de l'exécution du notebook 01 (graine 42). **Recopiez ceux de la partie B après exécution du notebook 02.**

### 6.1 Régression

Découpage 80 / 20 (train 78 140, test 19 536), doublons retirés avant le découpage. Les choix (modèle, profondeur, nettoyage) sont faits par **validation croisée à 5 plis sur le train** ; le test n'est utilisé qu'une fois.

**Expérience 1 : famille de modèles** (validation croisée, MAE en £ ± écart-type entre plis)

| Modèle | MAE | RMSE | MAPE | R² |
|---|---|---|---|---|
| Baseline (moyenne) | 7 108,6 ± 37,3 | 9 882,5 | 56,9 % | 0,000 |
| Régression linéaire | 1 646,3 ± 19,4 | 2 855,4 | 9,68 % | 0,916 |
| Linéaire + polynômes + Ridge | 1 644,6 ± 19,6 | 2 838,8 | 9,66 % | 0,917 |
| Random Forest (borné) | 1 660,4 ± 17,9 | 2 856,9 | 9,87 % | 0,916 |
| **XGBoost (profondeur 6)** | **1 362,5 ± 21,4** | **2 236,1** | **8,12 %** | **0,949** |

Polynômes + Ridge n'apportent rien de mesurable ; le Random Forest, borné pour tenir en temps, ne dépasse pas le linéaire ; XGBoost est nettement meilleur.

**Expérience 2 : `max_depth` d'XGBoost** (validation croisée)

| Profondeur | MAE validation | MAE entraînement |
|---|---|---|
| 2 | 1 840,0 ± 19,7 | 1 830,2 |
| 4 | 1 503,2 ± 24,2 | 1 471,4 |
| 6 | 1 362,5 ± 21,4 | 1 281,8 |
| **8** (retenue) | 1 302,2 ± 14,8 | 1 140,3 |
| 10 | 1 288,4 ± 15,4 | 1 016,0 |

Règle : la profondeur la plus petite dont la MAE de validation est à moins d'un écart-type de la meilleure. Sous-apprentissage à faible profondeur, surapprentissage modéré à partir de 8.

**Expérience 3 : nettoyage des prix aberrants** (18 lignes signalées sur 78 140)

| Entraînement | MAE | RMSE | MedAE |
|---|---|---|---|
| Brut | 1 302,2 ± 14,8 | 2 161,3 | 837,2 |
| Nettoyé | 1 302,1 ± 14,1 | 2 174,0 | 834,4 |

Aucune différence mesurable. Le filtre retire aussi des Mercedes A Class à moteur 4,0 L probablement légitimes (versions AMG).

**Évaluation finale sur le test** (jamais utilisé avant)

| Modèle | MAE (£) | RMSE (£) | MAPE (%) | MedAE (£) |
|---|---|---|---|---|
| Baseline (moyenne) | 7 025,1 | 9 810,9 | 56,5 | 5 896,5 |
| Régression linéaire | 1 614,2 | 2 817,1 | 9,56 | 1 044,3 |
| Linéaire + polynômes + Ridge | 1 613,0 | 2 820,9 | 9,54 | 1 047,6 |
| Random Forest (borné) | 1 612,1 | 2 807,9 | 9,65 | 1 004,3 |
| **XGBoost (profondeur 8), modèle final** | **1 282,9** | **2 227,0** | **7,69** | **820,9** |

Le modèle final se trompe en moyenne de ~1 280 £ (environ 7,7 % du prix). Le test confirme la validation croisée.

### 6.2 Sorties structurées

> _À compléter après exécution du notebook 02 : tableau des variantes A (zero-shot), B (few-shot), C (sans liste de modèles), D (sans schéma imposé) : précision globale, sorties conformes, champs inventés ; précision par catégorie ; impact des erreurs d'extraction sur le prix._

| Variante | Précision globale | Conformes au schéma | Champs inventés |
|---|---|---|---|
| A. zero-shot | … | … | … |
| B. few-shot | … | … | … |
| C. sans liste de modèles | … | … | … |
| D. sans schéma imposé | … | … | … |

## 7. Limites constatées

- **Données** : annonces britanniques d'environ 2020 (prix en £, miles) ; le modèle n'est pas représentatif du marché actuel ni français. Pas d'état, de finition, d'options ni d'historique.
- **Variantes confondues** sous un même nom de modèle (A45 AMG sous « A Class ») : erreurs importantes sur les versions sportives. Le modèle sous-estime des voitures chères atypiques et est moins fiable sous 5 000 £.
- **Données douteuses** : quelques prix mal saisis dans les données (une Hyundai i10 à 92 000 £) ; le filtre automatique retire l'évident mais peut retirer des voitures légitimes.
- **Random Forest borné** : comparaison avec XGBoost pas tout à fait à armes égales. Une seule graine, écarts inférieurs à l'écart-type entre plis non significatifs.
- **Fourchette à 80 %** empirique (valable en moyenne, pas adaptée à chaque annonce) ; la régression quantile permettrait mieux.
- **Extraction** : 34 annonces de test rédigées par l'équipe (pas de vraies annonces), annotations manuelles, une seule exécution à température 0, dépendance à l'API (clé, quota). Le schéma garantit la forme, pas l'exactitude du contenu. La conversion km → miles est confiée au LLM.
- _à compléter avec ce que vous constaterez dans l'application_

## 8. Utilisation d'un assistant d'IA

Un assistant de programmation (Claude) a aidé à écrire et relire le code et les notebooks. Chaque choix (prétraitement, modèle, métriques, prompt, schéma) a été compris et peut être expliqué par les deux membres du binôme.

## 9. Reproductibilité

- Graine fixe (`SEED = 42`) pour le découpage et les modèles.
- Versions figées dans `requirements.txt` : un modèle `joblib` n'est fiable qu'avec les mêmes versions de scikit-learn et XGBoost (la fonction `charger_modele` avertit en cas de différence).
- Aucune clé d'API dans le dépôt : `.env` est exclu par `.gitignore`.
