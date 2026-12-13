# Cote des voitures d'occasion

## 1. Présentation du projet

Ce projet a été réalisé dans le cadre du module d'intelligence artificielle. Il consiste à développer une application web combinant deux notions d'IA :

- **IA prédictive : la régression**, utilisée pour estimer le prix d'une voiture d'occasion à partir de ses caractéristiques.
- **IA générative : les sorties structurées**, utilisées pour transformer une annonce automobile rédigée en langage naturel en données structurées au format JSON.

L'application permet à un utilisateur de saisir une annonce de voiture d'occasion en texte libre. Un modèle de langage (LLM) extrait automatiquement les informations importantes, comme la marque, le modèle, l'année ou le kilométrage. Ces informations sont ensuite transmises à un modèle de régression entraîné sur des annonces automobiles afin d'estimer le prix du véhicule.

Les deux notions ont donc un rôle complémentaire :
1. Le LLM transforme une annonce textuelle en données exploitables.
2. Le modèle de régression utilise ces données pour prédire le prix du véhicule.

L'objectif est de montrer comment l'IA générative peut préparer les données nécessaires à un modèle d'IA prédictive.

---

## 2. Installation

### 2.1. Prérequis

Pour exécuter le projet, il faut disposer de :

- Python 3.12 ;
- Git ;
- Une connexion Internet ;
- Une clé API Google Gemini pour utiliser l'extraction des informations.

### 2.2. Récupération du projet

Cloner le dépôt GitHub :

```bash
git clone https://github.com/aliuluan/Projet_IA.git
```

Se placer dans le dossier du projet :

```bash
cd Projet_IA
```

### 2.3. Création de l'environnement virtuel

Sous Windows :

```bash
python -m venv .venv
.venv\Scripts\activate
```

Sous Linux ou macOS :

```bash
python -m venv .venv
source .venv/bin/activate
```

### 2.4. Installation des dépendances

Installer les bibliothèques nécessaires au fonctionnement du projet :

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2.5. Configuration de l'API Gemini

L'extraction des informations des annonces utilise l'API Google Gemini.

Pour obtenir une clé API, rendez-vous sur [Google AI Studio](https://aistudio.google.com/).

À la racine du projet, créer un fichier `.env` à partir du fichier `.env.example` :

Sous Windows :

```bash
copy .env.example .env
```

Sous Linux ou macOS :

```bash
cp .env.example .env
```

Ouvrir ensuite le fichier `.env` et renseigner votre clé API :

```env
GEMINI_API_KEY=votre_cle_api
```

**Important :** le fichier `.env` contient une information personnelle et ne doit jamais être envoyé sur GitHub. Il est exclu du dépôt grâce au fichier `.gitignore`.

---

## 3. Utilisation du projet

### 3.1. Lancer l'application web

Une fois les dépendances installées et la clé API configurée, lancer l'application avec Streamlit :

```bash
python -m streamlit run app.py
```

L'application s'ouvre automatiquement dans le navigateur à l'adresse :

```text
http://localhost:8501
```

Si le navigateur ne s'ouvre pas automatiquement, il suffit de copier cette adresse dans celui-ci.

### 3.2. Utiliser l'application

L'utilisateur peut saisir une annonce automobile en langage naturel.

Par exemple :

```text
Je vends une Ford Fiesta de 2018 avec 45 000 miles.
Elle possède une boîte manuelle et un moteur essence de 1.0 litre.
Le véhicule est en bon état.
```

L'application effectue alors les étapes suivantes :

1. **Extraction des informations :** le LLM analyse le texte et identifie les caractéristiques du véhicule.
2. **Structuration des données :** les informations extraites sont organisées dans un JSON conforme au schéma attendu.
3. **Vérification :** les informations extraites sont contrôlées avant d'être utilisées.
4. **Prédiction du prix :** les caractéristiques sont transmises au modèle de régression.
5. **Affichage du résultat :** l'application présente le prix estimé et une fourchette indicative.

Des exemples d'annonces sont également disponibles directement dans l'interface pour faciliter la prise en main.

### 3.3. Exécuter les notebooks

Les notebooks permettent de comprendre et de reproduire les expérimentations réalisées pendant le projet.

Ils se trouvent dans le dossier `notebooks/`.

**Notebook 01 – Régression**

```bash
jupyter notebook notebooks/01_regression.ipynb
```

Ce notebook permet notamment de :
- Charger et nettoyer les données automobiles ;
- Étudier les différentes variables ;
- Comparer plusieurs modèles de régression ;
- Évaluer les performances des modèles ;
- Entraîner et sauvegarder le modèle final.

**Notebook 02 – Sorties structurées**

```bash
jupyter notebook notebooks/02_sorties_structurees.ipynb
```

Ce notebook permet de :
- Tester l'extraction des caractéristiques automobiles avec Gemini ;
- Comparer différentes configurations de prompts ;
- Évaluer la conformité des sorties JSON ;
- Comparer les résultats des différentes variantes.

Les résultats des extractions sont sauvegardés dans le dossier `resultats/`. Lorsque les résultats existent déjà et que `REFAIRE_APPELS` est désactivé, le notebook peut réutiliser les résultats enregistrés sans effectuer de nouveaux appels à l'API.

---

## 4. Structure du projet

L'organisation du dépôt est la suivante :

```text
Projet_IA/
│
├── app.py                         # Application web Streamlit
│
├── data/
│   ├── raw/                       # Données automobiles originales
│   └── annonces_annotees.json     # Annonces de test et exemples
│
├── models/
│   ├── modele_prix.joblib         # Modèle de régression entraîné
│   └── metadonnees.json           # Métadonnées nécessaires aux prédictions
│
├── notebooks/
│   ├── 01_regression.ipynb        # Entraînement et évaluation du modèle
│   └── 02_sorties_structurees.ipynb # Expérimentations sur les extractions
│
├── resultats/
│   ├── extraction_A.json          # Résultats de la variante A
│   ├── extraction_B.json          # Résultats de la variante B
│   ├── extraction_C.json          # Résultats de la variante C
│   └── extraction_D.json          # Résultats de la variante D
│
├── src/
│   ├── extract.py                 # Extraction des caractéristiques avec Gemini
│   └── predict.py                 # Chargement du modèle et prédiction du prix
│
├── .env.example                   # Exemple de configuration de l'API
├── .gitignore                     # Fichiers exclus du dépôt
├── requirements.txt               # Dépendances Python
└── README.md                      # Documentation du projet
```

Le modèle de régression est entraîné à l'avance dans le notebook 01, puis sauvegardé dans le dossier `models/`. L'application charge directement ce modèle au démarrage : elle ne le réentraîne pas à chaque utilisation.

---

## 5. Données utilisées

### 5.1. Jeu de données automobile

Le modèle de régression est entraîné à partir du jeu de données :

[100,000 UK Used Car Data set – Kaggle](https://www.kaggle.com/datasets/adityadesai13/used-car-dataset-ford-and-mercedes)

Ce jeu de données contient des annonces de voitures d'occasion britanniques et leurs caractéristiques.

Il comprend notamment les variables suivantes :

| Variable | Description |
|---|---|
| `brand` | Marque du véhicule |
| `model` | Modèle du véhicule |
| `year` | Année de fabrication |
| `mileage` | Kilométrage |
| `transmission` | Type de boîte de vitesses |
| `fuelType` | Type de carburant |
| `engineSize` | Cylindrée du moteur |
| `price` | Prix du véhicule |

Le jeu de données original contient environ **108 540 lignes**.

Après le nettoyage et la préparation des données, le jeu utilisé contient environ **97 676 lignes**.

La licence du jeu de données est **CC0 1.0 (Creative Commons Zero)**.

### 5.2. Préparation des données

Plusieurs opérations de préparation ont été réalisées avant l'entraînement :

- Suppression des données inutilisables ;
- Nettoyage et harmonisation des noms de marques ;
- Sélection des variables utiles à la prédiction ;
- Préparation des données pour l'entraînement des modèles.

Une attention particulière a été portée à l'harmonisation des noms de marques afin d'éviter de considérer une même marque comme plusieurs catégories différentes.

### 5.3. Annonces automobiles rédigées

Le jeu de données Kaggle contient des caractéristiques sous forme de colonnes, mais pas les annonces complètes en langage naturel nécessaires à l'expérimentation sur les sorties structurées.

Des annonces textuelles ont donc été rédigées manuellement pour tester l'extraction avec le LLM.

Le fichier `data/annonces_annotees.json` contient :
- 34 annonces utilisées pour l'évaluation ;
- 3 exemples utilisés pour guider le LLM (few-shot learning) ;
- Les caractéristiques attendues pour les annonces annotées.

Ces annonces ont été rédigées par les membres du projet. Elles servent à évaluer la capacité du LLM à retrouver les bonnes informations dans un texte libre.

---

## 6. Résultats de la régression

### 6.1. Objectif

L'objectif de la régression est de prédire le prix d'une voiture d'occasion à partir de ses caractéristiques.

La variable cible est `price`.

Les variables explicatives sont principalement :
- La marque ;
- Le modèle ;
- L'année ;
- Le kilométrage ;
- La transmission ;
- Le carburant ;
- La cylindrée.

### 6.2. Modèles testés

Plusieurs modèles de régression ont été entraînés et comparés afin de sélectionner celui qui fournit les meilleures prédictions.

Les expérimentations sont réalisées dans le notebook `01_regression.ipynb`.

Le modèle final retenu est **XGBoost**, avec une profondeur maximale de 8.

Il est sauvegardé dans :

```text
models/modele_prix.joblib
```

Les métadonnées nécessaires à son utilisation sont enregistrées dans :

```text
models/metadonnees.json
```

### 6.3. Évaluation des performances

Les performances sont évaluées sur des données qui n'ont pas servi à l'entraînement.

Les métriques utilisées sont :

- **MAE (Mean Absolute Error)** : mesure l'erreur absolue moyenne entre les prix réels et les prix prédits.
- **RMSE (Root Mean Squared Error)** : pénalise davantage les erreurs importantes.
- **R² (coefficient de détermination)** : indique la part de la variation des prix expliquée par le modèle.

Résultats obtenus :

| Modèle | MAE | RMSE | R² |
|---|---:|---:|---:|
| Modèle 1 | À reprendre du notebook | À reprendre du notebook | À reprendre du notebook |
| Modèle 2 | À reprendre du notebook | À reprendre du notebook | À reprendre du notebook |
| XGBoost (profondeur 8) | À reprendre du notebook | À reprendre du notebook | À reprendre du notebook |

Le modèle XGBoost avec une profondeur de 8 a été retenu pour être utilisé dans l'application.

---

## 7. Résultats de l'extraction structurée

### 7.1. Objectif

L'objectif de cette partie est de transformer une annonce automobile rédigée en langage naturel en un objet JSON contenant les caractéristiques du véhicule.

Par exemple, à partir d'une annonce comme :

```text
Je vends une Ford Fiesta de 2018 avec 45 000 miles.
Elle possède une boîte manuelle et un moteur essence.
```

Le LLM doit produire des informations structurées telles que :

```json
{
  "brand": "ford",
  "model": "fiesta",
  "year": 2018,
  "mileage": 45000,
  "transmission": "Manual",
  "fuelType": "Petrol"
}
```

Ces informations peuvent ensuite être transmises au modèle de régression.

### 7.2. Expériences réalisées

Quatre variantes ont été testées afin d'étudier l'influence du prompt et du format de sortie sur la qualité des extractions.

| Variante | Description |
|---|---|
| A | Extraction avec un schéma JSON imposé, sans exemples (zero-shot) |
| B | Extraction avec un schéma JSON et trois exemples (few-shot) |
| C | Extraction avec un schéma JSON, mais sans fournir la liste des modèles disponibles |
| D | Extraction sans imposer de schéma de sortie |

Ces expériences permettent de comparer différentes façons de guider un LLM.

### 7.3. Évaluation

L'évaluation repose sur les 34 annonces annotées manuellement.

Les résultats sont comparés aux caractéristiques attendues dans le fichier `annonces_annotees.json`.

Les critères étudiés sont notamment :
- La capacité à retrouver la marque ;
- La capacité à retrouver le modèle ;
- La précision de l'année et du kilométrage ;
- La bonne identification de la transmission et du carburant ;
- La conformité du résultat au format JSON attendu.

Résultats observés lors des appels :

| Variante | Annonces correctement traitées | Observations |
|---|---:|---|
| A | 31 / 34 | 3 erreurs liées à une limitation de quota API (HTTP 429) |
| B | 28 / 34 | 6 erreurs liées à une limitation de quota |
| C | 27 / 34 | 7 erreurs dû au quota |
| D | 28 / 34 | 6 erreurs dû au quota |

**Attention :** les erreurs HTTP 429 correspondent à une limitation de l'API et ne signifient pas nécessairement que le LLM a mal compris l'annonce. Elles doivent être distinguées des erreurs réelles d'extraction.

Les résultats complets des variantes C et D, ainsi que l'évaluation détaillée de chaque champ, doivent être ajoutés après analyse des fichiers JSON correspondants.

---

## 8. Limites et améliorations possibles

Le projet présente plusieurs limites.

### 8.1. Limites de l'extraction

- Le LLM peut ne pas reconnaître certaines marques ou certains modèles.
- Certaines informations peuvent être absentes de l'annonce.
- Des erreurs d'extraction peuvent entraîner une mauvaise prédiction du prix.
- Les appels à l'API Gemini peuvent être limités par des quotas, comme le montrent les erreurs HTTP 429 observées.

### 8.2. Limites de la régression

- Le modèle ne connaît que les marques et modèles présents dans les données d'entraînement.
- La qualité de la prédiction dépend de la qualité des caractéristiques extraites.
- Le prix estimé reste une approximation et ne remplace pas une expertise automobile.
- Certains facteurs importants, comme l'état réel du véhicule ou son historique d'entretien, ne sont pas nécessairement disponibles dans les données.

### 8.3. Améliorations possibles

Plusieurs pistes pourraient améliorer le projet :
- Augmenter le nombre d'annonces annotées pour évaluer plus précisément l'extraction ;
- Améliorer les prompts et les exemples fournis au LLM ;
- Ajouter une gestion plus avancée des erreurs et des quotas API ;
- Enrichir les données d'entraînement avec de nouvelles marques et de nouveaux modèles ;
- Ajouter de nouvelles caractéristiques pour améliorer la précision de la prédiction.

---

## 9. Sources et licences

### Jeu de données

- [100,000 UK Used Car Data set – Kaggle](https://www.kaggle.com/datasets/adityadesai13/used-car-dataset-ford-and-mercedes)
- Licence : CC0 1.0.

### Outils et bibliothèques

- [Python](https://www.python.org/)
- [Streamlit](https://streamlit.io/)
- [Google Gemini API](https://ai.google.dev/)
- [Scikit-learn](https://scikit-learn.org/)
- [XGBoost](https://xgboost.readthedocs.io/)
- [Pandas](https://pandas.pydata.org/)
- [Jupyter](https://jupyter.org/)

### Données rédigées manuellement

Les 34 annonces d'évaluation et les 3 exemples few-shot ont été rédigés par les membres du projet. Ils ne proviennent pas du jeu de données Kaggle.

