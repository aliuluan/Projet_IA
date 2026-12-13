# Données

## `raw/` : annonces de voitures d'occasion

- **Source** : *100,000 UK Used Car Data set* (Aditya Desai), Kaggle  
  https://www.kaggle.com/datasets/adityadesai13/used-car-dataset-ford-and-mercedes
- **Licence** : CC0 1.0 (domaine public). La redistribution est autorisée.
- **Contenu** : un CSV par marque (`audi`, `bmw`, `ford`, `hyundi`, `merc`, `skoda`, `toyota`, `vauxhall`, `vw`),
  plus `cclass.csv` et `focus.csv` (fichiers par modèle) et deux fichiers `unclean ...` (versions brutes, non utilisées).
  Prix en livres (£), kilométrage en **miles**, annonces britanniques datant d'environ 2020.
- **À faire une fois** : télécharger l'archive sur Kaggle et copier **tous les `.csv`** dans `data/raw/`.

Le notebook `01_regression.ipynb` s'occupe du nettoyage (noms de marques, valeurs impossibles, doublons).

## `annonces_annotees.json` : jeu d'annonces rédigées par l'équipe

3 annonces servent d'exemples au few-shot, 34 annonces constituent le jeu de test de l'extraction
(catégories : standard, abrégé, kilomètres, champs manquants, pièges, anglais, fautes, hors périmètre).
Les annotations sont faites à la main ; kilométrage attendu en miles.
