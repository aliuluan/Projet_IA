"""Prédiction du prix d'une voiture d'occasion (partie A, régression).

Ce module est utilisé par le notebook 02 et par l'application. Il charge le pipeline entraîné
par le notebook 01 (`models/modele_prix.joblib`) et ses métadonnées (`models/metadonnees.json`).
Il n'entraîne jamais rien.
"""
import json
import warnings
from pathlib import Path

import joblib
import pandas as pd

RACINE = Path(__file__).resolve().parents[1]
DOSSIER_MODELES = RACINE / "models"

CHAMPS_OBLIGATOIRES = ["brand", "model", "year", "mileage"]
CHAMPS_FACULTATIFS = ["transmission", "fuelType", "engineSize"]

# Variantes d'écriture courantes de la marque (le LLM peut écrire « Mercedes-Benz »)
ALIAS_MARQUES = {"mercedes-benz": "mercedes", "mercedes benz": "mercedes", "merc": "mercedes",
                 "vw": "volkswagen", "hyundi": "hyundai"}


def charger_modele(dossier=DOSSIER_MODELES):
    """Charge le modèle et ses métadonnées. À appeler une seule fois, au démarrage."""
    dossier = Path(dossier)
    chemin_modele = dossier / "modele_prix.joblib"
    chemin_meta = dossier / "metadonnees.json"
    if not chemin_modele.exists() or not chemin_meta.exists():
        raise FileNotFoundError(
            f"Modèle introuvable dans {dossier}. Exécutez d'abord notebooks/01_regression.ipynb "
            "(il crée modele_prix.joblib et metadonnees.json), puis versionnez ces deux fichiers.")
    with open(chemin_meta, encoding="utf-8") as f:
        meta = json.load(f)

    import sklearn
    import xgboost
    attendu = meta.get("versions", {})
    actuel = {"scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__}
    for lib, version in actuel.items():
        if attendu.get(lib) and attendu[lib] != version:
            warnings.warn(f"{lib} {version} installé, mais le modèle a été entraîné avec {attendu[lib]} : "
                          "le chargement ou les prédictions peuvent être incorrects (voir requirements.txt).")
    return joblib.load(chemin_modele), meta


def completer_annonce(annonce, meta):
    """Valide l'annonce, rectifie la casse du modèle, complète les champs facultatifs manquants.

    Renvoie (annonce complète, liste des champs complétés, liste d'avertissements).
    Lève ValueError si un champ obligatoire manque ou si la marque / une catégorie est invalide.
    """
    a = {k: annonce.get(k) for k in meta["features"]}
    manquants = [c for c in CHAMPS_OBLIGATOIRES if a[c] is None]
    if manquants:
        raise ValueError(f"Champs obligatoires manquants : {manquants}")

    avertissements = []
    marque = str(a["brand"]).strip().lower()
    a["brand"] = ALIAS_MARQUES.get(marque, marque)
    if a["brand"] not in meta["modeles_par_marque"]:
        raise ValueError(f"Marque inconnue : {a['brand']} "
                         f"(marques gérées : {sorted(meta['modeles_par_marque'])})")

    index = {m.lower(): m for m in meta["modeles_par_marque"][a["brand"]]}
    canon = index.get(str(a["model"]).strip().lower())
    if canon:
        a["model"] = canon
    else:
        avertissements.append(f"Modèle '{a['model']}' absent des données d'entraînement pour "
                              f"{a['brand']} : estimation peu fiable.")

    defauts = (meta["defauts"]["par_modele"].get(f"{a['brand']}|{a['model']}")
               or meta["defauts"]["par_marque"][a["brand"]])
    imputes = []
    for champ in CHAMPS_FACULTATIFS:
        if a[champ] is None:
            a[champ] = defauts[champ]
            imputes.append(champ)

    for champ, (lo, hi) in meta["bornes"].items():
        try:
            valeur = float(a[champ])
        except (TypeError, ValueError):
            raise ValueError(f"{champ}={a[champ]!r} n'est pas un nombre")
        if not lo <= valeur <= hi:
            avertissements.append(f"{champ}={a[champ]} hors du domaine d'entraînement "
                                  f"[{lo:g}, {hi:g}] : extrapolation.")
    for champ, valeurs in meta["valeurs"].items():
        if a[champ] not in valeurs:
            raise ValueError(f"{champ}={a[champ]!r} invalide (valeurs possibles : {valeurs})")
    return a, imputes, avertissements


def predire_prix(annonce, modele, meta):
    """Prix estimé (£) d'une annonce structurée, avec fourchette à 80 % et traçabilité."""
    a, imputes, avertissements = completer_annonce(annonce, meta)
    df = pd.DataFrame([a])[meta["features"]]
    prix = float(modele.predict(df)[0])
    lo, hi = meta["bande_80"]
    return {"prix_estime": round(prix, -1),
            "fourchette_80": (round(prix * lo, -1), round(prix * hi, -1)),
            "annonce_completee": a,
            "champs_completes": imputes,
            "avertissements": avertissements}
