"""Extraction d'une annonce en texte libre vers un JSON structuré (partie B, sorties structurées).

Le LLM (Gemini) transforme une annonce en un objet conforme au schéma `Voiture`, qui reprend
exactement les 7 variables du modèle de prix (partie A). Ce module est utilisé par le notebook 02
et par l'application.
"""
import json
import os
import re
import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

RACINE = Path(__file__).resolve().parents[1]
MODELE_LLM_DEFAUT = "gemini-3.5-flash-lite"      # surchargeable avec la variable GEMINI_MODEL

CHAMPS = ["brand", "model", "year", "mileage", "transmission", "fuelType", "engineSize"]
MARQUES = ["audi", "bmw", "ford", "hyundai", "mercedes", "skoda", "toyota", "vauxhall", "volkswagen"]
BOITES = ["Manual", "Automatic", "Semi-Auto"]
CARBURANTS = ["Petrol", "Diesel", "Hybrid"]


# ----------------------------------------------------------------------------- schéma
class Voiture(BaseModel):
    """Schéma de sortie imposé au LLM. Tout champ absent de l'annonce vaut null (jamais inventé)."""

    brand: Literal["audi", "bmw", "ford", "hyundai", "mercedes", "skoda",
                   "toyota", "vauxhall", "volkswagen"] | None = Field(
        default=None, description="Marque de la voiture, en minuscules. null si la marque n'est pas dans la liste.")
    model: str | None = Field(
        default=None, description="Modèle de la voiture (ex. Fiesta, C Class, 3 Series)")
    year: int | None = Field(
        default=None, description="Année de fabrication ou de première mise en circulation")
    mileage: float | None = Field(
        default=None, description="Kilométrage en MILES (convertir si l'annonce donne des kilomètres)")
    transmission: Literal["Manual", "Automatic", "Semi-Auto"] | None = Field(
        default=None, description="Type de boîte de vitesses")
    fuelType: Literal["Petrol", "Diesel", "Hybrid"] | None = Field(
        default=None, description="Type de carburant. null pour électrique, GPL, etc.")
    engineSize: float | None = Field(
        default=None, description="Cylindrée du moteur en litres (ex. 1.5)")


def verifier_coherence_schema(meta):
    """Le schéma doit rester aligné sur ce que le modèle de prix connaît (métadonnées de la partie A)."""
    assert set(MARQUES) == set(meta["modeles_par_marque"]), "Marques du schéma ≠ marques du modèle de prix"
    assert set(BOITES) == set(meta["valeurs"]["transmission"]), "Boîtes du schéma ≠ celles du modèle"
    assert set(CARBURANTS) == set(meta["valeurs"]["fuelType"]), "Carburants du schéma ≠ ceux du modèle"
    assert list(CHAMPS) == list(meta["features"]), "Champs du schéma ≠ variables du modèle"


# ----------------------------------------------------------------------------- clé et client
def lire_cle_api():
    """GEMINI_API_KEY : variable d'environnement, puis fichier .env, puis secrets Colab."""
    cle = os.environ.get("GEMINI_API_KEY")
    if cle:
        return cle
    try:
        from dotenv import load_dotenv
        load_dotenv(RACINE / ".env")
        cle = os.environ.get("GEMINI_API_KEY")
        if cle:
            return cle
    except ImportError:
        pass
    try:
        from google.colab import userdata
        return userdata.get("GEMINI_API_KEY")
    except Exception:
        pass
    raise RuntimeError("Clé GEMINI_API_KEY introuvable : définissez-la dans l'environnement, dans un "
                       "fichier .env (voir .env.example) ou dans les secrets de Colab.")


def creer_client():
    from google import genai
    return genai.Client(api_key=lire_cle_api())


# ----------------------------------------------------------------------------- prompts
CONSIGNES = """Tu es un assistant spécialisé dans l'analyse des annonces de voitures d'occasion.

Extrais les informations suivantes de l'annonce :
- brand : marque, en minuscules, parmi : audi, bmw, ford, hyundai, mercedes, skoda, toyota, vauxhall, volkswagen
- model : modèle (ex. Fiesta, C Class, 3 Series)
- year : année de fabrication ou de première mise en circulation
- mileage : kilométrage en MILES
- transmission : Manual, Automatic ou Semi-Auto
- fuelType : Petrol, Diesel ou Hybrid
- engineSize : cylindrée en litres

Consignes :
- Respecte exactement les noms des champs et les valeurs autorisées ; ne traduis pas les catégories.
- Si une information est absente de l'annonce, retourne null. N'invente rien.
- Ne confonds pas la cylindrée avec la puissance (ch, cv), ni l'année du véhicule avec une autre date
  (contrôle technique, assurance), ni le kilométrage avec un prix ou un nombre de propriétaires.
- Si le kilométrage est donné en kilomètres, convertis-le en miles (1 mile = 1,609 km).
- Si la marque n'est pas dans la liste, retourne null pour brand (mais extrais les autres champs).
- Si le carburant n'est ni essence, diesel ni hybride (électrique, GPL...), retourne null pour fuelType."""


def bloc_modeles(meta):
    """Liste fermée des modèles connus par marque (aide le LLM à écrire les noms comme dans les données)."""
    lignes = [f"- {marque} : {', '.join(modeles)}"
              for marque, modeles in sorted(meta["modeles_par_marque"].items())]
    return ("Modèles connus par marque (si le modèle de l'annonce figure dans cette liste, "
            "écris-le exactement comme dans la liste) :\n" + "\n".join(lignes))


def construire_prompt(texte, meta=None, exemples=None, liste_modeles=True, demander_json=False):
    """Assemble le prompt : consignes, liste de modèles (option), exemples annotés (option), annonce.

    demander_json=True : on décrit le format JSON dans le prompt (cas sans schéma imposé à l'API).
    """
    parties = [CONSIGNES]
    if liste_modeles and meta is not None:
        parties.append(bloc_modeles(meta))
    if demander_json:
        parties.append("Réponds uniquement par un objet JSON avec exactement les clés : "
                       + ", ".join(CHAMPS) + ". Aucun texte avant ou après.")
    if exemples:
        bloc = "Exemples d'extraction :"
        for ex in exemples:
            bloc += (f"\n\nAnnonce : {ex['texte']}\n"
                     f"Réponse attendue : {json.dumps(ex['attendu'], ensure_ascii=False)}")
        parties.append(bloc)
    parties.append(f"Annonce à analyser :\n{texte}")
    return "\n\n".join(parties)


# ----------------------------------------------------------------------------- extraction
def _parse_json_libre(texte):
    """Lit un JSON écrit « à la main » par le LLM. Renvoie (dict ou None, lisible, conforme au schéma)."""
    if texte is None:
        return None, False, False
    t = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", texte.strip())
    try:
        data = json.loads(t)
    except json.JSONDecodeError:
        return None, False, False
    if not isinstance(data, dict):
        return None, False, False
    resultat = {c: data.get(c) for c in CHAMPS}
    try:
        Voiture.model_validate(data)
        conforme = True
    except ValidationError:
        conforme = False
    return resultat, True, conforme


def extraire(client, texte, meta=None, exemples=None, liste_modeles=True, avec_schema=True,
             modele_llm=None, essais=3, pause=5):
    """Extrait les 7 champs d'une annonce.

    avec_schema=True  : le schéma `Voiture` est imposé à l'API (sortie structurée).
    avec_schema=False : on demande seulement du JSON dans le prompt (témoin de l'expérience).

    Renvoie un dict : resultat (dict ou None), lisible, conforme, erreur.
    """
    from google.genai import types

    prompt = construire_prompt(texte, meta, exemples, liste_modeles, demander_json=not avec_schema)
    if avec_schema:
        config = types.GenerateContentConfig(response_mime_type="application/json",
                                             response_schema=Voiture, temperature=0)
    else:
        config = types.GenerateContentConfig(temperature=0)
    modele_llm = modele_llm or os.environ.get("GEMINI_MODEL", MODELE_LLM_DEFAUT)

    derniere_erreur = None
    for essai in range(essais):
        try:
            reponse = client.models.generate_content(model=modele_llm, contents=prompt, config=config)
            break
        except Exception as e:                      # quota, réseau, service indisponible
            derniere_erreur = f"{type(e).__name__}: {e}"
            if essai < essais - 1:
                time.sleep(pause)
    else:
        return {"resultat": None, "lisible": False, "conforme": False, "erreur": derniere_erreur}

    if avec_schema:
        if reponse.parsed is None:
            return {"resultat": None, "lisible": False, "conforme": False,
                    "erreur": "aucune réponse structurée"}
        return {"resultat": reponse.parsed.model_dump(), "lisible": True, "conforme": True, "erreur": None}

    resultat, lisible, conforme = _parse_json_libre(reponse.text)
    return {"resultat": resultat, "lisible": lisible, "conforme": conforme,
            "erreur": None if lisible else "JSON illisible"}


# ----------------------------------------------------------------------------- évaluation
def champ_correct(champ, obtenu, attendu):
    """Comparaison d'un champ. None n'est correct que si l'annonce ne contient vraiment pas l'information."""
    if attendu is None or obtenu is None:
        return attendu is None and obtenu is None
    try:
        if champ == "model":
            return str(obtenu).strip().casefold() == str(attendu).strip().casefold()
        if champ == "mileage":                        # tolérance de 1,5 % : conversion km → miles arrondie
            return abs(float(obtenu) - float(attendu)) <= 0.015 * float(attendu)
        if champ == "engineSize":
            return abs(float(obtenu) - float(attendu)) <= 0.05
        if champ == "year":
            return int(obtenu) == int(attendu)
    except (TypeError, ValueError):
        return False
    return str(obtenu).strip() == str(attendu).strip()


def type_erreur(obtenu, attendu, correct):
    """ok | invente (valeur donnée alors que l'annonce n'a rien) | manque (null alors qu'il y a une valeur) | faux.
    (« illisible » est ajouté par score_annonces quand toute la sortie est inexploitable.)"""
    if correct:
        return "ok"
    if attendu is None:
        return "invente"
    if obtenu is None:
        return "manque"
    return "faux"


def score_annonces(resultats, annonces):
    """Tableau « un champ par ligne » : id, catégorie, champ, attendu, obtenu, correct, type_erreur.

    resultats : liste de dicts renvoyés par `extraire` (même ordre que `annonces`).
    Une sortie illisible compte comme 7 champs faux (obtenu = None).
    """
    import pandas as pd
    lignes = []
    for res, ann in zip(resultats, annonces):
        sortie = res.get("resultat") or {}
        for champ in CHAMPS:
            attendu = ann["attendu"].get(champ)
            obtenu = sortie.get(champ)
            illisible = res.get("resultat") is None
            ok = False if illisible else champ_correct(champ, obtenu, attendu)
            lignes.append({"id": ann["id"], "categorie": ann["categorie"], "champ": champ,
                           "attendu": attendu, "obtenu": obtenu, "correct": ok,
                           "type_erreur": "illisible" if illisible else type_erreur(obtenu, attendu, ok)})
    return pd.DataFrame(lignes)
