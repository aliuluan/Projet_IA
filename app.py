"""Application Streamlit — estimation du prix d'une voiture d'occasion.

Lancement depuis la racine du dépôt :
    python -m streamlit run app.py
"""
import json
import sys
from pathlib import Path

import streamlit as st

RACINE = Path(__file__).resolve().parent
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

from src.extract import creer_client, extraire, verifier_coherence_schema
from src.predict import charger_modele, predire_prix


st.set_page_config(
    page_title="Cote des voitures d'occasion",
    page_icon="🚗",
    layout="wide",
)

CHAMPS_FR = {
    "brand": "Marque",
    "model": "Modèle",
    "year": "Année",
    "mileage": "Kilométrage (miles)",
    "transmission": "Boîte de vitesses",
    "fuelType": "Carburant",
    "engineSize": "Cylindrée (L)",
}


@st.cache_resource(show_spinner="Chargement du modèle de régression…")
def charger_ressources_modele():
    return charger_modele()


@st.cache_data
def charger_exemples():
    """Charge les exemples rédigés et annotés dans le fichier du projet."""
    chemin = RACINE / "data" / "annonces_annotees.json"
    if not chemin.exists():
        return []
    with chemin.open(encoding="utf-8") as fichier:
        donnees = json.load(fichier)
    return donnees.get("exemples_few_shot", [])


def utiliser_exemple(texte):
    """Place l'exemple choisi dans la zone de saisie."""
    st.session_state["annonce_texte"] = texte


def afficher_caracteristiques(annonce):
    colonnes = st.columns(4)
    for i, (champ, libelle) in enumerate(CHAMPS_FR.items()):
        valeur = annonce.get(champ)
        if valeur is None:
            valeur = "Non renseigné"
        elif champ == "mileage":
            valeur = f"{float(valeur):,.0f}"
        elif champ == "engineSize":
            valeur = f"{float(valeur):.1f} L"
        colonnes[i % 4].metric(libelle, str(valeur))


st.title("Cote des voitures d'occasion")
st.write(
    "Collez une annonce de voiture d'occasion. Gemini en extrait les caractéristiques "
    "dans un JSON structuré, puis le modèle XGBoost estime le prix du véhicule."
)

st.info(
    "Le modèle a été entraîné sur des annonces britanniques : le prix est estimé en livres "
    "sterling (£) et le kilométrage est exprimé en miles."
)

try:
    modele, meta = charger_ressources_modele()
    verifier_coherence_schema(meta)
except Exception as exc:
    st.error("Impossible de charger le modèle de prédiction.")
    st.exception(exc)
    st.stop()

with st.sidebar:
    st.header("À propos du modèle")
    st.write("**Modèle prédictif :** XGBoost")
    st.write(f"**Profondeur :** {meta.get('depth', 'Non indiquée')}")
    st.write("**Devise :** GBP (£)")
    st.write("**Kilométrage :** miles")
    st.caption(
        "Cette estimation est indicative. Elle ne constitue pas une expertise officielle "
        "du véhicule."
    )

st.subheader("1. Décrire le véhicule")

# Exemples tirés de data/annonces_annotees.json (exemples_few_shot).
exemples = charger_exemples()
if exemples:
    with st.expander("💡 Voir des exemples de textes à saisir", expanded=True):
        st.write(
            "sélectionner un exemple pour voir le type de description attendu."
        )
        choix = st.selectbox(
            "Choisir un exemple",
            options=range(len(exemples)),
            format_func=lambda i: f"Exemple {exemples[i]['id']}",
        )
        #st.text_area(
        #    "Texte de l'exemple sélectionné",
        #    value=exemples[choix]["texte"],
        #    height=100,
        #    disabled=True,
        #    key="texte_exemple_affiche",
        #)
        st.button(
            "Utiliser cet exemple",
            on_click=utiliser_exemple,
            args=(exemples[choix]["texte"],),
        )
else:
    st.caption(
        "Exemples non disponibles : vérifie que data/annonces_annotees.json est présent."
    )

if "annonce_texte" not in st.session_state:
    st.session_state["annonce_texte"] = ""

annonce_texte = st.text_area(
    "Texte de l'annonce",
    height=190,
    key="annonce_texte",
    placeholder=(
        "Exemple : Ford Fiesta de 2018, diesel, boîte manuelle, "
        "75 000 miles, moteur 1.5 litre…"
    ),
    help=(
        "Indique autant d'informations que possible : marque, modèle, année, "
        "kilométrage, boîte de vitesses, carburant et cylindrée."
    ),
)

lancer = st.button(
    "Extraire les caractéristiques et estimer le prix",
    type="primary",
    disabled=not annonce_texte.strip(),
)

if lancer:
    try:
        with st.spinner("Analyse de l'annonce par Gemini…"):
            client = creer_client()
            extraction = extraire(
                client=client,
                texte=annonce_texte.strip(),
                meta=meta,
                exemples=None,
                liste_modeles=True,
                avec_schema=True,
            )

        resultat_extraction = extraction.get("resultat")
        if resultat_extraction is None:
            st.error("Gemini n'a pas réussi à extraire les caractéristiques.")
            if extraction.get("erreur"):
                st.warning(extraction["erreur"])
            st.stop()

        st.subheader("2. Caractéristiques extraites par Gemini")
        afficher_caracteristiques(resultat_extraction)

        with st.expander("Afficher le JSON structuré renvoyé par Gemini"):
            st.json(resultat_extraction)

        if not extraction.get("conforme", False):
            st.error("La réponse obtenue ne respecte pas le schéma attendu.")
            st.stop()

        st.subheader("3. Estimation du prix par régression")
        with st.spinner("Calcul du prix estimé…"):
            prediction = predire_prix(resultat_extraction, modele, meta)

        prix = prediction["prix_estime"]
        borne_basse, borne_haute = prediction["fourchette_80"]

        c1, c2, c3 = st.columns(3)
        c1.metric("Prix estimé", f"{prix:,.0f} £")
        c2.metric("Borne basse (fourchette 80 %)", f"{borne_basse:,.0f} £")
        c3.metric("Borne haute (fourchette 80 %)", f"{borne_haute:,.0f} £")

        if prediction["champs_completes"]:
            noms = [
                CHAMPS_FR.get(champ, champ)
                for champ in prediction["champs_completes"]
            ]
            st.warning(
                "Certaines caractéristiques facultatives étaient absentes. "
                "Le modèle a utilisé ses valeurs par défaut pour : "
                + ", ".join(noms)
                + "."
            )

        for avertissement in prediction["avertissements"]:
            st.warning(avertissement)

        with st.expander("Voir les données transmises au modèle"):
            st.json(prediction["annonce_completee"])

        st.caption(
            "La fourchette à 80 % est une estimation empirique issue du jeu de test ; "
            "elle ne garantit pas que le prix réel se trouve dans cet intervalle."
        )

    except RuntimeError as exc:
        st.error("Impossible de contacter Gemini ou de lire la clé API.")
        st.write(str(exc))
        st.info(
            "Vérifie que le fichier .env se trouve à la racine du projet et contient "
            "GEMINI_API_KEY=ta_cle_api. Ne publie jamais ce fichier sur GitHub."
        )
    except ValueError as exc:
        st.error(
            "Les caractéristiques extraites ne permettent pas de calculer une estimation."
        )
        st.write(str(exc))
        st.caption(
            "Vérifie notamment que la marque est prise en charge et que la marque, "
            "le modèle, l'année et le kilométrage sont présents dans l'annonce."
        )
    except Exception as exc:
        st.error("Une erreur inattendue est survenue pendant l'analyse.")
        st.exception(exc)

st.divider()
st.caption(
    "Projet pédagogique — Régression × sorties structurées. "
    "Gemini transforme le texte en données structurées ; XGBoost estime ensuite le prix."
)
