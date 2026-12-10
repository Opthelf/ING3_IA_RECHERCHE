"""Éléments partagés par les scripts : dossier de travail, console en UTF-8, téléchargement des données."""

import os
import sys

ICI = os.path.dirname(os.path.abspath(__file__))

DONNEES = (
    ("openlifescienceai/medqa", "data/medqa", "data/medqa/data/dev-00000-of-00001.parquet"),
    ("MedRAG/textbooks", "data/textbooks", "data/textbooks/chunk/InternalMed_Harrison.jsonl"),
)


def console_utf8():
    """Sous Windows la console n'est pas toujours en UTF-8 : sans cela, l'affichage des passages échoue."""
    for flux in (sys.stdout, sys.stderr):
        if hasattr(flux, "reconfigure"):
            flux.reconfigure(encoding="utf-8", errors="replace")


def preparer_donnees():
    """Télécharge depuis Hugging Face les questions MedQA et les manuels s'ils ne sont pas déjà là."""
    for depot, dossier, temoin in DONNEES:
        if not os.path.exists(os.path.join(ICI, temoin)):
            from huggingface_hub import snapshot_download

            print(f"Téléchargement de {depot} dans {dossier} ...", flush=True)
            snapshot_download(depot, repo_type="dataset", local_dir=os.path.join(ICI, dossier))
