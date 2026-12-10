"""Traces publiées sans le texte des passages (manuels sous droit d'auteur).

Deux fichiers par dossier de résultats :
  traces.jsonl            version publiée, avec les identifiants des passages mais sans leur texte
  traces_completes.jsonl  version locale avec le texte, ignorée par git

avec_texte() remet le texte dans une trace publiée à partir du corpus téléchargé (data/textbooks).

Usage : python traces.py resultats/pilote resultats/reglage
        (convertit des traces complètes en version publiée)
"""

import glob
import json
import os
import sys

from commun import ICI, console_utf8, preparer_donnees

LISTES = (("tour1", "passages"), ("tour2", "passages_nouveaux"), ("tour2", "passages"))
_corpus = None


def sans_texte(trace):
    t = json.loads(json.dumps(trace))
    for tour, cle in LISTES:
        t[tour][cle] = [{k: v for k, v in p.items() if k != "passage"} for p in t[tour][cle]]
    return t


def corpus():
    global _corpus
    if _corpus is None:
        preparer_donnees()
        _corpus = {}
        for f in sorted(glob.glob(os.path.join(ICI, "data/textbooks/chunk/*.jsonl"))):
            with open(f, encoding="utf-8") as fh:
                for ligne in fh:
                    d = json.loads(ligne)
                    _corpus[d["id"]] = d["content"]
    return _corpus


def avec_texte(trace):
    for tour, cle in LISTES:
        for p in trace[tour][cle]:
            if "passage" not in p:
                p["passage"] = corpus()[p["source_id"]]
    return trace


def charger(dossier, texte=False):
    with open(os.path.join(dossier, "traces.jsonl"), encoding="utf-8") as fh:
        T = [json.loads(l) for l in fh]
    return [avec_texte(t) for t in T] if texte else T


def convertir(dossier):
    public = os.path.join(dossier, "traces.jsonl")
    complet = os.path.join(dossier, "traces_completes.jsonl")
    if not os.path.exists(complet):
        with open(public, encoding="utf-8") as fh:
            premiere = json.loads(fh.readline())
        if "passage" not in premiere["tour1"]["passages"][0]:
            raise SystemExit(f"{public} est déjà sans texte et {complet} n'existe pas : rien à convertir.")
        os.replace(public, complet)
    n = 0
    with open(complet, encoding="utf-8") as fh, open(public, "w", encoding="utf-8", newline="\n") as out:
        for ligne in fh:
            out.write(json.dumps(sans_texte(json.loads(ligne)), ensure_ascii=False) + "\n")
            n += 1
    return n


if __name__ == "__main__":
    console_utf8()
    for d in sys.argv[1:]:
        print(d, ":", convertir(d), "traces publiées sans le texte des passages")
