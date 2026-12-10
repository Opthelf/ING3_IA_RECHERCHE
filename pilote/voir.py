"""Affiche une trace complète (question, passages, réponses, verdicts) pour la lecture manuelle.

Le texte des passages n'est pas dans les traces publiées : il est relu dans le corpus
(data/textbooks) à partir des identifiants.

Usage : python voir.py resultats/pilote 7 12      (numéros de ligne de traces.jsonl, à partir de 1)
"""

import sys
import textwrap

from commun import console_utf8
from traces import avec_texte, charger


def bloc(texte, marge="      "):
    return "\n".join(textwrap.wrap(texte, 150, initial_indent=marge, subsequent_indent=marge))


def main(dossier, numeros):
    T = charger(dossier)
    for n in numeros:
        t = avec_texte(T[n - 1])
        print("=" * 150)
        print(f"TRACE {n} · question_id {t['question_id']} · corrigé {t['corrige']}")
        print(bloc(t["question"], "  "))
        for l, o in t["options"].items():
            print(f"    {l}. {o}{'   <- corrigé' if l == t['corrige'] else ''}")
        print(f"\n  TOUR 1 · requête = la question · réponse {t['tour1']['reponse']}")
        for i, p in enumerate(t["tour1"]["passages"], 1):
            print(f"    [{i}] {p['source_id']} (score {p['score']})")
            print(bloc(p["passage"]))
        print(f"  VERIFY 1 : {t['verif1']['verdict']} · {t['verif1']['justification']}")
        print(f"\n  TOUR 2 · requête = « {t['tour2']['requete']} » · réponse {t['tour2']['reponse']}")
        for i, p in enumerate(t["tour2"]["passages_nouveaux"], 4):
            print(f"    [{i}] {p['source_id']} (score {p['score']})")
            print(bloc(p["passage"]))
        print(f"  VERIFY 2 (analyse seule) : {t['verif2_analyse']['verdict']} · {t['verif2_analyse']['justification']}")
        m = t["methodes"]
        print(f"\n  RAG direct {m['rag_direct']['reponse']} ({m['rag_direct']['tokens']} tokens) · 2 tours fixes {m['deux_tours_fixes']['reponse']} ({m['deux_tours_fixes']['tokens']} tokens) · arrêt sur preuve {m['arret_sur_preuve']['reponse']} ({m['arret_sur_preuve']['tokens']} tokens, {m['arret_sur_preuve']['statut']})")


if __name__ == "__main__":
    console_utf8()
    main(sys.argv[1], [int(x) for x in sys.argv[2:]])
