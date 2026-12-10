"""Analyse des traces du pilote : tableau exactitude / tokens / corrections / détériorations,
fiabilité du vérificateur, et liste des cas candidats pour les trois exemples.

Usage : python analyse.py resultats/pilote
"""

import json
import os
import random
import sys

from commun import console_utf8

METHODES = [("rag_direct", "RAG direct"), ("deux_tours_fixes", "Boucle à 2 tours fixes"), ("arret_sur_preuve", "Boucle avec arrêt sur preuve")]


def charger(dossier):
    with open(os.path.join(dossier, "traces.jsonl"), encoding="utf-8") as fh:
        return [json.loads(l) for l in fh]


def juste(t, methode):
    return t["methodes"][methode]["reponse"] == t["corrige"]


def ic_bootstrap(diffs, n_iter=10000, seed=13):
    rng = random.Random(seed)
    n = len(diffs)
    moyennes = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(n_iter))
    return moyennes[int(0.025 * n_iter)], moyennes[int(0.975 * n_iter) - 1]


def main(dossier):
    T = charger(dossier)
    n = len(T)
    L = []
    w = L.append

    w(f"Questions : {n} (MedQA {T[0]['split']}, graine {T[0]['seed']}) · modèle : {T[0]['modele']} · k = {T[0]['k']} · 2 recherches au plus\n")

    # ---------------------------------------------------------------- tableau principal
    w("## Tableau principal\n")
    w("| Méthode | Exactitude | Tokens (total) | Tokens / question | Appels LLM / question | Recherches / question | Corrigées | Détériorées | Net |")
    w("|---|---|---|---|---|---|---|---|---|")
    resume = {}
    for cle, nom in METHODES:
        ok = sum(juste(t, cle) for t in T)
        tok = sum(t["methodes"][cle]["tokens"] for t in T)
        app = sum(t["methodes"][cle]["appels_llm"] for t in T)
        rech = sum(t["methodes"][cle]["recherches"] for t in T)
        corr = sum((not juste(t, "rag_direct")) and juste(t, cle) for t in T)
        det = sum(juste(t, "rag_direct") and (not juste(t, cle)) for t in T)
        inval = sum(t["methodes"][cle]["reponse"] is None for t in T)
        resume[cle] = {"exactitude": ok / n, "justes": ok, "tokens": tok, "tokens_par_question": tok / n, "appels_llm": app, "recherches": rech, "corrigees": corr, "deteriorees": det, "invalides": inval}
        ref = cle == "rag_direct"
        w(f"| {nom} | {ok}/{n} ({100 * ok / n:.0f} %) | {tok:,} | {tok / n:,.0f} | {app / n:.2f} | {rech / n:.2f} | {'réf.' if ref else corr} | {'réf.' if ref else det} | {'réf.' if ref else f'{corr - det:+d}'} |".replace(",", " "))
    w("")
    w("Corrigées : fausses avec le RAG direct, justes avec la méthode. Détériorées : justes avec le RAG direct, fausses avec la méthode. Tokens : entrée + sortie de tous les appels au modèle (réponse, vérification, reformulation).\n")
    w(f"Réponses au format invalide (comptées fausses) : " + ", ".join(f"{nom} {resume[cle]['invalides']}" for cle, nom in METHODES) + "\n")

    # ---------------------------------------------------------------- différences appariées
    w("## Différences appariées d'exactitude (bootstrap, 10 000 tirages)\n")
    w("| Comparaison | Différence | IC à 95 % |")
    w("|---|---|---|")
    for a, b, nom in [("deux_tours_fixes", "rag_direct", "2 tours fixes − RAG direct"), ("arret_sur_preuve", "rag_direct", "Arrêt sur preuve − RAG direct"), ("arret_sur_preuve", "deux_tours_fixes", "Arrêt sur preuve − 2 tours fixes")]:
        d = [int(juste(t, a)) - int(juste(t, b)) for t in T]
        lo, hi = ic_bootstrap(d)
        w(f"| {nom} | {100 * sum(d) / n:+.0f} points | [{100 * lo:+.0f} ; {100 * hi:+.0f}] |")
    w("")

    # ---------------------------------------------------------------- coût détaillé
    w("## Coût moyen par appel (tokens entrée + sortie)\n")
    # Les durées sont dans les traces mais ne sont pas rapportées : la machine s'est mise en veille pendant l'exécution.
    w("| Appel | Tokens entrée | Tokens sortie |")
    w("|---|---|---|")
    for a in ["answer1", "verify1", "reformulate", "answer2", "verify2"]:
        e = sum(t["couts_appels"][a]["tokens_entree"] for t in T) / n
        s = sum(t["couts_appels"][a]["tokens_sortie"] for t in T) / n
        w(f"| {a}{' (analyse seule, hors coût)' if a == 'verify2' else ''} | {e:.0f} | {s:.0f} |")
    b_sans = sum(t["methodes"]["deux_tours_fixes"]["tokens"] - t["couts_appels"]["answer1"]["tokens_entree"] - t["couts_appels"]["answer1"]["tokens_sortie"] for t in T)
    w(f"\nVariante de la boucle fixe sans réponse intermédiaire au tour 1 : {b_sans:,} tokens ({b_sans / n:,.0f} par question).\n".replace(",", " "))

    # ---------------------------------------------------------------- vérificateur, tour 1
    w("## Vérificateur au tour 1 (décision d'arrêt), croisé avec le corrigé après coup\n")
    w("| Verdict au tour 1 | Réponse du tour 1 | Questions | Réponse du tour 2 juste | Effet de la décision |")
    w("|---|---|---|---|---|")
    cases = {}
    for t in T:
        arret = t["verif1"]["verdict"] == "SOUTENUE"
        c = (arret, juste(t, "rag_direct"))
        cases.setdefault(c, []).append(t)
    libelles = {
        (True, True): ("SOUTENUE → arrêt", "juste", "arrêt sur une réponse juste"),
        (True, False): ("SOUTENUE → arrêt", "fausse", "arrêt prématuré : réponse fausse validée"),
        (False, True): ("PARTIELLE ou NON SOUTENUE → relance", "juste", "bonne réponse rejetée"),
        (False, False): ("PARTIELLE ou NON SOUTENUE → relance", "fausse", "relance sur une réponse fausse"),
    }
    for c in [(True, True), (True, False), (False, True), (False, False)]:
        ts = cases.get(c, [])
        a2 = sum(juste(t, "deux_tours_fixes") for t in ts)
        v, r, effet = libelles[c]
        w(f"| {v} | {r} | {len(ts)} | {a2}/{len(ts)} | {effet} |")
    w("")
    det = {v: sum(t["verif1"]["verdict"] == v for t in T) for v in ["SOUTENUE", "PARTIELLE", "NON SOUTENUE", None]}
    w(f"Détail des verdicts au tour 1 : SOUTENUE {det['SOUTENUE']}, PARTIELLE {det['PARTIELLE']}, NON SOUTENUE {det['NON SOUTENUE']}, format invalide {det[None]}.\n")

    w("## Vérificateur au tour 2 (hors décision, analyse seule)\n")
    w("| Verdict au tour 2 | Réponse du tour 2 juste | Réponse du tour 2 fausse |")
    w("|---|---|---|")
    for v in ["SOUTENUE", "PARTIELLE", "NON SOUTENUE", None]:
        ts = [t for t in T if t["verif2_analyse"]["verdict"] == v]
        w(f"| {v or 'format invalide'} | {sum(juste(t, 'deux_tours_fixes') for t in ts)} | {sum(not juste(t, 'deux_tours_fixes') for t in ts)} |")
    w("")

    # ---------------------------------------------------------------- candidats aux exemples
    w("## Cas candidats pour les exemples (numéro de ligne dans traces.jsonl, à partir de 1)\n")
    def lignes(cond):
        return ", ".join(str(i + 1) for i, t in enumerate(T) if cond(t)) or "aucun"
    arret = lambda t: t["verif1"]["verdict"] == "SOUTENUE"
    w("- Arrêt sur réponse juste : " + lignes(lambda t: arret(t) and juste(t, "rag_direct")))
    w("- dont le tour 2 aurait détérioré la réponse : " + lignes(lambda t: arret(t) and juste(t, "rag_direct") and not juste(t, "deux_tours_fixes")))
    w("- Relance qui corrige une erreur : " + lignes(lambda t: not arret(t) and not juste(t, "rag_direct") and juste(t, "deux_tours_fixes")))
    w("- Vérificateur en défaut, arrêt sur réponse fausse : " + lignes(lambda t: arret(t) and not juste(t, "rag_direct")))
    w("- dont le tour 2 aurait corrigé : " + lignes(lambda t: arret(t) and not juste(t, "rag_direct") and juste(t, "deux_tours_fixes")))
    w("- Vérificateur en défaut, bonne réponse rejetée puis détériorée : " + lignes(lambda t: not arret(t) and juste(t, "rag_direct") and not juste(t, "deux_tours_fixes")))
    w("- Bonne réponse rejetée, conservée au tour 2 : " + lignes(lambda t: not arret(t) and juste(t, "rag_direct") and juste(t, "deux_tours_fixes")))
    w("")

    texte = "\n".join(L)
    with open(os.path.join(dossier, "tableau.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(texte + "\n")
    with open(os.path.join(dossier, "resume.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(resume, fh, indent=1, ensure_ascii=False)
    print(texte)


if __name__ == "__main__":
    console_utf8()
    main(sys.argv[1])
