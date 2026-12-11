"""Extension exploratoire du pilote AGENTIC (deux tours maximum).

Trajectoires partagées et coûts reconstruits à partir des appels mesurés.
Le pilote publié et ses résultats ne sont pas modifiés.
"""
import argparse
import csv
import hashlib
import json
import random
import re
import subprocess
from pathlib import Path

LETTRES = tuple("ABCD")
PROMPT_SEUL = """Answer the multiple-choice question.

QUESTION
{question}

OPTIONS
{options}

Reply with the single letter of the best option (A, B, C or D) and nothing else."""
DEFAULT_CONFIGS = ["bm25:3:question", "bm25:5:question", "bm25:3:options"]
MODES = ("bm25", "medcpt-rerank", "hybrid-rerank")
METHODES = (
    "llm_seul", "rag_direct", "deux_tours_fixes", "deux_tours_sans_answer1",
    "arret_strict", "arret_partiel", "arret_compact",
    "arret_compact_top1", "arret_aleatoire",
)
VERDICTS = {"S": "SOUTENUE", "P": "PARTIELLE", "N": "NON SOUTENUE"}


def parse_config(spec):
    mode, k, query = spec.split(":")
    k = int(k)
    if mode not in MODES or k < 1 or query not in ("question", "options"):
        raise ValueError(f"Configuration invalide : {spec}")
    return mode, k, query


def requete_initiale(q, mode):
    if mode == "question":
        return q["question"]
    return q["question"] + "\n" + "\n".join(q["options"][l] for l in LETTRES)


def answer_seul(llm, q, fmt_options):
    r = llm(PROMPT_SEUL.format(question=q["question"], options=fmt_options(q["options"])), max_tokens=4)
    m = re.match(r"\s*\(?([ABCD])\b", r["sortie"])
    return {**r, "lettre": m.group(1) if m else None}


def verify_compact(llm, q, lettre, passages, api):
    # Mêmes définitions que le juge initial, sans justification générée.
    prompt = api.PROMPT_VERIFY.split("Reply in exactly this format:")[0]
    prompt += "Reply with exactly one letter: S for SUPPORTED, P for PARTIAL, N for NOT_SUPPORTED."
    r = llm(prompt.format(
        passages=api.fmt_passages(passages), question=q["question"],
        options=api.fmt_options(q["options"]), lettre=lettre, texte=q["options"][lettre],
    ), max_tokens=8)
    return {**r, "verdict": VERDICTS.get(r["sortie"].strip()), "justification": ""}


def random_stop(qid, seed, rate):
    # Stable quel que soit l'ordre d'évaluation ; ni corrigé, ni verdict.
    digest = hashlib.sha256(f"{seed}|{qid}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64 < rate


def cout(appels):
    return {
        "tokens_entree": sum(a["tokens_entree"] for a in appels),
        "tokens_sortie": sum(a["tokens_sortie"] for a in appels),
        "tokens": sum(a["tokens_entree"] + a["tokens_sortie"] for a in appels),
        "appels_llm": len(appels),
        "duree_llm_s": round(sum(a["duree_s"] for a in appels), 3),
    }


def resultat(reponse, recherches, appels, statut):
    return {"reponse": reponse, "recherches": recherches, "statut": statut, **cout(appels)}


def politique(a1, a2, rf, verif, accepte, stop, recherches2):
    # Un verdict invalide ou une réponse invalide ne déclenche jamais l'arrêt.
    appels = [a1] + ([verif] if verif is not None else [])
    arret = a1["lettre"] in LETTRES and stop and (
        verif is None or verif["verdict"] in accepte
    )
    if arret:
        return resultat(a1["lettre"], 1, appels, "arret_tour1")
    return resultat(a2["lettre"], recherches2, appels + [rf, a2], "fin_tour2")


def sources(passages):
    return [{k: p[k] for k in ("source_id", "score") if k in p} for p in passages]


def trace_appel(a):
    if a is None:
        return None
    # Les sorties brutes peuvent néanmoins citer un passage : traces locales.
    return {k: a[k] for k in ("lettre", "verdict", "sortie", "justification",
                             "requete", "tokens_entree", "tokens_sortie", "duree_s") if k in a}


def episode(llm, moteur, q, config, api, seul, random_seed, random_rate):
    mode, k, query_mode = parse_config(config)
    # Le corrigé est retiré explicitement de toutes les entrées aux outils.
    entree = {key: q[key] for key in ("id", "question", "options")}
    query = requete_initiale(entree, query_mode)
    p1 = moteur.search(query, k, mode)
    a1 = api.answer(llm, entree, p1)
    rf = api.reformulate(llm, entree)  # sans verdict : seule la règle d'arrêt varie
    p2n = moteur.search(rf["requete"], k, mode) if rf["requete"] else []
    ids = {p["source_id"] for p in p1}
    p2 = p1 + [p for p in p2n if p["source_id"] not in ids]
    a2 = api.answer(llm, entree, p2)
    recherches2 = 1 + int(bool(rf["requete"]))
    v = vc = vt = None
    if a1["lettre"] in LETTRES:
        v = api.verify(llm, entree, a1["lettre"], p1)
        vc = verify_compact(llm, entree, a1["lettre"], p1, api)
        vt = vc if len(p1) <= 1 else verify_compact(llm, entree, a1["lettre"], p1[:1], api)
    strict = {"SOUTENUE"}
    large = {"SOUTENUE", "PARTIELLE"}
    # Si answer1 est invalide, les juges sont sautés et non facturés.
    methodes = {
        "llm_seul": resultat(seul["lettre"], 0, [seul], "termine"),
        "rag_direct": resultat(a1["lettre"], 1, [a1], "termine"),
        "deux_tours_fixes": resultat(a2["lettre"], recherches2, [a1, rf, a2], "fin_tour2"),
        # Le reformulateur ne lit pas answer1 : celle-ci est inutile pour cette baseline.
        "deux_tours_sans_answer1": resultat(a2["lettre"], recherches2, [rf, a2], "fin_tour2"),
        "arret_strict": politique(a1, a2, rf, v, strict, v is not None, recherches2),
        "arret_partiel": politique(a1, a2, rf, v, large, v is not None, recherches2),
        "arret_compact": politique(a1, a2, rf, vc, strict, vc is not None, recherches2),
        "arret_compact_top1": politique(a1, a2, rf, vt, strict, vt is not None, recherches2),
        "arret_aleatoire": politique(a1, a2, rf, None, set(),
                                      random_stop(q["id"], random_seed, random_rate), recherches2),
    }
    return {
        "question_id": str(q["id"]), "corrige": q["corrige"], "config": config,
        "modele": llm.nom, "tour1": {"requete": query, "sources": sources(p1)},
        "tour2": {"requete": rf["requete"], "sources_nouvelles": sources(p2n), "sources": sources(p2)},
        "appels": {n: trace_appel(a) for n, a in (
            ("llm_seul", seul), ("answer1", a1), ("reformulate", rf), ("answer2", a2),
            ("verify", v), ("verify_compact", vc), ("verify_compact_top1", vt))},
        "methodes": methodes,
    }


def bootstrap(diffs, n_iter=10000, seed=13):
    # Rééchantillonnage apparié exact via un multinomial à trois catégories.
    # Equivalent à tirer n différences avec remise, sans boucle sur n par tirage.
    rng = random.Random(seed)
    n = len(diffs)
    neg, pos = diffs.count(-1), diffs.count(1)
    if not neg and not pos:
        return 0.0, 0.0
    # random.binomialvariate existe à partir de Python 3.12 (fallback pour 3.11).
    if hasattr(rng, "binomialvariate"):
        def draw():
            a = rng.binomialvariate(n, neg/n)
            b = rng.binomialvariate(n-a, pos/(n-neg)) if neg < n else 0
            return (b-a)/n
    else:
        def draw():
            return sum(rng.choices(diffs, k=n))/n
    draws = sorted(draw() for _ in range(n_iter))
    return draws[int(.025*n_iter)], draws[int(.975*n_iter)-1]


def analyser(traces, out, ref_config):
    groupes = {}
    for t in traces:
        g = groupes.setdefault(t["config"], {})
        key = str(t["question_id"])
        if key in g:
            raise ValueError(f"Question dupliquée : {key}")
        g[key] = t
    ref = groupes[ref_config]
    if not ref:
        raise ValueError("Aucune trace")
    lignes = []
    juges = []
    for config, g in groupes.items():
        if set(g) != set(ref) or any(t["corrige"] != ref[k]["corrige"] for k, t in g.items()):
            raise ValueError("Les configurations ne portent pas sur les mêmes questions/corrigés")
        ts = list(g.values())
        n = len(ts)
        def ok(t, m):
            return int(t["methodes"][m]["reponse"] == t["corrige"])
        for methode in METHODES:
            # LLM seul est indépendant de la configuration de retrieval.
            if methode == "llm_seul" and config != ref_config:
                continue
            ds = [ok(t, methode)-ok(t, "rag_direct") for t in ts]
            df = [ok(t, methode)-ok(t, "deux_tours_fixes") for t in ts]
            dc = [ok(t, methode)-ok(ref[str(t["question_id"])], "rag_direct") for t in ts]
            dl = [ok(t, methode)-ok(t, "llm_seul") for t in ts]
            lo, hi = bootstrap(ds)
            flo, fhi = bootstrap(df)
            clo, chi = bootstrap(dc)
            llo, lhi = bootstrap(dl)
            ms = [t["methodes"][methode] for t in ts]
            tokens = sum(m["tokens"] for m in ms)
            fixe = sum(t["methodes"]["deux_tours_fixes"]["tokens"] for t in ts)
            lignes.append({
                "config": config, "methode": methode, "n": n,
                "exactitude": sum(ok(t, methode) for t in ts)/n,
                "tokens_total": tokens, "tokens_moyens": tokens/n,
                "appels_moyens": sum(m["appels_llm"] for m in ms)/n,
                "recherches_moyennes": sum(m["recherches"] for m in ms)/n,
                "arrets_tour1": sum(m["statut"] == "arret_tour1" for m in ms),
                "invalides": sum(m["reponse"] is None for m in ms),
                "corrections_vs_rag": ds.count(1), "deteriorations_vs_rag": ds.count(-1),
                "gain_vs_rag": sum(ds)/n, "ic_rag_bas": lo, "ic_rag_haut": hi,
                "gain_vs_fixe": sum(df)/n, "ic_fixe_bas": flo, "ic_fixe_haut": fhi,
                "gain_vs_rag_reference": sum(dc)/n, "ic_reference_bas": clo, "ic_reference_haut": chi,
                "gain_vs_llm_seul": sum(dl)/n, "ic_llm_bas": llo, "ic_llm_haut": lhi,
                "delta_tokens_vs_fixe": tokens-fixe,
            })
        for juge in ("verify", "verify_compact", "verify_compact_top1"):
            calls = [(t, t["appels"][juge]) for t in ts if t["appels"][juge] is not None]
            stats = {"config":config, "juge":juge, "appels":len(calls), "sautes":n-len(calls),
                     "tokens_moyens":sum(a["tokens_entree"]+a["tokens_sortie"] for _,a in calls)/len(calls) if calls else 0,
                     "invalides":sum(a["verdict"] is None for _,a in calls),
                     "soutenue":sum(a["verdict"]=="SOUTENUE" for _,a in calls),
                     "partielle":sum(a["verdict"]=="PARTIELLE" for _,a in calls),
                     "non_soutenue":sum(a["verdict"]=="NON SOUTENUE" for _,a in calls),
                     "arrete_correcte":sum(a["verdict"]=="SOUTENUE" and ok(t,"rag_direct") for t,a in calls),
                     "arrete_fausse":sum(a["verdict"]=="SOUTENUE" and not ok(t,"rag_direct") for t,a in calls),
                     "relance_correcte":sum(a["verdict"]!="SOUTENUE" and ok(t,"rag_direct") for t,a in calls)}
            juges.append(stats)
    out = Path(out)
    for nom, rows in (("comparaison", lignes), ("verificateurs", juges)):
        with (out/(nom+".csv")).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        with (out/(nom+".json")).open("w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=2)
    h = ["# Extension AGENTIC — analyse exploratoire", "",
         f"Référence entre configurations : {ref_config} / rag_direct.", "",
         "| Retrieval | Méthode | Exactitude | Tokens/QCM | Recherches/QCM | Arrêts T1 | Corr. / Dét. vs RAG local | Gain vs RAG local (IC95 %) |",
         "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in lignes:
        h.append(f"| {r['config']} | {r['methode']} | {r['exactitude']:.1%} | {r['tokens_moyens']:.0f} | {r['recherches_moyennes']:.2f} | {r['arrets_tour1']} | {r['corrections_vs_rag']} / {r['deteriorations_vs_rag']} | {r['gain_vs_rag']*100:+.1f} [{r['ic_rag_bas']*100:+.1f}; {r['ic_rag_haut']*100:+.1f}] pts |")
    h += ["", "Les coûts sont les tokens d'entrée et de sortie des appels LLM attribués à chaque politique ; "
          "ils excluent le calcul du retriever. Les IC bootstrap sont appariés, exploratoires, non corrigés "
          "pour les comparaisons multiples. Un IC [0;0] sur un petit échantillon ne prouve pas l'équivalence.",
          "", "Le CSV contient aussi les écarts appariés face à la boucle fixe, au LLM seul et au RAG de référence."
          " Les statistiques de verdicts croisent l'exactitude, pas une annotation humaine du soutien documentaire."]
    texte = "\n".join(h)+"\n"
    (out/"comparaison.md").write_text(texte, encoding="utf-8")
    print(texte)
    return lignes


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", choices=("train", "dev", "test"), default="dev")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--modele", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    ap.add_argument("--configs", nargs="+", default=DEFAULT_CONFIGS)
    ap.add_argument("--candidats", type=int, default=30)
    ap.add_argument("--retrieval-device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--random-rate", type=float, default=.10)
    ap.add_argument("--random-seed", type=int, default=41)
    ap.add_argument("--out", default="resultats/extension")
    ap.add_argument("--analyse-seule", action="store_true")
    ap.add_argument("--rejeu", action="store_true")
    ap.add_argument("--autoriser-test", action="store_true")
    args = ap.parse_args()
    out = (Path(__file__).resolve().parent / args.out).resolve()
    manifest = out/"configuration.json"
    if args.analyse_seule:
        config = json.loads(manifest.read_text(encoding="utf-8"))
        traces = [json.loads(l) for l in (out/"traces.jsonl").read_text(encoding="utf-8").splitlines()]
        if len(traces) != config["n"]*len(config["configs"]) or {t["config"] for t in traces} != set(config["configs"]):
            ap.error("Traces incomplètes ou configurations différentes du manifeste")
        analyser(traces, out, config["configs"][0])
        return
    try:
        parsed = [parse_config(c) for c in args.configs]
    except ValueError as exc:
        ap.error(str(exc))
    if args.n < 1 or not 0 <= args.random_rate <= 1 or args.candidats < 1:
        ap.error("n et candidats > 0, random-rate entre 0 et 1")
    if len(set(args.configs)) != len(args.configs):
        ap.error("Configurations dupliquées")
    if any(m != "bm25" and k > args.candidats for m, k, _ in parsed):
        ap.error("candidats doit être >= k pour les reclassements")
    if args.split == "test" and not args.autoriser_test:
        ap.error("Geler les choix sur validation avant d'utiliser --autoriser-test")
    # Imports différés : analyse et tests unitaires sans GPU ni bibliothèques ML.
    import pilote as api
    from commun import preparer_donnees, console_utf8
    from retrieval_extension import Retrieval
    console_utf8()
    config = {k: getattr(args,k) for k in ("split","n","seed","modele","device","configs",
        "candidats","retrieval_device","random_rate","random_seed")}
    try:
        config["git_commit"] = subprocess.check_output(
            ["git","rev-parse","HEAD"], cwd=Path(__file__).parent, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        config["git_commit"] = None
    # Empêche de modifier un dossier historique, ou de mélanger des configurations.
    if out.exists() and any(out.iterdir()) and not manifest.exists():
        ap.error("Dossier non vide sans manifeste d'extension : choisir un autre --out")
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != config:
        ap.error("Configuration différente : choisir un nouveau --out")
    out.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    preparer_donnees()
    questions = api.charger_questions(args.split, args.n, args.seed)
    moteur = Retrieval(api.Moteur(), args.candidats, args.retrieval_device)
    llm = api.LLM(str(out/"cache_llm.jsonl"), args.modele, args.device, args.rejeu)
    traces = []
    with (out/"traces.jsonl.tmp").open("w", encoding="utf-8") as f:
        for i, q in enumerate(questions, 1):
            # Le corrigé reste dans la trace d'évaluation, jamais dans les prompts.
            entree = {key:q[key] for key in ("id", "question", "options")}
            seul = answer_seul(llm, entree, api.fmt_options)
            for spec in args.configs:
                t = episode(llm, moteur, q, spec, api, seul, args.random_seed, args.random_rate)
                traces.append(t)
                f.write(json.dumps(t, ensure_ascii=False)+"\n")
                f.flush()
            print(f"{i}/{len(questions)} — {q['id']}", flush=True)
    (out/"traces.jsonl.tmp").replace(out/"traces.jsonl")
    if llm.generer is not None or not (out/"execution.json").exists():
        (out/"execution.json").write_text(json.dumps(llm.infos, ensure_ascii=False, indent=2), encoding="utf-8")
    analyser(traces, out, args.configs[0])


if __name__ == "__main__":
    main()
