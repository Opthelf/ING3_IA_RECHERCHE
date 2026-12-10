"""Pilote AGENTIC, Groupe B : règle d'arrêt fondée sur la vérification, QCM MedQA.

Trois méthodes comparées sur les mêmes questions, le même modèle et le même corpus :
  A. RAG direct          : search(question, k) -> answer
  B. Boucle 2 tours fixes : tour 1 comme A, puis reformulate -> search -> answer, toujours
  C. Boucle avec arrêt    : tour 1 comme A, puis verify ; SOUTENUE -> arrêt,
                            sinon même tour 2 que B

Le tour 1 est calculé une seule fois et partagé par les trois méthodes ; le tour 2 est
calculé une seule fois et partagé par B et C. La reformulation ne voit pas le verdict du
vérificateur : la seule différence entre B et C est donc la décision d'arrêt.

Usage :
  python pilote.py --split dev --n 50 --seed 13 --out resultats/pilote
  python pilote.py --split train --n 8 --seed 1 --out resultats/reglage   (mise au point)
"""

import argparse
import glob
import hashlib
import json
import os
import random
import re
import time

import bm25s
import pandas as pd
import Stemmer
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler

from traces import sans_texte

ICI = os.path.dirname(os.path.abspath(__file__))
MODELE = "mlx-community/Qwen2.5-3B-Instruct-4bit"   # même modèle de base que le juge zero-shot de HALT
CHEMIN_MODELE = os.path.join(ICI, "modeles/Qwen2.5-3B-Instruct-4bit")
K = 3            # passages par recherche
N_MAX = 2        # nombre maximal de recherches
LETTRES = ["A", "B", "C", "D"]

# --------------------------------------------------------------------------- prompts

SYSTEME = "You are a careful medical assistant. Follow the output format exactly."

PROMPT_ANSWER = """Answer the multiple-choice question using the passages below. The passages come from medical textbooks and may be incomplete or off-topic.

PASSAGES
{passages}

QUESTION
{question}

OPTIONS
{options}

Reply with the single letter of the best option (A, B, C or D) and nothing else."""

PROMPT_VERIFY = """You are checking whether a proposed answer to a multiple-choice question is supported by retrieved passages. You do not know the answer key. Judge only what the passages say, not what you know from elsewhere.

PASSAGES
{passages}

QUESTION
{question}

OPTIONS
{options}

PROPOSED ANSWER
{lettre}. {texte}

Definitions:
- SUPPORTED: the passages state the medical facts needed to conclude that the proposed answer is the correct option for this question. A reader with only the passages could justify it.
- PARTIAL: the passages are on the right topic and do not contradict the proposed answer, but at least one fact needed to link the question to the proposed answer is missing.
- NOT_SUPPORTED: the passages are off-topic, or they point to a different option.

Reply in exactly this format:
VERDICT: <SUPPORTED, PARTIAL or NOT_SUPPORTED>
REASON: <one short sentence quoting or naming the passage fact you relied on>"""

PROMPT_REFORMULATE = """A first search of medical textbooks used the full question below as its query. Write a new, different search query for a second search.

QUESTION
{question}

OPTIONS
{options}

The new query must be a short list of keywords (at most 15 words) naming the diagnosis, mechanism, drug or concept that has to be looked up to choose between the options. Do not copy the question. Do not answer the question.

Reply with the query only."""

VERDICTS = {"SUPPORTED": "SOUTENUE", "PARTIAL": "PARTIELLE", "NOT_SUPPORTED": "NON SOUTENUE"}

# --------------------------------------------------------------------------- recherche


class Moteur:
    """BM25 (bm25s, racinisation anglaise) sur les 18 manuels MedRAG/textbooks."""

    def __init__(self):
        self.ids, self.textes = [], []
        for f in sorted(glob.glob(os.path.join(ICI, "data/textbooks/chunk/*.jsonl"))):
            with open(f) as fh:
                for ligne in fh:
                    d = json.loads(ligne)
                    self.ids.append(d["id"])
                    self.textes.append(d["content"])
        self.stemmer = Stemmer.Stemmer("english")
        dossier = os.path.join(ICI, "data/index_bm25")
        if os.path.isdir(dossier):
            self.bm25 = bm25s.BM25.load(dossier)
        else:
            jetons = bm25s.tokenize(self.textes, stopwords="en", stemmer=self.stemmer)
            self.bm25 = bm25s.BM25()
            self.bm25.index(jetons)
            self.bm25.save(dossier)

    def search(self, requete, k=K):
        jetons = bm25s.tokenize([requete], stopwords="en", stemmer=self.stemmer, show_progress=False)
        res, scores = self.bm25.retrieve(jetons, k=k, show_progress=False)
        return [
            {"source_id": self.ids[i], "passage": self.textes[i], "score": round(float(s), 2)}
            for i, s in zip(res[0], scores[0])
        ]


# --------------------------------------------------------------------------- modèle


class LLM:
    """Modèle local figé, décodage glouton (température 0), avec cache disque par prompt."""

    def __init__(self, chemin_cache):
        self.model, self.tok = load(CHEMIN_MODELE)
        self.sampler = make_sampler(temp=0.0)
        self.chemin_cache = chemin_cache
        self.cache = {}
        if os.path.exists(chemin_cache):
            with open(chemin_cache) as fh:
                for ligne in fh:
                    d = json.loads(ligne)
                    self.cache[d["cle"]] = d

    def __call__(self, prompt, max_tokens):
        cle = hashlib.sha256(f"{MODELE}|{max_tokens}|{prompt}".encode()).hexdigest()
        if cle in self.cache:
            return dict(self.cache[cle])
        messages = [{"role": "system", "content": SYSTEME}, {"role": "user", "content": prompt}]
        texte_prompt = self.tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        t0 = time.time()
        sortie, dernier = "", None
        for r in stream_generate(self.model, self.tok, texte_prompt, max_tokens=max_tokens, sampler=self.sampler):
            sortie += r.text
            dernier = r
        d = {
            "cle": cle,
            "sortie": sortie.strip(),
            "tokens_entree": int(dernier.prompt_tokens),
            "tokens_sortie": int(dernier.generation_tokens),
            "duree_s": round(time.time() - t0, 2),
        }
        self.cache[cle] = d
        with open(self.chemin_cache, "a") as fh:
            fh.write(json.dumps(d, ensure_ascii=False) + "\n")
        return dict(d)


# --------------------------------------------------------------------------- outils


def fmt_passages(passages):
    return "\n\n".join(f"[{i + 1}] ({p['source_id']}) {p['passage']}" for i, p in enumerate(passages))


def fmt_options(options):
    return "\n".join(f"{l}. {options[l]}" for l in LETTRES)


def answer(llm, q, passages):
    r = llm(PROMPT_ANSWER.format(passages=fmt_passages(passages), question=q["question"], options=fmt_options(q["options"])), max_tokens=4)
    m = re.match(r"\s*\(?([ABCD])\b", r["sortie"])
    r["lettre"] = m.group(1) if m else None          # None = format invalide, compté faux
    return r


def verify(llm, q, lettre, passages):
    r = llm(
        PROMPT_VERIFY.format(passages=fmt_passages(passages), question=q["question"], options=fmt_options(q["options"]), lettre=lettre, texte=q["options"][lettre]),
        max_tokens=120,
    )
    m = re.search(r"VERDICT:\s*(NOT[_ ]SUPPORTED|SUPPORTED|PARTIAL)", r["sortie"], re.I)
    brut = m.group(1).upper().replace(" ", "_") if m else None
    r["verdict"] = VERDICTS.get(brut)                 # None = format invalide, traité comme non soutenue
    m = re.search(r"REASON:\s*(.+)", r["sortie"], re.S)
    r["justification"] = m.group(1).strip() if m else ""
    return r


def reformulate(llm, q):
    r = llm(PROMPT_REFORMULATE.format(question=q["question"], options=fmt_options(q["options"])), max_tokens=40)
    r["requete"] = r["sortie"].splitlines()[0].strip().strip('"') if r["sortie"] else ""
    return r


def cout(*appels):
    return {
        "tokens_entree": sum(a["tokens_entree"] for a in appels),
        "tokens_sortie": sum(a["tokens_sortie"] for a in appels),
        "tokens": sum(a["tokens_entree"] + a["tokens_sortie"] for a in appels),
        "appels_llm": len(appels),
        "duree_s": round(sum(a["duree_s"] for a in appels), 2),
    }


# --------------------------------------------------------------------------- épisode


def episode(llm, moteur, q):
    # Tour 1 : identique pour les trois méthodes.
    p1 = moteur.search(q["question"], K)
    a1 = answer(llm, q, p1)
    # Vérification du tour 1 : utilisée par la méthode C seulement.
    v1 = verify(llm, q, a1["lettre"], p1) if a1["lettre"] else {"verdict": None, "justification": "", "sortie": "", "tokens_entree": 0, "tokens_sortie": 0, "duree_s": 0.0}
    # Tour 2 : identique pour B et C (la reformulation ne voit pas le verdict).
    rf = reformulate(llm, q)
    p2_nouveaux = moteur.search(rf["requete"], K) if rf["requete"] else []
    deja = {p["source_id"] for p in p1}
    p2 = p1 + [p for p in p2_nouveaux if p["source_id"] not in deja]   # état cumulé
    a2 = answer(llm, q, p2)
    # Vérification du tour 2 : hors décision (N_MAX = 2), sert seulement à l'analyse du vérificateur.
    v2 = verify(llm, q, a2["lettre"], p2) if a2["lettre"] else {"verdict": None, "justification": "", "sortie": "", "tokens_entree": 0, "tokens_sortie": 0, "duree_s": 0.0}

    arret = v1["verdict"] == "SOUTENUE"
    return {
        "question_id": q["id"],
        "question": q["question"],
        "options": q["options"],
        "corrige": q["corrige"],                      # jamais transmis au modèle
        "modele": MODELE,
        "k": K,
        "tour1": {"requete": q["question"], "passages": p1, "reponse": a1["lettre"], "sortie_brute": a1["sortie"]},
        "verif1": {"verdict": v1["verdict"], "justification": v1["justification"], "sortie_brute": v1["sortie"]},
        "tour2": {"requete": rf["requete"], "passages_nouveaux": p2_nouveaux, "passages": p2, "reponse": a2["lettre"], "sortie_brute": a2["sortie"]},
        "verif2_analyse": {"verdict": v2["verdict"], "justification": v2["justification"], "sortie_brute": v2["sortie"]},
        "methodes": {
            "rag_direct": {"reponse": a1["lettre"], "recherches": 1, "statut": "termine", **cout(a1)},
            "deux_tours_fixes": {"reponse": a2["lettre"], "recherches": 2, "statut": "budget atteint", **cout(a1, rf, a2)},
            "arret_sur_preuve": (
                {"reponse": a1["lettre"], "recherches": 1, "statut": "arret: reponse soutenue", **cout(a1, v1)}
                if arret
                else {"reponse": a2["lettre"], "recherches": 2, "statut": "budget atteint", **cout(a1, v1, rf, a2)}
            ),
        },
        "couts_appels": {n: {c: a[c] for c in ("tokens_entree", "tokens_sortie", "duree_s")} for n, a in (("answer1", a1), ("verify1", v1), ("reformulate", rf), ("answer2", a2), ("verify2", v2))},
    }


def charger_questions(split, n, seed):
    df = pd.read_parquet(os.path.join(ICI, f"data/medqa/data/{split}-00000-of-00001.parquet"))
    lignes = [
        {"id": r["id"], "question": r["data"]["Question"], "options": {l: r["data"]["Options"][l] for l in LETTRES}, "corrige": r["data"]["Correct Option"]}
        for r in df.to_dict("records")
    ]
    lignes.sort(key=lambda r: r["id"])
    return random.Random(seed).sample(lignes, n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out", default="resultats/pilote")
    args = ap.parse_args()

    sortie = os.path.join(ICI, args.out)
    os.makedirs(sortie, exist_ok=True)
    questions = charger_questions(args.split, args.n, args.seed)
    moteur = Moteur()
    llm = LLM(os.path.join(sortie, "cache_llm.jsonl"))
    # traces_completes.jsonl garde le texte des passages (local, ignoré par git) ;
    # traces.jsonl est la version publiée, avec les identifiants des passages seulement.
    with open(os.path.join(sortie, "traces_completes.jsonl"), "w") as complet, open(os.path.join(sortie, "traces.jsonl"), "w") as public:
        for i, q in enumerate(questions, 1):
            t = episode(llm, moteur, q)
            t["split"], t["seed"] = args.split, args.seed
            complet.write(json.dumps(t, ensure_ascii=False) + "\n")
            complet.flush()
            public.write(json.dumps(sans_texte(t), ensure_ascii=False) + "\n")
            public.flush()
            m = t["methodes"]
            print(f"{i:>2}/{len(questions)} corrigé={t['corrige']} A={m['rag_direct']['reponse']} B={m['deux_tours_fixes']['reponse']} C={m['arret_sur_preuve']['reponse']} verdict1={t['verif1']['verdict']}", flush=True)


if __name__ == "__main__":
    main()
