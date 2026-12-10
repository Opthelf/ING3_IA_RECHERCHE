"""Pilote AGENTIC, Groupe B : règle d'arrêt fondée sur la vérification, QCM MedQA.

Trois méthodes comparées sur les mêmes questions, le même modèle et le même corpus :
  A. RAG direct          : search(question, k) -> answer
  B. Boucle 2 tours fixes : tour 1 comme A, puis reformulate -> search -> answer, toujours
  C. Boucle avec arrêt    : tour 1 comme A, puis verify ; SOUTENUE -> arrêt,
                            sinon même tour 2 que B

Le tour 1 est calculé une seule fois et partagé par les trois méthodes ; le tour 2 est
calculé une seule fois et partagé par B et C. La reformulation ne voit pas le verdict du
vérificateur : la seule différence entre B et C est donc la décision d'arrêt.

Deux moteurs pour le modèle, choisis par --backend (par défaut : automatique) :
  mlx           Mac à processeur Apple Silicon, modèle quantifié sur 4 bits (résultats publiés)
  transformers  PyTorch, sous Windows, Linux ou Mac ; carte NVIDIA, GPU Apple ou processeur

Usage :
  python pilote.py --split dev --n 50 --seed 13 --out resultats/nouvelle_execution
  python pilote.py --backend mlx --rejeu --out resultats/pilote                        (rejeu du cache, sans modèle)
  python pilote.py --backend transformers --rejeu --out resultats/pilote_transformers  (idem, résultats PyTorch)
"""

import argparse
import glob
import hashlib
import importlib.util
import json
import os
import platform
import random
import re
import time

# À son import, bm25s essaie JAX quand il est installé (c'est le cas sur Colab), et JAX réserve alors
# les trois quarts de la mémoire du GPU : le modèle ne peut plus s'y charger. On garde JAX sur le processeur.
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import bm25s  # noqa: E402
import pandas as pd
import Stemmer

from commun import ICI, console_utf8, preparer_donnees
from traces import sans_texte

# Même modèle de base que le juge zero-shot de HALT, dans le format propre à chaque moteur.
MODELES = {"mlx": "mlx-community/Qwen2.5-3B-Instruct-4bit", "transformers": "Qwen/Qwen2.5-3B-Instruct"}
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
            with open(f, encoding="utf-8") as fh:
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
        # Sélection des k meilleurs avec numpy, comme pour les résultats publiés, que JAX soit installé ou non.
        res, scores = self.bm25.retrieve(jetons, k=k, show_progress=False, backend_selection="numpy")
        # Un score nul veut dire qu'aucun mot de la requête n'est dans le passage : bm25s complète alors la
        # liste avec des passages arbitraires, qui changent d'une machine à l'autre. On ne les garde pas.
        return [
            {"source_id": self.ids[i], "passage": self.textes[i], "score": round(float(s), 2)}
            for i, s in zip(res[0], scores[0])
            if s > 0
        ]


# --------------------------------------------------------------------------- modèle


def backend_auto():
    """MLX sur un Mac Apple Silicon où il est installé, PyTorch partout ailleurs."""
    if platform.system() == "Darwin" and platform.machine() == "arm64" and importlib.util.find_spec("mlx_lm"):
        return "mlx"
    return "transformers"


def source_modele(nom):
    """Copie locale dans modeles/ si elle existe, sinon identifiant Hugging Face (téléchargé au premier usage)."""
    local = os.path.join(ICI, "modeles", nom.split("/")[-1])
    return local if os.path.exists(os.path.join(local, "config.json")) else nom


class LLM:
    """Modèle local figé, décodage glouton (température 0), avec cache disque par prompt.

    Le modèle n'est chargé qu'au premier appel absent du cache : rejouer une exécution dont le
    cache est publié ne demande donc aucun modèle.
    """

    def __init__(self, chemin_cache, backend="auto", modele=None, device="auto", rejeu=False):
        self.rejeu = rejeu
        self.backend = backend_auto() if backend == "auto" else backend
        self.nom = modele or MODELES[self.backend]
        self.device = device
        self.generer = None
        self.infos = {"backend": self.backend, "modele": self.nom}
        self.chemin_cache = chemin_cache
        self.cache = {}
        if os.path.exists(chemin_cache):
            with open(chemin_cache, encoding="utf-8") as fh:
                for ligne in fh:
                    d = json.loads(ligne)
                    self.cache[d["cle"]] = d

    def charger(self):
        source = source_modele(self.nom)
        print(f"Chargement du modèle {self.nom} (moteur {self.backend}) ...", flush=True)
        if self.backend == "mlx":
            import mlx_lm
            from mlx_lm.sample_utils import make_sampler

            model, tok = mlx_lm.load(source)
            sampler = make_sampler(temp=0.0)

            def generer(messages, max_tokens):
                texte = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
                sortie, dernier = "", None
                for r in mlx_lm.stream_generate(model, tok, texte, max_tokens=max_tokens, sampler=sampler):
                    sortie += r.text
                    dernier = r
                return sortie, int(dernier.prompt_tokens), int(dernier.generation_tokens)

            self.infos["mlx_lm"] = mlx_lm.__version__
        else:
            import torch
            import transformers

            device = self.device
            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
            dtype = torch.float32 if device == "cpu" else torch.float16
            materiel = {"cuda": "carte NVIDIA", "mps": "GPU Apple", "cpu": "processeur seul, sans GPU : l'exécution sera lente"}[device]
            print(f"Matériel : {device} ({materiel})", flush=True)
            tok = transformers.AutoTokenizer.from_pretrained(source)
            model = transformers.AutoModelForCausalLM.from_pretrained(source, dtype=dtype).to(device).eval()

            def generer(messages, max_tokens):
                texte = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
                entree = tok(texte, return_tensors="pt", add_special_tokens=False).to(device)
                with torch.no_grad():
                    # Décodage glouton, sans la pénalité de répétition que le modèle applique par défaut,
                    # pour faire la même chose que le moteur MLX.
                    out = model.generate(**entree, max_new_tokens=max_tokens, do_sample=False, temperature=None, top_p=None, top_k=None, repetition_penalty=1.0, pad_token_id=tok.eos_token_id)
                n = entree["input_ids"].shape[1]
                produits = out[0, n:]
                return tok.decode(produits, skip_special_tokens=True), int(n), int(produits.shape[0])

            self.infos.update(device=device, dtype=str(dtype).replace("torch.", ""), torch=torch.__version__, transformers=transformers.__version__)
        self.generer = generer

    def __call__(self, prompt, max_tokens):
        cle = hashlib.sha256(f"{self.nom}|{max_tokens}|{prompt}".encode("utf-8")).hexdigest()
        if cle in self.cache:
            return dict(self.cache[cle])
        if self.rejeu:
            raise SystemExit(f"Rejeu impossible : un appel au modèle {self.nom} n'est pas dans {self.chemin_cache}.\nRelancer sans --rejeu pour exécuter le modèle.")
        if self.generer is None:
            self.charger()
        messages = [{"role": "system", "content": SYSTEME}, {"role": "user", "content": prompt}]
        t0 = time.time()
        sortie, tokens_entree, tokens_sortie = self.generer(messages, max_tokens)
        d = {
            "cle": cle,
            "sortie": sortie.strip(),
            "tokens_entree": tokens_entree,
            "tokens_sortie": tokens_sortie,
            "duree_s": round(time.time() - t0, 2),
        }
        self.cache[cle] = d
        with open(self.chemin_cache, "a", encoding="utf-8", newline="\n") as fh:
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
        "modele": llm.nom,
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


def verifier_dossier(sortie, nom):
    """Refuse d'écrire dans un dossier qui contient déjà les résultats d'un autre modèle."""
    chemin = os.path.join(sortie, "traces.jsonl")
    if os.path.exists(chemin):
        with open(chemin, encoding="utf-8") as fh:
            ligne = fh.readline()
        deja = json.loads(ligne)["modele"] if ligne.strip() else nom
        if deja != nom:
            raise SystemExit(f"Le dossier {sortie} contient déjà les résultats du modèle {deja}.\nChoisir un autre dossier avec --out pour le modèle {nom}.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out", default="resultats/nouvelle_execution", help="dossier de résultats")
    ap.add_argument("--backend", choices=["auto", "mlx", "transformers"], default="auto", help="moteur du modèle")
    ap.add_argument("--modele", default=None, help="autre modèle : identifiant Hugging Face ou dossier de modeles/")
    ap.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto", help="moteur transformers seulement")
    ap.add_argument("--rejeu", action="store_true", help="rejoue le cache du dossier de résultats sans jamais charger de modèle")
    args = ap.parse_args()

    console_utf8()
    backend = backend_auto() if args.backend == "auto" else args.backend
    sortie = os.path.join(ICI, args.out)
    verifier_dossier(sortie, args.modele or MODELES[backend])
    preparer_donnees()
    os.makedirs(sortie, exist_ok=True)
    questions = charger_questions(args.split, args.n, args.seed)
    moteur = Moteur()
    llm = LLM(os.path.join(sortie, "cache_llm.jsonl"), backend, args.modele, args.device, args.rejeu)
    # traces_completes.jsonl garde le texte des passages (local, ignoré par git) ;
    # traces.jsonl est la version publiée, avec les identifiants des passages seulement.
    # On écrit dans des fichiers temporaires, renommés à la fin : une exécution interrompue n'écrase rien.
    ecrire = dict(mode="w", encoding="utf-8", newline="\n")
    f_complet, f_public = os.path.join(sortie, "traces_completes.jsonl"), os.path.join(sortie, "traces.jsonl")
    with open(f_complet + ".tmp", **ecrire) as complet, open(f_public + ".tmp", **ecrire) as public:
        for i, q in enumerate(questions, 1):
            t = episode(llm, moteur, q)
            t["split"], t["seed"] = args.split, args.seed
            complet.write(json.dumps(t, ensure_ascii=False) + "\n")
            complet.flush()
            public.write(json.dumps(sans_texte(t), ensure_ascii=False) + "\n")
            public.flush()
            m = t["methodes"]
            print(f"{i:>2}/{len(questions)} corrigé={t['corrige']} A={m['rag_direct']['reponse']} B={m['deux_tours_fixes']['reponse']} C={m['arret_sur_preuve']['reponse']} verdict1={t['verif1']['verdict']}", flush=True)
    os.replace(f_complet + ".tmp", f_complet)
    os.replace(f_public + ".tmp", f_public)
    if llm.generer is not None:   # le modèle a tourné : on note avec quel moteur et sur quelle machine
        infos = dict(llm.infos, python=platform.python_version(), systeme=f"{platform.system()} {platform.machine()}", split=args.split, n=args.n, seed=args.seed)
        with open(os.path.join(sortie, "execution.json"), "w", encoding="utf-8", newline="\n") as fh:
            json.dump(infos, fh, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
