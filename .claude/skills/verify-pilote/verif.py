#!/usr/bin/env python3
"""Harnais de vérification du pilote MedQA. Mode d'emploi : SKILL.md, dans ce dossier.

Bibliothèque standard seulement : n'importe quel Python 3 le lance. Les commandes du pilote,
elles, tournent avec l'interpréteur du pilote (pilote/.venv, ou PILOTE_PYTHON).

    verif.py nouveau                          crée une vérification, affiche son identifiant
    verif.py --run ID doctor                  état de l'installation, lecture seule
    verif.py --run ID launch                  données et index prêts, prouvé par un rejeu d'une question
    verif.py --run ID copie NOM [FICHIER...]  copie privée d'un dossier de résultats publié
    verif.py --run ID run FEATURE NOM [attentes] -- COMMANDE...
    verif.py --run ID compare FEATURE OBTENU PUBLIE [--hors-durees] [--premieres N]
    verif.py --run ID colab --source local|github [--n N]
    verif.py --run ID cleanup                 arrête ce que la vérification a créé, garde les preuves
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import zipfile
from pathlib import Path

ICI = Path(__file__).resolve().parent
RACINE = ICI.parents[2]
PILOTE = RACINE / "pilote"
VERIF = RACINE / ".verification"
ATTENDUS = {"pilote": 50, "qwen2.5-3b": 50, "reglage": 8}   # traces par dossier publié
REQUIS = ("bm25s", "PyStemmer", "pandas", "pyarrow", "huggingface-hub")
MOTEURS = ("torch", "transformers", "accelerate")
GROS = 100 * 1024 * 1024


def python_pilote():
    if os.environ.get("PILOTE_PYTHON"):
        return os.environ["PILOTE_PYTHON"]
    for p in (PILOTE / ".venv/bin/python", PILOTE / ".venv/Scripts/python.exe"):
        if p.exists():
            return str(p)
    return sys.executable


def dossier_run(run):
    if not run:
        sys.exit("Donner --run ID. Un identifiant se crée avec : verif.py nouveau")
    d = VERIF / run
    if not d.is_dir():
        sys.exit(f"Vérification inconnue : {d}")
    return d


def remplacer(texte, d):
    for cle, valeur in (("{py}", python_pilote()), ("{scratch}", str(d / "scratch")), ("{preuves}", str(d / "preuves")), ("{racine}", str(RACINE)), ("{pilote}", str(PILOTE)), ("{run}", d.name)):
        texte = texte.replace(cle, valeur)
    return texte


def chemin(texte, d):
    p = Path(remplacer(texte, d))
    return p if p.is_absolute() else PILOTE / p


def journal(d, entree):
    with open(d / "preuves" / "journal.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entree, ensure_ascii=False) + "\n")


def gros_fichiers():
    """Fichiers de plus de 100 Mo là où un modèle se télécharge : cache Hugging Face et pilote/modeles."""
    trouves = set()
    for base in (Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")), PILOTE / "modeles"):
        if base.is_dir():
            for f in base.rglob("*"):
                try:
                    if f.is_file() and not f.is_symlink() and f.stat().st_size > GROS:
                        trouves.add(str(f))
                except OSError:
                    pass
    return trouves


def executer(d, feature, nom, cmd, attendu=0, contient=(), sans=(), cree=(), ne_cree_pas=(), sans_modele=False, cwd=None):
    """Lance une commande, garde commande, sorties et code de sortie dans les preuves, vérifie les attentes."""
    dossier = d / "preuves" / feature
    dossier.mkdir(parents=True, exist_ok=True)
    rang = len(list(dossier.glob("*.stdout.txt"))) + 1
    base = dossier / f"{rang:02d}-{nom}"
    cmd = [remplacer(c, d) for c in cmd]
    contient, sans = [remplacer(t, d) for t in contient], [remplacer(t, d) for t in sans]
    avant = gros_fichiers() if sans_modele else set()
    debut = time.time()
    with open(f"{base}.stdout.txt", "wb") as out, open(f"{base}.stderr.txt", "wb") as err:
        try:
            code = subprocess.run(cmd, cwd=cwd or PILOTE, stdout=out, stderr=err).returncode
        except FileNotFoundError as e:
            code = 127
            err.write(str(e).encode())
    duree = round(time.time() - debut, 1)
    sortie = Path(f"{base}.stdout.txt").read_text(encoding="utf-8", errors="replace")
    erreur = Path(f"{base}.stderr.txt").read_text(encoding="utf-8", errors="replace")
    tout = sortie + "\n" + erreur
    controles = [(f"code de sortie {code}, attendu {attendu}", code == attendu)]
    controles += [(f"la sortie contient « {t} »", t in tout) for t in contient]
    controles += [(f"la sortie ne contient pas « {t} »", t not in tout) for t in sans]
    controles += [(f"fichier créé : {p}", chemin(p, d).exists()) for p in cree]
    controles += [(f"fichier non créé : {p}", not chemin(p, d).exists()) for p in ne_cree_pas]
    if sans_modele:
        nouveaux = sorted(gros_fichiers() - avant)
        controles.append(("aucun fichier de plus de 100 Mo téléchargé" + (f" (apparus : {nouveaux})" if nouveaux else ""), not nouveaux))
    ok = all(c[1] for c in controles)
    journal(d, {"feature": feature, "nom": nom, "commande": cmd, "cwd": str(cwd or PILOTE), "code": code, "duree_s": duree, "controles": [{"controle": c, "ok": r} for c, r in controles], "ok": ok, "sorties": f"{base.relative_to(d)}.(stdout|stderr).txt"})
    print(f"$ {' '.join(cmd)}")
    for ligne in [l for l in sortie.splitlines() if l.strip()][-8:]:
        print("   ", ligne[:200])
    for ligne in [l for l in erreur.splitlines() if l.strip() and "it/s]" not in l and "s/it]" not in l][-4:]:
        print("    (stderr)", ligne[:200])
    for c, r in controles:
        print(f"  [{'OK' if r else 'ECHEC'}] {c}")
    print(f"  => {'OK' if ok else 'ECHEC'} · {feature}/{base.name} · {duree} s")
    return ok


# ------------------------------------------------------------------------------------------ commandes
def cmd_nouveau(args):
    VERIF.mkdir(exist_ok=True)
    ignore = VERIF / ".gitignore"
    if not ignore.exists():
        ignore.write_text("*\n", encoding="utf-8")    # preuves et brouillons ne vont jamais dans git
    run = time.strftime("%Y%m%d-%H%M%S") + f"-{os.getpid() % 10000:04d}"
    for sous in ("preuves", "scratch"):
        (VERIF / run / sous).mkdir(parents=True)
    print(run)
    return 0


def git(*a):
    r = subprocess.run(["git", *a], cwd=RACINE, capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def cmd_doctor(args):
    lignes, bloquant = [], False

    def note(etat, texte):
        nonlocal bloquant
        bloquant = bloquant or etat == "ECHEC"
        lignes.append(f"[{etat}] {texte}")

    py = python_pilote()
    for f in ("pilote.py", "analyse.py", "voir.py", "traces.py", "commun.py", "colab_pilote.py", "requirements.txt"):
        if not (PILOTE / f).exists():
            note("ECHEC", f"fichier absent : pilote/{f}")
    code = "import json, sys, importlib.metadata as m\nv = {}\nfor p in sys.argv[1:]:\n    try: v[p] = m.version(p)\n    except Exception: v[p] = None\nprint(json.dumps({'python': list(sys.version_info[:3]), 'paquets': v}))"
    try:
        infos = json.loads(subprocess.run([py, "-c", code, *REQUIS, *MOTEURS], capture_output=True, text=True, check=True).stdout)
    except Exception as e:
        note("ECHEC", f"interpréteur du pilote inutilisable : {py} ({e})")
        infos = None
    if infos:
        version = ".".join(map(str, infos["python"]))
        note("OK" if tuple(infos["python"]) >= (3, 11) else "ECHEC", f"interpréteur du pilote : {py} (Python {version}, 3.11 au moins)")
        epingles = {}
        for l in (PILOTE / "requirements.txt").read_text(encoding="utf-8").splitlines():
            if "==" in l and not l.startswith("#"):
                n, v = l.split(";")[0].split("==")
                epingles[n.strip()] = v.strip()
        for p in REQUIS:
            v = infos["paquets"][p]
            if v is None:
                note("ECHEC", f"paquet absent : {p} (pip install -r requirements.txt)")
            elif epingles.get(p) and v.split("+")[0] != epingles[p]:
                note("ATTENTION", f"{p} {v}, requirements.txt demande {epingles[p]}")
        moteurs = {p: infos["paquets"][p] for p in MOTEURS}
        note("OK" if all(moteurs.values()) else "ATTENTION", f"paquets du modèle : {moteurs} (un rejeu n'en demande aucun)")
    temoins = ("data/medqa/data/dev-00000-of-00001.parquet", "data/textbooks/chunk/InternalMed_Harrison.jsonl")
    manuels = len(list((PILOTE / "data/textbooks/chunk").glob("*.jsonl"))) if (PILOTE / "data/textbooks/chunk").is_dir() else 0
    if all((PILOTE / t).exists() for t in temoins) and manuels == 18 and (PILOTE / "data/index_bm25").is_dir():
        note("OK", "données prêtes : questions MedQA, 18 manuels, index BM25")
    else:
        note("ECHEC", f"données incomplètes ({manuels} manuels sur 18, index {'présent' if (PILOTE / 'data/index_bm25').is_dir() else 'absent'}) : lancer « verif.py --run ID launch »")
    for nom, n in ATTENDUS.items():
        f = PILOTE / "resultats" / nom / "traces.jsonl"
        lu = sum(1 for _ in open(f, encoding="utf-8")) if f.exists() else None
        note("OK" if lu == n else "ECHEC", f"résultats publiés {nom} : {lu} traces, {n} attendues")
    restes = [str(p.relative_to(RACINE)) for p in (PILOTE / "resultats").rglob("*.tmp")]
    if restes:
        note("ATTENTION", f"fichiers temporaires d'une exécution interrompue : {restes}")
    tete = git("rev-parse", "--short", "HEAD")
    if tete is None:
        note("ATTENTION", "git indisponible : version du code non identifiée")
    else:
        modifies = [l for l in (git("status", "--porcelain") or "").splitlines() if l]
        note("OK", f"version du code : commit {tete}, {len(modifies)} fichier(s) modifié(s) ou non suivis" + (f" : {[m.split(maxsplit=1)[1] for m in modifies[:8]]}" if modifies else ""))
        publies = git("status", "--porcelain", "--", "pilote/resultats")
        note("ATTENTION" if publies else "OK", "résultats publiés différents de git : " + publies.replace("\n", " ; ") if publies else "résultats publiés identiques à git")
    if os.name == "posix":
        ps = subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True, text=True).stdout
        autres = [l.strip()[:120] for l in ps.splitlines() if "pilote.py" in l and "verif.py" not in l and str(os.getpid()) != l.split()[0]]
        note("ATTENTION" if autres else "OK", f"autre exécution du pilote en cours : {autres}" if autres else "aucune autre exécution du pilote en cours")
    note("OK" if shutil.which("colab") else "ATTENTION", f"Colab CLI : {shutil.which('colab') or 'absent (parcours colab impossible)'}")
    verdict = "NE PAS PILOTER : corriger les lignes ECHEC" if bloquant else "PRET A PILOTER"
    texte = "\n".join(lignes + [f"=> {verdict}"])
    print(texte)
    if args.run:
        (dossier_run(args.run) / "preuves" / "doctor.txt").write_text(texte + "\n", encoding="utf-8")
    return 1 if bloquant else 0


def copier(d, nom, vers, fichiers):
    cible = d / "scratch" / (vers or nom)
    cible.mkdir(parents=True, exist_ok=True)
    for f in fichiers or ["cache_llm.jsonl"]:
        shutil.copy2(PILOTE / "resultats" / nom / f, cible / f)
    return cible


def cmd_copie(args):
    print(copier(dossier_run(args.run), args.nom, args.vers, args.fichiers))
    return 0


def cmd_launch(args):
    d = dossier_run(args.run)
    cible = copier(d, "pilote", "launch", None)
    ok = executer(d, "launch", "donnees-et-index", ["{py}", "pilote.py", "--rejeu", "--split", "dev", "--n", "1", "--seed", "13", "--out", str(cible)],
                  contient=[" 1/1 corrigé="], sans=["Chargement du modèle"], cree=[str(cible / "traces.jsonl")], sans_modele=True)
    print("PRET" if ok else "PAS PRET")
    return 0 if ok else 1


def cmd_run(args):
    if not args.commande:
        sys.exit("Donner la commande à lancer après « -- ».")
    d = dossier_run(args.run)
    return 0 if executer(d, args.feature, args.nom, args.commande, args.attendu, args.contient, args.sans, args.cree, args.ne_cree_pas, args.sans_modele) else 1


def sans_durees(t):
    for bloc in ("couts_appels", "methodes"):
        for v in t.get(bloc, {}).values():
            v.pop("duree_s", None)
    return t


def decisions(t):
    """Ce qui fait le résultat d'une trace : passages, requêtes, réponses et verdicts, sans le texte libre ni les tokens."""
    ids = lambda ps: [p["source_id"] for p in ps]
    return {"question": t["question_id"], "modele": t["modele"],
            "tour1": (ids(t["tour1"]["passages"]), t["tour1"]["reponse"]), "verdict1": t["verif1"]["verdict"],
            "tour2": (t["tour2"]["requete"], ids(t["tour2"]["passages"]), t["tour2"]["reponse"]), "verdict2": t["verif2_analyse"]["verdict"],
            "methodes": {m: (v["reponse"], v["statut"]) for m, v in t["methodes"].items()}}


def comparer(d, feature, obtenu, publie, hors_durees=False, premieres=None, mode_decisions=False):
    a, b = chemin(obtenu, d), chemin(publie, d)
    if not a.exists() or not b.exists():
        ok, detail = False, f"fichier absent : {a if not a.exists() else b}"
    elif mode_decisions:
        A = [decisions(json.loads(l)) for l in open(a, encoding="utf-8")]
        B = [decisions(json.loads(l)) for l in open(b, encoding="utf-8")]
        B = B[:premieres] if premieres else B
        differentes = [i for i, (x, y) in enumerate(zip(A, B), 1) if x != y]
        ok = len(A) == len(B) and not differentes
        detail = f"{len(A)} traces obtenues, {len(B)} de référence, décisions différentes : {differentes or 'aucune'}"
    elif hors_durees:
        A = [sans_durees(json.loads(l)) for l in open(a, encoding="utf-8")]
        B = [sans_durees(json.loads(l)) for l in open(b, encoding="utf-8")]
        B = B[:premieres] if premieres else B
        differentes = [i for i, (x, y) in enumerate(zip(A, B), 1) if x != y]
        ok = len(A) == len(B) and not differentes
        detail = f"{len(A)} traces obtenues, {len(B)} de référence, différentes hors durées : {differentes or 'aucune'}"
    else:
        sa, sb = (hashlib.sha256(p.read_bytes()).hexdigest() for p in (a, b))
        ok, detail = sa == sb, f"sha256 {sa[:16]} / {sb[:16]}"
    journal(d, {"feature": feature, "nom": "compare", "obtenu": str(a), "reference": str(b), "hors_durees": hors_durees, "decisions": mode_decisions, "premieres": premieres, "detail": detail, "ok": ok})
    portee = " (décisions)" if mode_decisions else " (hors durées)" if hors_durees else ""
    print(f"  [{'OK' if ok else 'ECHEC'}] {a.name} identique à {b.relative_to(RACINE) if b.is_relative_to(RACINE) else b}{portee} · {detail}")
    return ok


def cmd_compare(args):
    return 0 if comparer(dossier_run(args.run), args.feature, args.obtenu, args.publie, args.hors_durees, args.premieres, args.decisions) else 1


def archiver(d):
    """Archive du dépôt tel qu'il est sur le disque : fichiers suivis et nouveaux fichiers non ignorés."""
    fichiers = subprocess.run(["git", "ls-files", "-co", "--exclude-standard", "-z"], cwd=RACINE, capture_output=True, check=True).stdout.decode().split("\0")
    cible = d / "scratch" / "depot.tar.gz"
    with tarfile.open(cible, "w:gz") as tar:
        for f in fichiers:
            if f and (RACINE / f).is_file():
                tar.add(RACINE / f, arcname=f"ING3_IA_RECHERCHE/{f}")
    return cible


def cmd_colab(args):
    d = dossier_run(args.run)
    if not shutil.which("colab"):
        sys.exit("Colab CLI absent : pip install google-colab-cli")
    session = f"verif-{d.name}"
    with open(d / "preuves" / "colab_sessions.txt", "a", encoding="utf-8") as fh:
        fh.write(session + "\n")                      # noté avant la création : cleanup saura l'arrêter
    E = lambda nom, cmd, **k: executer(d, "colab", nom, cmd, cwd=RACINE, **k)
    archive_zip = d / "preuves" / "colab" / "resultats.zip"
    ok, n = True, 50
    E("usage-avant", ["colab", "usage"])
    try:
        ok = E("new", ["colab", "new", "-s", session, "--gpu", args.gpu], contient=["READY"])
        if ok and args.source == "local":
            n = args.n
            (d / "scratch" / "verif_args.json").write_text(json.dumps({"n": n}), encoding="utf-8")
            ok = (E("upload-depot", ["colab", "upload", "-s", session, str(archiver(d)), "/content/depot.tar.gz"], contient=["Uploaded"])
                  and E("upload-args", ["colab", "upload", "-s", session, "{scratch}/verif_args.json", "/content/verif_args.json"], contient=["Uploaded"])
                  and E("exec", ["colab", "exec", "-s", session, "-f", str(ICI / "colab_local.py"), "--timeout", "5400"], contient=["Matériel : cuda", f"{n:>2}/{n} corrigé=", "VERIF COLAB TERMINEE"])
                  and E("download", ["colab", "download", "-s", session, "/content/verif_colab.zip", str(archive_zip)], cree=[str(archive_zip)]))
        elif ok:
            ok = (E("exec", ["colab", "exec", "-s", session, "-f", str(PILOTE / "colab_pilote.py"), "--timeout", "7200"], contient=["Matériel : cuda", "50/50 corrigé=", "Résultats rangés dans /content/resultats_pilote.zip"])
                  and E("download", ["colab", "download", "-s", session, "/content/resultats_pilote.zip", str(archive_zip)], cree=[str(archive_zip)]))
    finally:
        E("stop", ["colab", "stop", "-s", session])
        ok = E("sessions-apres", ["colab", "sessions"], sans=[session]) and ok
        E("usage-apres", ["colab", "usage"])
    if ok:
        extrait = d / "scratch" / "colab_resultats"
        with zipfile.ZipFile(archive_zip) as z:
            z.extractall(extrait)
        execution = json.loads((extrait / "execution.json").read_text(encoding="utf-8"))
        cuda = execution.get("device") == "cuda"
        shutil.copy2(extrait / "execution.json", d / "preuves" / "colab" / "execution.json")
        journal(d, {"feature": "colab", "nom": "execution", "execution": execution, "ok": cuda})
        print(f"  [{'OK' if cuda else 'ECHEC'}] le modèle a tourné sur le GPU de Colab : {execution}")
        # Le calcul en bf16 sur GPU n'est pas reproductible au bit près d'une machine à l'autre : la justification
        # d'un verdict peut changer de quelques mots. On exige les mêmes décisions, et on signale seulement le reste.
        ok = comparer(d, "colab", str(extrait / "traces.jsonl"), "resultats/pilote/traces.jsonl", premieres=n, mode_decisions=True) and cuda
        if not comparer(d, "colab-texte", str(extrait / "traces.jsonl"), "resultats/pilote/traces.jsonl", hors_durees=True, premieres=n):
            print("  [ATTENTION] le texte libre ou les tokens diffèrent (justifications) : attendu en bf16, sans effet sur les décisions")
    print(f"=> colab {args.source} : {'OK' if ok else 'ECHEC'}")
    return 0 if ok else 1


def cmd_cleanup(args):
    d = dossier_run(args.run)
    sessions = d / "preuves" / "colab_sessions.txt"
    if sessions.exists() and shutil.which("colab"):
        actives = subprocess.run(["colab", "sessions"], cwd=RACINE, capture_output=True, text=True)
        for session in dict.fromkeys(sessions.read_text(encoding="utf-8").split()):
            if session in actives.stdout + actives.stderr:
                executer(d, "cleanup", "colab-stop", ["colab", "stop", "-s", session], cwd=RACINE)
            else:
                print(f"  session Colab {session} : déjà arrêtée")
    shutil.rmtree(d / "scratch", ignore_errors=True)
    preuves = [p for p in (d / "preuves").rglob("*") if p.is_file()]
    print(f"brouillons supprimés : {d / 'scratch'}")
    print(f"preuves conservées : {d / 'preuves'} ({len(preuves)} fichiers)")
    return 0 if preuves else 1


def main():
    ap = argparse.ArgumentParser(description="Harnais de vérification du pilote MedQA")
    ap.add_argument("--run", default=os.environ.get("VERIF_RUN"), help="identifiant créé par « nouveau »")
    sp = ap.add_subparsers(dest="commande_verif", required=True)
    sp.add_parser("nouveau").set_defaults(f=cmd_nouveau)
    sp.add_parser("doctor").set_defaults(f=cmd_doctor)
    sp.add_parser("launch").set_defaults(f=cmd_launch)
    p = sp.add_parser("copie")
    p.add_argument("nom", choices=list(ATTENDUS))
    p.add_argument("fichiers", nargs="*", help="par défaut cache_llm.jsonl")
    p.add_argument("--vers", help="nom du dossier de destination dans scratch (par défaut NOM)")
    p.set_defaults(f=cmd_copie)
    p = sp.add_parser("run")
    p.add_argument("feature")
    p.add_argument("nom")
    p.add_argument("--attendu", type=int, default=0, help="code de sortie attendu")
    p.add_argument("--contient", action="append", default=[], help="texte attendu dans la sortie (répétable)")
    p.add_argument("--sans", action="append", default=[], help="texte qui ne doit pas apparaître (répétable)")
    p.add_argument("--cree", action="append", default=[], help="fichier qui doit exister après (répétable)")
    p.add_argument("--ne-cree-pas", action="append", default=[], help="fichier qui ne doit pas exister après (répétable)")
    p.add_argument("--sans-modele", action="store_true", help="échoue si un fichier de plus de 100 Mo a été téléchargé")
    p.set_defaults(f=cmd_run)
    p = sp.add_parser("compare")
    p.add_argument("feature")
    p.add_argument("obtenu")
    p.add_argument("publie")
    p.add_argument("--hors-durees", action="store_true", help="compare des traces en ignorant les durées")
    p.add_argument("--premieres", type=int, help="ne compare qu'aux N premières traces de la référence")
    p.add_argument("--decisions", action="store_true", help="compare seulement passages, requêtes, réponses et verdicts des traces")
    p.set_defaults(f=cmd_compare)
    p = sp.add_parser("colab")
    p.add_argument("--source", choices=["local", "github"], required=True)
    p.add_argument("--n", type=int, default=3, help="nombre de questions (source local ; github en fait toujours 50)")
    p.add_argument("--gpu", default="L4", help="GPU de 24 Go au moins pour Qwen3.5-9B")
    p.set_defaults(f=cmd_colab)
    sp.add_parser("cleanup").set_defaults(f=cmd_cleanup)
    argv = sys.argv[1:]
    coupe = argv.index("--") if "--" in argv else len(argv)      # tout ce qui suit « -- » est la commande à lancer
    args = ap.parse_args(argv[:coupe])
    args.commande = argv[coupe + 1:]
    sys.exit(args.f(args))


if __name__ == "__main__":
    main()
