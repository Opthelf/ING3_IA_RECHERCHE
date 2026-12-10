"""S'exécute sur la machine Colab, envoyé par « verif.py colab --source local ».

Déballe l'archive du dépôt local (/content/depot.tar.gz), installe les dépendances, lance le pilote
sur le GPU pour le nombre de questions donné dans /content/verif_args.json, puis range les résultats
dans /content/verif_colab.zip.

Tout passe par des sous-processus : importer bm25s dans le noyau Colab y fait réserver par JAX
11 Go de mémoire GPU, et le modèle ne peut plus se charger.
"""

import json
import os
import shutil
import subprocess
import sys

ARGS = json.load(open("/content/verif_args.json", encoding="utf-8"))


def lancer(commande):
    print("$", " ".join(commande), flush=True)
    p = subprocess.Popen(commande, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    for ligne in p.stdout:
        if "it/s]" not in ligne and "s/it]" not in ligne and ligne.strip():      # barres de progression
            print(ligne, end="", flush=True)
    if p.wait() != 0:
        raise SystemExit(f"Échec (code {p.returncode}) : {' '.join(commande)}")


os.chdir("/content")
shutil.rmtree("ING3_IA_RECHERCHE", ignore_errors=True)
lancer(["tar", "-xzf", "depot.tar.gz"])
os.chdir("/content/ING3_IA_RECHERCHE/pilote")
lancer([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"])
lancer([sys.executable, "pilote.py", "--split", "dev", "--n", str(ARGS["n"]), "--seed", "13", "--out", "resultats/verif_colab"])
shutil.make_archive("/content/verif_colab", "zip", "resultats/verif_colab")
print("VERIF COLAB TERMINEE", flush=True)
