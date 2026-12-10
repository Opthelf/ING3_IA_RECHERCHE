"""Lance le pilote sur une machine Google Colab, depuis n'importe quel ordinateur.

Avec le Colab CLI (pip install google-colab-cli), depuis le dossier pilote/ :

    colab new -s pilote --gpu L4
    colab exec -s pilote -f colab_pilote.py --timeout 7200
    colab download -s pilote /content/resultats_pilote.zip resultats_pilote.zip
    colab stop -s pilote

Ce script s'exécute sur la machine Colab : il y clone le dépôt, installe les dépendances,
lance pilote.py sur le GPU, puis range les résultats dans /content/resultats_pilote.zip.
Qwen3.5-9B occupe 19 Go en bf16 : il faut un GPU d'au moins 24 Go (L4 ou A100), pas un T4.
Une session Colab ouverte consomme des unités de calcul : ne pas oublier `colab stop`.
"""

import os
import shutil
import subprocess
import sys

DEPOT = "https://github.com/Opthelf/ING3_IA_RECHERCHE.git"
ARGUMENTS = ["--split", "dev", "--n", "50", "--seed", "13", "--out", "resultats/nouvelle_execution"]


def lancer(commande):
    print("$", " ".join(commande), flush=True)
    p = subprocess.Popen(commande, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    for ligne in p.stdout:
        if "it/s]" not in ligne and "s/it]" not in ligne:      # barres de progression
            print(ligne, end="", flush=True)
    if p.wait() != 0:
        raise SystemExit(f"Échec (code {p.returncode}) : {' '.join(commande)}")


os.chdir("/content")
if not os.path.isdir("ING3_IA_RECHERCHE"):
    lancer(["git", "clone", "--depth", "1", DEPOT])
os.chdir("/content/ING3_IA_RECHERCHE/pilote")
lancer([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"])
lancer([sys.executable, "pilote.py", *ARGUMENTS])
dossier = ARGUMENTS[ARGUMENTS.index("--out") + 1]
shutil.make_archive("/content/resultats_pilote", "zip", dossier)
print("Résultats rangés dans /content/resultats_pilote.zip", flush=True)
