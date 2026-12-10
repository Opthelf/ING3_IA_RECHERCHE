# Exécuter sur Colab

Un utilisateur sans GPU fait tourner le pilote sur une machine Google Colab avec un GPU L4, depuis un carnet dans le navigateur ou depuis son terminal avec le Colab CLI. La machine clone le dépôt depuis GitHub, installe les dépendances, télécharge Qwen3.5-9B (19 Go), l'exécute sur le GPU, et l'utilisateur rapatrie une archive des résultats.

## Sub-features

- `colab-github` suit le parcours terminal du README : clonage depuis GitHub, 50 questions, archive téléchargée.
- `colab-local` exécute sur la même machine le code du disque local, modifications non commitées comprises.
- `colab-gpu` fait tourner le modèle sur le GPU de la machine Colab.
- `colab-reproductible` redonne les décisions des traces publiées de `resultats/pilote` (passages, requêtes, réponses, verdicts) ; le texte des justifications peut changer de quelques mots.
- `colab-arret` ne laisse aucune session ouverte.
- `colab-carnet` est le parcours du carnet dans le navigateur.

## How to get to it (user POV)

- Dans un carnet Colab avec un GPU L4, coller les cinq lignes du README (`!git clone`, `%cd`, `!pip install`, `!python pilote.py`, `!python analyse.py`).
- Depuis un terminal, dans `pilote/` : `colab new -s pilote --gpu L4`, puis `colab exec -s pilote -f colab_pilote.py --timeout 7200`, puis `colab download -s pilote /content/resultats_pilote.zip resultats_pilote.zip`, puis `colab stop -s pilote`.

## Driving it with verif.py

Preconditions:

- `doctor` affiche la ligne `Colab CLI` en `OK`.
- `colab sessions` répond sans erreur d'authentification et ne liste aucune session `verif-`.
- `colab usage` montre un solde suffisant. Un L4 consomme environ 2,7 unités par heure : de l'ordre de 0,4 unité pour `--source local --n 3` (8 minutes) et de 0,8 pour les 50 questions depuis GitHub (17 minutes).
- Pour `colab-github` : le code à vérifier est sur la branche `main` de GitHub. `git status -sb` n'indique ni avance ni retard, et aucun fichier de `pilote/` n'est modifié.
- Lancer ces commandes en arrière-plan, avec un délai d'au moins 40 minutes : elles durent de 8 à 17 minutes.

- **Code local sur un L4.** Lancer `python3 $V --run $RUN colab --source local --n 3`. Le harnais enchaîne `colab usage`, `colab new -s verif-$RUN --gpu L4`, deux `colab upload`, `colab exec`, `colab download`, `colab stop`, `colab sessions` et `colab usage`. Chaque étape affiche `=> OK`. L'étape `exec` contient `Matériel : cuda`, ` 3/3 corrigé=` et `VERIF COLAB TERMINEE`. Environ 8 minutes : installation (2 minutes et demie), téléchargement du modèle (1 minute), index BM25, chargement du modèle et 3 questions.
- **GPU et reproductibilité.** La fin de la même commande affiche `[OK] le modèle a tourné sur le GPU de Colab`, puis `[OK] traces.jsonl identique à pilote/resultats/pilote/traces.jsonl (décisions) · 3 traces obtenues, 3 de référence, décisions différentes : aucune`, puis une comparaison du texte complet, et `=> colab local : OK`. Code 0. La comparaison du texte peut afficher `[ECHEC] ... différentes hors durées : [2]` suivi de `[ATTENTION] le texte libre ou les tokens diffèrent` : c'est attendu (voir Gotchas) et ne fait pas échouer le parcours.
- **Parcours du README depuis GitHub.** Lancer `python3 $V --run $RUN colab --source github`. Même enchaînement, mais l'étape `exec` envoie `pilote/colab_pilote.py`, qui clone le dépôt public. Elle contient `Matériel : cuda`, `50/50 corrigé=` et `Résultats rangés dans /content/resultats_pilote.zip`. La comparaison porte sur les 50 traces. Environ 17 minutes. Fin attendue : `=> colab github : OK`.
- **Arrêt confirmé.** Lancer `python3 $V --run $RUN run colab sessions-fin --sans "verif-{run}" -- colab sessions`. Code 0 et aucune session de cette vérification dans la liste.
- **Carnet dans le navigateur.** Non pilotable par ce harnais. Écrire dans le compte rendu : `colab-carnet non vérifié : le harnais ne pilote pas de navigateur`.
- **Preuve.** `.verification/$RUN/preuves/colab/` contient la sortie de chaque commande `colab`, `resultats.zip` (les fichiers rapportés de la machine) et `execution.json` (matériel et versions). Le solde avant et après est dans `01-usage-avant` et dans la dernière sortie `usage-apres`.

## Gotchas

- `--source local` ne prouve pas le parcours du README : la machine reçoit une archive du disque local au lieu de cloner GitHub. Avant un push, c'est le seul parcours utile ; après un push, lancer `--source github`.
- `--source github` vérifie ce qui est sur GitHub, pas le disque local. Une modification non poussée n'y est pas.
- L'archive de `--source local` contient les fichiers suivis par git et les nouveaux fichiers non ignorés. Les données, le modèle, l'environnement Python et `.verification/` n'y sont pas.
- Ne jamais importer `bm25s` dans le noyau de la session Colab, par exemple pour inspecter une valeur : JAX y réserve 11 Go de mémoire GPU et le modèle ne se charge plus (`CUDA out of memory`). Tout lancer en sous-processus, comme le font `colab_pilote.py` et `colab_local.py`.
- Pendant l'installation, `pip` affiche `ERROR: pip's dependency resolver ...` pour pandas, pyarrow et huggingface-hub. C'est sans effet : le repère de réussite est la sortie du pilote, pas celle de `pip`.
- `colab exec` coupe au bout de 30 secondes par défaut. Le harnais donne `--timeout` ; le garder dans toute commande écrite à la main.
- Le harnais ne se fie pas au code de sortie de `colab exec` : il cherche les repères dans la sortie.
- Le calcul en bf16 sur GPU n'est pas reproductible au bit près d'une machine à l'autre. Mesuré le 2026-12-10 sur deux L4 : mêmes réponses et mêmes verdicts sur les 3 premières questions, mais la justification du verdict de la question 2 change de quelques mots (4 tokens de sortie). Le harnais exige donc les mêmes décisions, et signale seulement les écarts de texte. Un verdict ou une réponse différents, eux, font échouer le parcours.
- Si la commande est interrompue, la session peut rester ouverte et consommer des unités. Lancer `cleanup`, puis `colab sessions`.
- Le solde de `colab usage` se met à jour avec retard : relevé juste après l'arrêt, il sous-estime le coût. Le relire quelques minutes plus tard avant de le rapporter.
- Garder `--gpu L4`, la valeur par défaut du harnais. Le T4 (16 Go) ne peut pas charger Qwen3.5-9B. D'après l'aide du Colab CLI (`colab skill`), une valeur non reconnue bascule sans avertir sur un A100, plus coûteux. Le H100 est refusé pour ce compte.
- `colab new` peut répondre `Service Unavailable` : aucun L4 n'est libre à ce moment. Le harnais échoue à l'étape `new` ; réessayer quelques minutes plus tard, puis lancer `cleanup`.
- `resultats.zip` contient `traces_completes.jsonl`, avec le texte des passages. Il reste dans les preuves et ne se publie pas.
- Les autres sessions Colab du compte appartiennent à l'utilisateur. Ne toucher qu'aux sessions `verif-<RUN>`.
