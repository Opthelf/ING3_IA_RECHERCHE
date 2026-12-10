---
name: verify-pilote
description: Vérifie le pilote MedQA du projet AGENTIC (scripts en ligne de commande du dossier pilote/ - pilote.py, analyse.py, voir.py, colab_pilote.py) en le pilotant comme un utilisateur et en gardant des preuves. À utiliser après toute modification de pilote/, du README ou des résultats publiés, avant un commit ou un push, ou pour prouver qu'un rejeu, une analyse, une relecture de trace, une nouvelle exécution ou une exécution sur Colab fonctionne encore.
---

# Vérifier le pilote MedQA

Le pilote est un ensemble de scripts Python lancés à la main depuis `pilote/`. Il n'y a ni serveur ni interface graphique : chaque commande démarre, écrit des fichiers dans un dossier de résultats et s'arrête. La surface secondaire est Google Colab, pour faire tourner le modèle sur un GPU.

Le harnais `verif.py` lance les mêmes commandes qu'un utilisateur, garde la commande, les sorties et le code de sortie, et compare les fichiers produits aux résultats publiés. Les parcours par fonctionnalité sont dans [`features/`](features/README.md) : lire l'index, puis la fiche de la fonctionnalité touchée.

```bash
cd /chemin/du/depot                      # la racine, là où se trouve README.md
V=.claude/skills/verify-pilote/verif.py
RUN=$(python3 $V nouveau)                # identifiant de cette vérification, à réutiliser partout
python3 $V --run $RUN doctor
python3 $V --run $RUN launch
# ... parcours des fiches de features/ ...
python3 $V --run $RUN cleanup
```

L'état du shell ne survit pas d'un appel d'outil à l'autre : redonner `V=...` et la valeur littérale de `RUN` au début de chaque appel. Écrire `python3 $V`, pas une variable qui contient `python3 ...` : zsh ne la découpe pas.

## Règles de ce dépôt

Les quatre premières viennent d'incidents réels.

1. **Ne jamais écrire dans `pilote/resultats/pilote`, `qwen2.5-3b` ou `reglage`.** Ce sont les résultats publiés. Travailler sur une copie privée faite par `verif.py copie`, et donner `--out "{scratch}/..."` à chaque commande.
2. **Un rejeu se lance toujours avec `--rejeu`.** Sans ce drapeau, un seul appel absent du cache télécharge le modèle (19 Go pour Qwen3.5-9B) et le fait tourner sur la machine.
3. **Sur le Mac de l'utilisateur, aucun modèle ne tourne en local.** Le moteur MLX a été retiré ; le modèle (PyTorch) demande un GPU de 24 Go au moins : il se vérifie sur Colab, avec `verif.py colab` (GPU L4). C'est une consigne de l'utilisateur.
4. **Une session Colab ouverte consomme des unités de calcul.** Passer par `verif.py colab`, qui arrête la session dans tous les cas, et finir par `cleanup`.
5. **Les trois dossiers publiés se rejouent**, chacun avec son modèle : `qwen2.5-3b` demande `--modele Qwen/Qwen2.5-3B-Instruct`, sinon c'est la garde qui répond.

## Launch

Il n'y a rien à garder en vie. « Lancer » veut dire : un interpréteur avec les dépendances, les données téléchargées et l'index construit.

Depuis un clone neuf, une seule fois :

```bash
cd pilote
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt        # Windows : .venv\Scripts\python.exe
```

Le harnais prend l'interpréteur donné par la variable `PILOTE_PYTHON`, sinon `pilote/.venv` s'il existe, sinon celui qui le lance. Le harnais lui-même n'utilise que la bibliothèque standard.

Sur le Mac de l'utilisateur, `pilote/.venv` existe déjà (Python 3.12, créé avec `uv`, sans `pip`) : ne pas le recréer. Pour y ajouter un paquet : `uv pip install --python pilote/.venv/bin/python <paquet>`.

Puis, à chaque vérification :

```bash
python3 $V --run $RUN launch
```

`launch` rejoue une question du pilote publié dans un dossier brouillon. Si `pilote/data/` est vide, cette commande télécharge les questions MedQA et les manuels depuis Hugging Face (environ 270 Mo, sans compte) et construit l'index BM25. Le pilote est prêt quand la sortie contient ` 1/1 corrigé=C A=C B=C C=C verdict1=NON SOUTENUE`, que le code de sortie est 0 et que le harnais affiche `PRET`. Mesuré : 1 à 2 secondes avec les données en place, 13 secondes depuis un dossier vide sur le Mac, 40 secondes sur Colab.

Arrêt : rien à arrêter en local. Voir Cleanup pour les sessions Colab et les brouillons.

## Doctor

```bash
python3 $V --run $RUN doctor        # sans --run : affiche seulement, n'écrit rien
```

Lecture seule. À lancer en premier, et dès que quelque chose paraît anormal. Code de sortie 0 et `PRET A PILOTER`, ou 1 et `NE PAS PILOTER`.

| Ligne | Ce qu'elle vérifie | Si elle n'est pas OK |
|---|---|---|
| interpréteur du pilote | Chemin et version, 3.11 au moins | Créer `pilote/.venv` ou donner `PILOTE_PYTHON` |
| paquet absent, ou version différente de `requirements.txt` | bm25s, PyStemmer, pandas, pyarrow, huggingface-hub | `pip install -r requirements.txt` |
| paquets du modèle | torch, transformers, accelerate | Sans eux, seuls les rejeux, l'analyse et la relecture sont vérifiables |
| données | Questions MedQA, 18 manuels, index BM25 | `launch` |
| résultats publiés | 50, 50 et 8 traces | Restaurer depuis git : `git checkout -- pilote/resultats` |
| fichiers temporaires | `*.tmp` d'une exécution interrompue dans `pilote/resultats` | Les signaler ; ne les supprimer qu'après avoir vérifié que personne n'exécute le pilote |
| version du code | Commit et fichiers modifiés : c'est cette version qui est vérifiée | À citer dans le compte rendu |
| résultats publiés identiques à git | Aucune modification non commitée dans `pilote/resultats` | Si la modification n'est pas voulue, restaurer avant de comparer |
| autre exécution du pilote | Un autre `pilote.py` tourne | Attendre, ou ne lancer que des parcours sans modèle |
| Colab CLI | La commande `colab` existe | Sans elle, le parcours Colab est à signaler comme non vérifié |

## Drive

| Commande | Rôle |
|---|---|
| `python3 $V --run $RUN copie NOM [FICHIER...] [--vers DEST]` | Copie des fichiers de `pilote/resultats/NOM` vers `{scratch}/DEST` (par défaut `cache_llm.jsonl` vers `{scratch}/NOM`). Affiche le dossier. |
| `python3 $V --run $RUN run FEATURE NOM [attentes] -- COMMANDE...` | Lance la commande depuis `pilote/`, enregistre commande, sorties et code de sortie, vérifie les attentes. Code 0 si tout est conforme. |
| `python3 $V --run $RUN compare FEATURE OBTENU PUBLIE` | Compare deux fichiers par leur empreinte sha256. Avec `--hors-durees [--premieres N]` : compare des traces en ignorant les durées, contre les N premières traces de la référence. Avec `--decisions [--premieres N]` : compare seulement passages, requêtes, réponses et verdicts, ce qu'il faut pour une exécution neuve sur GPU. |
| `python3 $V --run $RUN colab --source local\|github [--n N] [--gpu L4]` | Parcours Colab complet, session arrêtée dans tous les cas. Voir [`features/colab.md`](features/colab.md). |

Attentes de `run`, toutes répétables : `--attendu CODE` (code de sortie, 0 par défaut), `--contient TEXTE`, `--sans TEXTE` (dans la sortie standard ou d'erreur), `--cree FICHIER`, `--ne-cree-pas FICHIER`, `--sans-modele` (échec si un fichier de plus de 100 Mo apparaît dans le cache Hugging Face ou dans `pilote/modeles`).

Jokers remplacés dans les commandes et les chemins, à mettre entre guillemets : `{py}` (interpréteur du pilote), `{scratch}` (brouillons de cette vérification), `{preuves}`, `{pilote}`, `{racine}`, `{run}`. Un chemin relatif est lu depuis `pilote/`.

Le schéma de presque tous les parcours :

```bash
python3 $V --run $RUN copie pilote
python3 $V --run $RUN run rejeu pilote --contient "50/50 corrigé=" --sans "Chargement du modèle" --sans-modele \
  -- "{py}" pilote.py --rejeu --split dev --n 50 --seed 13 --out "{scratch}/pilote"
python3 $V --run $RUN compare rejeu "{scratch}/pilote/traces.jsonl" resultats/pilote/traces.jsonl
```

Repères stables dans les sorties, à préférer à tout comptage de lignes :

- `N/N corrigé=` : dernière question traitée (` 1/1`, ` 2/2`, `50/50`, sur deux caractères).
- `Chargement du modèle <nom> ...` : un modèle est chargé. Son absence prouve un rejeu depuis le cache.
- `Matériel : cuda (carte NVIDIA)`, `mps (GPU Apple)` ou `cpu (processeur seul, sans GPU : ...)` : juste après le chargement.
- `Téléchargement de <jeu> dans <dossier> ...` : données absentes au lancement.
- `Rejeu impossible : un appel au modèle` et `contient déjà les résultats du modèle` : refus, code de sortie 1.
- `TRACE <n> · question_id` (voir.py) et `| RAG direct | 38/50 (76 %)` (analyse.py).

Deux vérifications peuvent tourner en même temps si chacune a son `RUN` : brouillons, preuves et session Colab portent cet identifiant. Deux limites : faire un `launch` avant de lancer des parcours en parallèle, parce que la première construction de l'index écrit dans le dossier commun `pilote/data/index_bm25` ; et un seul parcours avec modèle à la fois sur une même machine Colab.

## Evidence

Les preuves vont dans `.verification/<RUN>/preuves/`, à la racine du dépôt. Ce dossier s'ignore lui-même dans git.

| Fichier | Contenu |
|---|---|
| `journal.jsonl` | Une ligne par commande ou comparaison : commande exacte, code de sortie, durée, chaque contrôle et son résultat. |
| `doctor.txt` | Le diagnostic, avec le commit vérifié. |
| `<feature>/NN-<nom>.stdout.txt` et `.stderr.txt` | Sorties complètes de chaque commande. |
| `colab/resultats.zip`, `colab/execution.json` | Résultats rapportés de Colab et matériel utilisé. |

Ce qui fait une preuve dans ce dépôt :

- **Le chemin de l'utilisateur.** Les commandes du README, lancées telles quelles. Seul `--out` change, pour ne pas toucher aux résultats publiés.
- **L'action et l'état.** Un `run` montre l'action ; un `compare` montre l'état sur le disque. L'un sans l'autre ne suffit pas : la ligne `50/50` s'affiche même si les traces écrites sont fausses.
- **Les effets de bord.** Fichiers créés ou non créés, aucun modèle téléchargé, et à la fin `git status --short pilote/resultats` vide.
- **Ne pas croire le nom d'un mode.** `--rejeu` dit ne charger aucun modèle. La preuve est observée : cache identique à l'octet près, pas de `execution.json`, pas de ligne `Chargement du modèle`, aucun fichier de plus de 100 Mo apparu.
- **Sur Colab.** `colab sessions` après l'arrêt ne liste plus la session, `execution.json` indique `cuda`, et le solde d'unités est relevé avant et après.

Le compte rendu donne : l'identifiant `RUN`, le commit lu dans `doctor.txt`, les sous-fonctionnalités pilotées, les points d'entrée non pilotés avec la raison, et toute ligne du journal où `ok` vaut `false`. Un point d'entrée non piloté n'est pas vérifié par un autre chemin.

Les preuves contiennent du texte de manuels sous droit d'auteur (sorties de `voir.py`, `traces_completes.jsonl` dans l'archive Colab). Ne jamais les commiter ni les publier.

## Cleanup

```bash
python3 $V --run $RUN cleanup
ls .verification/$RUN/preuves        # les preuves doivent toujours être là
```

`cleanup` arrête les sessions Colab créées par cette vérification si `colab sessions` les liste encore. Elles s'appellent `verif-<RUN>` et sont notées dans `preuves/colab_sessions.txt` avant leur création. Il supprime ensuite `.verification/<RUN>/scratch/` et garde `preuves/`.

Il ne tue aucun processus : les commandes locales se terminent seules. Il ne touche ni à `pilote/data`, ni à `pilote/modeles`, ni à `pilote/.venv`, ni aux résultats publiés. Le lancer aussi après un parcours raté ou interrompu, puis vérifier que `colab sessions` ne liste aucune session `verif-<RUN>`.

Les preuves des vérifications passées restent dans `.verification/` : ne les supprimer que si l'utilisateur le demande.

## Helpers

| Fichier | Invocation |
|---|---|
| `verif.py` | `python3 .claude/skills/verify-pilote/verif.py --help`, puis les commandes ci-dessus. Exécutable, bibliothèque standard seulement. |
| `colab_local.py` | Jamais lancé à la main : `verif.py colab --source local` l'envoie à la machine Colab, où il déballe l'archive du dépôt, installe les dépendances, lance le pilote et range les résultats. |

## Limites connues

- Vérifié sur macOS (Apple Silicon, sans modèle) et sur une machine Colab Linux avec GPU L4. Aucun parcours n'a tourné sous Windows.
- Le carnet Colab dans le navigateur (cinq lignes du README) n'est pas pilotable par ce harnais.
- L'exécution sur processeur seul n'a été essayée qu'avec un petit modèle de test.
- Colab n'attribue pas toujours un L4 (« Service Unavailable ») : réessayer plus tard. Le T4 (16 Go) ne suffit pas pour Qwen3.5-9B en bf16.
