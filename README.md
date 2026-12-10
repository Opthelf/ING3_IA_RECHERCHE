# Règle d'arrêt fondée sur la vérification pour des QCM médicaux

Pilote sur 50 questions MedQA : un RAG direct, une boucle à deux tours fixes et une boucle qui s'arrête dès que la réponse est jugée soutenue par les passages. Les résultats et le positionnement par rapport à HALT sont dans [`rapport_pilote.md`](rapport_pilote.md).

Le modèle est [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B), exécuté avec PyTorch sur un GPU de Google Colab. Relire et rejouer les résultats publiés ne demande ni modèle ni GPU, sous Windows, Linux ou Mac.

## Contenu

| Fichier | Rôle |
|---|---|
| `rapport_pilote.md` | Positionnement, protocole, tableau de résultats, trois exemples, limites. |
| `pilote/pilote.py` | Les trois méthodes, les prompts, la recherche BM25, la trace de chaque appel. |
| `pilote/analyse.py` | Tableaux du rapport à partir des traces. |
| `pilote/voir.py` | Affiche une trace complète pour relire les passages. |
| `pilote/traces.py` | Retire le texte des passages des traces publiées et le relit dans le corpus à la demande. |
| `pilote/commun.py` | Téléchargement des données et réglage de l'encodage, partagés par les scripts. |
| `pilote/colab_pilote.py` | Lance le pilote sur une machine Google Colab. |
| `pilote/resultats/` | Traces et tableaux : `pilote/` (résultats du rapport, Qwen3.5-9B), `qwen2.5-3b/` (les mêmes 50 questions avec l'ancien modèle, Qwen2.5-3B-Instruct), `reglage/` (8 questions du jeu d'entraînement, contrôle du format avant l'exécution). |

## Installation

Il faut Python 3.11 ou plus récent.

```bash
cd pilote
python -m venv .venv
```

Activer l'environnement, puis installer les dépendances :

| Système | Activation |
|---|---|
| Windows (PowerShell) | `.venv\Scripts\Activate.ps1` |
| Windows (invite de commandes) | `.venv\Scripts\activate.bat` |
| Linux, Mac | `source .venv/bin/activate` |

```bash
pip install -r requirements.txt
```

Les questions MedQA (`openlifescienceai/medqa`) et les manuels découpés (`MedRAG/textbooks`), environ 270 Mo, se téléchargent depuis Hugging Face au premier lancement, dans `pilote/data/`. L'index BM25 est construit à ce moment-là. Le modèle se télécharge au premier appel qui en a besoin.

## Relire les résultats publiés

Aucun modèle ni GPU n'est nécessaire.

```bash
python analyse.py resultats/pilote
python voir.py resultats/pilote 39 22 36
```

Les traces publiées (`traces.jsonl`) donnent l'identifiant de chaque passage récupéré, pas son texte : les manuels sont sous droit d'auteur. `voir.py` relit le texte dans le corpus téléchargé.

Chaque dossier de résultats garde aussi un cache des appels au modèle (`cache_llm.jsonl`). Avec `--rejeu`, `pilote.py` reconstruit les traces à partir de ce cache sans jamais charger de modèle :

```bash
python pilote.py --rejeu --split dev --n 50 --seed 13 --out resultats/pilote
python pilote.py --rejeu --split train --n 8 --seed 1 --out resultats/reglage
python pilote.py --modele Qwen/Qwen2.5-3B-Instruct --rejeu --split dev --n 50 --seed 13 --out resultats/qwen2.5-3b
```

## Lancer une nouvelle exécution

Le modèle par défaut, `Qwen/Qwen3.5-9B`, pèse 19 Go en bf16 : il faut un GPU d'au moins 24 Go, comme le L4 ou l'A100 de Google Colab. Le T4 (16 Go) ne suffit pas. Voir la section suivante.

```bash
python pilote.py --split dev --n 50 --seed 13 --out resultats/nouvelle_execution
python analyse.py resultats/nouvelle_execution
```

Au chargement du modèle, `pilote.py` affiche le matériel utilisé. Sous Windows avec une carte NVIDIA, s'il affiche « processeur seul », installer la version de PyTorch 2.15.0 compilée pour CUDA avec la commande donnée sur [pytorch.org](https://pytorch.org/get-started/locally/).

Qwen3.5 réfléchit par défaut avant de répondre ; `pilote.py` désactive ce mode, pour que chaque appel donne directement la lettre, le verdict ou la requête demandés.

Une nouvelle exécution ne redonne pas forcément les traces publiées au caractère près : le calcul en bf16 sur GPU varie légèrement d'une machine à l'autre. Sur les 3 premières questions, une seconde exécution sur un autre L4 a donné les mêmes réponses et les mêmes verdicts, mais la justification d'un verdict a changé de quelques mots. Le rejeu depuis le cache, lui, redonne les traces publiées à l'identique.

Les dossiers `resultats/pilote`, `resultats/qwen2.5-3b` et `resultats/reglage` contiennent les résultats publiés : donner un autre dossier avec `--out` pour une nouvelle exécution. `pilote.py` refuse d'écrire dans un dossier qui contient les résultats d'un autre modèle.

### Avec un autre modèle

`--modele` accepte un identifiant Hugging Face ou un dossier de `pilote/modeles/`. Par exemple, l'ancien modèle du pilote tient sur un T4 :

```bash
python pilote.py --modele Qwen/Qwen2.5-3B-Instruct --split dev --n 50 --seed 13 --out resultats/essai_3b
```

Sur les mêmes 50 questions, avec les mêmes prompts et les mêmes passages au tour 1 :

| | Qwen2.5-3B-Instruct (`resultats/qwen2.5-3b`) | Qwen3.5-9B (`resultats/pilote`, rapport) |
|---|---|---|
| RAG direct | 26/50 | 38/50 |
| Boucle à 2 tours fixes | 24/50 | 39/50 |
| Boucle avec arrêt | 24/50 | 39/50 |
| Arrêts au tour 1 | 5 | 4 |
| Taille en bf16 ou fp16, GPU suffisant sur Colab | 6,2 Go, T4 | 19 Go, L4 |

La réponse du tour 1 est la même pour 32 questions sur 50.

## Sans GPU : Google Colab

Sur un GPU L4, l'installation et le téléchargement du modèle (19 Go) prennent environ 5 minutes, et les 50 questions environ 10 minutes. Pendant l'installation, `pip` signale des conflits de versions avec des paquets préinstallés de Colab (pandas, huggingface-hub, pyarrow) : ils sont sans effet sur le pilote. Colab n'attribue pas toujours un L4 tout de suite (« Service Unavailable ») : réessayer quelques minutes plus tard.

Dans un carnet Colab avec un GPU L4 :

```
!git clone https://github.com/Opthelf/ING3_IA_RECHERCHE.git
%cd ING3_IA_RECHERCHE/pilote
!pip install -q -r requirements.txt
!python pilote.py --split dev --n 50 --seed 13 --out resultats/nouvelle_execution
!python analyse.py resultats/nouvelle_execution
```

Ou depuis un terminal, avec le [Colab CLI](https://pypi.org/project/google-colab-cli/) :

```bash
cd pilote
colab new -s pilote --gpu L4
colab exec -s pilote -f colab_pilote.py --timeout 7200
colab download -s pilote /content/resultats_pilote.zip resultats_pilote.zip
colab stop -s pilote
```

Une session Colab ouverte consomme des unités de calcul : penser à `colab stop`.
