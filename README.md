# Règle d'arrêt fondée sur la vérification pour des QCM médicaux

Pilote sur 50 questions MedQA : un RAG direct, une boucle à deux tours fixes et une boucle qui s'arrête dès que la réponse est jugée soutenue par les passages. Les résultats et le positionnement par rapport à HALT sont dans [`rapport_pilote.md`](rapport_pilote.md).

Le code tourne sous Windows, Linux et Mac.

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
| `pilote/resultats/` | Traces et tableaux : `pilote/` (résultats du rapport, moteur MLX), `pilote_transformers/` (mêmes 50 questions, moteur PyTorch), `reglage/` (8 questions de mise au point). |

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

Au chargement du modèle, `pilote.py` affiche le matériel utilisé. Sous Windows avec une carte NVIDIA, s'il affiche « processeur seul », installer la version de PyTorch 2.15.0 compilée pour CUDA avec la commande donnée sur [pytorch.org](https://pytorch.org/get-started/locally/).

Les questions MedQA (`openlifescienceai/medqa`) et les manuels découpés (`MedRAG/textbooks`), environ 270 Mo, se téléchargent depuis Hugging Face au premier lancement, dans `pilote/data/`. L'index BM25 est construit à ce moment-là. Le modèle se télécharge au premier appel qui en a besoin.

## Relire les résultats publiés

Aucun modèle ni GPU n'est nécessaire.

```bash
python analyse.py resultats/pilote
python voir.py resultats/pilote 39 9 48
```

Les traces publiées (`traces.jsonl`) donnent l'identifiant de chaque passage récupéré, pas son texte : les manuels sont sous droit d'auteur. `voir.py` relit le texte dans le corpus téléchargé.

Chaque dossier de résultats garde aussi un cache des appels au modèle (`cache_llm.jsonl`). Avec `--rejeu`, `pilote.py` reconstruit les traces à partir de ce cache sans jamais charger de modèle, sur n'importe quel système :

```bash
python pilote.py --backend mlx --rejeu --split dev --n 50 --seed 13 --out resultats/pilote
python pilote.py --backend transformers --rejeu --split dev --n 50 --seed 13 --out resultats/pilote_transformers
```

## Lancer une nouvelle exécution

`pilote.py` choisit le moteur selon la machine ; `--backend` permet de l'imposer.

| Machine | Moteur | Modèle |
|---|---|---|
| Mac à processeur Apple Silicon | `mlx` | `mlx-community/Qwen2.5-3B-Instruct-4bit` (1,6 Go, quantifié sur 4 bits) |
| Windows ou Linux avec carte NVIDIA | `transformers` | `Qwen/Qwen2.5-3B-Instruct` (6,2 Go, demi-précision) |
| Sans GPU | `transformers` sur le processeur | le même, en précision simple : lent, préférer Colab |

```bash
python pilote.py --split dev --n 50 --seed 13 --out resultats/nouvelle_execution
python analyse.py resultats/nouvelle_execution
```

Les dossiers `resultats/pilote` et `resultats/pilote_transformers` contiennent les résultats publiés : donner un autre dossier avec `--out` pour une nouvelle exécution.

### Les deux moteurs ne donnent pas les mêmes chiffres

Les deux moteurs utilisent le même modèle de base, mais pas les mêmes poids : 4 bits pour MLX, 16 bits pour PyTorch. Sur les mêmes 50 questions, avec les mêmes passages au tour 1 et les mêmes prompts :

| | MLX, 4 bits (`resultats/pilote`, rapport) | PyTorch, 16 bits (`resultats/pilote_transformers`) |
|---|---|---|
| RAG direct | 24/50 | 26/50 |
| Boucle à 2 tours fixes | 25/50 | 24/50 |
| Boucle avec arrêt | 26/50 | 24/50 |
| Arrêts au tour 1 | 16 | 5 |

La réponse du tour 1 est la même pour 42 questions sur 50, le verdict du vérificateur pour 38. Les résultats de deux moteurs ne se mélangent donc pas : `pilote.py` refuse d'écrire dans un dossier qui contient les résultats d'un autre modèle.

Sur un Mac Apple Silicon, le moteur PyTorch s'utilise après `pip install torch==2.15.0`, avec `--backend transformers`.

## Sans GPU : Google Colab

Sur un GPU T4, l'installation prend environ 4 minutes et les 50 questions environ 7 minutes. Pendant l'installation, `pip` signale des conflits de versions avec des paquets préinstallés de Colab (pandas, huggingface-hub) : ils sont sans effet sur le pilote.

Dans un carnet Colab avec un GPU T4 :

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
colab new -s pilote --gpu T4
colab exec -s pilote -f colab_pilote.py --timeout 7200
colab download -s pilote /content/resultats_pilote.zip resultats_pilote.zip
colab stop -s pilote
```

Une session Colab ouverte consomme des unités de calcul : penser à `colab stop`.
