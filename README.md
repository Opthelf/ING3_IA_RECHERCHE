# Règle d'arrêt fondée sur la vérification pour des QCM médicaux

Pilote sur 50 questions MedQA : un RAG direct, une boucle à deux tours fixes et une boucle qui s'arrête dès que la réponse est jugée soutenue par les passages. Les résultats et le positionnement par rapport à HALT sont dans [`rapport_pilote.md`](rapport_pilote.md).

## Contenu

| Fichier | Rôle |
|---|---|
| `rapport_pilote.md` | Positionnement, protocole, tableau de résultats, trois exemples, limites. |
| `pilote/pilote.py` | Les trois méthodes, les prompts, la recherche BM25, la trace de chaque appel. |
| `pilote/analyse.py` | Tableaux du rapport à partir des traces. |
| `pilote/voir.py` | Affiche une trace complète pour relire les passages. |
| `pilote/traces.py` | Retire le texte des passages des traces publiées et le relit dans le corpus à la demande. |
| `pilote/resultats/` | Traces et tableaux du pilote (`pilote/`) et des 8 questions de mise au point (`reglage/`). |

## Ce qui n'est pas dans le dépôt

Le modèle et les données sont trop volumineux pour GitHub et appartiennent à leurs auteurs. Ils se téléchargent depuis Hugging Face :

| Élément | Source | Destination |
|---|---|---|
| Questions MedQA | `openlifescienceai/medqa` (jeu de données) | `pilote/data/medqa` |
| Manuels médicaux découpés | `MedRAG/textbooks` (jeu de données) | `pilote/data/textbooks` |
| Modèle | `mlx-community/Qwen2.5-3B-Instruct-4bit` | `pilote/modeles/Qwen2.5-3B-Instruct-4bit` |

L'index BM25 (`pilote/data/index_bm25`) est reconstruit automatiquement au premier lancement.

Les traces publiées (`traces.jsonl`) donnent l'identifiant de chaque passage récupéré, pas son texte : les manuels sont sous droit d'auteur. Une fois le corpus téléchargé, `python voir.py resultats/pilote 39` affiche la trace 39 avec le texte des passages.

## Relancer le pilote

Le modèle tourne avec MLX : il faut un Mac à processeur Apple Silicon.

```bash
cd pilote
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt

.venv/bin/python -c "
from huggingface_hub import snapshot_download as d
d('openlifescienceai/medqa', repo_type='dataset', local_dir='data/medqa')
d('MedRAG/textbooks', repo_type='dataset', local_dir='data/textbooks')
d('mlx-community/Qwen2.5-3B-Instruct-4bit', local_dir='modeles/Qwen2.5-3B-Instruct-4bit')
"

.venv/bin/python pilote.py --split dev --n 50 --seed 13 --out resultats/nouvelle_execution
.venv/bin/python analyse.py resultats/nouvelle_execution
```

Chaque dossier de résultats garde un cache des appels au modèle (`cache_llm.jsonl`). Relancer avec `--out resultats/pilote` rejoue ce cache sans rappeler le modèle ; un autre dossier de sortie force une nouvelle exécution.
