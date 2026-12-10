# Lancer une nouvelle exécution

`pilote.py` tire des questions MedQA, récupère des passages, puis fait répondre, vérifier et reformuler le modèle (Qwen3.5-9B par défaut) pour comparer les trois méthodes. Il écrit les traces dans le dossier donné par `--out` et garde un cache qui évite de rappeler le modèle au lancement suivant. Le modèle demande un GPU de 24 Go au moins : sur le Mac de l'utilisateur, cette fonctionnalité se vérifie sur Colab.

## Sub-features

- `neuve-gpu` exécute Qwen3.5-9B en bf16 sur un GPU NVIDIA.
- `neuve-fichiers` écrit `traces.jsonl`, `traces_completes.jsonl`, `cache_llm.jsonl` et `execution.json`.
- `neuve-sans-texte` écrit des traces publiables sans le texte des passages, et des traces complètes avec.
- `neuve-reproductible` redonne, pour les mêmes questions, les décisions des traces publiées (passages, requêtes, réponses, verdicts).
- `neuve-cache` relancée dans le même dossier, ne recharge pas le modèle.

## How to get to it (user POV)

- Lancer `python pilote.py --split dev --n 50 --seed 13 --out resultats/nouvelle_execution` depuis `pilote/`, sur une machine avec un GPU de 24 Go.
- Ajouter `--modele <identifiant>` pour un autre modèle, `--device cuda`, `mps` ou `cpu` pour imposer le matériel.
- Sur Colab : voir [Exécuter sur Colab](./colab.md).

## Driving it with verif.py

Preconditions:

- `doctor` affiche `PRET A PILOTER`, avec la ligne `Colab CLI` en `OK`.
- Les préconditions de la fiche [Exécuter sur Colab](./colab.md) sont remplies.

- **Exécuter 3 questions sur un GPU.** Lancer `python3 $V --run $RUN colab --source local --n 3` (fiche Colab). L'étape `exec` contient `Chargement du modèle Qwen/Qwen3.5-9B ...`, `Matériel : cuda (carte NVIDIA)` et ` 3/3 corrigé=C A=C B=C C=C verdict1=NON SOUTENUE`.
- **Confirmer les fichiers produits.** Lancer `python3 $V --run $RUN run nouvelle-execution fichiers --cree "{scratch}/colab_resultats/traces.jsonl" --cree "{scratch}/colab_resultats/traces_completes.jsonl" --cree "{scratch}/colab_resultats/cache_llm.jsonl" --cree "{scratch}/colab_resultats/execution.json" --ne-cree-pas "{scratch}/colab_resultats/traces.jsonl.tmp" -- "{py}" -c "print(open(r'{scratch}/colab_resultats/execution.json', encoding='utf-8').read())"`. Code 0 ; `execution.json` donne le modèle, `"device": "cuda"`, `"dtype": "bfloat16"`, le GPU et les versions.
- **Confirmer le texte des passages.** Lancer `python3 $V --run $RUN run nouvelle-execution texte-des-passages --contient "publiees: False" --contient "completes: True" -- "{py}" -c "d = r'{scratch}/colab_resultats/'; t = lambda f: '\"passage\":' in open(d + f, encoding='utf-8').read(); print('publiees:', t('traces.jsonl')); print('completes:', t('traces_completes.jsonl'))"`. Code 0 et les deux lignes : les traces publiables n'ont pas le texte, les traces complètes l'ont.
- **Relancer depuis le cache produit.** Lancer `python3 $V --run $RUN run nouvelle-execution cache --contient " 3/3 corrigé=" --sans "Chargement du modèle" --sans-modele -- "{py}" pilote.py --rejeu --split dev --n 3 --seed 13 --out "{scratch}/colab_resultats"`. Code 0 en une seconde environ, sans chargement de modèle.
- **Reproductibilité.** Elle est prouvée par la comparaison que fait `colab` à la fin : `3 traces obtenues, 3 de référence, décisions différentes : aucune`. Pour comparer à la main : `python3 $V --run $RUN compare nouvelle-execution "{scratch}/colab_resultats/traces.jsonl" resultats/pilote/traces.jsonl --decisions --premieres 3`.
- **Preuve.** Les sorties sont dans `.verification/$RUN/preuves/nouvelle-execution/` et `.verification/$RUN/preuves/colab/`. `git status --short pilote/resultats` n'affiche rien.

## Gotchas

- Sans `--out`, le pilote écrit dans `pilote/resultats/nouvelle_execution`, dans le dépôt. Toujours donner `--out "{scratch}/..."`.
- Sur le Mac de l'utilisateur, ne jamais lancer `pilote.py` sans `--rejeu` : il téléchargerait 19 Go et ferait tourner le modèle sur la machine, contre la consigne de l'utilisateur.
- Les traces ne sont reproductibles que pour le même modèle : comparer une exécution de Qwen3.5-9B à `resultats/pilote`, une exécution de Qwen2.5-3B à `resultats/qwen2.5-3b`. Entre les deux modèles, 18 réponses du tour 1 sur 50 diffèrent.
- Une comparaison par empreinte échoue toujours sur une exécution neuve, parce que les durées changent. Même hors durées, le texte des justifications peut différer : le calcul en bf16 n'est pas reproductible au bit près. Comparer avec `--decisions`. Les chemins relatifs donnés à `compare` sont lus depuis `pilote/` : utiliser `{scratch}`.
- `execution.json` n'est écrit que si le modèle a tourné. Après une relance depuis le cache, il garde les valeurs de l'exécution précédente.
- Sur un T4, le pilote choisit le fp16 (pas de bf16 natif) et Qwen3.5-9B ne tient pas en mémoire. Le L4 est le plus petit GPU de Colab qui convient.
- Une recherche dont la requête ne correspond à rien ne ramène aucun passage, au lieu de passages arbitraires. Ce cas n'apparaît pas avec Qwen3.5-9B ; il se relit dans la trace 15 de `resultats/qwen2.5-3b` (fiche [Relire une trace](./voir.md)).
- Avec 50 questions, compter environ 12 secondes par question sur un L4, plus le chargement du modèle : lancer la commande en arrière-plan.
