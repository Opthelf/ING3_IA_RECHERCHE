# Extension expérimentale : retrieval, vérification et arrêt

Ce module ne remplace pas le pilote publié. Il conserve son modèle, ses prompts de réponse/RAG et de reformulation, ses données, sa limite de deux recherches, et ses trajectoires appariées. Aucun résultat de cette extension n'est fourni avant exécution réelle.

## Exécuter

Depuis la racine du dépôt :

```bash
cd pilote
pip install -r requirements.txt
python -m unittest test_extension
python extension.py --n 8 --split train --seed 1 --out resultats/extension_smoke
```

Sur Google Colab (L4 pour le modèle 9B), dans une cellule, après avoir appliqué et poussé le patch :

```python
!git clone https://github.com/Opthelf/ING3_IA_RECHERCHE.git
%cd ING3_IA_RECHERCHE/pilote
!pip install -q -r requirements.txt
!python -m unittest test_extension
!python extension.py --split dev --n 50 --seed 13 --out resultats/extension_dev
```

Le réglage par défaut compare trois configurations BM25 : question seule k=3 (référence), question seule k=5, question + les quatre options k=3. La dernière variante n'utilise jamais le corrigé, mais les distracteurs peuvent biaiser la recherche.

Pour comparer aussi le reclassement MedCPT et la fusion hybride, sur le même échantillon :

```bash
python extension.py --split dev --n 50 --seed 13 --configs bm25:3:question bm25:5:question bm25:3:options medcpt-rerank:3:question hybrid-rerank:3:question --candidats 30 --out resultats/extension_retrieval
```

MedCPT ([code et exemples](https://github.com/ncbi/MedCPT)) encode la requête et les passages candidats avec ses deux encodeurs ; produit scalaire des représentations CLS. L'hybride combine les rangs BM25 et MedCPT par RRF (constante 60). Ces deux variantes reclassent les 30 premiers candidats BM25 : elles ne constituent pas une recherche dense sur tout le corpus et ne peuvent pas récupérer un passage absent des candidats. L'encodeur d'articles reçoit un titre vide et le passage du manuel. La requête est limitée à 64 tokens, les passages à 512 tokens ; le transfert PubMed vers les manuels et la troncature des cas cliniques sont des limites. Le CPU est utilisé par défaut pour préserver la VRAM du LLM. Le coût de reclassement (calcul encodeur, RAM, temps) n'est pas inclus dans les tokens LLM.

## Politiques, évaluées pour chaque configuration

| Méthode | Décision |
|---|---|
| llm_seul | Question et options, sans passage ni vérification ; calculé une fois par question |
| rag_direct | Première recherche et réponse |
| deux_tours_fixes | Reformulation indépendante du verdict, deuxième recherche, réponse sur contexte cumulé |
| deux_tours_sans_answer1 | Même réponse finale que la boucle fixe, sans appel de réponse intermédiaire |
| arret_strict | Juge historique, arrêt seulement si SOUTENUE |
| arret_partiel | Même verdict historique ; arrêt si SOUTENUE ou PARTIELLE |
| arret_compact | Mêmes définitions, sortie d'une lettre S/P/N, sans justification, tous les passages |
| arret_compact_top1 | Même juge compact, premier passage uniquement ; réduction du contexte, mais information perdue possible |
| arret_aleatoire | Arrêt sans juge, probabilité fixée par --random-rate (0,10 par défaut), tirage reproductible --random-seed |

La probabilité aléatoire doit être choisie sur validation (par exemple pour approcher le taux d'arrêt du juge strict), puis gelée. Le taux réalisé et les tokens ne sont pas garantis identiques : ne pas parler de coût égal sans le constater.

Une sortie de réponse invalide compte comme fausse ; une sortie du juge invalide déclenche la relance. La vérification est sautée si la première réponse est invalide. Les deux tours sont calculés pour obtenir le contrefactuel commun. Aucun second verdict n'est utilisé : le plafond est déjà atteint. Si la reformulation est vide, pas de deuxième recherche effective ; la seconde réponse et ses coûts restent comptés.

## Sorties et analyse

Le dossier de sortie distinct contient configuration.json, execution.json, cache_llm.jsonl, traces.jsonl (identifiants des passages et sorties brutes des appels), comparaison.csv, comparaison.json, comparaison.md, verificateurs.csv et verificateurs.json. Les traces ne recopient pas intégralement les manuels ; les justifications peuvent toutefois contenir des citations et les sorties locales ne doivent pas être publiées sans contrôle des droits.

```bash
python extension.py --out resultats/extension_dev --analyse-seule
```

Le rejeu du cache est possible avec la configuration identique et --rejeu, mais ce n'est pas une nouvelle exécution indépendante. Le script refuse les dossiers d'un autre pilote ou d'une autre configuration. Le commit Git est enregistré quand disponible. Les révisions Hugging Face des modèles et données ne sont pas épinglées par cette extension ; les fixer avant le test final.

Les coûts sont reconstruits pour chaque politique à partir des tokens réels (entrée + sortie) des appels nécessaires. La mutualisation du calcul n'est pas une économie attribuée à la méthode. Les durées LLM par appel sont tracées, pas le temps mural complet. L'analyse fournit exactitude, corrections/détériorations, taux d'arrêt, erreurs de format de réponse, coût, et intervalles appariés bootstrap (10 000 tirages). Le CSV compare aussi chaque méthode à la boucle fixe locale, au LLM seul et au RAG de la première configuration. Le LLM seul est présenté une fois. Le tableau des vérificateurs rapporte les coûts, les verdicts et leur relation à l'exactitude ; celle-ci ne mesure pas directement le soutien documentaire.

## Protocole scientifique

1. Reproduire le contrôle BM25 k=3 et ajouter le LLM seul.
2. Sur train/dev, comparer les configurations de retrieval à méthode identique ; examiner manuellement la qualité des passages.
3. À retrieval identique, comparer juge historique, juge compact et contexte top1, puis les règles stricte, partielle et aléatoire.
4. Choisir et geler les configurations, le taux aléatoire, les versions et les métriques avant le test indépendant. L'option --autoriser-test est volontairement nécessaire pour lancer le split test ; elle n'atteste pas du gel.
5. Les 50 questions déjà explorées ne constituent pas une validation finale. Les nombreux IC sont descriptifs, non corrigés pour comparaisons multiples. Un gain observé sur dev n'est pas une confirmation de H1.

Cette extension ne met pas en place de plafond global de tokens, d'annotation humaine du soutien documentaire, ni de mesure complète du coût de retrieval. Elle reste une expérimentation à deux tours, et non un agent clinique validé.
