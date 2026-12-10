Questions : 50 (MedQA dev, graine 13) · modèle : Qwen/Qwen2.5-3B-Instruct · k = 3 · 2 recherches au plus

## Tableau principal

| Méthode | Exactitude | Tokens (total) | Tokens / question | Appels LLM / question | Recherches / question | Corrigées | Détériorées | Net |
|---|---|---|---|---|---|---|---|---|
| RAG direct | 26/50 (52 %) | 48 135 | 963 | 1.00 | 1.00 | réf. | réf. | réf. |
| Boucle à 2 tours fixes | 24/50 (48 %) | 141 013 | 2 820 | 3.00 | 2.00 | 2 | 4 | -2 |
| Boucle avec arrêt sur preuve | 24/50 (48 %) | 189 118 | 3 782 | 3.80 | 1.90 | 2 | 4 | -2 |

Corrigées : fausses avec le RAG direct, justes avec la méthode. Détériorées : justes avec le RAG direct, fausses avec la méthode. Tokens : entrée + sortie de tous les appels au modèle (réponse, vérification, reformulation).

Réponses au format invalide (comptées fausses) : RAG direct 0, Boucle à 2 tours fixes 0, Boucle avec arrêt sur preuve 0

## Différences appariées d'exactitude (bootstrap, 10 000 tirages)

| Comparaison | Différence | IC à 95 % |
|---|---|---|
| 2 tours fixes − RAG direct | -4 points | [-14 ; +6] |
| Arrêt sur preuve − RAG direct | -4 points | [-14 ; +6] |
| Arrêt sur preuve − 2 tours fixes | +0 points | [+0 ; +0] |

## Coût moyen par appel (tokens entrée + sortie)

| Appel | Tokens entrée | Tokens sortie |
|---|---|---|
| answer1 | 961 | 2 |
| verify1 | 1098 | 44 |
| reformulate | 323 | 11 |
| answer2 | 1521 | 2 |
| verify2 (analyse seule, hors coût) | 1659 | 54 |

Variante de la boucle fixe sans réponse intermédiaire au tour 1 : 92 878 tokens (1 858 par question).

## Vérificateur au tour 1 (décision d'arrêt), croisé avec le corrigé après coup

| Verdict au tour 1 | Réponse du tour 1 | Questions | Réponse du tour 2 juste | Effet de la décision |
|---|---|---|---|---|
| SOUTENUE → arrêt | juste | 4 | 4/4 | arrêt sur une réponse juste |
| SOUTENUE → arrêt | fausse | 1 | 0/1 | arrêt prématuré : réponse fausse validée |
| PARTIELLE ou NON SOUTENUE → relance | juste | 22 | 18/22 | bonne réponse rejetée |
| PARTIELLE ou NON SOUTENUE → relance | fausse | 23 | 2/23 | relance sur une réponse fausse |

Détail des verdicts au tour 1 : SOUTENUE 5, PARTIELLE 0, NON SOUTENUE 45, format invalide 0.

## Vérificateur au tour 2 (hors décision, analyse seule)

| Verdict au tour 2 | Réponse du tour 2 juste | Réponse du tour 2 fausse |
|---|---|---|
| SOUTENUE | 15 | 8 |
| PARTIELLE | 0 | 0 |
| NON SOUTENUE | 9 | 18 |
| format invalide | 0 | 0 |

## Cas candidats pour les exemples (numéro de ligne dans traces.jsonl, à partir de 1)

- Arrêt sur réponse juste : 1, 14, 33, 39
- dont le tour 2 aurait détérioré la réponse : aucun
- Relance qui corrige une erreur : 9, 38
- Vérificateur en défaut, arrêt sur réponse fausse : 48
- dont le tour 2 aurait corrigé : aucun
- Vérificateur en défaut, bonne réponse rejetée puis détériorée : 5, 6, 41, 43
- Bonne réponse rejetée, conservée au tour 2 : 2, 3, 8, 10, 11, 15, 17, 18, 21, 23, 24, 25, 27, 28, 31, 40, 46, 49

