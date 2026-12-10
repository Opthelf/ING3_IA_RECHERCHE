Questions : 50 (MedQA dev, graine 13) · modèle : Qwen/Qwen3.5-9B · k = 3 · 2 recherches au plus

## Tableau principal

| Méthode | Exactitude | Tokens (total) | Tokens / question | Appels LLM / question | Recherches / question | Corrigées | Détériorées | Net |
|---|---|---|---|---|---|---|---|---|
| RAG direct | 38/50 (76 %) | 48 426 | 969 | 1.00 | 1.00 | réf. | réf. | réf. |
| Boucle à 2 tours fixes | 39/50 (78 %) | 144 065 | 2 881 | 3.00 | 2.00 | 5 | 4 | +1 |
| Boucle avec arrêt sur preuve | 39/50 (78 %) | 195 156 | 3 903 | 3.84 | 1.92 | 5 | 4 | +1 |

Corrigées : fausses avec le RAG direct, justes avec la méthode. Détériorées : justes avec le RAG direct, fausses avec la méthode. Tokens : entrée + sortie de tous les appels au modèle (réponse, vérification, reformulation).

Réponses au format invalide (comptées fausses) : RAG direct 0, Boucle à 2 tours fixes 0, Boucle avec arrêt sur preuve 0

## Différences appariées d'exactitude (bootstrap, 10 000 tirages)

| Comparaison | Différence | IC à 95 % |
|---|---|---|
| 2 tours fixes − RAG direct | +2 points | [-10 ; +14] |
| Arrêt sur preuve − RAG direct | +2 points | [-10 ; +14] |
| Arrêt sur preuve − 2 tours fixes | +0 points | [+0 ; +0] |

## Coût moyen par appel (tokens entrée + sortie)

| Appel | Tokens entrée | Tokens sortie |
|---|---|---|
| answer1 | 965 | 4 |
| verify1 | 1108 | 57 |
| reformulate | 330 | 20 |
| answer2 | 1559 | 4 |
| verify2 (analyse seule, hors coût) | 1702 | 61 |

Variante de la boucle fixe sans réponse intermédiaire au tour 1 : 95 639 tokens (1 913 par question).

## Vérificateur au tour 1 (décision d'arrêt), croisé avec le corrigé après coup

| Verdict au tour 1 | Réponse du tour 1 | Questions | Réponse du tour 2 juste | Effet de la décision |
|---|---|---|---|---|
| SOUTENUE → arrêt | juste | 4 | 4/4 | arrêt sur une réponse juste |
| SOUTENUE → arrêt | fausse | 0 | 0/0 | arrêt prématuré : réponse fausse validée |
| PARTIELLE ou NON SOUTENUE → relance | juste | 34 | 30/34 | bonne réponse rejetée |
| PARTIELLE ou NON SOUTENUE → relance | fausse | 12 | 5/12 | relance sur une réponse fausse |

Détail des verdicts au tour 1 : SOUTENUE 4, PARTIELLE 1, NON SOUTENUE 45, format invalide 0.

## Vérificateur au tour 2 (hors décision, analyse seule)

| Verdict au tour 2 | Réponse du tour 2 juste | Réponse du tour 2 fausse |
|---|---|---|
| SOUTENUE | 25 | 7 |
| PARTIELLE | 5 | 0 |
| NON SOUTENUE | 9 | 4 |
| format invalide | 0 | 0 |

## Cas candidats pour les exemples (numéro de ligne dans traces.jsonl, à partir de 1)

- Arrêt sur réponse juste : 14, 17, 39, 48
- dont le tour 2 aurait détérioré la réponse : aucun
- Relance qui corrige une erreur : 7, 19, 22, 30, 34
- Vérificateur en défaut, arrêt sur réponse fausse : aucun
- dont le tour 2 aurait corrigé : aucun
- Vérificateur en défaut, bonne réponse rejetée puis détériorée : 13, 21, 37, 47
- Bonne réponse rejetée, conservée au tour 2 : 1, 3, 4, 5, 6, 8, 9, 10, 11, 12, 15, 18, 23, 24, 25, 26, 27, 28, 31, 33, 35, 38, 40, 41, 42, 43, 45, 46, 49, 50

