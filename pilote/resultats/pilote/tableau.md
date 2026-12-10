Questions : 50 (MedQA dev, graine 13) · modèle : mlx-community/Qwen2.5-3B-Instruct-4bit · k = 3 · 2 recherches au plus

## Tableau principal

| Méthode | Exactitude | Tokens (total) | Tokens / question | Appels LLM / question | Recherches / question | Corrigées | Détériorées | Net |
|---|---|---|---|---|---|---|---|---|
| RAG direct | 24/50 (48 %) | 48 135 | 963 | 1.00 | 1.00 | réf. | réf. | réf. |
| Boucle à 2 tours fixes | 25/50 (50 %) | 143 103 | 2 862 | 3.00 | 2.00 | 4 | 3 | +1 |
| Boucle avec arrêt sur preuve | 26/50 (52 %) | 170 440 | 3 409 | 3.36 | 1.68 | 4 | 2 | +2 |

Corrigées : fausses avec le RAG direct, justes avec la méthode. Détériorées : justes avec le RAG direct, fausses avec la méthode. Tokens : entrée + sortie de tous les appels au modèle (réponse, vérification, reformulation).

Réponses au format invalide (comptées fausses) : RAG direct 0, Boucle à 2 tours fixes 0, Boucle avec arrêt sur preuve 0

## Différences appariées d'exactitude (bootstrap, 10 000 tirages)

| Comparaison | Différence | IC à 95 % |
|---|---|---|
| 2 tours fixes − RAG direct | +2 points | [-8 ; +12] |
| Arrêt sur preuve − RAG direct | +4 points | [-6 ; +14] |
| Arrêt sur preuve − 2 tours fixes | +2 points | [+0 ; +6] |

## Coût moyen par appel (tokens entrée + sortie)

| Appel | Tokens entrée | Tokens sortie |
|---|---|---|
| answer1 | 961 | 2 |
| verify1 | 1098 | 50 |
| reformulate | 323 | 12 |
| answer2 | 1562 | 2 |
| verify2 (analyse seule, hors coût) | 1700 | 62 |

Variante de la boucle fixe sans réponse intermédiaire au tour 1 : 94 968 tokens (1 899 par question).

## Vérificateur au tour 1 (décision d'arrêt), croisé avec le corrigé après coup

| Verdict au tour 1 | Réponse du tour 1 | Questions | Réponse du tour 2 juste | Effet de la décision |
|---|---|---|---|---|
| SOUTENUE → arrêt | juste | 11 | 10/11 | arrêt sur une réponse juste |
| SOUTENUE → arrêt | fausse | 5 | 0/5 | arrêt prématuré : réponse fausse validée |
| PARTIELLE ou NON SOUTENUE → relance | juste | 13 | 11/13 | bonne réponse rejetée |
| PARTIELLE ou NON SOUTENUE → relance | fausse | 21 | 4/21 | relance sur une réponse fausse |

Détail des verdicts au tour 1 : SOUTENUE 16, PARTIELLE 1, NON SOUTENUE 33, format invalide 0.

## Vérificateur au tour 2 (hors décision, analyse seule)

| Verdict au tour 2 | Réponse du tour 2 juste | Réponse du tour 2 fausse |
|---|---|---|
| SOUTENUE | 18 | 17 |
| PARTIELLE | 1 | 1 |
| NON SOUTENUE | 6 | 7 |
| format invalide | 0 | 0 |

## Cas candidats pour les exemples (numéro de ligne dans traces.jsonl, à partir de 1)

- Arrêt sur réponse juste : 1, 2, 6, 8, 11, 14, 18, 33, 39, 44, 46
- dont le tour 2 aurait détérioré la réponse : 33
- Relance qui corrige une erreur : 7, 9, 23, 32
- Vérificateur en défaut, arrêt sur réponse fausse : 4, 16, 17, 29, 48
- dont le tour 2 aurait corrigé : aucun
- Vérificateur en défaut, bonne réponse rejetée puis détériorée : 28, 30
- Bonne réponse rejetée, conservée au tour 2 : 3, 5, 10, 15, 21, 24, 25, 27, 31, 40, 49

