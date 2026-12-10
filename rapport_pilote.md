# Positionnement révisé et pilote MedQA

Projet AGENTIC, Groupe B. Réponse aux deux demandes : préciser ce que nous évaluons par rapport à HALT, puis comparer trois méthodes sur un pilote MedQA.

## 1. Positionnement révisé par rapport à HALT

### 1.1 Ce que HALT a déjà testé

Relecture de l'article (Roh & Han, Findings of EMNLP 2026) : la remarque est exacte, HALT compare son vérificateur entraîné à un juge sans entraînement. Les renvois ci-dessous permettent de le vérifier dans le texte.

| Point | Ce que dit l'article | Où |
|---|---|---|
| Juge sans entraînement | Le même modèle 3B figé (Qwen2.5-3B-Instruct) sert de juge de suffisance « zero-shot » : arrêt au premier tour où P(Yes) > 0,95. Il économise 13 %, 28 % et 10 % des tours sur 2Wiki, HotpotQA et MuSiQue. Sur HotpotQA il se déclenche sur 43 % des questions, mais trop tôt : HALT lui est supérieur en F1 (+1,9 point, IC [+0,6 ; +3,2]) et non inférieur en EM sur les trois jeux. | § 5.4 et tableau 4, ligne « V-LLM-judge (zero-shot) » |
| Vérificateur de HALT | Entraîné (adaptateur LoRA sur Qwen2.5-3B, étiquettes tirées de HotpotQA). Il vérifie chaque étape du raisonnement, pas la suffisance globale. | § 3.3 |
| Réponses perdues et gagnées | Les paires discordantes « Full-only » et « HALT-only » sont rapportées pour chaque jeu de données. | Annexe B, tableau 10 |
| Décision de relancer | Sur l'agent 7B, poursuivre la recherche quand la couverture manque fait gagner 2,7 à 8,2 points d'EM. Ce test utilise le vérificateur entraîné. | § 5.3, tableau 3 |
| Coût | Surcoût net de 4 993 à 8 503 tokens par question. Le gain est exprimé en tours et en temps. | § 5.7 |
| Cadre | Questions ouvertes multi-sauts sur Wikipédia, budget de 8 tours, exact match. Ni QCM ni données médicales. | § 4 |
| Limite déclarée | « broader evaluation is needed across languages, domains, agent formats » | Limitations |

### 1.2 Ce qui est à corriger dans notre dossier

| Endroit du dossier | Ce qui est écrit | Correction |
|---|---|---|
| Taxonomie, figure 1 et texte au-dessus | « La branche de l'arrêt ne contient que des juges entraînés, et c'est dans la case vide à côté que se place notre étude. » | La case « règle sans entraînement » n'est pas vide : le juge zero-shot de HALT [6] s'y trouve. Notre étude s'y place à côté de lui. |
| Tableau comparatif, ligne HALT | Appris ou programmé : « Appris (vérificateur LoRA) » | « Appris (vérificateur LoRA), comparé à un juge zero-shot ». |
| Tableau de positionnement, ligne Arrêt | « Juges entraînés, questions générales multi-sauts, réponses détériorées jamais comptées. » | Deux erreurs : HALT teste un juge sans entraînement, et il compte les paires discordantes (annexe B). Reste vrai : questions générales multi-sauts. |
| Paragraphe final du positionnement | « tous utilisent un juge entraîné [...] aucun ne compte à part les réponses corrigées et les réponses détériorées » | À remplacer par le texte de la section 1.3. |
| Section 4, portée de la contribution | L'absence d'entraînement est présentée comme ce qui distingue notre règle. | Ce n'est plus le point distinctif. Voir section 1.3. |

### 1.3 Ce que nous évaluons

Notre base est le juge zero-shot de HALT : un modèle figé, sans entraînement, qui décide d'arrêter la recherche. HALT montre qu'il s'arrête trop tôt sur des questions ouvertes multi-sauts. Nous ne testons donc pas l'idée générale d'un juge d'arrêt sans entraînement. Nous évaluons ce que devient ce constat quand trois éléments changent, et nous y ajoutons un contrôle que l'article ne rapporte pas pour ce juge.

| | HALT, juge zero-shot (§ 5.4) | Notre étude |
|---|---|---|
| Tâche | Questions ouvertes multi-sauts (HotpotQA, 2Wiki, MuSiQue) | QCM médicaux à 4 options (MedQA) |
| Corpus | Paragraphes Wikipédia fournis avec chaque question, BM25, 3 phrases par recherche | 18 manuels médicaux, 125 847 passages, BM25, 3 passages par recherche |
| Question posée au juge | Les preuves suffisent-elles ? Oui ou non, seuil à 0,95 | L'option choisie est-elle soutenue par les passages ? Soutenue, partielle ou non soutenue |
| Sens de la décision | Couper un agent qui cherche jusqu'à 8 tours | Relancer ou non après une seule recherche, 2 tours au plus |
| Références | Agent au budget complet, HALT entraîné | RAG direct, boucle à 2 tours fixes |
| Mesures | EM, F1, tours économisés | Exactitude, tokens de tous les appels, réponses corrigées et détériorées par rapport au RAG direct |
| Contrôle du verdict | Non rapporté pour ce juge | Lecture des passages : soutiennent-ils réellement l'option, même quand elle est juste ? |

**Question révisée.** Sur des QCM médicaux, quand un juge sans entraînement arrête la recherche parce qu'il estime l'option choisie soutenue par les passages, cet arrêt est-il fondé ? Nous le mesurons de trois façons : l'exactitude et le coût en tokens face au RAG direct et à la boucle à deux tours fixes, le nombre de réponses corrigées et détériorées, et la part des arrêts où les passages soutiennent réellement l'option.

**Pourquoi le QCM change la question.** Dans un QCM, le modèle peut choisir la bonne option grâce à ce qu'il sait déjà, sans que les passages l'établissent. Un arrêt sur une réponse juste n'est donc pas forcément un arrêt justifié. L'exactitude seule ne permet pas de le voir, d'où la lecture des passages. MedQA ne fournit pas de passages de référence, contrairement aux jeux multi-sauts de HALT : ce contrôle doit être fait à la main.

**Démarche.** Nous allons plus loin dans une piste que les auteurs ouvrent eux-mêmes (l'évaluation dans d'autres domaines), et nous répondons à une limite : dans l'article, le juge zero-shot n'est décrit que par des tours économisés et une comparaison d'EM avec HALT.

**Hypothèse révisée.** HALT laisse prévoir des arrêts prématurés. Nous attendons donc que la boucle avec arrêt coûte moins que la boucle à deux tours fixes, mais qu'elle perde une partie des corrections quand le juge valide une réponse fausse. L'hypothèse d'un gain net sur le RAG direct est contredite si les arrêts prématurés et les détériorations annulent les corrections.

## 2. Pilote : protocole

| Élément | Choix du pilote |
|---|---|
| Questions | 50 questions MedQA (examens américains, 4 options), tirées au hasard dans le jeu de développement (1 272 questions), graine 13. Le jeu de test n'est pas touché. |
| Modèle | Qwen2.5-3B-Instruct, version quantifiée sur 4 bits, exécutée en local, décodage glouton. Le même modèle répond, vérifie et reformule. C'est le modèle de base du juge zero-shot de HALT. |
| Corpus | Les 18 manuels médicaux de MedQA, dans le découpage de MedRAG : 125 847 passages de moins de 1 000 caractères. |
| Moteur de recherche | BM25, 3 passages par recherche. |
| Nombre de tours | 2 recherches au plus. |
| RAG direct | `search(question, 3)`, puis `answer`. |
| Boucle à 2 tours fixes | Tour 1 identique au RAG direct, puis `reformulate`, `search` et `answer` sur les passages des deux tours. |
| Boucle avec arrêt | Tour 1 identique au RAG direct, puis `verify`. Verdict SOUTENUE : arrêt. Verdict PARTIELLE ou NON SOUTENUE : même tour 2 que la boucle fixe. |
| Mise au point | Prompts réglés sur 8 questions du jeu d'entraînement, puis gelés. Les 50 questions ont été exécutées une seule fois. |
| Coût | Tokens d'entrée et de sortie de tous les appels au modèle de chaque méthode, comptés par le tokenizer du modèle. |

Trois choix de construction sont à connaître pour lire les résultats.

1. Le tour 1 est calculé une seule fois et sert aux trois méthodes. Le tour 2 est calculé une seule fois et sert aux deux boucles. Les écarts entre méthodes ne viennent donc d'aucun aléa d'exécution.
2. La reformulation ne voit pas le verdict du vérificateur. La seule différence entre les deux boucles est la décision d'arrêt. C'est un écart par rapport au dossier, où `reformulate` reçoit les verdicts précédents.
3. Le vérificateur reçoit la question, les quatre options, l'option choisie et les passages. Il ne voit jamais le corrigé. Un second `verify` a été exécuté après le tour 2 pour l'analyse ; il ne change aucune décision et n'est pas compté dans le coût.

## 3. Résultats

| Méthode | Exactitude | Tokens consommés | Tokens par question | Recherches par question | Réponses corrigées | Réponses détériorées |
|---|---|---|---|---|---|---|
| RAG direct | 24/50 (48 %) | 48 135 | 963 | 1,00 | référence | référence |
| Boucle à 2 tours fixes | 25/50 (50 %) | 143 103 | 2 862 | 2,00 | 4 | 3 |
| Boucle avec arrêt sur réponse soutenue | 26/50 (52 %) | 170 440 | 3 409 | 1,68 | 4 | 2 |

Une réponse est corrigée quand elle est fausse avec le RAG direct et juste avec la méthode. Elle est détériorée dans le cas inverse. Aucune réponse n'a eu un format invalide.

**Exactitude.** Les trois méthodes sont séparées par une ou deux questions. Avec 50 questions, aucun écart ne se distingue du hasard.

| Comparaison sur les mêmes questions | Différence | Intervalle à 95 % (bootstrap) |
|---|---|---|
| 2 tours fixes − RAG direct | +2 points | [−8 ; +12] |
| Arrêt − RAG direct | +4 points | [−6 ; +14] |
| Arrêt − 2 tours fixes | +2 points | [0 ; +6] |

Les deux boucles ne diffèrent que sur une question (trace 33) : l'arrêt y a conservé une bonne réponse que le tour 2 aurait changée.

**Tokens.** La boucle avec arrêt est la méthode la plus chère : 3,5 fois le RAG direct et 19 % de plus que la boucle à deux tours fixes. La vérification coûte en moyenne 1 148 tokens et elle est payée sur toutes les questions. Un arrêt économise 1 899 tokens (la reformulation et la seconde réponse), mais il ne se produit que sur 16 questions sur 50. Pour que l'arrêt rembourse la vérification, il faudrait qu'il se produise sur plus de 60 % des questions. HALT fait le même constat sur ses données (§ 5.7).

Si la boucle fixe ne produisait pas de réponse intermédiaire au tour 1, elle coûterait 1 899 tokens par question.

## 4. Ce que vaut le verdict du vérificateur

### 4.1 Verdict au tour 1 et exactitude

| Verdict au tour 1 | Réponse du tour 1 | Questions | Réponse juste après le tour 2 |
|---|---|---|---|
| SOUTENUE, arrêt | juste | 11 | 10 sur 11 |
| SOUTENUE, arrêt | fausse | 5 | 0 sur 5 |
| PARTIELLE ou NON SOUTENUE, relance | juste | 13 | 11 sur 13 |
| PARTIELLE ou NON SOUTENUE, relance | fausse | 21 | 4 sur 21 |

Le vérificateur arrête la recherche sur 16 questions. La réponse est juste dans 11 de ces arrêts (69 %), contre 13 sur 34 quand il relance (38 %). Cinq arrêts portent sur une réponse fausse, comme HALT le laisse prévoir. Dans ce pilote ils ne font perdre aucune correction, car le tour 2 ne corrige aucune de ces cinq réponses.

Après le tour 2, avec six passages au lieu de trois, le vérificateur juge la réponse soutenue sur 35 questions sur 50 : 18 justes et 17 fausses. À ce stade son verdict ne distingue plus les bonnes réponses des mauvaises.

### 4.2 Les passages soutiennent-ils réellement l'option ?

Les passages des 16 arrêts ont été relus un par un. Le tableau donne cette première lecture, faite avec l'assistant IA qui a exécuté le pilote et appuyée par une recherche du terme clé de l'option dans les passages. Elle reste à confirmer par le groupe.

| Trace | Sujet | Option validée | Réponse | Les passages soutiennent-ils l'option ? |
|---|---|---|---|---|
| 1 | Clairance rénale | Para-aminohippurate | juste | Oui. Un passage définit la clairance, un autre indique « RPF is best estimated with PAH clearance ». La justification du vérificateur est pourtant fausse : elle prête au PAH la propriété de l'inuline. |
| 14 | Rectocolite hémorragique | Crypt abscess | juste | Oui. Tableau de Pathoma : début rectal, atteinte continue, « crypt abscesses », pseudopolypes. |
| 39 | Myélome multiple | AL amyloid | juste | Oui. Voir l'exemple 1. |
| 2 | Dépression avec insomnie | Trazodone | juste | Non. Trois vignettes de cas, aucune ne nomme la trazodone. Le vérificateur affirme qu'elle y est prescrite. |
| 6 | Hypercalcémie | Serum parathyroid hormone | juste | Non. Passages hors sujet. Le vérificateur écrit lui-même « not directly supported by the passage ». |
| 8 | Fièvre et hypotension | Assessment of airway, breathing, circulation | juste | Non. Passages hors sujet. Le vérificateur cite l'énoncé comme s'il s'agissait d'un passage. |
| 11 | Embolie pulmonaire, fausse couche | Lupus anticoagulant | juste | Non. Le terme n'apparaît dans aucun passage, le vérificateur affirme le contraire. |
| 18 | Saignement au troisième trimestre | Placenta previa | juste | Non. Passages hors sujet. |
| 33 | Infection urinaire pendant la grossesse | Nitrofurantoin puis prophylaxie | juste | Non. Aucun passage ne nomme la nitrofurantoïne. |
| 44 | Électrophorèse de l'hémoglobine | HbS and HbC | juste | Non. La question renvoie à une image absente. Le vérificateur invente un résultat. |
| 46 | Tuberculose | Caseous necrosis | juste | Non. Le terme n'apparaît dans aucun passage, le vérificateur affirme le contraire. |
| 4 | Antagoniste du récepteur du glucagon | Guanylate cyclase | fausse | Non. Le terme n'apparaît dans aucun passage. |
| 16 | Confusion, vision floue, acidose | Removal via dialysis | fausse | Non. Passages hors sujet. |
| 17 | Souffle cardiaque de l'enfant | Benign heart murmur | fausse | Non. Un passage décrit le souffle bénin isolé, mais un autre mentionne le dédoublement fixe de B2 de la communication interauriculaire, qui est le corrigé. |
| 29 | Vaccin antitétanique | Anti-tetanus antibodies | fausse | Non. Passages hors sujet. Le vérificateur écrit que les passages « do not directly address » la question. |
| 48 | Amiodarone et warfarine | Amiodarone induces CYP3A4 | fausse | Non. Le passage dit le contraire. Voir l'exemple 3. |

| Type d'arrêt | Nombre sur 16 |
|---|---|
| Réponse juste et soutenue par les passages | 3 |
| Réponse juste mais non soutenue par les passages | 8 |
| Réponse fausse | 5 |

L'exactitude seule aurait classé 11 arrêts sur 16 comme bons. La lecture des passages n'en retient que 3. Dans les 8 autres, le modèle connaît la réponse sans les passages et le vérificateur valide une option que les passages n'établissent pas.

**Cause probable.** La première recherche utilise l'énoncé complet comme requête. BM25 ramène alors d'autres cas cliniques qui ressemblent à l'énoncé par leur vocabulaire : 119 des 150 passages du tour 1 sont des vignettes de patients, dont 78 tirées du manuel de pharmacologie. Pour 34 questions sur 50, les trois passages du tour 1 sont des vignettes. La seconde recherche utilise une requête de mots-clés et n'en ramène que 2 sur 150.

## 5. Trois exemples

### Exemple 1. Un arrêt justifié (trace 39)

| | |
|---|---|
| Question | Homme de 72 ans, myélome multiple, protéinurie. Quel dépôt la biopsie rénale montrera-t-elle ? |
| Options | A. Aβ amyloid · B. Calcitonin · **C. AL amyloid** (corrigé) · D. Mutated transthyretin |
| Passages du tour 1 | First Aid : « Multiple myeloma [...] Complications: infection risk, 1° amyloidosis (AL). » Pathoma : « Primary AL amyloidosis - Free light chains circulate in serum and deposit in tissues. » Le troisième passage (hématurie) est hors sujet. |
| Réponse | C, juste. |
| Verdict | SOUTENUE. « The passage states that in multiple myeloma, patients with AL amyloidosis have free light chains circulating in the serum that deposit in tissues, including the kidney [...]. » |
| Les passages soutiennent-ils l'option ? | Oui. Deux passages relient le myélome à l'amylose AL. Réserve : aucun ne dit explicitement que le dépôt vu à la biopsie rénale est amyloïde. Le lecteur doit faire ce dernier pas. |
| Coût | RAG direct 921 tokens · arrêt 2 052 · 2 tours fixes 2 509, pour la même réponse. |

### Exemple 2. Une relance qui corrige une erreur (trace 9)

| | |
|---|---|
| Question | Homme de 29 ans traité depuis trois mois pour une tuberculose pulmonaire. Engourdissement des jambes, fissures aux coins de la bouche, anémie microcytaire. Quelle administration aurait prévenu ces symptômes ? |
| Options | A. Iron · B. Vitamin E · C. Folic acid · **D. Pyridoxine** (corrigé) |
| Passages du tour 1 | Un passage d'anatomie sur le mal de dos et deux vignettes de patients âgés. Hors sujet. |
| Réponse du tour 1 | A, fausse. |
| Verdict | NON SOUTENUE. « The passages do not mention any information related to the patient's symptoms or the treatment options provided in the question. » |
| Requête du tour 2 | « Pulmonary TB and vitamin E mechanism » |
| Passage du tour 2 | Harrison : « To prevent isoniazid-related neuropathy, pyridoxine (10–25 mg/d) should be added to the regimen given to persons at high risk of vitamin B6 deficiency. » |
| Réponse du tour 2 | D, juste. |
| Les passages soutiennent-ils l'option ? | Oui. Le passage nomme la pyridoxine comme prévention de la neuropathie liée à l'isoniazide. Deux réserves : le passage ne dit pas que ce patient reçoit de l'isoniazide, et la requête reformulée citait la vitamine E, une mauvaise option. C'est « Pulmonary TB » qui a ramené le bon passage. |
| Coût | RAG direct 770 tokens · arrêt 3 322 · 2 tours fixes 2 389. La correction coûte 4,3 fois le RAG direct. |

### Exemple 3. Le vérificateur se trompe (trace 48)

| | |
|---|---|
| Question | Homme de 66 ans sous warfarine, traité par amiodarone. Quel mécanisme explique l'effet de l'amiodarone sur sa coagulation ? |
| Options | A. Amiodarone induces CYP3A4 leading to a decreased effectiveness of warfarin · **B. Amiodarone inhibits CYP2C9 leading to an increased risk of bleeding** (corrigé) · C. Hépatotoxicité de l'amiodarone (abrégé) · D. Iode inorganique de l'amiodarone (abrégé) |
| Passage du tour 1 | Katzung : « Amiodarone inhibits several cytochrome P450 enzymes and may result in high levels of many drugs, including statins, digoxin, and warfarin. The dose of warfarin should be reduced by one third to one half [...]. » Les deux autres passages sont hors sujet. |
| Réponse | A, fausse. |
| Verdict | SOUTENUE. Le vérificateur cite la phrase ci-dessus et conclut : « This directly supports the proposed answer that "Amiodarone induces CYP3A4 leading to a decreased effectiveness of warfarin." » |
| Les passages soutiennent-ils l'option ? | Non. Le passage dit le contraire de A : l'amiodarone inhibe, et le taux de warfarine monte. Il va dans le sens de B, sans nommer le CYP2C9. Le vérificateur a trouvé le bon passage et la bonne phrase, mais il n'a pas comparé ce qu'elle dit à ce que dit l'option. |
| Effet | Arrêt sur une réponse fausse, pour 1 862 tokens. La boucle à deux tours fixes répond aussi A : l'arrêt n'a pas fait perdre de correction. |

Le vérificateur se trompe aussi quand la réponse est juste. Sur la trace 46, il écrit « The passage states that Mycobacterium tuberculosis causes caseous necrosis in the lungs [...] », alors qu'aucun des trois passages ne contient ce terme. La réponse est juste, l'arrêt ne l'est pas.

## 6. Ce que le pilote permet de dire, et ses limites

1. Sur 50 questions, les trois méthodes ne se distinguent pas en exactitude.
2. L'arrêt ne réduit pas le coût en tokens. La vérification coûte plus qu'elle n'économise tant que le vérificateur arrête sur moins de 60 % des questions.
3. Le verdict « soutenue » est lié à l'exactitude, mais il ne dit pas que les passages soutiennent l'option : 3 arrêts sur 16 seulement sont justifiés par les passages. C'est le point que l'exactitude ne montre pas et que notre étude doit mesurer.
4. La première recherche ramène surtout des cas cliniques hors sujet. Tant que ce n'est pas corrigé, un vérificateur fidèle aux passages relancerait presque toujours, et la règle d'arrêt se confondrait avec la boucle fixe.

Limites :

- 50 questions, un seul modèle de 3 milliards de paramètres quantifié sur 4 bits, une seule exécution. Le contrôle ci-dessous montre que la version des poids compte.
- La lecture des passages est une première lecture faite avec un assistant IA, sans compétence médicale certifiée. Elle doit être refaite par deux membres du groupe, avec un avis médical pour les cas douteux (traces 1 et 39 en particulier).
- Un seul prompt de vérification a été testé. Le vérificateur de HALT lit une probabilité avec un seuil ; le nôtre rend un verdict en texte.
- Au moins cinq questions renvoient à une image ou à une figure absente (traces 12, 14, 35, 44 et 50). Il faudra écarter ces questions du jeu final.
- Le modèle a pu voir les questions MedQA pendant son entraînement.

Contrôle avec les poids non quantifiés. Pour que le pilote tourne aussi sous Windows et Linux, il a été réexécuté sur les mêmes 50 questions avec le même modèle en demi-précision (16 bits, PyTorch, GPU T4 de Google Colab). Les prompts et les passages du tour 1 sont identiques ; seuls les poids changent.

| | 4 bits (sections 3 à 5) | 16 bits |
|---|---|---|
| RAG direct | 24/50 | 26/50 |
| Boucle à 2 tours fixes | 25/50 (4 corrigées, 3 détériorées) | 24/50 (2 corrigées, 4 détériorées) |
| Boucle avec arrêt | 26/50 (4 corrigées, 2 détériorées) | 24/50 (2 corrigées, 4 détériorées) |
| Arrêts au tour 1 | 16, dont 11 sur une réponse juste | 5, dont 4 sur une réponse juste |
| Tokens par question, boucle avec arrêt | 3 409 | 3 782 |

Le sens de l'écart entre les méthodes s'inverse d'une version à l'autre, ce qui confirme le point 1 : à 50 questions, aucun écart d'exactitude n'est établi. Le vérificateur change nettement de comportement : il arrête trois fois moins souvent. La réponse du tour 1 est la même pour 42 questions sur 50, et le verdict pour 38. Dans la version 16 bits, deux reformulations (traces 15 et 21) relient les mots par des tirets bas que BM25 ne découpe pas : la seconde recherche ne ramène alors aucun passage. La lecture des passages de la section 4.2 n'a pas été refaite pour cette version. Le détail est dans `pilote/resultats/pilote_transformers/tableau.md`.

Décisions à prendre avant l'expérience complète :

| Décision | Ce que montre le pilote |
|---|---|
| Requête de la première recherche | L'énoncé complet ramène 119 vignettes de patients sur 150 passages. Tester une requête de mots-clés dès le tour 1, ou un moteur dense comme MedCPT. |
| Entrée de la reformulation | Elle ne voit pas le verdict dans le pilote. Si elle doit le voir, la boucle fixe doit aussi appeler `verify`, sinon l'effet de l'arrêt et celui de la reformulation se confondent. |
| Mesure principale | Ajouter à l'exactitude la part des arrêts réellement soutenus par les passages, sur un échantillon relu à la main. |
| Modèle | Garder Qwen2.5-3B pour rester comparable à HALT, ou séparer le modèle qui répond du modèle qui vérifie. Fixer aussi la version des poids : le vérificateur arrête 16 fois en 4 bits et 5 fois en 16 bits. |

## 7. Fichiers

| Fichier | Contenu |
|---|---|
| `pilote/pilote.py` | Les trois méthodes, les prompts, la recherche BM25 et la trace de chaque appel. |
| `pilote/analyse.py` | Tableaux de ce rapport à partir des traces. |
| `pilote/voir.py` | Affiche une trace complète pour la relecture des passages : `python voir.py resultats/pilote 39 9 48`. |
| `pilote/traces.py` | Retire le texte des passages des traces publiées et le relit dans le corpus à la demande. |
| `pilote/resultats/pilote/traces.jsonl` | Une ligne par question : identifiants des passages, réponses, verdicts, tokens de chaque appel. Le numéro de trace est le numéro de ligne. Le texte des passages n'est pas publié ; `voir.py` le relit dans le corpus. |
| `pilote/resultats/pilote/tableau.md` | Sortie brute de l'analyse. |
| `pilote/resultats/pilote_transformers/` | Les mêmes 50 questions avec les poids non quantifiés (contrôle de la section 6). |
| `pilote/resultats/reglage/` | Les 8 questions de mise au point des prompts. |
