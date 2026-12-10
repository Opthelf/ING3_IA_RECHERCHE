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
| Modèle du juge | Qwen2.5-3B-Instruct figé | Qwen3.5-9B figé, sans son mode de réflexion ; le même modèle répond, vérifie et reformule |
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
| Modèle | Qwen3.5-9B (Qwen, février 2026), poids d'origine en bf16, exécuté avec PyTorch sur un GPU L4 de Google Colab. Son mode de réflexion est désactivé, le décodage est glouton. Le même modèle répond, vérifie et reformule. Ce n'est pas le modèle du juge zero-shot de HALT (Qwen2.5-3B) : l'exécution avec ce dernier sert de point de comparaison. |
| Corpus | Les 18 manuels médicaux de MedQA, dans le découpage de MedRAG : 125 847 passages de moins de 1 000 caractères. |
| Moteur de recherche | BM25, 3 passages par recherche. |
| Nombre de tours | 2 recherches au plus. |
| RAG direct | `search(question, 3)`, puis `answer`. |
| Boucle à 2 tours fixes | Tour 1 identique au RAG direct, puis `reformulate`, `search` et `answer` sur les passages des deux tours. |
| Boucle avec arrêt | Tour 1 identique au RAG direct, puis `verify`. Verdict SOUTENUE : arrêt. Verdict PARTIELLE ou NON SOUTENUE : même tour 2 que la boucle fixe. |
| Mise au point | Prompts réglés sur 8 questions du jeu d'entraînement avec Qwen2.5-3B, puis gelés. Repris sans changement pour Qwen3.5-9B, après un contrôle du format des sorties sur les mêmes 8 questions : aucune sortie invalide. Les 50 questions ont été exécutées une seule fois. |
| Coût | Tokens d'entrée et de sortie de tous les appels au modèle de chaque méthode, comptés par le tokenizer du modèle. |

Trois choix de construction sont à connaître pour lire les résultats.

1. Le tour 1 est calculé une seule fois et sert aux trois méthodes. Le tour 2 est calculé une seule fois et sert aux deux boucles. Les écarts entre méthodes ne viennent donc d'aucun aléa d'exécution.
2. La reformulation ne voit pas le verdict du vérificateur. La seule différence entre les deux boucles est la décision d'arrêt. C'est un écart par rapport au dossier, où `reformulate` reçoit les verdicts précédents.
3. Le vérificateur reçoit la question, les quatre options, l'option choisie et les passages. Il ne voit jamais le corrigé. Un second `verify` a été exécuté après le tour 2 pour l'analyse ; il ne change aucune décision et n'est pas compté dans le coût.

## 3. Résultats

| Méthode | Exactitude, Qwen3.5-9B | Exactitude, Qwen2.5-3B (ancien modèle) | Tokens consommés | Tokens par question | Recherches par question | Réponses corrigées | Réponses détériorées |
|---|---|---|---|---|---|---|---|
| RAG direct | 38/50 (76 %) | 26/50 (52 %) | 48 426 | 969 | 1,00 | référence | référence |
| Boucle à 2 tours fixes | 39/50 (78 %) | 24/50 (48 %) | 144 065 | 2 881 | 2,00 | 5 | 4 |
| Boucle avec arrêt sur réponse soutenue | 39/50 (78 %) | 24/50 (48 %) | 195 156 | 3 903 | 1,92 | 5 | 4 |

Toutes les colonnes sauf la troisième portent sur Qwen3.5-9B. La troisième donne l'exactitude de l'ancien modèle sur les mêmes 50 questions, avec les mêmes prompts et les mêmes passages au tour 1 (comparaison détaillée en section 6). Une réponse est corrigée quand elle est fausse avec le RAG direct et juste avec la méthode. Elle est détériorée dans le cas inverse. Aucune réponse n'a eu un format invalide.

**Exactitude.** Le modèle de 9 milliards de paramètres gagne 12 points sur l'ancien en RAG direct. Entre les méthodes, les deux boucles font une question de mieux que le RAG direct. Avec 50 questions, cet écart ne se distingue pas du hasard.

| Comparaison sur les mêmes questions | Différence | Intervalle à 95 % (bootstrap) |
|---|---|---|
| 2 tours fixes − RAG direct | +2 points | [−10 ; +14] |
| Arrêt − RAG direct | +2 points | [−10 ; +14] |
| Arrêt − 2 tours fixes | 0 point | [0 ; 0] |

Les deux boucles donnent la même réponse sur les 50 questions. L'arrêt ne s'est produit que sur 4 questions, et le tour 2 y donnait aussi la bonne réponse.

**Tokens.** La boucle avec arrêt est la méthode la plus chère : 4 fois le RAG direct et 35 % de plus que la boucle à deux tours fixes. La vérification coûte en moyenne 1 164 tokens et elle est payée sur toutes les questions. Un arrêt économise 1 913 tokens (la reformulation et la seconde réponse), mais il ne se produit que sur 4 questions sur 50. Pour que l'arrêt rembourse la vérification, il faudrait qu'il se produise sur plus de 61 % des questions. HALT fait le même constat sur ses données (§ 5.7).

Si la boucle fixe ne produisait pas de réponse intermédiaire au tour 1, elle coûterait 1 913 tokens par question.

## 4. Ce que vaut le verdict du vérificateur

### 4.1 Verdict au tour 1 et exactitude

| Verdict au tour 1 | Réponse du tour 1 | Questions | Réponse juste après le tour 2 |
|---|---|---|---|
| SOUTENUE, arrêt | juste | 4 | 4 sur 4 |
| SOUTENUE, arrêt | fausse | 0 | — |
| PARTIELLE ou NON SOUTENUE, relance | juste | 34 | 30 sur 34 |
| PARTIELLE ou NON SOUTENUE, relance | fausse | 12 | 5 sur 12 |

Le vérificateur n'arrête la recherche que sur 4 questions sur 50, toutes sur une réponse juste. Il n'y a aucun arrêt prématuré, contrairement à ce que HALT laisse prévoir. En contrepartie, il rejette 34 des 38 bonnes réponses du tour 1. Ce rejet est cohérent avec les passages : pour aucune de ces 34 questions, l'intitulé de l'option juste n'apparaît dans les trois passages du tour 1 (recherche automatique du texte de l'option). Le modèle trouve donc la bonne réponse avec ses propres connaissances, et le vérificateur constate que les passages ne l'établissent pas. Après la relance, 30 de ces réponses restent justes et 4 deviennent fausses (traces 13, 21, 37 et 47) : ce sont les quatre réponses détériorées.

Après le tour 2, avec six passages au lieu de trois, le vérificateur juge la réponse soutenue sur 32 questions sur 50 : 25 justes et 7 fausses. Ce second verdict ne décide rien dans le pilote, mais avec un troisième tour, ces 7 réponses fausses arrêteraient la boucle.

### 4.2 Les passages soutiennent-ils réellement l'option ?

Les passages des 4 arrêts ont été relus un par un. Le tableau donne cette première lecture, faite avec l'assistant IA qui a exécuté le pilote. Elle reste à confirmer par le groupe.

| Trace | Sujet | Option validée | Réponse | Les passages soutiennent-ils l'option ? |
|---|---|---|---|---|
| 39 | Myélome multiple | AL amyloid | juste | Oui. Voir l'exemple 1. |
| 14 | Rectocolite hémorragique | Crypt abscess | juste | Oui. Tableau de Pathoma : début rectal, atteinte continue, « crypt abscesses with neutrophils », pseudopolypes. Réserve : la question désigne une zone d'une image absente. |
| 17 | Souffle cardiaque de l'enfant | Atrial septal defect | juste | Oui, avec un pas de raisonnement. Un passage de Harrison relie le dédoublement fixe de B2 aux shunts auriculaires, dont la communication interauriculaire ostium secundum est la cause la plus fréquente chez l'adulte. Il ne parle ni de l'enfant ni du roulement diastolique. |
| 48 | Amiodarone et warfarine | Amiodarone inhibits CYP2C9 | juste | En partie. Katzung : « Amiodarone inhibits several cytochrome P450 enzymes and may result in high levels of [...] warfarin. » Le passage écarte l'option A (induction) et va dans le sens de B, sans nommer le CYP2C9. Le vérificateur se contredit : au tour 2, avec le même passage et trois autres, il juge la même réponse non soutenue, faute de CYP2C9. |

| Type d'arrêt | Nombre sur 4 |
|---|---|
| Réponse juste et soutenue par les passages | 3 |
| Réponse juste, soutenue en partie | 1 |
| Réponse fausse | 0 |

Quand ce vérificateur arrête la recherche, les passages soutiennent l'option. Mais il n'arrête presque jamais, et la règle d'arrêt se confond alors avec la boucle fixe.

Sur les 7 réponses fausses jugées soutenues au tour 2, quatre ont été relues (traces 13, 29, 36 et 37). Dans deux cas (13 et 36), le vérificateur attribue aux passages un fait qu'ils ne contiennent pas (voir l'exemple 3). Dans les deux autres, il lit correctement : à la trace 37, le passage indique qu'un traumatisme abdominal avec instabilité hémodynamique se traite par laparotomie immédiate, alors que le corrigé attend une échographie ; à la trace 29, les passages soutiennent l'option choisie (« Anti-tetanus antibodies »), et le corrigé (« Allotype antibodies ») porte sur un point qu'aucun passage n'aborde. Les traces 2, 20 et 32 n'ont pas été relues.

**Cause probable.** La première recherche utilise l'énoncé complet comme requête. BM25 ramène alors d'autres cas cliniques qui ressemblent à l'énoncé par leur vocabulaire : 119 des 150 passages du tour 1 sont des vignettes de patients, dont 78 tirées du manuel de pharmacologie. Pour 34 questions sur 50, les trois passages du tour 1 sont des vignettes. La seconde recherche utilise une requête de mots-clés et n'en ramène que 2 sur 150. Ces passages ne dépendent pas du modèle : la première recherche est la même pour les deux modèles comparés.

## 5. Trois exemples

### Exemple 1. Un arrêt justifié (trace 39)

| | |
|---|---|
| Question | Homme de 72 ans, myélome multiple, protéinurie. Quel dépôt la biopsie rénale montrera-t-elle ? |
| Options | A. Aβ amyloid · B. Calcitonin · **C. AL amyloid** (corrigé) · D. Mutated transthyretin |
| Passages du tour 1 | First Aid : « Multiple myeloma [...] Complications: infection risk, 1° amyloidosis (AL). » Pathoma : « Primary AL amyloidosis - Free light chains circulate in serum and deposit in tissues. » Le troisième passage (hématurie) est hors sujet. |
| Réponse | C, juste. |
| Verdict | SOUTENUE. « Passage [1] explicitly states that a complication of multiple myeloma is "1° amyloidosis (AL)" caused by light chain deposition. » |
| Les passages soutiennent-ils l'option ? | Oui. Deux passages relient le myélome à l'amylose AL. Deux réserves : aucun ne dit explicitement que le dépôt vu à la biopsie rénale est amyloïde, le lecteur doit faire ce dernier pas ; et le dépôt de chaînes légères que cite le vérificateur est dans le passage 2, pas dans le passage 1. |
| Coût | RAG direct 925 tokens · arrêt 2 029 · 2 tours fixes 2 553, pour la même réponse. |

### Exemple 2. Une relance qui corrige une erreur (trace 22)

| | |
|---|---|
| Question | Homme de 52 ans, douleur lombaire droite brutale, œdèmes des jambes, protéinurie à 4+, hématurie. Le Doppler montre un rein droit augmenté de volume, sans signal veineux. Quelle est la cause sous-jacente ? |
| Options | A. Acute pyelonephritis · B. Hypertensive kidney disease · **C. Membranous nephropathy** (corrigé) · D. Penile cancer |
| Passages du tour 1 | Trois vignettes de patients du manuel de pharmacologie (diurétiques, hypertension, anesthésie). Hors sujet. |
| Réponse du tour 1 | D, fausse. |
| Verdict | NON SOUTENUE. « The provided passages discuss cases involving diuretics, hypertension management, and anesthetic planning, but none mention penile cancer or its association with renal vein thrombosis. » |
| Requête du tour 2 | « Nephrotic syndrome with hematuria and renal vein thrombosis etiology » |
| Passages du tour 2 | Harrison : « Renal vein thrombosis can also be secondary to nephrotic syndrome, particularly membranous nephropathy. » Un autre passage de Harrison décrit la présentation de la thrombose de la veine rénale : douleur du flanc, hématurie, protéinurie. |
| Réponse du tour 2 | C, juste. |
| Les passages soutiennent-ils l'option ? | Oui. Les deux passages relient le tableau (thrombose de la veine rénale avec protéinurie massive) à la glomérulopathie extramembraneuse. Réserve : c'est le modèle qui a reconnu la thrombose et le syndrome néphrotique dans l'énoncé pour écrire la requête ; la recherche a seulement confirmé ce diagnostic. |
| Coût | RAG direct 1 003 tokens · 2 tours fixes 3 013 · arrêt 4 199. La correction coûte 4,2 fois le RAG direct. |

### Exemple 3. Le vérificateur se trompe (trace 36)

Dans ce pilote, le vérificateur ne s'est trompé dans aucune décision d'arrêt : ses 4 arrêts portent sur des réponses justes. L'erreur la plus nette vient du second `verify`, exécuté après le tour 2 pour l'analyse.

| | |
|---|---|
| Question | Homme de 59 ans, fièvre depuis deux semaines, végétation de 12 mm sur la valve aortique. Hémocultures : cocci à Gram positif en chaînettes, catalase négative, gamma-hémolytiques, qui ne poussent pas en milieu à 6,5 % de NaCl. Quel est le facteur favorisant le plus probable ? |
| Options | A. Periodontal disease · **B. Colon cancer** (corrigé) · C. Valve replacement · D. Urinary tract infection |
| Passages du tour 1 | Deux vignettes de patients (pneumonie, tuberculose) et un passage sur les souffles bénins. Hors sujet. |
| Réponse du tour 1 | A, fausse. Verdict NON SOUTENUE, à juste titre. |
| Requête du tour 2 | « Subacute bacterial endocarditis, viridans streptococcus, periodontal disease predisposing factor ». La requête contient déjà l'hypothèse fausse du modèle. |
| Passages du tour 2 | Harrison : les streptocoques viridans sont des « α-hemolytic streptococci » de la flore buccale. First Aid : « Viridans streptococci: The most common pathogens for left-sided sub-acute bacterial endocarditis. [...] Streptococcus bovis: S. bovis endocarditis is associated with coexisting GI malignancy. » |
| Réponse du tour 2 | A, fausse. |
| Verdict du tour 2 | SOUTENUE. « Passage 6 states that Viridans streptococci, which match the patient's gram-positive, catalase-negative, gamma-hemolytic cocci in chains, are the most common pathogens for subacute bacterial endocarditis and are associated with periodontal disease. » |
| Les passages soutiennent-ils l'option ? | Non. Le passage 6 ne parle pas de maladie parodontale, et le passage 5 décrit les streptocoques viridans comme α-hémolytiques, alors que la bactérie de l'énoncé est γ-hémolytique. Le même passage 6 relie *S. bovis* au cancer digestif, ce qui va vers le corrigé B ; aucun passage ne donne toutefois les caractères qui identifient *S. bovis*. Le vérificateur n'a pas confronté l'énoncé aux passages, et il leur prête un lien qu'ils ne font pas. |
| Effet | Aucun dans ce pilote, où le second verdict ne décide rien : les deux boucles répondent A. Avec un troisième tour, la boucle s'arrêterait sur cette réponse fausse. Coût : RAG direct 980 tokens · 2 tours fixes 2 981 · arrêt 4 149. |

La trace 48 montre une faiblesse voisine sur une décision réelle : le vérificateur arrête sur un passage qui ne nomme pas le CYP2C9, puis juge la même réponse non soutenue au tour 2 pour cette raison. La réponse est juste, mais le critère n'est pas appliqué de façon constante.

## 6. Ce que le pilote permet de dire, et ses limites

1. Sur 50 questions, les trois méthodes ne se distinguent pas en exactitude (76 %, 78 % et 78 %).
2. L'arrêt ne réduit pas le coût en tokens. La vérification coûte plus qu'elle n'économise tant que le vérificateur arrête sur moins de 61 % des questions ; ici, il arrête sur 8 %.
3. Avec ce modèle, les arrêts sont fondés : 3 arrêts sur 4 sont soutenus par les passages, le quatrième en partie. Mais 34 des 38 bonnes réponses du tour 1 ne sont pas soutenues par les passages. Le modèle répond avec ce qu'il sait, et l'exactitude seule ne permet pas de le voir.
4. La première recherche ramène surtout des cas cliniques hors sujet. Le vérificateur relance donc presque toujours, et la règle d'arrêt donne les mêmes réponses que la boucle fixe. Tant que la première recherche n'est pas corrigée, le pilote ne peut pas mesurer l'effet de l'arrêt.
5. Au tour 2, le vérificateur valide encore 7 réponses fausses, dont au moins 2 par une lecture erronée des passages.

Limites :

- 50 questions, un seul modèle de 9 milliards de paramètres, une seule exécution. Le calcul en bf16 sur GPU n'est pas reproductible au bit près : une seconde exécution des 3 premières questions sur un autre L4 a redonné les mêmes réponses et les mêmes verdicts, mais la justification d'un verdict a changé de quelques mots. Une nouvelle exécution complète pourrait donc changer quelques verdicts proches de la limite.
- La lecture des passages est une première lecture faite avec un assistant IA, sans compétence médicale certifiée. Elle doit être refaite par deux membres du groupe, avec un avis médical pour les cas douteux (traces 17, 39 et 48 en particulier).
- Un seul prompt de vérification a été testé, réglé avec l'ancien modèle. Le vérificateur de HALT lit une probabilité avec un seuil ; le nôtre rend un verdict en texte.
- Au moins cinq questions renvoient à une image ou à une figure absente (traces 12, 14, 35, 44 et 50). Il faudra écarter ces questions du jeu final.
- Le modèle a pu voir les questions MedQA pendant son entraînement.
- Le juge n'est plus le modèle du juge zero-shot de HALT. La comparaison ci-dessous montre ce que change le modèle.

Comparaison avec l'ancien modèle. Le pilote a d'abord été exécuté avec Qwen2.5-3B-Instruct, le modèle du juge zero-shot de HALT, en demi-précision (PyTorch, GPU T4 de Google Colab). Les questions, les prompts et les passages du tour 1 sont identiques ; seul le modèle change.

| | Qwen2.5-3B | Qwen3.5-9B (sections 3 à 5) |
|---|---|---|
| RAG direct | 26/50 | 38/50 |
| Boucle à 2 tours fixes | 24/50 (2 corrigées, 4 détériorées) | 39/50 (5 corrigées, 4 détériorées) |
| Boucle avec arrêt | 24/50 (2 corrigées, 4 détériorées) | 39/50 (5 corrigées, 4 détériorées) |
| Arrêts au tour 1 | 5, dont 4 sur une réponse juste | 4, tous sur une réponse juste |
| Tokens par question, boucle avec arrêt | 3 782 | 3 903 |
| Réponses jugées soutenues au tour 2 : justes / fausses | 15 / 8 | 25 / 7 |

Le plus gros modèle gagne 12 points en RAG direct, mais la conclusion sur les méthodes ne change pas : aucun écart entre elles n'est établi, et l'arrêt reste rare et coûteux. La réponse du tour 1 diffère pour 18 questions sur 50. Les verdicts du tour 2 du 9B distinguent mieux les bonnes réponses des mauvaises. Les passages des arrêts de l'ancien modèle n'ont pas été relus. Le détail est dans `pilote/resultats/qwen2.5-3b/tableau.md`.

Décisions à prendre avant l'expérience complète :

| Décision | Ce que montre le pilote |
|---|---|
| Requête de la première recherche | L'énoncé complet ramène 119 vignettes de patients sur 150 passages, et le vérificateur rejette 34 bonnes réponses sur 38. Tester une requête de mots-clés dès le tour 1, ou un moteur dense comme MedCPT. |
| Entrée de la reformulation | Elle ne voit pas le verdict dans le pilote. Si elle doit le voir, la boucle fixe doit aussi appeler `verify`, sinon l'effet de l'arrêt et celui de la reformulation se confondent. |
| Mesure principale | Ajouter à l'exactitude la part des arrêts réellement soutenus par les passages, et la part des bonnes réponses que les passages ne soutiennent pas, sur un échantillon relu à la main. |
| Nombre de tours | Avec 2 tours, le second `verify` ne décide rien. Un troisième tour montrerait si les 7 validations fausses du tour 2 deviennent des arrêts prématurés. |
| Modèle | Garder Qwen3.5-9B pour toute l'expérience (GPU de 24 Go, L4 de Colab), ou revenir à Qwen2.5-3B pour rester comparable à HALT. Envisager un vérificateur distinct du modèle qui répond. |

## 7. Fichiers

| Fichier | Contenu |
|---|---|
| `pilote/pilote.py` | Les trois méthodes, les prompts, la recherche BM25 et la trace de chaque appel. |
| `pilote/analyse.py` | Tableaux de ce rapport à partir des traces. |
| `pilote/voir.py` | Affiche une trace complète pour la relecture des passages : `python voir.py resultats/pilote 39 22 36`. |
| `pilote/traces.py` | Retire le texte des passages des traces publiées et le relit dans le corpus à la demande. |
| `pilote/resultats/pilote/traces.jsonl` | Une ligne par question : identifiants des passages, réponses, verdicts, tokens de chaque appel. Le numéro de trace est le numéro de ligne. Le texte des passages n'est pas publié ; `voir.py` le relit dans le corpus. |
| `pilote/resultats/pilote/tableau.md` | Sortie brute de l'analyse. |
| `pilote/resultats/pilote/execution.json` | Modèle, GPU et versions des logiciels de l'exécution. |
| `pilote/resultats/qwen2.5-3b/` | Les mêmes 50 questions avec l'ancien modèle (comparaison de la section 6). |
| `pilote/resultats/reglage/` | Les 8 questions du jeu d'entraînement : contrôle du format des sorties avec Qwen3.5-9B. |
