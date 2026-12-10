# Analyser des traces

`analyse.py` lit les traces d'un dossier de résultats et affiche les tableaux du rapport : exactitude, tokens, réponses corrigées et détériorées, intervalles de confiance, fiabilité du vérificateur, cas candidats pour les exemples. Il écrit aussi ces tableaux dans le dossier.

## Sub-features

- `analyse-tableau` affiche le tableau principal des trois méthodes.
- `analyse-fichiers` écrit `tableau.md` et `resume.json` dans le dossier analysé.
- `analyse-conforme` redonne, à partir des traces publiées, les tableaux publiés à l'octet près, pour les deux modèles.
- `analyse-sans-argument` échoue quand aucun dossier n'est donné.

## How to get to it (user POV)

- Lancer `python analyse.py resultats/pilote` depuis `pilote/`.
- Lancer `python analyse.py resultats/qwen2.5-3b` depuis `pilote/`.
- Lancer `python analyse.py <dossier>` sur le dossier d'une nouvelle exécution.

## Driving it with verif.py

Preconditions:

- `doctor` affiche `PRET A PILOTER`. Aucun modèle ni corpus n'est nécessaire.
- Les dossiers `{scratch}/analyse` et `{scratch}/analyse_3b` n'existent pas encore dans cette vérification.

- **Préparer les traces du pilote.** `analyse.py` écrit dans le dossier qu'il lit, donc travailler sur une copie. Lancer `python3 $V --run $RUN copie pilote --vers analyse traces.jsonl`. Le chemin `.verification/$RUN/scratch/analyse` s'affiche.
- **Analyser le pilote.** Lancer `python3 $V --run $RUN run analyse tableau --contient "| RAG direct | 38/50 (76 %)" --contient "| Boucle avec arrêt sur preuve | 39/50 (78 %)" --cree "{scratch}/analyse/tableau.md" --cree "{scratch}/analyse/resume.json" -- "{py}" analyse.py "{scratch}/analyse"`. Code 0, les deux lignes du tableau et les deux fichiers.
- **Confirmer les fichiers du pilote.** Lancer `python3 $V --run $RUN compare analyse "{scratch}/analyse/tableau.md" resultats/pilote/tableau.md` et `python3 $V --run $RUN compare analyse "{scratch}/analyse/resume.json" resultats/pilote/resume.json`. Empreintes égales.
- **Analyser l'ancien modèle.** Lancer `python3 $V --run $RUN copie qwen2.5-3b --vers analyse_3b traces.jsonl`, puis `python3 $V --run $RUN run analyse tableau-3b --contient "| RAG direct | 26/50 (52 %)" --contient "| Boucle avec arrêt sur preuve | 24/50 (48 %)" -- "{py}" analyse.py "{scratch}/analyse_3b"`. Code 0 et les deux lignes.
- **Confirmer les fichiers de l'ancien modèle.** Lancer `python3 $V --run $RUN compare analyse "{scratch}/analyse_3b/tableau.md" resultats/qwen2.5-3b/tableau.md` et `python3 $V --run $RUN compare analyse "{scratch}/analyse_3b/resume.json" resultats/qwen2.5-3b/resume.json`. Empreintes égales.
- **Sans argument.** Lancer `python3 $V --run $RUN run analyse sans-argument --attendu 1 -- "{py}" analyse.py`. Code 1 et une erreur `IndexError` sur la sortie d'erreur.
- **Preuve.** Les sorties sont dans `.verification/$RUN/preuves/analyse/`. `git status --short pilote/resultats` n'affiche rien.

## Gotchas

- `analyse.py` écrit `tableau.md` et `resume.json` dans le dossier qu'on lui donne. Le lancer sur `resultats/pilote` modifie un dossier publié : toujours passer par une copie.
- Les chiffres attendus (38/50, 39/50, etc.) sont ceux des résultats publiés. Si une modification voulue change les traces publiées, mettre à jour les attentes de cette fiche en même temps que le rapport.
- Les intervalles de confiance viennent d'un tirage à graine fixe : deux exécutions donnent le même fichier. Une différence d'empreinte est donc un vrai changement, pas un aléa.
- Sans argument, l'utilisateur voit une trace d'erreur Python et non un message d'usage. C'est le comportement actuel, noté ici pour qu'un changement soit remarqué.
