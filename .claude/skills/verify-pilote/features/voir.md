# Relire une trace

`voir.py` affiche une ou plusieurs traces en clair pour la lecture manuelle : la question et ses options, les passages récupérés à chaque tour, les réponses, les verdicts du vérificateur et le coût de chaque méthode. Les traces publiées ne contiennent que l'identifiant des passages ; `voir.py` relit leur texte dans le corpus téléchargé.

## Sub-features

- `voir-trace` affiche une trace : question, options, corrigé, deux tours, verdicts, résumé des méthodes.
- `voir-plusieurs` affiche plusieurs traces dans l'ordre demandé.
- `voir-texte` montre le texte des passages alors que les traces publiées ne le contiennent pas.
- `voir-sans-passage` affiche une trace dont la seconde recherche n'a rien ramené.
- `voir-hors-limite` échoue pour un numéro de trace qui n'existe pas.

## How to get to it (user POV)

- Lancer `python voir.py resultats/pilote 39` depuis `pilote/`. Le numéro est le numéro de ligne dans `traces.jsonl`, à partir de 1.
- Lancer `python voir.py resultats/pilote 39 22 36` pour plusieurs traces (les trois exemples du rapport).
- Lancer `python voir.py resultats/qwen2.5-3b 15` pour le dossier de l'ancien modèle.

## Driving it with verif.py

Preconditions:

- `doctor` affiche `PRET A PILOTER`, avec la ligne `données prêtes` : `voir.py` lit le corpus.
- `voir.py` ne fait que lire : ces commandes s'adressent directement aux dossiers publiés.

- **Afficher une trace.** Lancer `python3 $V --run $RUN run voir trace-39 --contient "TRACE 39" --contient "corrigé C" --contient "[1] First_Aid_Step1_469 (score 19.02)" --contient "amyloidosis (AL)" --contient "VERIFY 1 : SOUTENUE" --contient "TOUR 2 · requête = « Multiple myeloma renal biopsy proteinuria AL amyloid" -- "{py}" voir.py resultats/pilote 39`. Code 0 et les six repères : en-tête, corrigé, identifiant et score du premier passage, texte du passage, verdict, requête du tour 2.
- **Le texte vient du corpus.** Lancer `python3 $V --run $RUN run voir traces-sans-texte -- "{py}" -c "import sys; sys.exit('\"passage\":' in open('resultats/pilote/traces.jsonl', encoding='utf-8').read())"`. Code 0 : les traces publiées n'ont aucun champ `passage`, donc le texte `amyloidosis (AL)` affiché à l'étape précédente a été relu dans le corpus.
- **Afficher plusieurs traces.** Lancer `python3 $V --run $RUN run voir plusieurs --contient "TRACE 39 " --contient "TRACE 22 " --contient "TRACE 36 " -- "{py}" voir.py resultats/pilote 39 22 36`. Code 0 et les trois en-têtes.
- **Trace sans nouveau passage.** Lancer `python3 $V --run $RUN run voir sans-passage --contient "TRACE 15 " --contient "right_apex_opacity_tuberculosis_cough_fever" --sans "[4]" -- "{py}" voir.py resultats/qwen2.5-3b 15`. Code 0, la requête du tour 2 s'affiche et aucun passage numéro 4 n'est listé.
- **Numéro hors limite.** Lancer `python3 $V --run $RUN run voir hors-limite --attendu 1 -- "{py}" voir.py resultats/pilote 51`. Code 1 et une erreur `IndexError`.
- **Preuve.** Les sorties complètes sont dans `.verification/$RUN/preuves/voir/`. `git status --short pilote/resultats` n'affiche rien.

## Gotchas

- Les sorties de `voir.py` contiennent du texte de manuels sous droit d'auteur. Elles restent dans `.verification/`, qui n'est jamais commité.
- Les repères `TRACE 39 `, `TRACE 22 ` et `TRACE 36 ` se terminent par une espace : sans elle, un repère comme `TRACE 3` correspondrait aussi à `TRACE 36`.
- Sans le corpus, `voir.py` commence par le télécharger (270 Mo). La ligne `Téléchargement de MedRAG/textbooks` dans la sortie signale que `launch` n'a pas été fait.
- `voir.py` lit toujours `traces.jsonl` et le corpus, même quand `traces_completes.jsonl` existe à côté.
- Les numéros de passage continuent d'un tour à l'autre : `[1]` à `[3]` au tour 1, `[4]` à `[6]` au tour 2. L'absence de `[4]` est donc le repère d'une seconde recherche vide.
- Un numéro hors limite donne une trace d'erreur Python et non un message d'usage. C'est le comportement actuel.
