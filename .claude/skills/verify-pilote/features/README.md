# Carte de vérification du pilote MedQA

Ce dossier est la source tenue à jour pour vérifier ce qu'un utilisateur fait avec le pilote. Lire cet index avant de piloter, puis suivre la fiche de la fonctionnalité touchée comme une recette.

## Baseline preconditions

- Se placer à la racine du dépôt et poser `V=.claude/skills/verify-pilote/verif.py`.
- Créer une vérification : `RUN=$(python3 $V nouveau)`. Tous les brouillons vont dans `.verification/$RUN/scratch`, toutes les preuves dans `.verification/$RUN/preuves`.
- `python3 $V --run $RUN doctor` rend le code 0 et affiche `PRET A PILOTER`. Sinon, `python3 $V --run $RUN launch`, puis `doctor` à nouveau.
- Les résultats publiés sont ceux de git : `git status --short pilote/resultats` n'affiche rien.
- Ne jamais écrire dans `pilote/resultats/pilote`, `pilote/resultats/qwen2.5-3b` ni `pilote/resultats/reglage`.
- Sur le Mac de l'utilisateur, aucun parcours ne fait tourner de modèle : les exécutions avec modèle passent par Colab.

## Driving conventions

- Chaque recette part d'une vérification neuve ou d'un dossier brouillon qu'elle crée elle-même avec `copie`.
- Chaque commande est littérale. Garder les guillemets, les drapeaux et les jokers `"{py}"` et `"{scratch}"` tels quels.
- Les commandes du pilote passent par `python3 $V --run $RUN run FEATURE NOM [attentes] -- COMMANDE`. Elles tournent depuis `pilote/`.
- Les fichiers produits se comparent avec `python3 $V --run $RUN compare`. Un chemin relatif est lu depuis `pilote/`.
- S'appuyer sur les repères de sortie listés dans `SKILL.md`, pas sur un nombre de lignes ni sur une durée.
- Finir par `python3 $V --run $RUN cleanup`, y compris après un échec. Il ne supprime pas les preuves.

## Proof and skip reporting

- Une preuve montre l'action de l'utilisateur et l'état qui en résulte : un `run`, puis un `compare` ou un contrôle de fichier.
- Une preuve en ligne de commande contient la commande, la sortie standard, la sortie d'erreur et le code de sortie. `run` les enregistre.
- Un rejeu ou une analyse se prouve par des fichiers identiques aux fichiers publiés, à l'octet près.
- Une exécution avec modèle se prouve par les mêmes décisions que les traces publiées (`compare --decisions`) : passages, requêtes, réponses et verdicts. Le texte des justifications peut changer de quelques mots en bf16.
- Noter avec chaque preuve l'identifiant de la sous-fonctionnalité et le point d'entrée utilisé.
- Un chemin inaccessible se signale avec la commande tentée et la précondition manquante.
- Un point d'entrée sauté n'est pas déclaré vérifié par un autre chemin. En particulier, `colab --source local` ne prouve pas le parcours du README, qui clone depuis GitHub.

## Feature entry contract

Chaque fiche commence par un titre H1 et un paragraphe qui décrit le comportement vu par l'utilisateur. Elle a ensuite exactement quatre sections H2, dans cet ordre.

1. `Sub-features` liste des identifiants courts, une ligne par comportement.
2. `How to get to it (user POV)` liste tous les points d'entrée de l'utilisateur.
3. `Driving it with verif.py` commence par `Preconditions:` et associe chaque action de l'utilisateur à une commande exacte et à un résultat observable.
4. `Gotchas` liste les pièges qui font perdre ou qui invalident une vérification.

Pas de détail d'implémentation dans la carte : seulement des chemins d'utilisateur, des repères stables, l'état requis, des commandes et des preuves observables.

## Features

- [Rejouer des résultats publiés](./rejeu.md) : reconstruire les traces des trois dossiers publiés depuis leur cache, sans modèle ; refus quand le cache est incomplet ou appartient à un autre modèle.
- [Analyser des traces](./analyse.md) : tableaux d'exactitude, de tokens et de fiabilité du vérificateur.
- [Relire une trace](./voir.md) : question, passages relus dans le corpus, réponses et verdicts.
- [Lancer une nouvelle exécution](./nouvelle-execution.md) : le modèle répond à des questions ; fichiers produits, cache, reproductibilité.
- [Exécuter sur Colab](./colab.md) : Qwen3.5-9B sur un GPU L4, depuis le code local ou depuis GitHub.

## Non couvert

- `python traces.py DOSSIER` (retirer le texte des passages de traces complètes) n'a pas encore de fiche.
- Le carnet Colab dans le navigateur n'est pas pilotable par le harnais.
- Aucun parcours n'a tourné sous Windows.
