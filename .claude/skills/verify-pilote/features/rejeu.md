# Rejouer des résultats publiés

Avec `--rejeu`, un utilisateur reconstruit les traces d'un dossier de résultats à partir de son cache d'appels au modèle, sans charger de modèle ni de GPU, sur n'importe quel système. Le pilote refuse proprement quand le cache ne suffit pas ou quand le dossier appartient à un autre modèle.

## Sub-features

- `rejeu-pilote` reconstruit les 50 traces du pilote du rapport (Qwen3.5-9B).
- `rejeu-reglage` reconstruit les 8 traces du contrôle de format (Qwen3.5-9B, jeu d'entraînement).
- `rejeu-3b` reconstruit les 50 traces de l'ancien modèle (Qwen2.5-3B-Instruct), avec `--modele`.
- `rejeu-sans-modele` ne charge et ne télécharge aucun modèle, et laisse le cache intact.
- `rejeu-refus` s'arrête avec un message quand un appel manque dans le cache, sans écraser les traces existantes.
- `rejeu-garde` refuse d'écrire dans un dossier qui contient les résultats d'un autre modèle.

## How to get to it (user POV)

- Lancer `python pilote.py --rejeu --split dev --n 50 --seed 13 --out resultats/pilote` depuis `pilote/`.
- Lancer `python pilote.py --rejeu --split train --n 8 --seed 1 --out resultats/reglage` depuis `pilote/`.
- Lancer `python pilote.py --modele Qwen/Qwen2.5-3B-Instruct --rejeu --split dev --n 50 --seed 13 --out resultats/qwen2.5-3b` depuis `pilote/`.

## Driving it with verif.py

Preconditions:

- `doctor` affiche `PRET A PILOTER`.
- Les dossiers `{scratch}/pilote`, `{scratch}/reglage`, `{scratch}/qwen2.5-3b`, `{scratch}/refus` et `{scratch}/garde` n'existent pas encore dans cette vérification.

- **Préparer le rejeu du pilote.** Copier le cache publié dans un brouillon. Lancer `python3 $V --run $RUN copie pilote`. Le chemin `.verification/$RUN/scratch/pilote` s'affiche.
- **Rejouer le pilote.** Lancer `python3 $V --run $RUN run rejeu pilote --contient "50/50 corrigé=" --sans "Chargement du modèle" --cree "{scratch}/pilote/traces.jsonl" --ne-cree-pas "{scratch}/pilote/execution.json" --sans-modele -- "{py}" pilote.py --rejeu --split dev --n 50 --seed 13 --out "{scratch}/pilote"`. Code 0, dernière ligne `50/50 corrigé=A A=A B=A C=A verdict1=NON SOUTENUE`, tous les contrôles `OK`.
- **Confirmer les traces et le cache du pilote.** Lancer `python3 $V --run $RUN compare rejeu "{scratch}/pilote/traces.jsonl" resultats/pilote/traces.jsonl`, puis `python3 $V --run $RUN compare rejeu "{scratch}/pilote/cache_llm.jsonl" resultats/pilote/cache_llm.jsonl`. Empreintes égales : traces identiques, aucun appel au modèle ajouté.
- **Rejouer le réglage.** Lancer `python3 $V --run $RUN copie reglage`, puis `python3 $V --run $RUN run rejeu reglage --contient " 8/8 corrigé=D A=D B=D C=D verdict1=SOUTENUE" --sans "Chargement du modèle" --sans-modele -- "{py}" pilote.py --rejeu --split train --n 8 --seed 1 --out "{scratch}/reglage"`, puis `python3 $V --run $RUN compare rejeu "{scratch}/reglage/traces.jsonl" resultats/reglage/traces.jsonl`. Code 0 et empreintes égales.
- **Rejouer l'ancien modèle.** Lancer `python3 $V --run $RUN copie qwen2.5-3b`, puis `python3 $V --run $RUN run rejeu qwen2.5-3b --contient "50/50 corrigé=A A=D B=D C=D verdict1=NON SOUTENUE" --sans "Chargement du modèle" --ne-cree-pas "{scratch}/qwen2.5-3b/execution.json" --sans-modele -- "{py}" pilote.py --modele Qwen/Qwen2.5-3B-Instruct --rejeu --split dev --n 50 --seed 13 --out "{scratch}/qwen2.5-3b"`, puis comparer `traces.jsonl` et `cache_llm.jsonl` aux fichiers de `resultats/qwen2.5-3b` avec `compare rejeu`. Code 0 et empreintes égales.
- **Refus sur cache absent.** Lancer `python3 $V --run $RUN copie reglage traces.jsonl --vers refus` (les traces sans le cache), puis `python3 $V --run $RUN run rejeu refus --attendu 1 --contient "Rejeu impossible : un appel au modèle Qwen/Qwen3.5-9B" --sans "Chargement du modèle" --sans-modele -- "{py}" pilote.py --rejeu --split train --n 8 --seed 1 --out "{scratch}/refus"`. Code 1.
- **Rien n'est écrasé après un refus.** Lancer `python3 $V --run $RUN compare rejeu "{scratch}/refus/traces.jsonl" resultats/reglage/traces.jsonl`. Empreintes égales : les traces présentes avant le refus sont intactes.
- **Garde sur le modèle.** Lancer `python3 $V --run $RUN copie qwen2.5-3b --vers garde cache_llm.jsonl traces.jsonl`, puis `python3 $V --run $RUN run rejeu garde --attendu 1 --contient "contient déjà les résultats du modèle Qwen/Qwen2.5-3B-Instruct" --sans "Chargement du modèle" -- "{py}" pilote.py --rejeu --split dev --n 50 --seed 13 --out "{scratch}/garde"`. Code 1 : sans `--modele`, le pilote attend Qwen3.5-9B et refuse le dossier.
- **Preuve.** Lancer `git status --short pilote/resultats` depuis la racine. Aucune ligne : les résultats publiés n'ont pas bougé. Les sorties sont dans `.verification/$RUN/preuves/rejeu/`.

## Gotchas

- Sans `--rejeu`, un appel absent du cache charge le modèle : 19 Go téléchargés pour Qwen3.5-9B, sur une machine qui n'a pas le GPU pour le faire tourner. Ne jamais retirer ce drapeau d'un parcours de rejeu.
- `qwen2.5-3b` se rejoue avec `--modele Qwen/Qwen2.5-3B-Instruct`. Sans lui, c'est la garde qui répond, pas le rejeu.
- La ligne `50/50` s'affiche avant l'écriture finale des fichiers. Seul `compare` prouve que les traces sont justes.
- Après un refus, le dossier de sortie garde `traces.jsonl.tmp` et `traces_completes.jsonl.tmp`. C'est attendu dans un brouillon ; dans un dossier publié, `doctor` les signale.
- Un rejeu dure environ une seconde. S'il dure des minutes, un modèle est en train de se charger : arrêter et lire la sortie.
