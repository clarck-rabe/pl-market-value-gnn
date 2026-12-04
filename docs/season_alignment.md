# Modification 3 : réaligner les saisons et fiabiliser l'appariement (branche `fix/season-alignment`)

## Problèmes corrigés

| Problème du pipeline original | Correction |
|---|---|
| **Décalage d'une saison.** Les stats FBref de la saison S-1/S sont jointes à la valeur Transfermarkt de la fin de la saison **suivante** (sauf pour le test 2024). La cible n'a pas la même définition en train et en test. | Stats FBref `season_end_year = S` jointes à Transfermarkt `start_year = S-1` : la **même saison** partout. |
| **Jointure many-to-many sur le seul nom.** Un joueur transféré en cours de saison produit des lignes croisées. Les homonymes se mélangent. | Jointure sur le nom **et** le club. Chaque ligne FBref correspond à au plus un joueur Transfermarkt. |
| **Identifiant `Nom_Année`.** Deux homonymes fusionnent en un seul nœud. | Identifiant Transfermarkt (tiré de l'URL du joueur). |
| **Noms écrits différemment** (« Son Heung-min » et « Heung-min Son », « Jáder Durán » et « Jhon Durán »). | Noms normalisés (accents, ponctuation), plus une règle de secours. |

Pour vérifier la convention des saisons : pour `start_year = 2023`, Cole Palmer apparaît à 80 M€, ce qui correspond à son estimation du 27/05/2024 (voir [data/README.md](../data/README.md)).

## Appariement : deux règles

```bash
uv run python -m pmv.data      # écrit data/processed/aligned/
```

1. **Même nom normalisé et même club.**
2. Sinon, **même club, même année de naissance et au moins un mot du nom en commun.**

Une ligne n'est appariée que si **un seul** joueur Transfermarkt correspond. Sinon elle reste non appariée : on ne devine pas. Les 89 appariements faits par la règle 2 avec un nom différent ont été vérifiés à la main (`fuzzy_matches.csv`) : tous désignent le bon joueur.

Le contrôle de l'année de naissance a été ajouté après un cas réel. FBref « Emerson » (Emerson Royal, Tottenham, né en 1999) recevait la valeur de Transfermarkt « Emerson » (Emerson Palmieri, West Ham, né en 1994). Un test pytest couvre ce cas, ainsi que les homonymes (Ben Davies).

| Saison FBref | Règle 1 | Règle 2 | Non appariés | Taux | Original (même saison FBref) |
|---|---|---|---|---|---|
| 2019/20 | 490 | 15 | 17 | 96,7 % | 348 nœuds |
| 2020/21 | 508 | 23 | 1 | 99,8 % | 343 |
| 2021/22 | 506 | 31 | 9 | 98,4 % | 364 |
| 2022/23 | 524 | 30 | 15 | 97,4 % | 354 |
| 2023/24 | 539 | 35 | 6 | 99,0 % | 512 |
| 2024/25 (holdout) | 534 | 33 | 7 | 98,8 % | non utilisé |

Les lignes non appariées sont surtout des jeunes sans valeur Transfermarkt (`unmatched.csv`).

## Effet sur les données

| | Original | Réaligné |
|---|---|---|
| Nœuds joueurs 2020 à 2024 | 1 921 | 2 652 |
| Nœuds d'entraînement (2020 à 2022) | 1 055 | 1 549 (**+47 %**) |
| Médiane de la cible en train | 12,5 M€ | 10,0 M€ |
| Médiane de la cible en test | 13,5 M€ | 13,0 M€ |

**Biais de survie du jeu original.** Les joueurs étaient cherchés dans l'effectif Transfermarkt de la saison *suivante*. Ceux qui avaient quitté la Premier League (relégués, départs) disparaissaient donc. Le train ne contenait que les joueurs restés, plus chers en moyenne : sa médiane passe de 12,5 à 10 M€ une fois le biais corrigé.

## Effet sur le modèle des auteurs (sans fuite, 5 graines, test 2024)

Même modèle et même protocole que dans [leakage.md](leakage.md). Seules les données changent.

| Modèle | Perte | MAE original (M€) | MAE réaligné (M€) | R² réaligné |
|---|---|---|---|---|
| *Constante (médiane du train)* | | *15,15* | *15,03* | *-0,21* |
| Base | notebook | 19,84 ± 0,69 | 19,49 ± 0,38 | -0,70 ± 0,09 |
| + dropout | notebook | 19,94 ± 0,79 | 19,48 ± 0,31 | -0,70 ± 0,08 |
| + sampling | notebook | 19,83 ± 1,65 | 19,92 ± 1,76 | -0,66 ± 0,21 |
| Base | mape | 19,42 ± 0,79 | 18,57 ± 0,74 | -0,66 ± 0,09 |
| + dropout | mape | 18,95 ± 0,25 | 17,91 ± 0,25 | -0,59 ± 0,03 |
| + sampling | mape | 18,99 ± 0,17 | 18,34 ± 0,10 | -0,64 ± 0,01 |

Les deux ensembles de test ne contiennent pas exactement les mêmes joueurs (512 contre 564). La comparaison se lit donc par rapport à la constante de chaque colonne.

**Lecture.** Le réalignement améliore légèrement la MAE (moins de 1 M€), mais le modèle reste **moins bon qu'une constante**. C'est attendu : les données sont maintenant justes, mais le modèle ne voit toujours aucune statistique de performance. Avec la perte d'origine, le meilleur checkpoint reste celui de l'époque 0 pour 14 entraînements sur 15. Cette correction est un **prérequis**, pas une amélioration en soi : elle garantit que la cible a la même définition en train, en validation et en test, et que la branche suivante (`feat/player-features-graph`) sera évaluée sur des données saines.

## Limite connue : stats d'équipe 2024/25

Le fichier FBref précompilé des équipes s'arrête à la 7e journée pour 2024/25 (instantané d'octobre 2024). Les stats joueurs 2024/25 sont, elles, complètes. Le nouveau modèle calculera donc les features d'équipe en agrégeant les stats des joueurs.
