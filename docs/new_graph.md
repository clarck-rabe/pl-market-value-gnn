# Modification 4 : un graphe qui contient la performance (branche `feat/player-features-graph`)

C'est la partie **adaptation** du projet. Les modifications 1 à 3 ont montré que le modèle original ne voyait aucune statistique de performance et ne faisait pas mieux qu'une constante. Ici, on change les features, le graphe et le modèle.

## Ce qui change

| | Graphe original | Nouveau graphe |
|---|---|---|
| Features joueur | Année de naissance, poste (entier), **valeur (fuite)** | Âge, poste en multi-hot (GK/DF/MF/FW), nombre de clubs dans la saison, minutes, titularisations, buts, passes, penalties, cartons, xG, xAG, progression (en log), et 7 statistiques par 90 minutes |
| Features équipe | Fichier d'équipes FBref | Somme des stats de tous les joueurs de l'équipe (le fichier d'équipes 2024/25 est incomplet) |
| Nœud joueur | `Nom_Année` (homonymes et transferts fusionnés) | Identifiant Transfermarkt et saison. Un transfert en cours de saison donne un seul nœud relié à deux clubs. |
| Arêtes | Dirigées : l'équipe ne renvoie rien, le joueur ne reçoit que de sa saison t-1 | **Bidirectionnelles** : joueur et équipe, joueur t-1 et joueur t |
| Attributs d'arête | Construits mais **jamais utilisés** | Utilisés par GINE : stats du joueur dans ce club, ou évolution de ses stats d'une saison à l'autre |
| Cible | Valeur / max, sortie ReLU (prédictions à 0 €) | log(1 + valeur), sortie linéaire, perte L1 |
| Information future | Le graphe contient toutes les saisons | Pour prédire la saison S, le modèle ne voit que les saisons ≤ S |

Le code : [src/pmv/graph.py](../src/pmv/graph.py) (construction), [src/pmv/models.py](../src/pmv/models.py) (MLP, GraphSAGE, GINE), [src/pmv/experiment.py](../src/pmv/experiment.py) (protocoles).

### Les trois modèles comparés

- **MLP** : aucune arête, uniquement les features du joueur. C'est la référence qui mesure ce que le graphe apporte.
- **GraphSAGE** : 2 couches, comme l'original, mais sur le nouveau graphe. Il ignore les attributs d'arête.
- **GINE** (GINEConv) : 2 couches qui **utilisent les attributs d'arête**. GINE additionne les messages, or un nœud équipe a une trentaine de voisins : une LayerNorm après chaque couche évite que les valeurs explosent (sans elle, l'entraînement divergeait dès la validation).

Hyperparamètres communs : 64 neurones cachés, dropout 0,2, Adam, weight decay 1e-4, 1 500 époques, checkpoint choisi sur l'erreur absolue moyenne de validation, calculée sur log(1 + valeur). Le taux d'apprentissage de chaque modèle a été choisi **sur la validation 2023 seulement** (2 graines, valeurs 1e-3 et 3e-3) : 3e-3 pour le MLP, 1e-3 pour GraphSAGE et GINE. Les hyperparamètres ont été figés avant de lancer la grille finale, et les chiffres 2025 n'ont été regardés qu'ensuite.

## Deux protocoles

| Protocole | Entraînement | Validation | Test |
|---|---|---|---|
| **Test 2024** | 2020 à 2022 | 2023 | 2024 (564 joueurs), comparable à l'article |
| **Holdout 2025** | 2020 à 2023 | 2024 | **2025 (555 joueurs)**, saison jamais utilisée auparavant |

```bash
uv run python -m pmv.experiment --model gine --protocol test
uv run python -m pmv.experiment --model gine --protocol holdout
uv run python -m pmv.summarize results/metrics/new_graph
```

## Résultats (5 graines, moyenne ± écart type)

### Test 2024

| Modèle | MAE (M€) | MédAE (M€) | RMSLE | R² |
|---|---|---|---|---|
| *Constante (médiane du train)* | *15,03* | *8,90* | *1,45* | *-0,21* |
| *Modèle original corrigé (sans fuite, réaligné, meilleure variante)* | *17,91 ± 0,25* | *10,90 ± 0,43* | *4,10 ± 2,39* | *-0,59 ± 0,03* |
| MLP | 10,44 ± 1,09 | 5,55 ± 0,43 | 0,96 ± 0,04 | -0,02 ± 0,42 |
| GraphSAGE | 12,05 ± 0,98 | 5,78 ± 0,62 | 0,96 ± 0,05 | -0,76 ± 0,47 |
| **GINE** | **7,72 ± 0,26** | **4,83 ± 0,15** | **0,84 ± 0,02** | **0,70 ± 0,02** |

### Holdout 2025

| Modèle | MAE (M€) | MédAE (M€) | RMSLE | R² |
|---|---|---|---|---|
| MLP | 9,02 ± 0,24 | 5,27 ± 0,14 | 0,85 ± 0,03 | 0,47 ± 0,02 |
| GraphSAGE | 9,54 ± 0,45 | 4,98 ± 0,11 | 0,79 ± 0,01 | -0,15 ± 0,27 |
| **GINE** | **7,73 ± 0,06** | **4,27 ± 0,13** | **0,77 ± 0,03** | **0,61 ± 0,03** |

### Ablation : ajouter la valeur de la saison précédente

Feature `log_prev_value` (0 pour un joueur sans valeur l'an passé) et un indicateur `has_prev_value`. Ce n'est pas une fuite : la valeur de la saison précédente est connue avant la saison prédite.

| Modèle | Test 2024 : MAE / R² | Holdout 2025 : MAE / R² |
|---|---|---|
| MLP + valeur t-1 | 7,07 ± 0,56 / 0,69 ± 0,09 | **6,32 ± 0,28 / 0,74 ± 0,03** |
| GraphSAGE + valeur t-1 | 10,99 ± 1,76 / -0,01 ± 0,65 | 7,62 ± 0,37 / 0,57 ± 0,15 |
| GINE + valeur t-1 | 7,41 ± 0,15 / 0,70 ± 0,01 | 7,60 ± 0,19 / 0,62 ± 0,02 |

## Lecture

1. **Le modèle apprend enfin.** GINE divise l'erreur par deux par rapport à la constante (MAE de 7,7 contre 15 M€, R² de 0,70 contre -0,21). Le modèle original corrigé, lui, restait sous la constante. L'écart vient des statistiques de performance, que l'original n'utilisait pas.
2. **Le graphe aide, mais seulement avec les attributs d'arête.** Sans historique, GINE bat nettement le MLP (7,7 contre 10,4 M€ en 2024, 7,7 contre 9,0 en 2025). GraphSAGE, qui ignore les attributs d'arête, fait **moins bien que le MLP** : moyenner les features des voisins (une équipe entière, ou la saison précédente) sans savoir ce qu'a fait le joueur dans ce club dilue l'information. Utiliser `edge_attr` n'était donc pas un détail, c'était ce qui manquait.
3. **Les conclusions tiennent sur une saison jamais vue.** Sur 2025, le classement est le même qu'en 2024 (GINE, puis MLP, puis GraphSAGE) et GINE garde un R² de 0,61. Les écarts types sont faibles pour GINE (0,06 M€ de MAE en 2025) : le résultat ne dépend pas de la graine.
4. **Avec la valeur de l'an passé, le graphe n'apporte plus rien.** Le MLP + valeur t-1 égale ou dépasse GINE, et devient le meilleur modèle en 2025 (R² 0,74). Interprétation : une grande partie de ce que GINE extrait du graphe vient de l'arête vers la saison précédente du joueur, c'est-à-dire de son historique. Quand l'historique est donné directement, le graphe devient redondant. La valeur t-1 n'existe pas pour les joueurs qui arrivent en Premier League : sur ces joueurs, le graphe reste utile (à quantifier dans la branche `feat/baselines`).
5. **GraphSAGE est instable** (R² de -0,76 ± 0,47 en 2024). Quelques prédictions très surestimées, puis passées à l'exponentielle, suffisent à rendre le R² en euros négatif, alors que sa RMSLE reste correcte.
6. **La MAPE reste élevée** (55 à 170 %) : une erreur de 2 M€ sur un joueur à 0,5 M€ fait 400 %. C'est pourquoi les conclusions s'appuient sur la MAE, la MédAE, la RMSLE et le R².

## Limites

- Hyperparamètres peu explorés (seul le taux d'apprentissage a été choisi, sur 2 graines).
- Les comparaisons avec des modèles non neuronaux (Ridge, gradient boosting) sur les mêmes features sont dans [baselines.md](baselines.md).
- La cible reste une estimation communautaire Transfermarkt, pas un prix de transfert.
