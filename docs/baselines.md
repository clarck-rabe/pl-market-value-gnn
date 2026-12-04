# Modification 5 : baselines et analyse par historique (branche `feat/baselines`)

Question : **le graphe apporte-t-il quelque chose qu'un modèle tabulaire n'obtient pas ?** Le tutoriel ne comparait GraphSAGE à aucune référence.

## Baselines

Mêmes features joueur que le MLP et les GNN, mêmes splits, cible en log.

- **Constante** : médiane du train.
- **Ridge** : régression linéaire régularisée. α choisi sur la validation parmi {0,1 ; 1 ; 10 ; 100 ; 1000}.
- **Gradient boosting** (`HistGradientBoostingRegressor`, perte L1, 500 itérations, taux 0,05) : 5 graines.

Trois jeux de features :

- `player` : features du nœud joueur, exactement celles du MLP.
- `lag` : `player` plus les mêmes features pour la **saison précédente** du joueur (0 et un indicateur s'il n'en a pas). C'est l'information qu'un GNN peut lire par l'arête t-1 et t. Ce jeu sert à séparer l'apport du graphe de celui de l'historique.
- `prev` : `player` plus la **valeur de l'an passé** (même ablation que pour les GNN).

```bash
uv run python -m pmv.baselines --protocol test
uv run python -m pmv.baselines --protocol holdout
uv run python -m pmv.subgroups
```

## Tableau d'ensemble (MAE en M€ / R², moyenne sur 5 graines quand le modèle est aléatoire)

| Modèle | Features | Test 2024 | Holdout 2025 |
|---|---|---|---|
| Constante | | 15,03 / -0,21 | 14,90 / -0,21 |
| Ridge | player | 10,05 / 0,46 | 9,69 / 0,41 |
| Gradient boosting | player | 9,37 / 0,53 | 9,25 / 0,43 |
| MLP | player | 10,44 / -0,02 | 9,02 / 0,47 |
| GraphSAGE | graphe | 12,05 / -0,76 | 9,54 / -0,15 |
| Ridge | lag | 9,46 / 0,46 | 9,67 / 0,16 |
| Gradient boosting | lag | 8,54 / 0,59 | 8,14 / 0,53 |
| **GINE** | **graphe** | **7,72 / 0,70** | **7,73 / 0,61** |
| Ridge | prev | 8,23 / 0,56 | 7,46 / 0,63 |
| MLP | prev | 7,07 / 0,69 | 6,32 / 0,74 |
| GINE | graphe + prev | 7,41 / 0,70 | 7,60 / 0,62 |
| **Gradient boosting** | **prev** | **6,02 / 0,78** | **6,04 / 0,74** |

## Analyse par historique

Un **nouvel arrivant** est un joueur qui n'avait pas de saison en Premier League (avec une valeur) l'année précédente : promu, recruté à l'étranger ou jeune. Ils représentent environ 38 % des joueurs de test (221 sur 564 en 2024, 207 sur 555 en 2025). Pour eux, la valeur de l'an passé n'existe pas.

R² (MAE en M€) par groupe :

| Modèle | 2024 nouveaux | 2024 anciens | 2025 nouveaux | 2025 anciens |
|---|---|---|---|---|
| MLP | 0,16 (8,06) | 0,01 (11,38) | 0,47 (5,98) | 0,43 (10,64) |
| Gradient boosting, lag | 0,47 (6,37) | 0,57 (9,93) | 0,34 (6,49) | 0,51 (9,13) |
| **GINE** | **0,61 (6,38)** | 0,72 (7,77) | **0,58 (5,30)** | 0,60 (8,50) |
| MLP, prev | 0,47 (6,47) | 0,79 (6,78) | 0,40 (6,29) | 0,79 (5,78) |
| Gradient boosting, prev | 0,44 (6,57) | **0,83 (5,66)** | 0,35 (6,49) | **0,78 (5,77)** |

## Lecture

1. **Le graphe apporte plus que l'historique.** GINE (R² 0,70 et 0,61) bat le gradient boosting nourri des stats de la saison précédente (`lag` : 0,59 et 0,53), en 2024 comme en 2025. Son avantage ne se résume donc pas à lire la saison t-1 : il tire aussi parti du **contexte d'équipe**, via les arêtes vers les clubs et les stats du joueur dans chaque club.
2. **C'est sur les nouveaux arrivants que le graphe est le plus utile.** Pour eux, GINE a le meilleur R² des deux saisons (0,61 et 0,58), loin devant le meilleur modèle avec valeur t-1 (0,47 et 0,40). Sans historique, savoir dans quelle équipe le joueur arrive et ce qu'il y a fait est l'information la plus utile.
3. **Pour les joueurs déjà présents, la valeur de l'an passé domine.** Le gradient boosting avec la valeur t-1 atteint un R² de 0,83 et 0,78. Transfermarkt fait évoluer ses estimations progressivement : la valeur précédente est le meilleur prédicteur, et le graphe n'ajoute rien par-dessus (GINE + prev ne fait pas mieux que GINE).
4. **Meilleur modèle global : le gradient boosting avec la valeur t-1** (MAE de 6,0 M€ en 2024 et en 2025). Le modèle le plus utile dépend donc du cas d'usage : avec un historique, un modèle tabulaire simple suffit, et c'est sans historique que le GNN montre son intérêt.
5. **Un modèle hybride serait la suite logique** : GINE pour les nouveaux arrivants, gradient boosting avec la valeur t-1 pour les autres, ou bien les embeddings GINE donnés en entrée du gradient boosting. Non testé ici, faute de temps.

## Reproductibilité

La grille GNN a été relancée pour sauvegarder les prédictions (`results/predictions/`). Les 12 fichiers de métriques obtenus sont **identiques octet pour octet** à ceux de la première exécution.
