# Étape 1 : reproduction du tutoriel

Objectif : réexécuter le pipeline des auteurs **avec ses défauts** pour obtenir un point de référence, puis noter les écarts.

## Pipeline

```bash
Rscript scripts/collect_data.R
Rscript scripts/preprocess_original.R 2023
uv run python -m pmv.original --data-dir data/processed/original_tm2024from2023 --variant base
uv run python -m pmv.original --data-dir data/processed/original_tm2024from2023 --variant dropout
uv run python -m pmv.original --data-dir data/processed/original_tm2024from2023 --variant sampling
```

`src/pmv/original.py` est une copie du notebook, découpée en fonctions. Hyperparamètres, initialisation, graine (2), normalisation et boucles d'entraînement sont inchangés.

## Écarts imposés par l'environnement

| Écart | Raison | Impact attendu |
|---|---|---|
| Stats FBref lues dans les fichiers précompilés | `fb_league_stats()` renvoie 403 | Mêmes colonnes, mêmes joueurs. |
| `market_value_euro` renommé en `Market_Value_Euro` | Oubli dans le script publié : son filtre ligne 234 ne peut pas fonctionner tel quel | Aucun. |
| CPU au lieu d'un GPU T4, PyTorch 2.5.1 dans les deux cas | Pas de GPU | Petites différences numériques. |
| Ajout de `pyg-lib` | Requis par `NeighborLoader` dans PyG 2.6 | Aucun. |
| Données Transfermarkt téléchargées en novembre 2026 | Les auteurs les ont récupérées vers début 2025 | 3 nœuds joueurs de moins (révisions des effectifs). |

## Le script publié n'est pas celui qui a produit le graphe des auteurs

La ligne 207 du script joint les stats FBref 2024 aux valeurs Transfermarkt 2022. Or le nombre de joueurs appariés selon la saison Transfermarkt utilisée est le suivant :

| Stats FBref (`season_end_year`) | TM 2019 | TM 2020 | TM 2021 | TM 2022 | TM 2023 | TM 2024 |
|---|---|---|---|---|---|---|
| 2020 | 463 | **348** | 310 | 248 | 194 | 163 |
| 2021 | 330 | 483 | **343** | 296 | 233 | 188 |
| 2022 | 300 | 355 | 482 | **364** | 268 | 231 |
| 2023 | 228 | 276 | 327 | 495 | **354** | 322 |
| 2024 | 181 | 226 | 258 | *341* | **512** | 362 |

Les auteurs ont exactement **512 nœuds de test**, ce qui correspond à TM 2023 et non à TM 2022 (341). Avec le décalage d'une saison pour 2020 à 2023 et TM 2023 pour 2024, on obtient 1 921 nœuds joueurs, contre 1 924 chez les auteurs.

Conséquence : la cible n'a pas la même définition selon le split.
- **Train et validation (2020 à 2023)** : stats de la saison Y-1/Y, valeur à la fin de la saison **suivante** Y/Y+1.
- **Test (2024)** : stats de la saison 2023/24, valeur à la fin de **cette même** saison.

La reproduction de référence utilise donc TM 2023 pour 2024 (`original_tm2024from2023`). La variante fidèle au script publié (`original_tm2024from2022`) est conservée à titre de comparaison.

## Graphe obtenu

| | Auteurs | Reproduction (TM 2023) | Script publié (TM 2022) |
|---|---|---|---|
| `x` | [2044, 33] | [2041, 33] | [1870, 33] |
| `edge_index` | [2, 3307] | [2, 3304] | [2, 3087] |
| Nœuds de test | 512 | 512 | 341 |

## Résultats (MAPE en %, dernière époque journalisée, comme dans le notebook)

| Modèle | Mises à jour | Auteurs (train / val / test) | Reproduction TM 2023 | Script publié TM 2022 |
|---|---|---|---|---|
| GraphSAGE de base | 10 000 | 4,80 / 6,30 / **11 945** | 4,63 / 6,88 / **1 095** | 5,26 / 7,92 / **13 042** |
| + dropout | 10 000 | 7,27 / 6,64 / 9,02 | 7,30 / 6,22 / 9,23 | 7,62 / 6,60 / 6,00 |
| + dropout + sampling | 25 500 | 5,32 / 3,20 / 5,25 | 5,69 / 4,53 / 6,73 | 728,64 / 4,86 / 4,92 |

Les ordres de grandeur sont reproduits, y compris l'explosion de la MAPE de test du modèle de base. Sur les 500 dernières époques du sampling, la MAPE de validation oscille entre 3,3 et 6,4 : les écarts de quelques points entre modèles sont dans le bruit.

## Constat majeur : la MAPE du notebook divise par la prédiction

La fonction est définie comme `mean_absolute_percentage_error(y_true, y_pred)` mais appelée comme `criterion(out[mask], data.y[mask])`. Le dénominateur est donc **la prédiction + 1e-7**, pas la valeur réelle.

Comme la sortie passe par une ReLU, une prédiction peut valoir exactement 0. Le terme d'erreur vaut alors y / 1e-7, soit environ 10⁹ fois la valeur normalisée.

- **Les cibles ne sont jamais nulles** : 0 cible nulle dans chaque split (Transfermarkt ne renvoie aucune valeur à 0 et les valeurs manquantes sont filtrées). L'hypothèse B de l'audit (« cibles nulles ») est donc **réfutée**. La vraie cause, ce sont des **prédictions nulles**.
- Modèle de base, reproduction : **un seul** joueur de test est prédit à 0 (valeur réelle 0,1 M€). Contribution : 0,1 / 180 × 10⁹ / 512 ≈ 1 085 %, soit la quasi-totalité des 1 095 % observés. Script publié : un joueur à 0,8 M€ donne 0,8 / 180 × 10⁹ / 341 ≈ 13 034 %, pour 13 042 % observés.
- À l'initialisation, presque toutes les sorties ReLU sont nulles, d'où une MAPE de départ d'environ moyenne(y) × 10⁹ ≈ 80 millions de %. Les auteurs affichent 78 millions de %.
- Le 728 % d'entraînement du sampling (script publié) a la même origine.
- Optimiser |ŷ - y| / ŷ pousse en outre le modèle à **surestimer**, puisqu'une grande prédiction réduit l'erreur relative.

**La conclusion de l'article (« le modèle de base surapprend, le dropout corrige ») ne tient pas.** L'écart vient d'une prédiction nulle sur un joueur bon marché.

### MAPE correcte (divisée par la valeur réelle), test, même époque

| Modèle | Reproduction TM 2023 | Script publié TM 2022 |
|---|---|---|
| GraphSAGE de base | **12,55 %** | 12,58 % |
| + dropout | 21,64 % | 14,49 % |
| + dropout + sampling | 12,37 % | 8,86 % |

Avec la bonne formule, le modèle de base fait **mieux** que la version avec dropout.

## Autres points confirmés

- **« 10 % des itérations » est faux** : le sampling fait 1 500 époques × 17 mini-lots = **25 500 mises à jour**, contre 10 000 en full batch.
- **Fuite de la cible** : `Market_Value_Euro` est la 2e colonne de `x`. Les prédictions quasi parfaites (erreur d'environ 12 %) s'expliquent par là. Le modèle n'a besoin que de recopier une entrée.
- **Les nœuds équipe n'influencent pas les prédictions** : les arêtes vont du joueur vers l'équipe, et une équipe ne renvoie aucun message.
