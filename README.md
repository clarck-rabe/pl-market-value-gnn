# pl-market-value-gnn

Prédire la valeur marchande Transfermarkt des joueurs de Premier League avec des Graph Neural Networks.

Ce dépôt part du tutoriel Stanford CS224W « Here We Go! Predicting Transfer Market Valuations of Premier League Footballers » (Dimopoulos et Veliz, 2025). Il le **reproduit**, le **critique** (les bons résultats annoncés viennent d'une fuite de la cible), puis l'**adapte** : nouveau graphe avec les statistiques de performance, modèle GINE qui utilise les attributs d'arête, baselines tabulaires et test sur une saison jamais vue (2024/25). Projet réalisé pour un cours sur les GNN à l'EPITA.

**En bref**

- Le modèle original, une fois la fuite retirée, fait **moins bien qu'une constante** (MAE de 17,9 M€ contre 15,0).
- Le nouveau graphe avec GINE ramène l'erreur à **7,7 M€** (R² 0,70) en 2024, et le résultat tient en 2025 (7,7 M€, R² 0,61).
- Un gradient boosting qui connaît la **valeur de l'an passé** reste meilleur au global (6,0 M€). Le graphe est surtout utile pour les **joueurs sans historique** en Premier League (environ 38 % des joueurs).

## 1. Le problème

Pour chaque joueur et chaque saison, on veut prédire sa valeur Transfermarkt en fin de saison à partir de ce qu'il a fait sur le terrain (statistiques FBref) et de son contexte (son club, sa saison précédente). C'est une **régression sur les nœuds** d'un graphe.

Le tutoriel construit un graphe joueurs et équipes et entraîne GraphSAGE. Il annonce de bonnes performances, mais :

| Problème | Conséquence | Détail |
|---|---|---|
| La valeur à prédire est dans les features (`x`) | Le modèle recopie la cible | [docs/leakage.md](docs/leakage.md) |
| MAPE appelée avec les arguments inversés, prédictions à 0 € par la ReLU | MAPE de test de 11 945 % publiée pour le modèle de base, chiffres non comparables | [docs/metrics.md](docs/metrics.md) |
| Saisons FBref et Transfermarkt décalées, appariement par nom exact | Environ 35 % des joueurs perdus, cible incohérente entre train et test | [docs/season_alignment.md](docs/season_alignment.md) |
| Attributs d'arête construits mais jamais utilisés, arêtes dirigées | Le modèle ne voit aucune statistique de performance | [docs/new_graph.md](docs/new_graph.md) |
| Aucune baseline | Impossible de savoir ce que le graphe apporte | [docs/baselines.md](docs/baselines.md) |

## 2. Données et graphe

- **FBref** (via worldfootballR) : statistiques individuelles de Premier League, saisons 2019/20 à 2024/25.
- **Transfermarkt** (via worldfootballR) : dernière valeur estimée de chaque joueur pour chaque saison.
- Appariement par identifiant Transfermarkt, nom normalisé, club et année de naissance : 97 à 99,8 % des joueurs FBref trouvent leur valeur.

Les données ne sont **pas versionnées** (conditions d'usage, voir plus bas). [data/README.md](data/README.md) explique comment les obtenir et liste les problèmes de qualité relevés.

```mermaid
graph LR
    P1["Joueur, saison t-1<br/>âge, poste, minutes, buts,<br/>xG, passes, progression..."]
    P2["Joueur, saison t<br/>(cible : log valeur)"]
    T1["Club A, saison t<br/>somme des stats<br/>de ses joueurs"]
    T2["Club B, saison t"]
    P1 <-->|"évolution des stats"| P2
    P2 <-->|"stats du joueur<br/>dans ce club"| T1
    P2 <-->|"transfert en cours<br/>de saison"| T2
```

| | Graphe original | Nouveau graphe |
|---|---|---|
| Nœud joueur | `Nom_Année` | Identifiant Transfermarkt et saison |
| Features joueur | Année de naissance, poste, **valeur (fuite)** | Âge, poste, nombre de clubs, 15 statistiques de comptage, 7 statistiques par 90 minutes |
| Arêtes | Dirigées | Bidirectionnelles |
| Attributs d'arête | Ignorés | Utilisés par GINE |
| Cible | Valeur / max, sortie ReLU | log(1 + valeur), sortie linéaire, perte L1 |
| Information future | Toutes les saisons visibles | Pour prédire la saison S, seules les saisons ≤ S sont visibles |

Taille : 3 327 nœuds, 9 936 arêtes, 51 features par nœud, 23 attributs par arête.

## 3. Modifications et justifications

Une branche et une documentation par modification. Les modifications 1 à 3 relèvent de la **critique** (mesurer honnêtement ce que fait le modèle original), les modifications 4 à 6 de l'**adaptation**.

| # | Branche | Ce qui change | Pourquoi |
|---|---|---|---|
| 0 | tag `v0.1-repro` | Reproduction fidèle, défauts compris | Avoir un point de départ comparable à l'article |
| 1 | `fix/metrics` | MAE, MédAE, RMSLE, R², MAPE divisée par la vraie valeur, 5 graines, checkpoint choisi sur la validation | Les chiffres de l'article dépendaient d'un bug de métrique et d'une seule graine |
| 2 | `fix/target-leakage` | Retrait de la valeur des features | Le modèle recevait la réponse |
| 3 | `fix/season-alignment` | Saisons réalignées, appariement par club et année de naissance | La cible du test ne correspondait pas à celle du train |
| 4 | `feat/player-features-graph` | Nouveau graphe, MLP, GraphSAGE et GINE, test sur 2025 | Donner au modèle la performance des joueurs et utiliser les attributs d'arête |
| 5 | `feat/baselines` | Constante, Ridge, gradient boosting, analyse nouveaux arrivants | Vérifier que le graphe apporte quelque chose |
| 6 | `feat/figures` | Figures de résultats et d'analyse d'erreur | Montrer où le modèle se trompe |

Choix assumés :

- **Cible en log et perte L1** : les valeurs vont de 25 000 € à 180 M€. En euros bruts, quelques stars dominent la perte.
- **R² et MAE plutôt que MAPE** : une erreur de 2 M€ sur un joueur à 0,5 M€ donne une MAPE de 400 %, qui écrase tout le reste.
- **Hyperparamètres choisis sur la validation 2023 uniquement**, puis figés avant de regarder 2024 et 2025.

## 4. Résultats

MAE en M€ / R², moyenne sur 5 graines. Test 2024 : entraînement 2020 à 2022, validation 2023. Holdout 2025 : entraînement 2020 à 2023, validation 2024, saison jamais utilisée pendant le développement.

| Modèle | Test 2024 | Holdout 2025 |
|---|---|---|
| Constante (médiane) | 15,03 / -0,21 | 14,90 / -0,21 |
| Modèle original corrigé (sans fuite, réaligné) | 17,91 / -0,59 | non évalué |
| MLP (sans graphe) | 10,44 / -0,02 | 9,02 / 0,47 |
| GraphSAGE (nouveau graphe) | 12,05 / -0,76 | 9,54 / -0,15 |
| Gradient boosting + stats de la saison t-1 | 8,54 / 0,59 | 8,14 / 0,53 |
| **GINE (nouveau graphe, attributs d'arête)** | **7,72 / 0,70** | **7,73 / 0,61** |
| Gradient boosting + valeur t-1 | 6,02 / 0,78 | 6,04 / 0,74 |

![Comparaison des modèles](results/figures/results_mae.png)

Ce qu'il faut retenir :

1. **Les bons résultats du tutoriel viennent de la fuite.** Avec la valeur dans les features, les prédictions sont sur la diagonale. Sans elle, le modèle original n'apprend rien d'utile.

   ![Prédit contre réel](results/figures/pred_vs_true.png)

2. **Le graphe aide, à condition d'utiliser les attributs d'arête.** GINE bat le MLP et le gradient boosting qui connaît la saison précédente. GraphSAGE, qui moyenne les voisins sans savoir ce que le joueur a fait dans chaque club, fait moins bien que le MLP.
3. **Le graphe sert surtout aux nouveaux arrivants.** Pour un joueur sans historique, GINE a le meilleur R² (0,61 en 2024, 0,58 en 2025). Pour les autres, la valeur de l'an passé domine.

   ![Nouveaux arrivants et joueurs déjà présents](results/figures/newcomers_r2.png)

4. **Les jeunes sont les plus difficiles** : l'erreur médiane en log est de 0,70 chez les 21 ans et moins, contre 0,33 à 0,46 pour les autres âges. Voir [docs/figures.md](docs/figures.md).

## 5. Installation et usage

Prérequis : Python 3.10 à 3.12, [uv](https://docs.astral.sh/uv/), et R 4.2 ou plus pour la collecte (voir [scripts/README.md](scripts/README.md)). Tout tourne sur CPU.

```bash
uv sync                                   # environnement figé par uv.lock
uv run pytest                             # tests
uv run pre-commit install                 # ruff et black avant chaque commit

# 1. données (R)
Rscript scripts/collect_data.R            # télécharge FBref et Transfermarkt dans data/raw/
Rscript scripts/preprocess_original.R 2023

# 2. reproduction et critique du modèle original
uv run python -m pmv.original --data-dir data/processed/original_tm2024from2023 --variant base
uv run python -m pmv.eval_original --data-dir data/processed/original_tm2024from2023 \
    --variant base --loss notebook --no-leak

# 3. jeu réaligné, nouveau graphe, baselines
uv run python -m pmv.data
uv run python -m pmv.experiment --model gine --protocol test      # ou mlp, sage ; ou --protocol holdout
uv run python -m pmv.baselines --protocol test
uv run python -m pmv.subgroups
uv run python -m pmv.summarize results/metrics/new_graph
uv run python -m pmv.figures
```

Chaque document de [docs/](docs/) donne les commandes exactes de son étape. La grille complète est déterministe : relancée, elle redonne des fichiers de métriques identiques octet pour octet.

Arborescence :

```
original/    code des auteurs, tel quel (voir original/README.md)
scripts/     collecte et prétraitement des données (R, worldfootballR)
src/pmv/     paquet Python : données, graphe, modèles, entraînement, évaluation, figures
data/        instructions pour obtenir les données (non versionnées)
results/     métriques (CSV) et figures
docs/        une note par modification
tests/       tests pytest
```

## 6. Limites

- **La cible est une estimation communautaire** (Transfermarkt), pas un prix de transfert. Le modèle apprend à imiter Transfermarkt.
- **Peu de données** : environ 550 joueurs par saison et 3 saisons d'entraînement. Les hyperparamètres ont été peu explorés (seul le taux d'apprentissage a été choisi).
- **Une seule ligue.** Les joueurs qui arrivent d'un autre championnat n'ont pas d'historique dans le graphe.
- **Les jeunes sont mal prédits** : leur valeur dépend d'un potentiel que les statistiques d'une saison captent mal.
- **Le modèle original corrigé n'a pas été évalué sur 2025**, car il n'apportait rien dès 2024.
- **Un modèle hybride** (GINE pour les nouveaux arrivants, gradient boosting avec la valeur t-1 pour les autres) serait la suite logique. Il n'a pas été testé.

## 7. Références

- G. R. Dimopoulos et E. Veliz, « Here We Go! Predicting Transfer Market Valuations of Premier League Footballers », Stanford CS224W, Medium, février 2025.
- W. Hamilton, R. Ying, J. Leskovec, « Inductive Representation Learning on Large Graphs » (GraphSAGE), NeurIPS 2017.
- K. Xu, W. Hu, J. Leskovec, S. Jegelka, « How Powerful are Graph Neural Networks? » (GIN), ICLR 2019.
- W. Hu et al., « Strategies for Pre-training Graph Neural Networks » (GINE, GIN avec attributs d'arête), ICLR 2020.
- M. Fey et J. E. Lenssen, « Fast Graph Representation Learning with PyTorch Geometric », 2019.
- J. Zivkovic, [worldfootballR](https://github.com/JaseZiv/worldfootballR).

## 8. Crédits et différences

Le code original appartient à ses auteurs. Il est conservé **sans modification** dans [original/](original/), avec crédit, pour permettre la comparaison. Il n'est accompagné d'aucune licence et n'est donc pas couvert par celle de ce dépôt.

Tout le reste de ce dépôt est réécrit. Différences principales avec l'original :

- code Python organisé en paquet (`src/pmv/`) au lieu d'un notebook Colab, avec tests, versions figées et scripts exécutables en ligne de commande ;
- script R de collecte réécrit (le script original ne s'exécute plus : erreur 403 sur FBref, colonnes non renommées, objet non défini) ;
- métriques, protocole d'évaluation et sélection du modèle corrigés ;
- fuite de la cible retirée ;
- saisons réalignées et appariement des noms fiabilisé ;
- nouveau graphe, nouveau modèle (GINE), baselines, test sur 2025 et figures.

## 9. Sources et conditions d'utilisation des données

- **FBref** (Sports Reference) : statistiques lues depuis les fichiers précompilés de `JaseZiv/worldfootballR_data`. Les conditions d'utilisation de Sports Reference limitent la réutilisation et la redistribution de leurs données.
- **Transfermarkt** : valeurs récupérées avec worldfootballR, une seule fois grâce à un cache local. Les conditions d'utilisation de Transfermarkt encadrent l'extraction automatisée.

Pour ces raisons, **aucune donnée brute ni prédiction par joueur n'est versionnée**. Le dépôt ne contient que du code, des métriques agrégées et des figures. Ces données sont utilisées dans un cadre strictement académique.

## Licence

Code de ce dépôt : MIT (voir [LICENSE](LICENSE)). Le contenu de [original/](original/) n'est pas couvert par cette licence.
