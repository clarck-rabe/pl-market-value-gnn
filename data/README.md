# Données

Les données ne sont **pas versionnées** (conditions d'usage de FBref et Transfermarkt). Pour les obtenir, voir [scripts/README.md](../scripts/README.md).

```
data/
  raw/                      sorties brutes de scripts/collect_data.R, jamais modifiées
    fbref/
      fbref_pl_players_standard.csv   stats individuelles, Premier League, saisons 2019 à 2025
      fbref_pl_teams_standard.csv     stats d'équipe (lignes "team" et "opponent")
    transfermarkt/
      tm_england_<Y>.csv              valeurs des effectifs, start_year = Y (2019 à 2024)
    PROVENANCE.txt                    date de téléchargement et versions
  processed/                sorties des scripts de prétraitement
    original_tm2024from<Y>/   reproduction du pipeline des auteurs (scripts/preprocess_original.R)
    aligned/                  jeu corrigé (python -m pmv.data), voir docs/season_alignment.md
```

## Conventions de saison (vérifiées)

| Source | Paramètre | Saison désignée | Exemple |
|---|---|---|---|
| FBref | `season_end_year = 2024` | 2023/24 | |
| Transfermarkt | `start_year = 2023` | 2023/24 | clubs : Luton, Burnley, Sheffield United |

Sur Transfermarkt, la valeur affichée pour une saison passée est la **dernière estimation de cette saison**. Vérification : Cole Palmer apparaît avec 80 M€ chez Manchester City et chez Chelsea pour `start_year = 2023`, ce qui correspond à son estimation du 27/05/2024 (55 M€ le 14/03/2024, 90 M€ le 01/10/2024).

## Qualité des données brutes (téléchargement du 28/11/2026)

- FBref joueurs : 508 à 580 lignes par saison, aucun doublon (Player, Squad, Season_End_Year). 64 cas de joueurs ayant joué pour deux clubs la même saison. Quelques valeurs manquantes : `Born` (4), statistiques xG et de progression (3).
- FBref équipes : 20 équipes par saison. **Attention** : la saison 2024/25 du fichier précompilé s'arrête à la 7e journée (instantané d'octobre 2024), alors que les stats joueurs 2024/25 sont complètes.
- Transfermarkt : 775 à 855 joueurs par saison, **aucune valeur nulle**, 51 à 129 valeurs manquantes par saison (surtout des jeunes). Les noms en double correspondent presque tous au même joueur listé dans deux clubs (transfert ou prêt, même URL et même valeur). Seul vrai homonyme : Ben Davies (2020 et 2021).
- Appariement par nom exact FBref et Transfermarkt : environ 65 % des joueurs FBref trouvent une valeur avec la correspondance de saisons des auteurs, contre environ 92 % avec la bonne correspondance. Avec l'appariement par nom et club de `pmv.data`, le taux monte à 97 à 99 % (voir [docs/season_alignment.md](../docs/season_alignment.md)).
