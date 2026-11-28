# Scripts de collecte et de prétraitement (R)

| Script | Rôle |
|---|---|
| `collect_data.R` | Télécharge les données brutes FBref et Transfermarkt dans `data/raw/` (cache local : un fichier déjà présent n'est pas retéléchargé). |
| `preprocess_original.R` | Réimplémente fidèlement le prétraitement des auteurs, défauts compris, pour la reproduction. |

## Prérequis

- **R 4.2 ou plus récent.** La version de worldfootballR utilisée emploie le placeholder de pipe `_`, introduit dans R 4.2.
- Bibliothèques système (Ubuntu) : `sudo apt install libcurl4-openssl-dev libssl-dev libxml2-dev`
- worldfootballR, figé sur le commit `2271069b28` (version 0.6.8.0001, août 2025) :

```r
install.packages(c("remotes", "dplyr"))
remotes::install_github("JaseZiv/worldfootballR@2271069b28")
```

> Note : le développement a été fait sous R 4.1.2 avec une copie locale de worldfootballR dont une seule ligne (`R/player_market_values.R`, ligne 35) a été réécrite sans le placeholder `_`, de façon strictement équivalente. Avec R 4.2 ou plus, aucun patch n'est nécessaire.

## Usage

Depuis la racine du dépôt :

```bash
Rscript scripts/collect_data.R
Rscript scripts/preprocess_original.R 2023   # graphe des auteurs (512 nœuds de test)
Rscript scripts/preprocess_original.R 2022   # script publié, ligne 207 (341 nœuds de test)
```

L'argument indique la saison Transfermarkt (`start_year`) jointe aux statistiques FBref 2024. Voir [docs/reproduction.md](../docs/reproduction.md).

## Sources et conditions d'usage

- **FBref** (Sports Reference) : les statistiques sont lues depuis les fichiers précompilés du dépôt `JaseZiv/worldfootballR_data` via `load_fb_big5_advanced_season_stats()`. Le scraping direct (`fb_league_stats()`) renvoie aujourd'hui une erreur 403. Les conditions d'utilisation de Sports Reference limitent la réutilisation et la redistribution de leurs données : elles ne sont donc pas versionnées ici.
- **Transfermarkt** : les valeurs sont récupérées avec `tm_player_market_values()`, une page par club et par saison, une seule fois grâce au cache. Les conditions d'utilisation de Transfermarkt encadrent l'extraction automatisée : les données ne sont pas redistribuées et le volume de requêtes est réduit au minimum.
