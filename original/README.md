# Code original (non modifié)

Ce dossier contient le code du tutoriel sur lequel ce projet se base, conservé tel quel à des fins académiques de reproduction et de critique.

- **Article** : Dimopoulos et Veliz, « Here We Go! Predicting Transfer Market Valuations of Premier League Footballers », Stanford CS224W, Medium, 20 février 2025.
- **Auteurs du code** : les auteurs de l'article. Tout le mérite du contenu de ce dossier leur revient.

## Fichiers

| Fichier | Rôle |
|---|---|
| `CS224WProject.ipynb` | Notebook Colab : construction du graphe PyG, trois variantes de GraphSAGE, sorties d'exécution des auteurs incluses. |
| `player_data_preprocessing.R` | Collecte FBref et Transfermarkt avec worldfootballR, puis export CSV. |

Seule modification : le notebook a été renommé de `Copie de CS224WProject.ipynb` en `CS224WProject.ipynb`. Son contenu (code, sorties et métadonnées Colab) est identique octet pour octet au fichier reçu.

## Licence

Aucune licence n'accompagne ce code. Il n'est donc **pas** couvert par la licence MIT du dépôt. Il est reproduit uniquement pour permettre la comparaison avec mes modifications, avec crédit explicite aux auteurs. Si vous êtes l'un des auteurs et souhaitez son retrait, ouvrez une issue.

## Remarques

Ce code ne s'exécute plus tel quel. Les problèmes relevés sont détaillés dans le README principal et dans le rapport, par exemple :
- `fb_league_stats` renvoie aujourd'hui une erreur 403 (FBref bloque le scraping) ;
- dans le script R, la colonne `market_value_euro` n'est jamais renommée en `Market_Value_Euro`, que la ligne 234 utilise pourtant, et `teams_preprocessed` (ligne 251) n'est jamais défini ;
- la ligne 207 joint les statistiques 2024 aux valeurs Transfermarkt 2022 ;
- les chemins pointent vers `/content/` (Colab).
