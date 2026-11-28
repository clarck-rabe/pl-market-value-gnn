# pl-market-value-gnn

Prédiction de la valeur marchande Transfermarkt des joueurs de Premier League avec des Graph Neural Networks.

Ce dépôt reproduit puis corrige et étend le tutoriel Stanford CS224W « Here We Go! Predicting Transfer Market Valuations of Premier League Footballers » (Dimopoulos et Veliz, 2025). Projet réalisé dans le cadre d'un cours sur les GNN à l'EPITA.

> Travail en cours. Le code original des auteurs se trouve, non modifié, dans [original/](original/).

## Arborescence

```
original/    code des auteurs, tel quel (voir original/README.md)
scripts/     collecte des données (R, worldfootballR)
src/pmv/     paquet Python : données, graphe, modèles, entraînement, évaluation
data/        instructions pour obtenir les données (les données ne sont pas versionnées)
notebooks/   analyses exploratoires
results/     tableaux et figures
report/      rapport et slides
tests/       tests pytest
docs/        notes et documentation
```

## Licence

Code de ce dépôt : MIT (voir [LICENSE](LICENSE)). Le contenu de [original/](original/) n'est pas couvert par cette licence.
