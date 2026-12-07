# Modification 6 : visualisations (branche `feat/figures`)

Le tutoriel ne montrait qu'une courbe de perte. Les figures ci-dessous servent au rapport, aux slides et au README. Elles sont générées à partir des métriques de `results/metrics/` et des prédictions de `results/predictions/` (non versionnées, à régénérer avec `pmv.experiment` et `pmv.baselines`).

```bash
uv run python -m pmv.figures
```

| Fichier | Message |
|---|---|
| `results/figures/results_mae.png` | Comparaison de tous les modèles sur 2024 et 2025. GINE est le meilleur modèle sans valeur passée ; le gradient boosting avec la valeur t-1 reste le meilleur au global. Le modèle original corrigé fait pire que la constante. |
| `results/figures/pred_vs_true.png` | Pourquoi les résultats du tutoriel sont trompeurs : avec la valeur dans les features, les prédictions sont sur la diagonale. Sans fuite, GINE est plus dispersé mais réellement prédictif (R² 0,70). |
| `results/figures/newcomers_r2.png` | Le graphe aide surtout les joueurs sans historique (environ 38 %) : GINE a le meilleur R² sur les nouveaux arrivants, la valeur t-1 domine pour les autres. |
| `results/figures/error_by_position_age.png` | Où GINE se trompe : l'erreur dépend peu du poste mais est nettement plus forte chez les 21 ans et moins (0,70 contre 0,33 à 0,46). La valeur d'un jeune dépend de son potentiel, que les stats d'une saison captent mal. |
| `results/figures/over_under_valued.png` | Les plus gros écarts (joueurs valant au moins 5 M€). Sous-estimés : surtout des joueurs chers qui ont très peu joué cette saison (Andrey Santos 8 minutes, Schade 333, Ünal 328, Nkunku 443 après sa blessure) ou très jeunes (Mainoo, 19 ans). Surestimés : beaucoup de joueurs de Burnley et Luton (relégués), et Pascal Groß, très productif mais âgé de 32 ans, ce que Transfermarkt pénalise plus que le modèle. |

## Choix de présentation

- Bleu pour les GNN, gris pour les autres modèles, afin de repérer le graphe d'un coup d'œil.
- Erreurs en échelle log quand les valeurs vont de 25 000 € à 180 M€ : sinon les gros transferts écrasent tout.
- Barres d'erreur = écart type sur 5 graines.
- Les noms de joueurs n'apparaissent que dans les images (pas de fichier de prédictions versionné).
