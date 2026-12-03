# Modification 2 : retirer la fuite de la cible (branche `fix/target-leakage`)

## Ce qui change

Dans le notebook, les features d'un nœud joueur sont `[Born, Market_Value_Euro, Pos]`, alors que la cible est `Market_Value_Euro / max`. Le modèle reçoit donc la réponse en entrée. L'option `--no-leak` supprime cette colonne de `x`. **Rien d'autre ne change** : même graphe, mêmes arêtes, même modèle, même protocole que dans [metrics.md](metrics.md).

```bash
uv run python -m pmv.eval_original --data-dir data/processed/original_tm2024from2023 \
    --variant base --loss notebook --no-leak
uv run python -m pmv.summarize results/metrics/no_leak
```

Après correction, le modèle ne dispose plus que de l'année de naissance et du poste (entier ordinal) du joueur et de ses nœuds des saisons précédentes. En effet, les statistiques individuelles ne sont que dans `edge_attr`, jamais passé au modèle, et les nœuds équipe n'envoient aucun message (arêtes dirigées du joueur vers l'équipe).

## Résultats (test 2024, 512 joueurs, 5 graines)

| Modèle | Perte | MAE (M€) | MédAE (M€) | RMSLE | R² | MAPE (%) | Prédictions nulles (sur 512) |
|---|---|---|---|---|---|---|---|
| *Référence : valeur médiane du train (12,5 M€) pour tous* | | *15,15* | *9,75* | *1,46* | *-0,13* | *426* | *0* |
| Base | notebook | 19,84 ± 0,69 | 13,29 ± 1,09 | 13,28 ± 1,62 | -0,68 ± 0,10 | 209 ± 134 | 347 ± 88 |
| + dropout | notebook | 19,94 ± 0,79 | 13,41 ± 1,09 | 13,68 ± 2,06 | -0,70 ± 0,11 | 209 ± 134 | 370 ± 114 |
| + sampling | notebook | 19,83 ± 1,65 | 13,71 ± 1,36 | 12,04 ± 3,62 | -0,61 ± 0,24 | 316 ± 190 | 302 ± 164 |
| Base | mape | 19,42 ± 0,79 | 12,32 ± 0,74 | 11,07 ± 3,73 | -0,71 ± 0,08 | 99 ± 11 | 256 ± 161 |
| + dropout | mape | 18,95 ± 0,25 | 11,84 ± 0,23 | 6,26 ± 2,89 | -0,65 ± 0,02 | 95 ± 3 | 83 ± 66 |
| + sampling | mape | 18,99 ± 0,17 | 11,84 ± 0,20 | 3,48 ± 1,10 | -0,66 ± 0,02 | 93 ± 2 | 15 ± 18 |

Avec fuite (rappel, [metrics.md](metrics.md)) : MAE de 0,2 à 0,8 M€, R² de 0,99 à 1,00.

La référence constante est calculée à part (médiane des valeurs 2020 à 2022). Elle sera intégrée au code dans la branche `feat/baselines`.

## Lecture

1. **Effondrement total.** Sans la fuite, les trois variantes font **moins bien qu'une constante** : MAE d'environ 19 à 20 M€ contre 15 M€, et R² négatif d'environ -0,7. La qualité des résultats de l'article venait entièrement de la valeur présente dans les features.
2. **Avec la perte d'origine, le modèle n'apprend rien.** Pour 14 entraînements sur 15, le meilleur checkpoint de validation est celui de l'**époque 0**. La perte divisée par la prédiction pousse les sorties ReLU vers 0 : 300 à 370 joueurs sur 512 sont prédits à exactement 0 €.
3. **La MAPE n'est pas une bonne perte.** Même dans le bon sens, elle récompense les sous-estimations : prédire 0 coûte au plus 100 %, alors qu'une surestimation n'est pas bornée. D'où une MAPE plafonnée vers 95 % et de nombreuses prédictions nulles. C'est pourquoi la suite utilise une cible en log avec une perte L1 ou MSE.
4. **Le dropout et le sampling ne changent rien de fondamental.** Les écarts entre variantes (moins de 1 M€ de MAE) sont faibles devant l'écart à la référence.

**Conclusion** : la correction de la fuite et l'ajout des statistiques de performance ne peuvent pas être séparés. Le modèle original n'a aucune information sur la performance du joueur. Les branches suivantes réalignent les saisons (`fix/season-alignment`), puis donnent au modèle les statistiques individuelles dans un graphe bidirectionnel (`feat/player-features-graph`).
