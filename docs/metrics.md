# Modification 1 : mesurer correctement (branche `fix/metrics`)

## Ce qui change

Uniquement la **mesure**. Le graphe, les features (fuite de la cible comprise), l'architecture et les hyperparamètres restent ceux du notebook.

| Avant (notebook) | Après | Pourquoi |
|---|---|---|
| MAPE divisée par la **prédiction** | MAPE divisée par la **valeur réelle**, plus MAE et erreur médiane en M€, RMSLE, R² | La MAPE du notebook explose dès qu'une sortie ReLU vaut 0 (voir [reproduction.md](reproduction.md)). Une seule métrique relative masque les erreurs en euros sur les joueurs chers. |
| Une graine (2) | 5 graines (0 à 4), moyenne ± écart type | Les écarts entre modèles doivent dépasser la variabilité due à l'initialisation. |
| Dernière époque rapportée | Checkpoint ayant la meilleure MAPE de validation, sur le même nombre d'époques | Le test ne doit jamais servir à choisir. Le notebook rapporte une époque arbitraire, la dernière. |
| Normalisation et `y / max` calculés sur tous les nœuds, test compris | Calculés sur les nœuds de la période d'entraînement (années < 2023) | Ne rien apprendre de la validation ni du test. |
| Évaluation par sous-graphes échantillonnés (variante sampling) | Inférence sur le graphe complet | Évaluation déterministe. Sans effet ici, puisqu'un nœud joueur a au plus un voisin entrant. |

Le sens de la perte d'entraînement est un défaut du *modèle*, pas de la mesure. Il est donc évalué séparément : `--loss notebook` (perte d'origine, divisée par la prédiction) contre `--loss mape` (divisée par la valeur réelle).

> Note de méthode : un premier essai avec arrêt anticipé (patience de 1 000 époques) coupait 4 graines sur 5 du modèle avec dropout à l'époque 1 000. Avec la perte d'origine, le modèle surestime longtemps avant de converger. La sélection du checkpoint est donc conservée, mais sans arrêt anticipé.

## Résultats (test 2024, 512 joueurs, 5 graines)

```bash
uv run python -m pmv.eval_original --data-dir data/processed/original_tm2024from2023 --variant base --loss notebook
uv run python -m pmv.summarize results/metrics/original_eval
```

| Modèle | Perte | MAE (M€) | MédAE (M€) | RMSLE | R² | MAPE (%) | Prédictions nulles |
|---|---|---|---|---|---|---|---|
| Base | notebook | 0,81 ± 0,13 | 0,24 ± 0,06 | 0,61 ± 0,28 | 0,99 ± 0,01 | 8,61 ± 1,66 | 1,2 ± 1,1 |
| + dropout | notebook | 0,24 ± 0,06 | 0,18 ± 0,07 | 0,22 ± 0,06 | 1,00 ± 0,00 | 11,22 ± 4,83 | 0 |
| + sampling | notebook | 0,21 ± 0,10 | 0,16 ± 0,11 | 0,16 ± 0,05 | 1,00 ± 0,00 | 7,51 ± 3,58 | 0 |
| Base | mape | 0,82 ± 0,19 | 0,24 ± 0,06 | 0,89 ± 0,25 | 0,99 ± 0,01 | 6,13 ± 0,82 | 2,4 ± 1,3 |
| + dropout | mape | 0,42 ± 0,25 | 0,28 ± 0,18 | 0,07 ± 0,01 | 1,00 ± 0,00 | 3,65 ± 1,07 | 0 |
| + sampling | mape | 0,39 ± 0,27 | 0,24 ± 0,17 | 0,08 ± 0,01 | 1,00 ± 0,00 | 3,79 ± 1,17 | 0 |

Pour situer : la valeur médiane des 512 joueurs de test est de 13,5 M€.

## Lecture

1. **Avec la fuite, tous les modèles sont quasi parfaits** (R² de 0,99 à 1,00, erreur médiane inférieure à 0,3 M€). Ils recopient `Market_Value_Euro`, présente dans leurs propres features. Comparer les variantes dans ces conditions n'a pas de sens pour juger de leur capacité à *estimer* une valeur.
2. **Le classement des variantes dépend de la métrique et de la graine.** Avec la perte d'origine, la MAPE place le sampling devant la base, elle-même devant le dropout, mais les intervalles se chevauchent largement (dropout : 11,2 ± 4,8). La MAE place au contraire dropout et sampling nettement devant la base. La conclusion de l'article (« le dropout corrige un surapprentissage ») n'est pas soutenue.
3. **Le modèle de base produit encore 1 à 2 prédictions exactement nulles par graine.** C'est un effet de la ReLU en sortie, qui peut « mourir » sur les joueurs bon marché. Ça explique sa RMSLE plus élevée. Le dropout et la perte corrigée l'atténuent.
4. **Corriger la perte améliore la MAPE**, ce qui est attendu puisqu'on optimise directement cette métrique, sans changer le constat de fond.

Prochaine étape : retirer la valeur des features (`fix/target-leakage`) et mesurer ce que le modèle sait réellement faire.
