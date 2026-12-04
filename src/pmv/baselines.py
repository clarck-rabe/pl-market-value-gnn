"""Non-graph baselines on exactly the same player features and splits (branch feat/baselines).

Models: constant (training median), Ridge, gradient boosting (HistGradientBoosting,
absolute-error loss). All predict log(1 + value).

Feature sets:
  * player : the player-node features of the new graph (same as the MLP)
  * lag    : player + the same features for the player's previous season (what a GNN
             can read through the t-1 <-> t edge), 0 and a flag when there is none
  * prev   : player + last season's market value (same ablation as --prev-value)

Usage:
    python -m pmv.baselines --protocol test
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from pmv.experiment import PROTOCOLS, save_predictions
from pmv.graph import build_graph, split_view
from pmv.metrics import regression_metrics


def player_table(graph, protocol: str) -> pd.DataFrame:
    """One row per player-season up to the test season, features standardised on train."""
    fit_until, _, test_year = PROTOCOLS[protocol]
    d = split_view(graph, test_year, test_year, fit_until)
    cols = [i for i, n in enumerate(graph.feature_names) if not n.startswith("team_")]
    cols = [i for i in cols if graph.feature_names[i] != "is_team"]
    p = d.tm_id >= 0
    df = pd.DataFrame(d.x[p][:, cols].numpy(), columns=[graph.feature_names[i] for i in cols])
    df["tm_id"], df["year"], df["y"] = d.tm_id[p].numpy(), d.year[p].numpy(), d.y[p].numpy()
    return df


def add_lag(df: pd.DataFrame, features: list[str]) -> list[str]:
    lag = df[["tm_id", "year"] + features].copy()
    lag["year"] += 1
    lag = lag.rename(columns={f: f"lag_{f}" for f in features})
    merged = df.merge(lag, on=["tm_id", "year"], how="left")
    merged["has_lag"] = merged[f"lag_{features[0]}"].notna().astype(float)
    for c in lag.columns[2:]:
        df[c] = merged[c].fillna(0).values
    df["has_lag"] = merged["has_lag"].values
    return features + list(lag.columns[2:]) + ["has_lag"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--protocol", choices=list(PROTOCOLS), default="test")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--aligned", type=Path, default=Path("data/processed/aligned"))
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--out", type=Path, default=Path("results/metrics/baselines"))
    args = ap.parse_args(argv)
    fit_until, val_year, test_year = PROTOCOLS[args.protocol]
    args.out.mkdir(parents=True, exist_ok=True)

    for feat_set in ("player", "lag", "prev"):
        graph = build_graph(args.aligned, args.raw, prev_value=feat_set == "prev")
        df = player_table(graph, args.protocol)
        features = [c for c in df.columns if c not in ("tm_id", "year", "y")]
        if feat_set == "lag":
            features = add_lag(df, features)
        tr, va, te = df[df.year <= fit_until], df[df.year == val_year], df[df.year == test_year]

        def evaluate(pred_log, seed):
            y, p = np.expm1(te["y"].values), np.expm1(pred_log)
            preds = pd.DataFrame({"tm_id": te["tm_id"].values, "year": test_year,
                                  "true_eur": y, "pred_eur": p, "seed": seed})  # fmt: skip
            row = {"seed": seed, **{f"test_{k}": v for k, v in regression_metrics(y, p).items()}}
            return row, preds

        models = {}
        if feat_set == "player":  # the constant does not depend on the features
            models["median"] = lambda seed: np.full(len(te), tr["y"].median())
        # Ridge: alpha chosen on the validation season
        alphas = [0.1, 1, 10, 100, 1000]
        val_err = [np.abs(Ridge(alpha=a).fit(tr[features], tr["y"]).predict(va[features])
                          - va["y"]).mean() for a in alphas]  # fmt: skip
        best_alpha = alphas[int(np.argmin(val_err))]
        models["ridge"] = (
            lambda seed: Ridge(alpha=best_alpha).fit(tr[features], tr["y"]).predict(te[features])
        )
        models["hgb"] = (
            lambda seed: HistGradientBoostingRegressor(
                loss="absolute_error", learning_rate=0.05, max_iter=500, random_state=seed
            )
            .fit(tr[features], tr["y"])
            .predict(te[features])
        )

        for name, predict_fn in models.items():
            seeds = args.seeds if name == "hgb" else [0]  # median and ridge are deterministic
            results = [evaluate(predict_fn(s), s) for s in seeds]
            tag = f"{args.protocol}__{name}__{feat_set}"
            pd.DataFrame([r for r, _ in results]).to_csv(args.out / f"{tag}.csv", index=False)
            save_predictions(pd.concat([p for _, p in results]), tag)
            m = pd.DataFrame([r for r, _ in results])
            extra = f" (alpha={best_alpha})" if name == "ridge" else ""
            print(f"{tag:28s} MAE {m.test_mae_meur.mean():6.2f}  RMSLE {m.test_rmsle.mean():.3f}"
                  f"  R2 {m.test_r2.mean():6.3f}{extra}")  # fmt: skip


if __name__ == "__main__":
    main()
