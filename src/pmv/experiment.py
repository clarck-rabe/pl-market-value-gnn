"""Train and evaluate a model on the new graph (branch feat/player-features-graph).

Two protocols, same hyperparameters:
  * test    : train 2020-2022, validation 2023, test 2024 (comparable with the authors)
  * holdout : train 2020-2023, validation 2024, test 2025 (season never used before)

To predict season S the model only sees the graph of seasons <= S.

Usage:
    python -m pmv.experiment --model gine --protocol test --seeds 0 1 2 3 4
    python -m pmv.experiment --model gine --protocol test --prev-value
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from pmv.graph import build_graph, split_view
from pmv.metrics import regression_metrics
from pmv.models import MODELS
from pmv.original import set_seed
from pmv.train import TrainConfig, fit, predict

# learning rate of each model, chosen on the 2023 validation set (2 seeds); see docs/
LEARNING_RATES = {"mlp": 3e-3, "sage": 1e-3, "gine": 1e-3}

PROTOCOLS = {  # (last training season, validation season, test season)
    "test": (2022, 2023, 2024),
    "holdout": (2023, 2024, 2025),
}


def run(model_name, protocol, seed, graph, cfg, hidden=64, dropout=0.2):
    fit_until, val_year, test_year = PROTOCOLS[protocol]
    train = split_view(graph, fit_until, fit_until, fit_until)
    val = split_view(graph, val_year, val_year, fit_until)
    val.val_mask = val.mask
    test = split_view(graph, test_year, test_year, fit_until)

    set_seed(seed)
    model = MODELS[model_name](
        train.x.size(1), hidden=hidden, dropout=dropout, edge_dim=train.edge_attr.size(1)
    )
    info = fit(model, train, val, cfg)

    row = {"seed": seed, **info}
    for split, d in (("val", val), ("test", test)):
        pred = predict(model, d)[d.mask]
        y_eur, p_eur = np.expm1(d.y[d.mask].numpy()), np.expm1(pred.numpy())
        row.update({f"{split}_{k}": v for k, v in regression_metrics(y_eur, p_eur).items()})
    preds = pd.DataFrame(
        {"tm_id": test.tm_id[test.mask].numpy(), "year": test_year, "true_eur": y_eur,
         "pred_eur": p_eur, "seed": seed}
    )  # fmt: skip
    return row, preds


def save_predictions(preds: pd.DataFrame, name: str, out=Path("results/predictions")) -> None:
    """Test predictions averaged over seeds (used by the analyses and figures)."""
    out.mkdir(parents=True, exist_ok=True)
    g = preds.groupby(["tm_id", "year"])
    agg = g.agg(true_eur=("true_eur", "first"), pred_eur=("pred_eur", "mean"))
    agg["pred_eur_std"] = g["pred_eur"].std()
    agg.reset_index().to_csv(out / f"{name}.csv", index=False)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--model", choices=list(MODELS), required=True)
    ap.add_argument("--protocol", choices=list(PROTOCOLS), default="test")
    ap.add_argument("--prev-value", action="store_true", help="add last season's value")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=None, help="default: LEARNING_RATES[model]")
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--aligned", type=Path, default=Path("data/processed/aligned"))
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--out", type=Path, default=Path("results/metrics/new_graph"))
    args = ap.parse_args(argv)

    graph = build_graph(args.aligned, args.raw, prev_value=args.prev_value)
    lr = args.lr or LEARNING_RATES[args.model]
    cfg = TrainConfig(epochs=args.epochs, lr=lr, weight_decay=1e-4, loss="l1", select="l1")

    rows, preds = [], []
    for seed in args.seeds:
        row, p = run(args.model, args.protocol, seed, graph, cfg, args.hidden, args.dropout)
        rows.append(row)
        preds.append(p)
        print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}))

    name = f"{args.protocol}__{args.model}" + ("__prev" if args.prev_value else "")
    args.out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(args.out / f"{name}.csv", index=False)
    save_predictions(pd.concat(preds), name)
    cols = [
        "val_mae_meur",
        "val_rmsle",
        "test_mae_meur",
        "test_medae_meur",
        "test_rmsle",
        "test_r2",
    ]
    print(f"\n{name}\n", df[cols].agg(["mean", "std"]).T.round(3).to_string())
    print("torch", torch.__version__)


if __name__ == "__main__":
    main()
