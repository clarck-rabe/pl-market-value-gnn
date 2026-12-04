"""Honest evaluation of the authors' model (branch fix/metrics).

Same graph, same features (target leakage included), same architecture and
hyperparameters as the notebook. Only the measurement changes:
  * metrics in euros: MAE, median AE, RMSLE, R2 and MAPE divided by the true value;
  * several seeds, reported as mean and standard deviation;
  * checkpoint selected on the validation set (same number of epochs as the notebook);
  * feature normalisation and target scaling fitted on training-period nodes only.

Branch fix/target-leakage adds --no-leak: the Market_Value_Euro column (index 1
of x, the target itself) is removed from the node features. Nothing else changes.

Usage:
    python -m pmv.eval_original --data-dir data/processed/original_tm2024from2023 \
        --variant base --loss notebook --seeds 0 1 2 3 4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv

from pmv.metrics import regression_metrics
from pmv.original import build_graph, init_weights, set_seed
from pmv.train import TrainConfig, fit, predict

VAL_YEAR, TEST_YEAR = 2023, 2024
TARGET_FEATURE_COL = 1  # x = [Born, Market_Value_Euro, Pos, team stats...]


def drop_target_feature(data):
    """Remove the leaked target from the node features (fix/target-leakage)."""
    keep = [i for i in range(data.x.size(1)) if i != TARGET_FEATURE_COL]
    data.x = data.x[:, keep]
    return data


class GraphSAGEOriginal(nn.Module):
    """Notebook architecture, without the hard-coded torch.manual_seed(2) in __init__."""

    def __init__(self, in_channels, hidden_channels=64, dropout: float | None = None):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, 1)
        self.dropout = nn.Dropout(p=dropout) if dropout else None

    def forward(self, x, edge_index, edge_attr=None):  # edge_attr ignored, as in the notebook
        x = F.relu(self.conv1(x, edge_index))
        if self.dropout is not None:
            x = self.dropout(x)
        return F.relu(self.conv2(x, edge_index))


def prepare_honest(data, node_to_id, player_nodes):
    """Masks as in the notebook; statistics fitted on training-period nodes only."""
    n = data.x.size(0)
    years = torch.empty(n, dtype=torch.long)
    is_player = torch.zeros(n, dtype=torch.bool)
    for name, nid in node_to_id.items():
        years[nid] = int(name.rsplit("_", 1)[1])
        is_player[nid] = name in player_nodes

    data.train_mask = is_player & (years < VAL_YEAR)
    data.val_mask = is_player & (years == VAL_YEAR)
    data.test_mask = is_player & (years == TEST_YEAR)

    fit_nodes = years < VAL_YEAR  # players and teams of the training period
    mean = data.x[fit_nodes].mean(dim=0)
    std = data.x[fit_nodes].std(dim=0)
    std[std == 0] = 1.0
    data.x = (data.x - mean) / std

    y = torch.zeros(n)
    for name, nid in node_to_id.items():
        if name in player_nodes:
            y[nid] = float(player_nodes[name]["Market_Value_Euro"])
    data.y_scale = float(y[data.train_mask].max())
    data.y = y / data.y_scale
    return data


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--variant", choices=["base", "dropout", "sampling"], required=True)
    ap.add_argument("--loss", choices=["notebook", "mape"], default="notebook")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--out", type=Path, default=Path("results/metrics"))
    ap.add_argument("--no-leak", action="store_true", help="remove Market_Value_Euro from x")
    args = ap.parse_args(argv)

    sampling = args.variant == "sampling"
    cfg = TrainConfig(
        epochs=args.epochs or (1500 if sampling else 10_000),
        loss=args.loss,
        sampling=sampling,
    )
    dropout = None if args.variant == "base" else 0.1

    rows = []
    for seed in args.seeds:
        set_seed(seed)
        data, node_to_id, player_nodes = build_graph(
            args.data_dir / "players_preprocessed_cleaned.csv",
            args.data_dir / "teams_preprocessed.csv",
        )
        if args.no_leak:
            data = drop_target_feature(data)
        data = prepare_honest(data, node_to_id, player_nodes)
        model = GraphSAGEOriginal(data.x.size(1), 64, dropout)
        model.apply(init_weights)
        info = fit(model, data, data, cfg)
        pred = predict(model, data) * data.y_scale
        y = data.y * data.y_scale
        row = {"seed": seed, **{k: info[k] for k in ("best_epoch", "n_updates")}}
        for split in ("val", "test"):
            m = getattr(data, f"{split}_mask")
            metrics = regression_metrics(y[m].numpy(), pred[m].numpy())
            row.update({f"{split}_{k}": v for k, v in metrics.items()})
            row[f"{split}_n_pred_zero"] = int((pred[m] == 0).sum())
        rows.append(row)
        print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}))

    df = pd.DataFrame(rows)
    name = f"{args.data_dir.name}__{args.variant}__loss-{args.loss}"
    out = args.out / ("no_leak" if args.no_leak else "original_eval")
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{name}.csv", index=False)

    cols = [c for c in df.columns if c.startswith("test_") and not c.endswith("_n")]
    summary = df[cols].agg(["mean", "std"]).T
    print(f"\n{name}  (seeds {args.seeds})")
    print(summary.round(3).to_string())
    print("torch", torch.__version__, "numpy", np.__version__)


if __name__ == "__main__":
    main()
