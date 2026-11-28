"""Faithful port of the authors' notebook (original/CS224WProject.ipynb).

The graph construction, the three GraphSAGE variants and the training loops are
copied from the notebook with only these changes:
  * file paths are arguments instead of Colab's /content/;
  * the code is wrapped in functions and exposed as a CLI;
  * per-epoch losses and final predictions are saved to disk.

Known defects (target leakage, unused edge_attr, directed edges, ...) are kept on
purpose: this module is the reference point for the corrections.

Usage:
    python -m pmv.original --data-dir data/processed/original_tm2024from2023 \
        --variant base --epochs 10000 --out results/reproduction
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import LabelEncoder
from torch_geometric.data import Data
from torch_geometric.loader import NeighborLoader
from torch_geometric.nn import SAGEConv

SEED = 2

STAT_COLUMNS = [
    "Gls", "Ast", "G_plus_A", "G_minus_PK", "PK", "PKatt",
    "CrdY", "CrdR", "xG_Expected", "npxG_Expected", "xAG_Expected",
    "npxG_plus_xAG_Expected", "PrgC_Progression", "PrgP_Progression",
    "Gls_Per_90", "Ast_Per_90", "G_plus_A_Per_90", "G_minus_PK_Per_90",
    "G_plus_A_minus_PK_Per_90", "xG_Per_90", "xAG_Per_90",
    "xG_plus_xAG_Per_90", "npxG_Per_90", "npxG_plus_xAG_Per_90",
]  # fmt: skip


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# --------------------------------------------------------------------------- graph
def build_graph(players_csv: Path, teams_csv: Path):
    """Notebook cell 4, unchanged apart from the paths."""
    players_data = pd.read_csv(players_csv)
    teams_data = pd.read_csv(teams_csv)

    position_encoder = LabelEncoder()
    players_data["Pos"] = position_encoder.fit_transform(players_data["Pos"])

    player_nodes: dict = {}
    team_nodes: dict = {}
    player_to_team_edges = []
    player_to_player_edges = []

    for _, row in players_data.iterrows():
        player_key = f"{row['Player']}_{row['Year']}"
        player_nodes[player_key] = {
            "Born": row["Born"],
            "Pos": row["Pos"],
            "Market_Value_Euro": row["Market_Value_Euro"],
        }

    for _, row in teams_data.iterrows():
        team_key = f"{row['Squad']}_{row['Year']}"
        team_nodes[team_key] = {
            key: row[key] for key in teams_data.columns if key not in ["Year", "Squad"]
        }

    for _, row in players_data.iterrows():
        player_key = f"{row['Player']}_{row['Year']}"
        team_key = f"{row['Squad']}_{row['Year']}"
        if player_key in player_nodes and team_key in team_nodes:
            edge_features = {key: row[key] for key in STAT_COLUMNS}
            player_to_team_edges.append((player_key, team_key, edge_features))

    for _, group in players_data.groupby("Player"):
        group_sorted = group.sort_values(by="Year")
        for i in range(len(group_sorted) - 1):
            curr_row = group_sorted.iloc[i]
            next_row = group_sorted.iloc[i + 1]
            curr_key = f"{curr_row['Player']}_{curr_row['Year']}"
            next_key = f"{next_row['Player']}_{next_row['Year']}"
            if curr_key in player_nodes and next_key in player_nodes:
                edge_features = {key: next_row[key] - curr_row[key] for key in STAT_COLUMNS}
                player_to_player_edges.append((curr_key, next_key, edge_features))

    node_to_id = {
        node: i for i, node in enumerate(list(player_nodes.keys()) + list(team_nodes.keys()))
    }

    edge_index, edge_attr = [], []
    for src, dst, feats in player_to_team_edges + player_to_player_edges:
        edge_index.append([node_to_id[src], node_to_id[dst]])
        edge_attr.append(list(feats.values()))

    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
    edge_attr = torch.tensor(edge_attr, dtype=torch.float)

    n_team_feats = len(next(iter(team_nodes.values())))
    all_features = []
    for node in node_to_id:
        if node in player_nodes:
            p = player_nodes[node]
            all_features.append([p["Born"], p["Market_Value_Euro"], p["Pos"]] + [0] * n_team_feats)
        else:
            all_features.append([0, 0, 0] + list(team_nodes[node].values()))

    data = Data(
        x=torch.tensor(all_features, dtype=torch.float), edge_index=edge_index, edge_attr=edge_attr
    )
    return data, node_to_id, player_nodes


def prepare_targets(data: Data, node_to_id: dict, player_nodes: dict) -> Data:
    """Normalisation, target and temporal masks (notebook cells 6/8/10)."""
    data.x = (data.x - data.x.mean(dim=0)) / data.x.std(dim=0)

    data.y = torch.zeros(data.x.size(0))
    for name, nid in node_to_id.items():
        if name in player_nodes and "Market_Value_Euro" in player_nodes[name]:
            mv = player_nodes[name]["Market_Value_Euro"]
            if mv > 0:
                data.y[nid] = mv
    data.y_max = data.y.max()
    data.y = data.y / data.y_max

    val_year, test_year = 2023, 2024
    n = data.x.size(0)
    data.train_mask = torch.zeros(n, dtype=torch.bool)
    data.val_mask = torch.zeros(n, dtype=torch.bool)
    data.test_mask = torch.zeros(n, dtype=torch.bool)
    for name, nid in node_to_id.items():
        if name in player_nodes and "Market_Value_Euro" in player_nodes[name]:
            year = int(name.split("_")[-1])
            if year < val_year:
                data.train_mask[nid] = True
            elif year == val_year:
                data.val_mask[nid] = True
            elif year == test_year:
                data.test_mask[nid] = True
    return data


# --------------------------------------------------------------------------- model
class GraphSAGE(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, dropout: float | None = None):
        super().__init__()
        torch.manual_seed(SEED)
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, out_channels)
        self.dropout = nn.Dropout(p=dropout) if dropout is not None else None

    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        if self.dropout is not None:
            x = self.dropout(x)
        return F.relu(self.conv2(x, edge_index))


def mape(y_true, y_pred, epsilon=1e-7):
    """Notebook's MAPE. NB: called as criterion(pred, y), i.e. divides by the prediction."""
    return torch.mean(torch.abs((y_true - y_pred) / (y_true + epsilon))) * 100


def init_weights(m):
    if isinstance(m, SAGEConv):
        nn.init.xavier_uniform_(m.lin_l.weight)
        nn.init.xavier_uniform_(m.lin_r.weight)
        if m.lin_l.bias is not None:
            nn.init.zeros_(m.lin_l.bias)
        if getattr(m.lin_r, "bias", None) is not None:
            nn.init.zeros_(m.lin_r.bias)


# ------------------------------------------------------------------------ training
def run_full_batch(data: Data, dropout: float | None, epochs: int, log_every: int = 10):
    model = GraphSAGE(data.x.size(1), 64, 1, dropout=dropout)
    model.apply(init_weights)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=5e-3)
    history = []
    pred = None
    for epoch in range(epochs):
        model.train()
        opt.zero_grad()
        out = model(data.x, data.edge_index).squeeze()
        loss = mape(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()
        if epoch % log_every == 0:
            model.eval()
            with torch.no_grad():
                pred = model(data.x, data.edge_index).squeeze()
                val = mape(pred[data.val_mask], data.y[data.val_mask]).item()
                test = mape(pred[data.test_mask], data.y[data.test_mask]).item()
            history.append({"epoch": epoch, "train": loss.item(), "val": val, "test": test})
    test_pred = pred[data.test_mask]
    return history, test_pred


def run_sampling(data: Data, epochs: int, log_every: int = 10):
    loaders = {
        split: NeighborLoader(
            data, num_neighbors=[10, 5], batch_size=64, input_nodes=getattr(data, f"{split}_mask")
        )
        for split in ("train", "val", "test")
    }
    model = GraphSAGE(data.x.size(1), 64, 1, dropout=0.1)
    model.apply(init_weights)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=5e-3)

    def evaluate(split):
        model.eval()
        total, preds = 0.0, []
        with torch.no_grad():
            for batch in loaders[split]:
                out = model(batch.x, batch.edge_index).squeeze()
                m = getattr(batch, f"{split}_mask")
                total += mape(out[m], batch.y[m]).item()
                preds.append(out[m])
        return total / len(loaders[split]), torch.cat(preds)

    history, test_pred = [], None
    n_updates = 0
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for batch in loaders["train"]:
            opt.zero_grad()
            out = model(batch.x, batch.edge_index).squeeze()
            loss = mape(out[batch.train_mask], batch.y[batch.train_mask])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            total += loss.item()
            n_updates += 1
        train_loss = total / len(loaders["train"])
        val_loss, _ = evaluate("val")
        if epoch % log_every == 0:
            test_loss, test_pred = evaluate("test")
            history.append(
                {"epoch": epoch, "train": train_loss, "val": val_loss, "test": test_loss}
            )
    return history, test_pred, n_updates


# ----------------------------------------------------------------------------- CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--variant", choices=["base", "dropout", "sampling"], required=True)
    ap.add_argument("--epochs", type=int, default=None, help="default: 10000, or 1500 for sampling")
    ap.add_argument("--out", type=Path, default=Path("results/reproduction"))
    args = ap.parse_args(argv)
    epochs = args.epochs or (1500 if args.variant == "sampling" else 10000)

    set_seed(SEED)
    data, node_to_id, player_nodes = build_graph(
        args.data_dir / "players_preprocessed_cleaned.csv", args.data_dir / "teams_preprocessed.csv"
    )
    print(data)
    data = prepare_targets(data, node_to_id, player_nodes)
    graph_info = {
        "repr": str(data),
        "n_player_nodes": len(player_nodes),
        "n_train": int(data.train_mask.sum()),
        "n_val": int(data.val_mask.sum()),
        "n_test": int(data.test_mask.sum()),
        "n_zero_targets": {
            s: int((data.y[getattr(data, f"{s}_mask")] == 0).sum())
            for s in ("train", "val", "test")
        },
        "y_max": float(data.y_max),
    }
    print(json.dumps(graph_info, indent=2))

    t0 = time.time()
    n_updates = epochs
    if args.variant == "sampling":
        history, test_pred, n_updates = run_sampling(data, epochs)
    else:
        history, test_pred = run_full_batch(
            data, 0.1 if args.variant == "dropout" else None, epochs
        )
    elapsed = time.time() - t0

    last = history[-1]
    print(
        f"last logged epoch {last['epoch']}: train {last['train']:.2f} "
        f"val {last['val']:.2f} test {last['test']:.2f}  ({elapsed:.0f}s, {n_updates} updates)"
    )

    out = args.out / args.data_dir.name
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(out / f"{args.variant}_history.csv", index=False)
    y_max = float(data.y_max)
    pd.DataFrame(
        {
            "true_eur": (data.y[data.test_mask] * y_max).numpy(),
            # test nodes (2024) only receive edges from 2023 nodes, so in the sampling
            # variant the test mask only selects seed nodes and the order is preserved
            "pred_eur": (test_pred.detach() * y_max).numpy(),
        }
    ).to_csv(out / f"{args.variant}_test_predictions.csv", index=False)
    summary = {
        "variant": args.variant,
        "epochs": epochs,
        "n_updates": n_updates,
        "seconds": round(elapsed, 1),
        "last": last,
        "graph": graph_info,
        "torch": torch.__version__,
    }
    (out / f"{args.variant}_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
