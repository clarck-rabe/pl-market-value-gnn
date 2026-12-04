"""Models for the new graph. All predict log(1 + value) with a linear output.

  * mlp   : no graph, player features only (reference to measure what the graph adds)
  * sage  : GraphSAGE, ignores edge features
  * gine  : GINEConv, uses the edge features (player stats per club, change in stats)
"""

from __future__ import annotations

import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINEConv, SAGEConv


def mlp(sizes):
    layers = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(a, b), nn.ReLU()]
    return nn.Sequential(*layers[:-1])


class MLP(nn.Module):
    def __init__(self, in_dim, hidden=64, dropout=0.2, **_):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )  # fmt: skip

    def forward(self, x, edge_index=None, edge_attr=None):
        return self.net(x)


class SAGE(nn.Module):
    def __init__(self, in_dim, hidden=64, dropout=0.2, **_):
        super().__init__()
        self.conv1 = SAGEConv(in_dim, hidden)
        self.conv2 = SAGEConv(hidden, hidden)
        self.head = nn.Linear(hidden, 1)
        self.dropout = dropout

    def forward(self, x, edge_index, edge_attr=None):
        x = F.dropout(F.relu(self.conv1(x, edge_index)), self.dropout, self.training)
        x = F.dropout(F.relu(self.conv2(x, edge_index)), self.dropout, self.training)
        return self.head(x)


class GINE(nn.Module):
    def __init__(self, in_dim, hidden=64, dropout=0.2, edge_dim=None):
        super().__init__()
        self.inp = nn.Linear(in_dim, hidden)
        self.conv1 = GINEConv(mlp([hidden, hidden, hidden]), edge_dim=edge_dim)
        self.conv2 = GINEConv(mlp([hidden, hidden, hidden]), edge_dim=edge_dim)
        # GINE sums the messages: team nodes have ~30 neighbours, so normalise
        self.norm1, self.norm2 = nn.LayerNorm(hidden), nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, 1)
        self.dropout = dropout

    def forward(self, x, edge_index, edge_attr):
        x = F.relu(self.inp(x))
        x = self.norm1(F.relu(self.conv1(x, edge_index, edge_attr)))
        x = F.dropout(x, self.dropout, self.training)
        x = self.norm2(F.relu(self.conv2(x, edge_index, edge_attr)))
        x = F.dropout(x, self.dropout, self.training)
        return self.head(x)


MODELS = {"mlp": MLP, "sage": SAGE, "gine": GINE}
