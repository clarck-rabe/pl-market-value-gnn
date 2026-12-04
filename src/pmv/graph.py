"""New graph with player performance features (branch feat/player-features-graph).

Differences with the original graph:
  * player nodes carry their own season statistics (the original only had
    Born, Pos and the leaked market value);
  * one node per (Transfermarkt id, season): a mid-season transfer gives one node
    linked to two clubs, with the stats of both stints summed;
  * team features = sum of the stats of all the team's players (computed from the
    raw FBref player file, also valid for 2024/25 whose team file is incomplete);
  * edges are bidirectional (player <-> team, player season t-1 <-> t) and carry
    edge features;
  * position is multi-hot (GK/DF/MF/FW) instead of an ordinal integer;
  * the target is log(1 + value).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from torch_geometric.utils import subgraph, to_undirected

COUNTS = [
    "MP_Playing", "Starts_Playing", "Min_Playing", "Gls", "Ast", "PK", "PKatt", "CrdY", "CrdR",
    "xG_Expected", "npxG_Expected", "xAG_Expected",
    "PrgC_Progression", "PrgP_Progression", "PrgR_Progression",
]  # fmt: skip
PER90 = ["Gls", "Ast", "xG_Expected", "xAG_Expected", "PrgC_Progression", "PrgP_Progression",
         "PrgR_Progression"]  # fmt: skip
POSITIONS = ["GK", "DF", "MF", "FW"]


def stat_block(df: pd.DataFrame) -> pd.DataFrame:
    """log1p counts + per-90 rates, from summed counting stats."""
    out = np.log1p(df[COUNTS].clip(lower=0))
    nineties = (df["Min_Playing"] / 90).clip(lower=1)
    for c in PER90:
        out[f"{c}_p90"] = df[c] / nineties
    return out


@dataclass
class Graph:
    data: Data  # full graph, all seasons
    year: torch.Tensor  # season of each node
    is_player: torch.Tensor
    tm_id: torch.Tensor  # Transfermarkt id of player nodes, -1 for teams
    feature_names: list[str]


def build_graph(aligned_dir: Path, raw_dir: Path, prev_value: bool = False) -> Graph:
    players = pd.concat(
        [
            pd.read_csv(aligned_dir / "players_preprocessed_cleaned.csv"),
            pd.read_csv(aligned_dir / "holdout_2025.csv"),
        ]
    )
    players[COUNTS] = players[COUNTS].fillna(0)

    # ---------------------------------------------------------------- player nodes
    agg = players.groupby(["tm_id", "Year"]).agg(
        {**{c: "sum" for c in COUNTS}, "Born": "first", "Pos": "first",
         "Market_Value_Euro": "first", "Squad": "nunique"}
    ).reset_index()  # fmt: skip
    agg["age"] = agg["Year"] - agg["Born"].fillna(agg["Born"].median())
    for p in POSITIONS:
        agg[f"pos_{p}"] = agg["Pos"].fillna("").str.contains(p).astype(float)
    agg["n_clubs"] = agg["Squad"]
    pfeat = pd.concat([agg[["age", "n_clubs"] + [f"pos_{p}" for p in POSITIONS]],
                       stat_block(agg)], axis=1)  # fmt: skip
    if prev_value:
        prev = agg.set_index(["tm_id", "Year"])["Market_Value_Euro"]
        key = list(zip(agg["tm_id"], agg["Year"] - 1))
        pv = pd.Series([prev.get(k, np.nan) for k in key])
        pfeat["has_prev_value"] = pv.notna().astype(float).values
        pfeat["log_prev_value"] = np.log1p(pv.fillna(0)).values

    # ------------------------------------------------------------------ team nodes
    fb = pd.read_csv(raw_dir / "fbref" / "fbref_pl_players_standard.csv").rename(
        columns={"Season_End_Year": "Year"}
    )
    fb = fb[fb["Year"].isin(agg["Year"].unique())]
    fb[COUNTS] = fb[COUNTS].fillna(0)
    teams = fb.groupby(["Squad", "Year"])[COUNTS].sum().reset_index()
    tfeat = stat_block(teams)
    tfeat.columns = [f"team_{c}" for c in tfeat.columns]

    # ------------------------------------------------------------------ node table
    n_p, n_t = len(agg), len(teams)
    x = np.zeros((n_p + n_t, pfeat.shape[1] + tfeat.shape[1] + 1), dtype=np.float32)
    x[:n_p, : pfeat.shape[1]] = pfeat.values
    x[n_p:, pfeat.shape[1] : -1] = tfeat.values
    x[n_p:, -1] = 1.0  # is_team
    names = list(pfeat.columns) + list(tfeat.columns) + ["is_team"]

    pid = {k: i for i, k in enumerate(zip(agg["tm_id"], agg["Year"]))}
    tid = {k: n_p + i for i, k in enumerate(zip(teams["Squad"], teams["Year"]))}

    # ----------------------------------------------------------------------- edges
    # player <-> team: stats of the player for this club; t-1 <-> t: change in stats
    stint = stat_block(players)
    src, dst, attr = [], [], []
    for (_, r), s in zip(players.iterrows(), stint.values):
        src.append(pid[(r["tm_id"], r["Year"])])
        dst.append(tid[(r["Squad"], r["Year"])])
        attr.append(np.append(s, 0.0))
    season = stat_block(agg).values
    for (tm_id, year), i in pid.items():
        j = pid.get((tm_id, year - 1))
        if j is not None:
            src.append(j)
            dst.append(i)
            attr.append(np.append(season[i] - season[j], 1.0))  # last column: temporal edge

    edge_index = torch.tensor([src, dst], dtype=torch.long)
    edge_attr = torch.tensor(np.array(attr), dtype=torch.float)
    edge_index, edge_attr = to_undirected(edge_index, edge_attr, reduce="mean")

    years = np.concatenate([agg["Year"].values, teams["Year"].values])
    y = np.zeros(n_p + n_t, dtype=np.float32)
    y[:n_p] = np.log1p(agg["Market_Value_Euro"].values)
    data = Data(x=torch.tensor(x), edge_index=edge_index, edge_attr=edge_attr, y=torch.tensor(y))
    is_player = torch.zeros(n_p + n_t, dtype=torch.bool)
    is_player[:n_p] = True
    tm_id = torch.full((n_p + n_t,), -1, dtype=torch.long)
    tm_id[:n_p] = torch.tensor(agg["tm_id"].values)
    return Graph(data, torch.tensor(years), is_player, tm_id, names)


def split_view(g: Graph, max_year: int, target_year: int, fit_until: int) -> Data:
    """Graph restricted to seasons <= max_year (no future information).

    Features and edge features are standardised with statistics of the seasons
    <= fit_until (the training period). The mask selects the players of target_year.
    """
    keep = g.year <= max_year
    edge_index, edge_attr = subgraph(keep, g.data.edge_index, g.data.edge_attr,
                                     relabel_nodes=True)  # fmt: skip
    x, y, year, is_player = g.data.x[keep], g.data.y[keep], g.year[keep], g.is_player[keep]

    fit = year <= fit_until
    mu, sd = x[fit].mean(0), x[fit].std(0)
    sd[sd == 0] = 1
    x = (x - mu) / sd
    x[:, -1] = (~is_player).float()  # keep is_team as 0/1

    # edge features: statistics of training-period edges (both ends <= fit_until)
    efit = (year[edge_index[0]] <= fit_until) & (year[edge_index[1]] <= fit_until)
    emu, esd = edge_attr[efit].mean(0), edge_attr[efit].std(0)
    esd[esd == 0] = 1
    edge_attr = (edge_attr - emu) / esd

    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y)
    data.mask = is_player & (year == target_year)
    data.train_mask = is_player & (year <= fit_until)
    data.year, data.tm_id = year, g.tm_id[keep]
    return data
