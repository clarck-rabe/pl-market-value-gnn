import numpy as np
import pandas as pd
import pytest
import torch

from pmv.graph import COUNTS, build_graph, split_view


@pytest.fixture
def tiny(tmp_path):
    """Two clubs, three seasons, one player transferred mid-season."""
    rows = []
    values = {(1, 2022): 5e6, (1, 2023): 8e6, (2, 2022): 1e6, (2, 2023): 2e6, (3, 2023): 3e6,
              (1, 2024): 9e6, (2, 2024): 2e6, (3, 2024): 4e6}  # fmt: skip
    for (pid, year), value in values.items():
        squads = ["A", "B"] if (pid, year) == (3, 2023) else ["A" if pid != 2 else "B"]
        for squad in squads:
            r = {c: 1.0 for c in COUNTS}
            r.update(Year=year, Squad=squad, Player=f"p{pid}#{pid}", Pos="MF", Born=2000,
                     tm_id=pid, Market_Value_Euro=value, Min_Playing=900.0)  # fmt: skip
            rows.append(r)
    df = pd.DataFrame(rows)
    aligned, raw = tmp_path / "aligned", tmp_path / "raw" / "fbref"
    aligned.mkdir()
    raw.mkdir(parents=True)
    df[df.Year < 2024].to_csv(aligned / "players_preprocessed_cleaned.csv", index=False)
    df[df.Year == 2024].to_csv(aligned / "holdout_2025.csv", index=False)
    df.rename(columns={"Year": "Season_End_Year"}).to_csv(
        raw / "fbref_pl_players_standard.csv", index=False
    )
    return aligned, tmp_path / "raw", values


def test_target_is_not_a_feature(tiny):
    aligned, raw, values = tiny
    g = build_graph(aligned, raw)
    assert not any("value" in n.lower() for n in g.feature_names)
    for v in np.log1p(list(values.values())):
        assert not torch.isclose(g.data.x, torch.tensor(v, dtype=torch.float)).any()


def test_one_node_per_player_season_and_team_season(tiny):
    aligned, raw, values = tiny
    g = build_graph(aligned, raw)
    assert int(g.is_player.sum()) == len(values)  # the transfer gives a single node
    assert int((~g.is_player).sum()) == 6  # 2 clubs x 3 seasons
    assert torch.equal(g.data.x[:, -1], (~g.is_player).float())  # is_team column


def test_split_view_hides_future_seasons(tiny):
    aligned, raw, _ = tiny
    g = build_graph(aligned, raw)
    v = split_view(g, max_year=2023, target_year=2023, fit_until=2022)
    assert v.num_nodes == int((g.year <= 2023).sum())
    assert int(v.mask.sum()) == 3  # players of 2023
    assert not (v.mask & v.train_mask).any()  # target season never in the training mask


def test_edges_are_bidirectional(tiny):
    aligned, raw, _ = tiny
    g = build_graph(aligned, raw)
    e = set(map(tuple, g.data.edge_index.t().tolist()))
    assert all((b, a) in e for a, b in e)
