"""Errors of each model for newcomers vs returning players (branch feat/baselines).

A newcomer is a player with no Premier League player-season (with a value) the
season before: last season's value is then unknown, the case where the graph could
matter most.

Usage:
    python -m pmv.subgroups
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from pmv.metrics import regression_metrics


def history_flags(aligned: Path) -> pd.DataFrame:
    players = pd.concat(
        [pd.read_csv(aligned / "players_preprocessed_cleaned.csv"),
         pd.read_csv(aligned / "holdout_2025.csv")]
    )[["tm_id", "Year"]].drop_duplicates()  # fmt: skip
    seen = set(zip(players["tm_id"], players["Year"]))
    players["newcomer"] = [
        (i, y - 1) not in seen for i, y in zip(players["tm_id"], players["Year"])
    ]
    return players.rename(columns={"Year": "year"})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--predictions", type=Path, default=Path("results/predictions"))
    ap.add_argument("--aligned", type=Path, default=Path("data/processed/aligned"))
    ap.add_argument("--out", type=Path, default=Path("results/metrics/subgroups.csv"))
    args = ap.parse_args(argv)

    flags = history_flags(args.aligned)
    rows = []
    for f in sorted(args.predictions.glob("*.csv")):
        p = f.stem.split("__")
        if p[0] not in ("test", "holdout"):
            continue
        df = pd.read_csv(f).merge(flags, on=["tm_id", "year"], how="left")
        for group, d in df.groupby("newcomer"):
            m = regression_metrics(d["true_eur"].values, d["pred_eur"].values)
            rows.append({"config": f.stem, "group": "newcomer" if group else "returning",
                         **{k: round(v, 3) for k, v in m.items()}})  # fmt: skip
    table = pd.DataFrame(rows)
    table.to_csv(args.out, index=False)
    wide = table.pivot(index="config", columns="group", values=["n", "mae_meur", "rmsle", "r2"])
    print(wide.round(2).to_string())
    print("newcomer share:", flags.groupby("year")["newcomer"].mean().round(2).to_dict())


if __name__ == "__main__":
    main()
