"""Aggregate per-seed metric files into a mean ± std table (markdown).

Usage:
    python -m pmv.summarize results/metrics/original_eval
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

COLS = {
    "test_mae_meur": "MAE (M€)",
    "test_medae_meur": "MédAE (M€)",
    "test_rmsle": "RMSLE",
    "test_r2": "R²",
    "test_mape": "MAPE (%)",
    "test_n_pred_zero": "préd. nulles",
}


def summarize(folder: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(folder.glob("*.csv")):
        if f.name == "summary.csv":
            continue
        d = pd.read_csv(f)
        row = {"config": f.stem, "seeds": len(d)}
        for c, label in COLS.items():
            if c in d:
                row[label] = f"{d[c].mean():.2f} ± {d[c].std():.2f}"
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    table = summarize(folder)
    table.to_csv(folder / "summary.csv", index=False)
    print(table.to_string(index=False))
