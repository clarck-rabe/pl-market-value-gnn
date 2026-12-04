"""Figures for the report, the slides and the README (results/figures/).

Needs the metric files (committed) and the local predictions written by
pmv.experiment / pmv.baselines (results/predictions/, git-ignored).

Usage:
    python -m pmv.figures
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

BLUE, ORANGE, RED, GRAY = "#257de0", "#f47230", "#ec4647", "#b4b4b4"
TEXT, TEXT2 = "#191919", "#666666"
M = Path("results/metrics")
P = Path("results/predictions")

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "savefig.dpi": 200, "savefig.bbox": "tight", "figure.facecolor": "white",
})  # fmt: skip


def mae(path: Path) -> tuple[float, float]:
    d = pd.read_csv(path)["test_mae_meur"]
    return d.mean(), (d.std() if len(d) > 1 else 0.0)


# ------------------------------------------------------------------ 1. results
def fig_results(out: Path):
    rows = [  # (label, file 2024, file 2025, is_graph_model)
        ("Constante (médiane)", "baselines/test__median__player", "baselines/holdout__median__player", False),
        ("Modèle original corrigé", "no_leak/aligned__dropout__loss-mape", None, True),
        ("MLP", "new_graph/test__mlp", "new_graph/holdout__mlp", False),
        ("GraphSAGE", "new_graph/test__sage", "new_graph/holdout__sage", True),
        ("Gradient boosting + saison t-1", "baselines/test__hgb__lag", "baselines/holdout__hgb__lag", False),
        ("GINE (attributs d'arête)", "new_graph/test__gine", "new_graph/holdout__gine", True),
        ("Gradient boosting + valeur t-1", "baselines/test__hgb__prev", "baselines/holdout__hgb__prev", False),
    ]  # fmt: skip
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True, sharex=True)
    for ax, col, title in zip(axes, (1, 2), ("Test 2024", "Holdout 2025 (saison jamais vue)")):
        for i, r in enumerate(rows):
            if r[col] is None:
                ax.text(0.3, i, "non évalué", va="center", color=TEXT2, fontsize=8)
                continue
            m, s = mae(M / f"{r[col]}.csv")
            ax.barh(i, m, xerr=s, color=BLUE if r[3] else GRAY, height=0.6,
                    error_kw={"ecolor": TEXT2, "lw": 1})  # fmt: skip
            ax.text(m + s + 0.3, i, f"{m:.1f}", va="center", color=TEXT, fontsize=9)
        ax.set_title(title, loc="left", color=TEXT)
        ax.set_xlabel("Erreur absolue moyenne (M€), plus bas = mieux")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(rows)), [r[0] for r in rows])
    axes[0].invert_yaxis()
    fig.suptitle("Erreur de prédiction par modèle (5 graines, barres = écart type ; bleu = GNN)",
                 x=0.01, y=1.04, ha="left", color=TEXT)  # fmt: skip
    fig.savefig(out / "results_mae.png")
    plt.close(fig)


# ----------------------------------------------------------- 2. leakage scatter
def fig_leakage(out: Path):
    leak = pd.read_csv("results/reproduction/original_tm2024from2023/dropout_test_predictions.csv")
    gine = pd.read_csv(P / "test__gine.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharex=True, sharey=True)
    panels = [
        (axes[0], leak["true_eur"], leak["pred_eur"],
         "Tutoriel original (valeur dans les features)", GRAY),
        (axes[1], gine["true_eur"], gine["pred_eur"], "GINE, sans fuite (R² = 0,70)", BLUE),
    ]  # fmt: skip
    for ax, t, p, title, c in panels:
        ax.scatter(t / 1e6, p / 1e6, s=10, color=c, alpha=0.6, linewidths=0)
        ax.plot([0.05, 250], [0.05, 250], color=TEXT2, lw=1, ls="--")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(title, loc="left", color=TEXT, fontsize=10)
        ax.set_xlabel("Valeur Transfermarkt réelle (M€)")
    axes[0].set_ylabel("Valeur prédite (M€)")
    axes[0].text(
        0.06, 120, "presque parfait :\nle modèle recopie la cible", color=TEXT2, fontsize=8
    )
    fig.suptitle("Test 2024 : prédit contre réel (échelle log, pointillé = prédiction parfaite)",
                 x=0.01, y=1.04, ha="left", color=TEXT)  # fmt: skip
    fig.savefig(out / "pred_vs_true.png")
    plt.close(fig)


# --------------------------------------------------------------- 3. newcomers
def fig_newcomers(out: Path):
    sg = pd.read_csv(M / "subgroups.csv")
    models = [("mlp", "MLP"), ("hgb__lag", "Boosting\n+ saison t-1"), ("gine", "GINE"),
              ("hgb__prev", "Boosting\n+ valeur t-1")]  # fmt: skip
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    w = 0.38
    for ax, proto, title in zip(axes, ("test", "holdout"), ("Test 2024", "Holdout 2025")):
        for j, (group, color, label) in enumerate(
            [("newcomer", BLUE, "Nouveaux arrivants"), ("returning", ORANGE, "Déjà présents")]
        ):
            vals = [sg[(sg.config == f"{proto}__{m}") & (sg.group == group)]["r2"].iloc[0]
                    for m, _ in models]  # fmt: skip
            xs = np.arange(len(models)) + (j - 0.5) * w
            ax.bar(xs, vals, width=w - 0.04, color=color, label=label)
            for x, v in zip(xs, vals):
                ax.text(
                    x, v + 0.02, f"{round(v + 1e-9, 2):.2f}", ha="center", fontsize=8, color=TEXT
                )
        ax.set_xticks(range(len(models)), [lab for _, lab in models])
        ax.set_title(title, loc="left", color=TEXT)
        ax.axhline(0, color=TEXT2, lw=0.8)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("R² (plus haut = mieux)")
    axes[0].legend(frameon=False, loc="upper left")
    fig.suptitle("Le graphe aide surtout les joueurs sans historique (environ 38 % des joueurs)",
                 x=0.01, y=1.04, ha="left", color=TEXT)  # fmt: skip
    fig.savefig(out / "newcomers_r2.png")
    plt.close(fig)


# ------------------------------------------------- 4. error by position and age
def player_info(aligned: Path) -> pd.DataFrame:
    d = pd.concat([pd.read_csv(aligned / "players_preprocessed_cleaned.csv"),
                   pd.read_csv(aligned / "holdout_2025.csv")])  # fmt: skip
    d = d.groupby(["tm_id", "Year"]).agg(
        name=("Player_Name", "first"), pos=("Pos", "first"), born=("Born", "first"),
        squad=("Squad", lambda s: " / ".join(s)),
    ).reset_index().rename(columns={"Year": "year"})  # fmt: skip
    d["age"] = d["year"] - d["born"]
    return d


def fig_error_groups(out: Path, info: pd.DataFrame):
    d = pd.read_csv(P / "test__gine.csv").merge(info, on=["tm_id", "year"])
    d["log_err"] = np.abs(np.log1p(d["pred_eur"]) - np.log1p(d["true_eur"]))
    d["poste"] = (
        d["pos"]
        .str.split(",")
        .str[0]
        .map({"GK": "Gardien", "DF": "Défenseur", "MF": "Milieu", "FW": "Attaquant"})
    )
    d["âge"] = pd.cut(d["age"], [0, 21, 25, 29, 50], labels=["≤ 21", "22 à 25", "26 à 29", "≥ 30"])
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    med_max = 0.0
    for ax, col, order in zip(
        axes, ("poste", "âge"),
        (["Gardien", "Défenseur", "Milieu", "Attaquant"], ["≤ 21", "22 à 25", "26 à 29", "≥ 30"]),
    ):  # fmt: skip
        g = d.groupby(col, observed=True)["log_err"]
        med, n = g.median().reindex(order), g.size().reindex(order)
        med_max = max(med_max, med.max())
        ax.bar(range(len(order)), med.values, color=BLUE, width=0.6)
        for i, (v, k) in enumerate(zip(med.values, n.values)):
            ax.text(i, v + 0.01, f"{v:.2f}\n(n={k})", ha="center", fontsize=8, color=TEXT)
        ax.set_xticks(range(len(order)), order)
        ax.set_title(f"Par {col}", loc="left", color=TEXT)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylim(0, med_max * 1.25)
    axes[0].set_ylabel("Erreur médiane |log(prédit) - log(réel)|")
    fig.suptitle(
        "GINE, test 2024 : où le modèle se trompe-t-il ?", x=0.01, y=1.04, ha="left", color=TEXT
    )
    fig.savefig(out / "error_by_position_age.png")
    plt.close(fig)


# ------------------------------------------------------ 5. over / under valued
def fig_over_under(out: Path, info: pd.DataFrame, k: int = 8):
    d = pd.read_csv(P / "test__gine.csv").merge(info, on=["tm_id", "year"])
    d = d[d["true_eur"] >= 5e6]  # ignore very cheap players, where ratios explode
    d["ratio"] = np.log10(d["pred_eur"] / d["true_eur"])
    sel = pd.concat([d.nsmallest(k, "ratio"), d.nlargest(k, "ratio").iloc[::-1]])
    fig, ax = plt.subplots(figsize=(8, 5.2))
    colors = [RED if r < 0 else BLUE for r in sel["ratio"]]
    ax.barh(range(len(sel)), sel["ratio"], color=colors, height=0.65)
    labels = [f"{n} ({s}, {t / 1e6:.0f} M€)" for n, s, t in zip(sel["name"], sel["squad"],
                                                               sel["true_eur"])]  # fmt: skip
    ax.set_yticks(range(len(sel)), labels, fontsize=8)
    ax.axvline(0, color=TEXT2, lw=0.8)
    ticks = [-1, -0.5, 0, 0.5, 1]
    ax.set_xticks(ticks, ["÷10", "÷3", "=", "×3", "×10"])
    ax.set_xlabel("Valeur prédite par rapport à la valeur Transfermarkt")
    # red bars (model below Transfermarkt) are at the bottom, blue bars at the top
    ax.text(-0.05, -0.9, "le modèle prédit moins que Transfermarkt", color=RED, fontsize=8,
            ha="right")  # fmt: skip
    ax.text(0.05, len(sel) - 0.4, "le modèle prédit plus que Transfermarkt", color=BLUE, fontsize=8)
    ax.grid(axis="y", visible=False)
    ax.set_title("GINE, test 2024 : plus grands écarts (joueurs valant au moins 5 M€)",
                 loc="left", color=TEXT)  # fmt: skip
    fig.savefig(out / "over_under_valued.png")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--aligned", type=Path, default=Path("data/processed/aligned"))
    ap.add_argument("--out", type=Path, default=Path("results/figures"))
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    info = player_info(args.aligned)
    fig_results(args.out)
    fig_leakage(args.out)
    fig_newcomers(args.out)
    fig_error_groups(args.out, info)
    fig_over_under(args.out, info)
    print("figures written to", args.out)


if __name__ == "__main__":
    main()
