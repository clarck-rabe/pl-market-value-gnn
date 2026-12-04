"""Aligned FBref x Transfermarkt dataset (branch fix/season-alignment).

Fixes three defects of the original preprocessing:
  1. season shift: FBref season_end_year = S (season S-1/S) is now joined with
     Transfermarkt start_year = S-1 (same season; the value is the last valuation of
     that season). The original joined it with start_year = S (one season later),
     except for 2024 (start_year = 2023);
  2. many-to-many join on the name only: the join now uses the club, with a
     fallback cascade, and every FBref row matches at most one Transfermarkt player;
  3. homonyms / mid-season transfers merged under "Name_Year": players are
     identified by their Transfermarkt id.

Outputs (same columns as the original CSVs, so pmv.eval_original can read them):
  data/processed/aligned/players_preprocessed_cleaned.csv   seasons 2020-2024
  data/processed/aligned/teams_preprocessed.csv
  data/processed/aligned/holdout_2025.csv                   season 2024/25 (bonus test)
  data/processed/aligned/match_report.csv, unmatched.csv

Usage:
    python -m pmv.data --raw data/raw --out data/processed/aligned
"""

from __future__ import annotations

import argparse
import re
import unicodedata
from pathlib import Path

import pandas as pd

FBREF_TO_TM_CLUB = {
    "Arsenal": "Arsenal FC",
    "Aston Villa": "Aston Villa",
    "Bournemouth": "AFC Bournemouth",
    "Brentford": "Brentford FC",
    "Brighton": "Brighton & Hove Albion",
    "Burnley": "Burnley FC",
    "Chelsea": "Chelsea FC",
    "Crystal Palace": "Crystal Palace",
    "Everton": "Everton FC",
    "Fulham": "Fulham FC",
    "Ipswich Town": "Ipswich Town",
    "Leeds United": "Leeds United",
    "Leicester City": "Leicester City",
    "Liverpool": "Liverpool FC",
    "Luton Town": "Luton Town",
    "Manchester City": "Manchester City",
    "Manchester Utd": "Manchester United",
    "Newcastle Utd": "Newcastle United",
    "Norwich City": "Norwich City",
    "Nott'ham Forest": "Nottingham Forest",
    "Sheffield Utd": "Sheffield United",
    "Southampton": "Southampton FC",
    "Tottenham": "Tottenham Hotspur",
    "Watford": "Watford FC",
    "West Brom": "West Bromwich Albion",
    "West Ham": "West Ham United",
    "Wolves": "Wolverhampton Wanderers",
}

RENAME = {
    "Season_End_Year": "Year",
    "G+A": "G_plus_A",
    "npxG+xAG_Expected": "npxG_plus_xAG_Expected",
    "Gls_Per": "Gls_Per_90",
    "Ast_Per": "Ast_Per_90",
    "G+A_Per": "G_plus_A_Per_90",
    "G_minus_PK_Per": "G_minus_PK_Per_90",
    "G+A_minus_PK_Per": "G_plus_A_minus_PK_Per_90",
    "xG_Per": "xG_Per_90",
    "xAG_Per": "xAG_Per_90",
    "xG+xAG_Per": "xG_plus_xAG_Per_90",
    "npxG_Per": "npxG_Per_90",
    "npxG+xAG_Per": "npxG_plus_xAG_Per_90",
}

SEASONS = range(2020, 2025)  # FBref season_end_year used for train / val / test
HOLDOUT_SEASON = 2025


def normalize_name(name: str) -> str:
    """Lower case, no accents, letters and spaces only."""
    s = unicodedata.normalize("NFKD", str(name))
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    s = s.replace("ø", "o").replace("ß", "ss").replace("ł", "l").replace("đ", "d")
    s = s.replace("ð", "d").replace("þ", "th").replace("æ", "ae")
    s = re.sub(r"[^a-z ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def load_tm(raw: Path, start_year: int) -> pd.DataFrame:
    tm = pd.read_csv(raw / "transfermarkt" / f"tm_england_{start_year}.csv")
    tm = tm.dropna(subset=["player_market_value_euro"]).copy()
    tm["tm_id"] = tm["player_url"].str.extract(r"/spieler/(\d+)")[0].astype(int)
    tm["key_name"] = tm["player_name"].map(normalize_name)
    tm["birth_year"] = pd.to_datetime(tm["player_dob"], errors="coerce").dt.year
    # one row per (player, club): the same player can be listed by two clubs
    return tm.drop_duplicates(["tm_id", "squad"])


def match_season(fb: pd.DataFrame, tm: pd.DataFrame) -> pd.DataFrame:
    """Add tm_id, Market_Value_Euro and match_stage to the FBref rows of one season.

    Rule 1: same normalised name and same club.
    Rule 2: same club, same birth year and at least one name word in common
            (e.g. "Son Heung-min" / "Heung-min Son", "Jhon Duran" / "Jader Duran").
    A row is matched only if exactly one Transfermarkt player fits; otherwise it is
    left unmatched rather than guessed.
    """
    fb = fb.copy()
    fb["tm_squad"] = fb["Squad"].map(FBREF_TO_TM_CLUB)
    if fb["tm_squad"].isna().any():
        raise KeyError(
            f"unknown FBref clubs: {sorted(fb.loc[fb['tm_squad'].isna(), 'Squad'].unique())}"
        )
    fb["key_name"] = fb["Player"].map(normalize_name)

    def words(name):
        return {w for w in name.split() if len(w) >= 3}

    ids, stages = [], []
    for _, row in fb.iterrows():
        club = tm[tm["squad"] == row["tm_squad"]]
        cand = club[club["key_name"] == row["key_name"]]
        stage = "1_name_club"
        if cand["tm_id"].nunique() != 1:
            cand = club[
                (club["birth_year"] == row["Born"])
                & club["key_name"].map(lambda n: bool(words(n) & words(row["key_name"])))
            ]
            stage = "2_club_born_word"
        if cand["tm_id"].nunique() == 1:
            ids.append(cand["tm_id"].iloc[0])
            stages.append(stage)
        else:
            ids.append(pd.NA)
            stages.append(pd.NA)
    fb["tm_id"] = ids
    fb["match_stage"] = stages

    by_id = tm.drop_duplicates("tm_id").set_index("tm_id")
    fb["Market_Value_Euro"] = fb["tm_id"].map(by_id["player_market_value_euro"])
    fb["tm_name"] = fb["tm_id"].map(by_id["player_name"])
    return fb


def build(raw: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fb_all = pd.read_csv(raw / "fbref" / "fbref_pl_players_standard.csv")
    teams = pd.read_csv(raw / "fbref" / "fbref_pl_teams_standard.csv")

    seasons = list(SEASONS) + [HOLDOUT_SEASON]
    df = pd.concat(
        match_season(fb_all[fb_all["Season_End_Year"] == s], load_tm(raw, s - 1)) for s in seasons
    )

    # two different FBref players must never share one Transfermarkt player
    clash = df.dropna(subset=["tm_id"]).groupby(["Season_End_Year", "tm_id"])["key_name"].nunique()
    assert (clash == 1).all(), clash[clash > 1]

    report = pd.crosstab(df["Season_End_Year"], df["match_stage"].fillna("unmatched"))
    report["match_rate"] = (1 - report["unmatched"] / report.sum(axis=1)).round(3)
    report.to_csv(out / "match_report.csv")
    df[df["tm_id"].isna()][["Season_End_Year", "Player", "Squad", "Born", "Min_Playing"]].to_csv(
        out / "unmatched.csv", index=False
    )
    fuzzy = df[(df["match_stage"] == "2_club_born_word") & (df["Player"] != df["tm_name"])]
    fuzzy[["Season_End_Year", "Player", "tm_name", "Squad", "Born"]].to_csv(
        out / "fuzzy_matches.csv", index=False
    )

    df = df.dropna(subset=["tm_id"]).rename(columns=RENAME)
    df["tm_id"] = df["tm_id"].astype(int)
    df["Player_Name"] = df["Player"]
    df["Player"] = df["Player_Name"] + "#" + df["tm_id"].astype(str)  # unique node key
    df = df.drop(columns=["Url", "Comp", "key_name", "tm_squad"])
    df[df["Year"].isin(SEASONS)].to_csv(out / "players_preprocessed_cleaned.csv", index=False)
    df[df["Year"] == HOLDOUT_SEASON].to_csv(out / "holdout_2025.csv", index=False)

    teams = teams[
        (teams["Team_or_Opponent"] == "team") & teams["Season_End_Year"].between(2019, 2025)
    ]
    teams = teams.drop(columns=["Comp", "Num_Players", "Team_or_Opponent", "Url"])
    teams.rename(columns=RENAME).to_csv(out / "teams_preprocessed.csv", index=False)

    print(report.to_string())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--out", type=Path, default=Path("data/processed/aligned"))
    args = ap.parse_args(argv)
    build(args.raw, args.out)


if __name__ == "__main__":
    main()
