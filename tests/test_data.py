import pandas as pd

from pmv.data import match_season, normalize_name


def _tm(rows):
    df = pd.DataFrame(
        rows, columns=["player_name", "squad", "tm_id", "birth_year", "player_market_value_euro"]
    )
    df["key_name"] = df["player_name"].map(normalize_name)
    return df


def _fb(rows):
    return pd.DataFrame(rows, columns=["Player", "Squad", "Born"])


def test_normalize_name():
    assert normalize_name("Gylfi Sigurðsson") == "gylfi sigurdsson"
    assert normalize_name("Martin Ødegaard") == "martin odegaard"
    assert normalize_name("N'Golo Kanté") == "n golo kante"


def test_match_uses_club_and_rejects_birth_year_mismatch():
    tm = _tm(
        [
            ["Emerson", "West Ham United", 1, 1994, 10e6],  # Emerson Palmieri
            ["Emerson Royal", "Tottenham Hotspur", 2, 1999, 20e6],
            ["Ben Davies", "Tottenham Hotspur", 3, 1993, 5e6],
            ["Ben Davies", "Liverpool FC", 4, 1995, 1e6],  # homonym
        ]
    )
    fb = _fb(
        [
            ["Emerson", "Tottenham", 1999],
            ["Emerson Palmieri", "West Ham", 1994],
            ["Ben Davies", "Tottenham", 1993],
            ["Ben Davies", "Liverpool", 1995],
        ]
    )
    m = match_season(fb, tm)
    assert m["tm_id"].tolist() == [2, 1, 3, 4]
    assert m["Market_Value_Euro"].tolist() == [20e6, 10e6, 5e6, 1e6]


def test_each_row_matches_at_most_one_player():
    tm = _tm(
        [["John Smith", "Arsenal FC", 1, 2000, 1e6], ["John Smith", "Arsenal FC", 2, 2000, 2e6]]
    )
    m = match_season(_fb([["John Smith", "Arsenal", 2000]]), tm)
    assert m["tm_id"].isna().all()  # ambiguous: left unmatched rather than guessed
