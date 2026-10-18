"""
Build a team-season dataset (one row per playoff team per season) from
FiveThirtyEight's game-level NBA Elo data, and attach the regular-season MVP.

Every feature is computed from REGULAR-SEASON games only, so nothing that
happens in the playoffs can leak into the model.

Output: data/team_seasons.csv
"""
from pathlib import Path
import urllib.request

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW_URL = "https://raw.githubusercontent.com/fivethirtyeight/data/master/nba-elo/nbaallelo.csv"

FIRST_SEASON = 1956  # the MVP award starts in the 1955-56 season
LAST_SEASON = 2015   # last season in the FiveThirtyEight file

# Full team name (as written in the MVP file) -> franchise id used by FiveThirtyEight
MVP_TEAM_TO_FRANCHISE = {
    "Saint Louis Hawks": "Hawks", "Boston Celtics": "Celtics",
    "Philadelphia Warriors": "Warriors", "Golden State Warriors": "Warriors",
    "Cincinnati Royals": "Kings", "Philadelphia 76ers": "Sixers",
    "Baltimore Bullets": "Wizards", "New York Knicks": "Knicks",
    "Milwaukee Bucks": "Bucks", "Los Angeles Lakers": "Lakers",
    "Buffalo Braves": "Clippers", "Portland Trail Blazers": "Trailblazers",
    "Houston Rockets": "Rockets", "Chicago Bulls": "Bulls",
    "Phoenix Suns": "Suns", "San Antonio Spurs": "Spurs", "Utah Jazz": "Jazz",
    "Minnesota Timberwolves": "Timberwolves", "Dallas Mavericks": "Mavericks",
    "Cleveland Cavaliers": "Cavaliers", "Miami Heat": "Heat",
    "Oklahoma City Thunder": "Thunder",
}


def load_games() -> pd.DataFrame:
    path = DATA / "nbaallelo.csv"
    if not path.exists():
        print(f"Downloading raw game data to {path} ...")
        urllib.request.urlretrieve(RAW_URL, path)
    g = pd.read_csv(path)
    # NBA only; every game appears twice (once per team), which is what we want
    return g[g["lg_id"] == "NBA"].copy()


def champions(games: pd.DataFrame) -> pd.Series:
    """Champion = winner of the last playoff game of each season."""
    po = games[(games["is_playoffs"] == 1) & (games["_iscopy"] == 0)]
    last = po.sort_values("gameorder").groupby("year_id").tail(1)
    champ = np.where(last["game_result"] == "W", last["fran_id"], last["opp_fran"])
    return pd.Series(champ, index=last["year_id"].values, name="champion")


def team_season_features(games: pd.DataFrame) -> pd.DataFrame:
    reg = games[games["is_playoffs"] == 0].sort_values("gameorder")
    reg = reg.assign(win=(reg["game_result"] == "W").astype(int),
                     margin=reg["pts"] - reg["opp_pts"])

    grp = reg.groupby(["year_id", "fran_id"])
    feats = pd.DataFrame({
        "games": grp.size(),
        "win_pct": grp["win"].mean(),
        "point_diff": grp["margin"].mean(),          # average margin of victory
        "elo_end": grp["elo_n"].last(),              # Elo after the final regular-season game
        "elo_start": grp["elo_i"].first(),
        "opp_elo_avg": grp["opp_elo_i"].mean(),      # strength of schedule
    })
    # Form over the last 20 regular-season games
    last20 = reg.groupby(["year_id", "fran_id"]).tail(20).groupby(["year_id", "fran_id"])
    feats["win_pct_last20"] = last20["win"].mean()
    feats["elo_gain"] = feats["elo_end"] - feats["elo_start"]
    feats = feats.reset_index().rename(columns={"year_id": "season", "fran_id": "team"})

    # Playoff experience: playoff wins in the PREVIOUS season (known before the playoffs start)
    po = games[games["is_playoffs"] == 1]
    po_wins = (po.assign(win=(po["game_result"] == "W").astype(int))
                 .groupby(["year_id", "fran_id"])["win"].sum()
                 .rename("prev_playoff_wins").reset_index())
    po_wins["season"] = po_wins["year_id"] + 1
    feats = feats.merge(po_wins[["season", "fran_id", "prev_playoff_wins"]]
                        .rename(columns={"fran_id": "team"}),
                        on=["season", "team"], how="left")
    feats["prev_playoff_wins"] = feats["prev_playoff_wins"].fillna(0)

    # Keep only teams that made the playoffs (this is known before the playoffs start)
    playoff_teams = po[["year_id", "fran_id"]].drop_duplicates()
    playoff_teams.columns = ["season", "team"]
    return feats.merge(playoff_teams, on=["season", "team"])


def load_mvp() -> pd.DataFrame:
    mvp = pd.read_csv(DATA / "mvp_raw.csv", encoding="latin-1").dropna(subset=["Year"])
    mvp["season"] = mvp["Year"].astype(int)
    mvp["mvp_team"] = mvp["MVP Team"].map(MVP_TEAM_TO_FRANCHISE)
    missing = mvp.loc[mvp["mvp_team"].isna() & mvp["season"].between(FIRST_SEASON, LAST_SEASON)]
    assert missing.empty, f"Unmapped MVP teams: {missing['MVP Team'].unique()}"
    mvp["mvp_name"] = mvp["MVP Name"].str.strip()
    return mvp[["season", "mvp_name", "mvp_team"]]


def main() -> None:
    games = load_games()
    df = team_season_features(games)
    df = df.merge(champions(games).rename_axis("season").reset_index(), on="season")
    df["is_champion"] = (df["team"] == df["champion"]).astype(int)

    df = df.merge(load_mvp(), on="season", how="left")
    df["has_mvp"] = (df["team"] == df["mvp_team"]).astype(int)

    df = df[df["season"].between(FIRST_SEASON, LAST_SEASON)]
    df = df.drop(columns=["champion", "mvp_team"]).sort_values(["season", "team"])

    # Sanity checks
    per_season = df.groupby("season")["is_champion"].sum()
    assert (per_season == 1).all(), "every season must have exactly one champion"

    out = DATA / "team_seasons.csv"
    df.to_csv(out, index=False)
    print(f"Saved {len(df)} team-seasons across {df['season'].nunique()} seasons -> {out}")
    print(f"MVP's team made the playoffs in {df.groupby('season')['has_mvp'].max().sum()} "
          f"of {df['season'].nunique()} seasons")


if __name__ == "__main__":
    main()
