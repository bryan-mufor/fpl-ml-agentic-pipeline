"""
fpl_data_collection.py — Cyan FPL Pipeline Step 1
===================================================
Fetches all data needed for the prediction model:
  - FPL API: players, teams, fixtures, availability
  - vaastav GitHub: 3-season historical GW data
  - Understat: team-level xG, xGA, npxG, PPDA, deep completions

Outputs:
  fpl_history.csv    — player-gameweek history with rolling features
  fpl_players.csv    — current players with next-GW fixture context
  fpl_fixtures.csv   — next-GW fixture lookup per team
  fpl_understat.csv  — raw Understat team match data (if available)

Usage:
  python fpl_data_collection.py
  python fpl_data_collection.py --workspace /path/to/workspace
"""

import argparse
import asyncio
import subprocess
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

# ── Install understat if needed ───────────────────────────────────────────────
subprocess.run([sys.executable, "-m", "pip", "install", "understat", "aiohttp",
                "-q"], capture_output=True)

import aiohttp
import numpy as np
import pandas as pd
import requests
from understat import Understat

# ── Constants ─────────────────────────────────────────────────────────────────
HISTORICAL_BASE = "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data"
FPL_API         = "https://fantasy.premierleague.com/api"
SEASONS         = ["2023-24", "2024-25", "2025-26"]
CURRENT_SEASON  = "2025-26"
UNDERSTAT_SEASON_MAP = {"2023-24": "2023", "2024-25": "2024", "2025-26": "2025"}

UNDERSTAT_TEAM_MAP = {
    "Arsenal": "Arsenal", "Aston Villa": "Aston Villa", "Brentford": "Brentford",
    "Brighton": "Brighton", "Burnley": "Burnley", "Chelsea": "Chelsea",
    "Crystal Palace": "Crystal Palace", "Everton": "Everton", "Fulham": "Fulham",
    "Ipswich": "Ipswich", "Leeds": "Leeds", "Leicester": "Leicester",
    "Liverpool": "Liverpool", "Luton": "Luton", "Man City": "Manchester City",
    "Man Utd": "Manchester United", "Newcastle": "Newcastle United",
    "Nott'm Forest": "Nottingham Forest", "Sheffield Utd": "Sheffield United",
    "Southampton": "Southampton", "Sunderland": "Sunderland", "Spurs": "Tottenham",
    "West Ham": "West Ham", "Wolves": "Wolverhampton Wanderers",
}


def log(msg):
    print(f"[DATA] {msg}", flush=True)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — FPL API: bootstrap, teams, players, fixtures
# ══════════════════════════════════════════════════════════════════════════════

def fetch_fpl_bootstrap():
    log("Fetching FPL bootstrap...")
    bootstrap = requests.get(f"{FPL_API}/bootstrap-static/", timeout=15).json()

    teams_df = pd.DataFrame(bootstrap["teams"])[[
        "id", "name", "short_name",
        "strength", "strength_attack_home", "strength_attack_away",
        "strength_defence_home", "strength_defence_away"
    ]]
    team_id_map = teams_df.set_index("id")["name"].to_dict()

    events          = pd.DataFrame(bootstrap["events"])
    current_gw_rows = events[events["is_current"] == True]["id"].values
    next_gw_rows    = events[events["is_next"]    == True]["id"].values
    current_gw = int(current_gw_rows[0]) if len(current_gw_rows) > 0 else int(events["id"].max())
    next_gw    = int(next_gw_rows[0])    if len(next_gw_rows)    > 0 else current_gw + 1

    log(f"Current GW: {current_gw} | Next GW: {next_gw}")
    log(f"Teams: {len(teams_df)}")
    return bootstrap, teams_df, team_id_map, current_gw, next_gw


def build_players_df(bootstrap, teams_df):
    log("Building players dataframe...")
    players_raw = pd.DataFrame(bootstrap["elements"])

    player_cols = [
        "id", "first_name", "second_name", "web_name", "team", "element_type",
        "now_cost", "total_points", "points_per_game", "form",
        "selected_by_percent", "transfers_in_event", "transfers_out_event",
        "minutes", "goals_scored", "assists", "clean_sheets", "goals_conceded",
        "own_goals", "penalties_saved", "penalties_missed",
        "yellow_cards", "red_cards", "saves", "bonus", "bps",
        "influence", "creativity", "threat", "ict_index",
        "expected_goals", "expected_assists",
        "expected_goal_involvements", "expected_goals_conceded",
        "value_form", "value_season",
        "status", "chance_of_playing_next_round", "chance_of_playing_this_round",
        "direct_freekicks_order", "corners_and_indirect_freekicks_order", "penalties_order",
    ]
    player_cols = [c for c in player_cols if c in players_raw.columns]
    players_df  = players_raw[player_cols].copy()

    players_df["price"]    = players_df["now_cost"] / 10
    players_df["position"] = players_df["element_type"].map({1: "GK", 2: "DEF", 3: "MID", 4: "FWD"})
    players_df["is_pen_taker"] = (players_df["penalties_order"] == 1).astype(int)
    players_df["is_set_piece_taker"] = (
        (players_df.get("direct_freekicks_order", pd.Series([99]*len(players_df))) <= 2) |
        (players_df.get("corners_and_indirect_freekicks_order", pd.Series([99]*len(players_df))) <= 2)
    ).astype(int)

    for col in ["form", "points_per_game", "selected_by_percent",
                "influence", "creativity", "threat", "ict_index",
                "expected_goals", "expected_assists",
                "expected_goal_involvements", "expected_goals_conceded",
                "value_form", "value_season"]:
        if col in players_df.columns:
            players_df[col] = pd.to_numeric(players_df[col], errors="coerce")

    players_df = players_df.merge(
        teams_df[["id", "name", "short_name",
                  "strength_attack_home", "strength_attack_away",
                  "strength_defence_home", "strength_defence_away"]],
        left_on="team", right_on="id", suffixes=("", "_team")
    ).rename(columns={"name": "team_name", "short_name": "team_short"})

    log(f"Players: {len(players_df)} | Pen takers: {players_df['is_pen_taker'].sum()} | SP takers: {players_df['is_set_piece_taker'].sum()}")
    return players_df


def fetch_fixtures(next_gw, team_id_map):
    log(f"Fetching GW{next_gw} fixtures...")
    fixtures    = requests.get(f"{FPL_API}/fixtures/", timeout=15).json()
    fixtures_df = pd.DataFrame(fixtures)

    next_gw_fixtures = fixtures_df[fixtures_df["event"] == next_gw].copy()
    next_gw_fixtures["home_team"] = next_gw_fixtures["team_h"].map(team_id_map)
    next_gw_fixtures["away_team"] = next_gw_fixtures["team_a"].map(team_id_map)

    fixture_lookup = {}
    for _, row in next_gw_fixtures.iterrows():
        fixture_lookup[row["team_h"]] = {
            "next_opponent_id": row["team_a"],
            "next_opponent":    row["away_team"],
            "next_is_home":     1,
            "next_fdr":         row["team_h_difficulty"],
        }
        fixture_lookup[row["team_a"]] = {
            "next_opponent_id": row["team_h"],
            "next_opponent":    row["home_team"],
            "next_is_home":     0,
            "next_fdr":         row["team_a_difficulty"],
        }

    fixture_df = pd.DataFrame(fixture_lookup).T.reset_index()
    fixture_df.columns = ["team_id", "next_opponent_id", "next_opponent", "next_is_home", "next_fdr"]
    fixture_df["team_id"]  = fixture_df["team_id"].astype(int)
    fixture_df["next_fdr"] = pd.to_numeric(fixture_df["next_fdr"])

    # Detect DGW/BGW
    team_counts = {}
    for _, row in next_gw_fixtures.iterrows():
        for tid in [row["team_h"], row["team_a"]]:
            team_counts[tid] = team_counts.get(tid, 0) + 1
    dgw_teams = [team_id_map.get(t, str(t)) for t, c in team_counts.items() if c >= 2]
    if dgw_teams:
        log(f"DGW teams detected: {dgw_teams}")

    log(f"Fixtures: {len(next_gw_fixtures)} games in GW{next_gw}")
    return fixture_df


def build_team_stats(players_df, current_gw):
    games_played = max(current_gw, 1)
    team_stats = players_df.groupby("team").agg(
        team_goals_conceded=("goals_conceded", "max"),
        team_goals_scored=("goals_scored", "sum"),
        team_clean_sheets=("clean_sheets", "max"),
    ).reset_index().rename(columns={"team": "team_id"})
    team_stats["cs_rate"]               = team_stats["team_clean_sheets"] / games_played
    team_stats["goals_conceded_per_game"] = team_stats["team_goals_conceded"] / games_played
    return team_stats


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 — Understat
# ══════════════════════════════════════════════════════════════════════════════

async def fetch_team_season(session, understat_name, understat_year):
    try:
        u     = Understat(session)
        teams = await u.get_teams("epl", understat_year)
        for team in teams:
            if team["title"] == understat_name:
                rows = []
                for m in team.get("history", []):
                    ppda_att     = m.get("ppda", {}).get("att")
                    ppda_def     = m.get("ppda", {}).get("def")
                    ppda_val     = (ppda_att / ppda_def) if ppda_def and ppda_def > 0 else None
                    ppda_all_att = m.get("ppda_allowed", {}).get("att")
                    ppda_all_def = m.get("ppda_allowed", {}).get("def")
                    ppda_allowed = (ppda_all_att / ppda_all_def) if ppda_all_def and ppda_all_def > 0 else None
                    rows.append({
                        "date": m.get("date"), "h_a": m.get("h_a"),
                        "xG": m.get("xG"), "xGA": m.get("xGA"),
                        "npxG": m.get("npxG"), "npxGA": m.get("npxGA"),
                        "ppda": ppda_val, "ppda_allowed": ppda_allowed,
                        "deep": m.get("deep"), "deep_allowed": m.get("deep_allowed"),
                        "scored": m.get("scored"), "missed": m.get("missed"),
                        "xpts": m.get("xpts"), "result": m.get("result"),
                    })
                return rows
        return []
    except Exception as e:
        return []


async def fetch_all_understat(seasons, team_map, season_map):
    all_records = []
    async with aiohttp.ClientSession() as session:
        for season_str, year_str in season_map.items():
            if season_str not in seasons:
                continue
            log(f"Fetching Understat {season_str}...")
            for fpl_name, us_name in team_map.items():
                rows = await fetch_team_season(session, us_name, year_str)
                for r in rows:
                    r["fpl_team_name"] = fpl_name
                    r["season"]        = season_str
                all_records.extend(rows)
            await asyncio.sleep(1)
    return all_records


def fetch_understat():
    try:
        records           = asyncio.run(fetch_all_understat(SEASONS, UNDERSTAT_TEAM_MAP, UNDERSTAT_SEASON_MAP))
        understat_team_df = pd.DataFrame(records)
        log(f"Understat: {len(understat_team_df):,} records across {understat_team_df['season'].nunique()} seasons")
        return understat_team_df
    except Exception as e:
        log(f"Understat failed: {e} — continuing without it")
        return pd.DataFrame()


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 — Historical data from vaastav
# ══════════════════════════════════════════════════════════════════════════════

def fetch_vaastav():
    log("Fetching vaastav historical data...")
    all_seasons = []
    for season in SEASONS:
        try:
            url = f"{HISTORICAL_BASE}/{season}/gws/merged_gw.csv"
            df  = pd.read_csv(url)
            df["season"] = season
            all_seasons.append(df)
            log(f"  {season}: {len(df):,} rows")
        except Exception as e:
            log(f"  {season}: failed — {e}")
        time.sleep(0.5)

    if not all_seasons:
        log("No historical data loaded")
        return pd.DataFrame()

    hist_df = pd.concat(all_seasons, ignore_index=True)
    log(f"Total historical rows: {len(hist_df):,}")

    rename_map = {
        "name": "web_name", "GW": "round", "team": "team_name",
        "selected": "selected_by_percent", "was_home": "was_home",
        "opponent_team": "opponent_team", "value": "price_raw",
        "element": "player_id", "position": "position",
        "kickoff_time": "kickoff_time",
        "expected_goals": "expected_goals", "expected_assists": "expected_assists",
        "expected_goal_involvements": "expected_goal_involvements",
        "expected_goals_conceded": "expected_goals_conceded",
        "ict_index": "ict_index", "influence": "influence",
        "creativity": "creativity", "threat": "threat",
    }
    hist_df = hist_df.rename(columns={k: v for k, v in rename_map.items() if k in hist_df.columns})
    if "price_raw" in hist_df.columns:
        hist_df["price"] = hist_df["price_raw"] / 10
    for col in ["ict_index", "influence", "creativity", "threat",
                "expected_goals", "expected_assists",
                "expected_goal_involvements", "expected_goals_conceded"]:
        if col in hist_df.columns:
            hist_df[col] = pd.to_numeric(hist_df[col], errors="coerce")

    return hist_df


# ══════════════════════════════════════════════════════════════════════════════
# STEP 4 — Current season history from FPL API
# ══════════════════════════════════════════════════════════════════════════════

def fetch_current_season_history(players_df):
    log("Fetching current season history from FPL API (this takes a few minutes)...")
    current_season_history = []
    player_ids = players_df["id"].tolist()
    total      = len(player_ids)

    for i, pid in enumerate(player_ids):
        try:
            resp = requests.get(f"{FPL_API}/element-summary/{pid}/", timeout=10).json()
            for gw_row in resp.get("history", []):
                gw_row["player_id"] = pid
                current_season_history.append(gw_row)
        except Exception:
            pass
        if i % 100 == 0:
            log(f"  {i}/{total} players fetched")
        time.sleep(0.3)

    current_df = pd.DataFrame(current_season_history)
    current_df["season"] = CURRENT_SEASON

    player_meta = players_df[["id", "web_name", "team_name", "position",
                               "is_pen_taker", "is_set_piece_taker"]].copy()
    current_df  = current_df.merge(player_meta, left_on="player_id", right_on="id", how="left")
    current_df  = current_df.drop(columns=["id"], errors="ignore")
    log(f"Current season: {len(current_df):,} GW records")
    return current_df


# ══════════════════════════════════════════════════════════════════════════════
# STEP 5 — Combine and engineer features
# ══════════════════════════════════════════════════════════════════════════════

def combine_data(hist_df, current_df, players_df, fixture_df, understat_team_df, teams_df):
    log("Combining historical and current data...")

    shared_cols = [
        "player_id", "web_name", "season", "round", "position",
        "total_points", "minutes", "goals_scored", "assists",
        "clean_sheets", "goals_conceded", "bonus", "bps",
        "yellow_cards", "red_cards", "saves",
        "influence", "creativity", "threat", "ict_index",
        "expected_goals", "expected_assists",
        "expected_goal_involvements", "expected_goals_conceded",
        "was_home", "opponent_team", "price",
        "is_pen_taker", "is_set_piece_taker",
        "team_name", "kickoff_time",
    ]

    frames = []
    if len(hist_df) > 0:
        hist_df   = hist_df.loc[:, ~hist_df.columns.duplicated()]
        frames.append(hist_df[[c for c in shared_cols if c in hist_df.columns]])

    current_df = current_df.loc[:, ~current_df.columns.duplicated()]
    frames.append(current_df[[c for c in shared_cols if c in current_df.columns]])

    full_df = pd.concat(frames, ignore_index=True)
    full_df = full_df[full_df["minutes"] > 0].copy()
    log(f"Combined: {len(full_df):,} rows")

    # Dedup
    full_df = (
        full_df.sort_values("minutes", ascending=False)
        .drop_duplicates(subset=["player_id", "round", "season"], keep="first")
        .reset_index(drop=True)
    )
    log(f"After dedup: {len(full_df):,} rows")

    # Fill team_name
    player_team = (players_df[["id", "team_name"]].rename(columns={"id": "player_id"})
                   .drop_duplicates(subset="player_id"))
    full_df = full_df.merge(player_team, on="player_id", how="left", suffixes=("", "_cur"))
    full_df["team_name"] = full_df["team_name"].fillna(full_df["team_name_cur"])
    full_df = full_df.drop(columns=["team_name_cur"], errors="ignore")

    # FDR
    fdr_lookup = fixture_df.set_index("team_id")["next_fdr"].to_dict()
    full_df["opp_defence_strength"] = full_df["opponent_team"].map(fdr_lookup).fillna(3)

    # Understat merge
    if len(understat_team_df) > 0:
        log("Merging Understat stats...")
        understat_team_df["date"] = pd.to_datetime(
            understat_team_df["date"], errors="coerce"
        ).dt.date.astype(str)

        us_own = understat_team_df.rename(columns={
            "fpl_team_name": "team_name", "xG": "us_xG", "xGA": "us_xGA",
            "npxG": "us_npxG", "npxGA": "us_npxGA", "ppda": "us_ppda",
            "ppda_allowed": "us_ppda_allowed", "deep": "us_deep",
            "deep_allowed": "us_deep_allowed", "scored": "us_scored",
            "missed": "us_missed", "xpts": "us_xpts",
        })[["team_name", "season", "date",
            "us_xG", "us_xGA", "us_npxG", "us_npxGA",
            "us_ppda", "us_ppda_allowed", "us_deep", "us_deep_allowed",
            "us_scored", "us_missed", "us_xpts"]]

        if "kickoff_time" in full_df.columns:
            full_df["match_date"] = pd.to_datetime(
                full_df["kickoff_time"], errors="coerce"
            ).dt.date.astype(str)
        else:
            full_df["match_date"] = None

        full_df = full_df.merge(
            us_own, left_on=["team_name", "season", "match_date"],
            right_on=["team_name", "season", "date"], how="left"
        ).drop(columns=["date"], errors="ignore")
        log(f"Own Understat matched: {full_df['us_xG'].notna().sum():,} rows")

        us_opp = us_own.rename(columns={
            "team_name": "opp_team_name", "us_xG": "opp_us_xG", "us_xGA": "opp_us_xGA",
            "us_npxG": "opp_us_npxG", "us_npxGA": "opp_us_npxGA",
            "us_ppda": "opp_us_ppda", "us_ppda_allowed": "opp_us_ppda_allowed",
            "us_deep": "opp_us_deep", "us_deep_allowed": "opp_us_deep_allowed",
            "us_xpts": "opp_us_xpts",
        })
        full_df["opp_team_name"] = full_df["opponent_team"].map(
            teams_df.set_index("id")["name"].to_dict()
        )
        full_df = full_df.merge(
            us_opp[["opp_team_name", "season", "date",
                    "opp_us_xG", "opp_us_xGA", "opp_us_npxG", "opp_us_npxGA",
                    "opp_us_ppda", "opp_us_ppda_allowed",
                    "opp_us_deep", "opp_us_deep_allowed", "opp_us_xpts"]],
            left_on=["opp_team_name", "season", "match_date"],
            right_on=["opp_team_name", "season", "date"], how="left"
        ).drop(columns=["date"], errors="ignore")
        log(f"Opp Understat matched: {full_df['opp_us_xG'].notna().sum():,} rows")

    # League rank
    full_df = full_df.sort_values(["season", "round", "team_name"]).reset_index(drop=True)
    trg = full_df.groupby(["season", "round", "team_name"]).agg(
        team_gf=("goals_scored", "sum"), team_ga=("goals_conceded", "max")
    ).reset_index().sort_values(["season", "team_name", "round"])
    trg["cum_gd"] = trg.groupby(["season", "team_name"])["team_gf"].cumsum() - \
                    trg.groupby(["season", "team_name"])["team_ga"].cumsum()
    trg["league_rank"] = trg.groupby(["season", "round"])["cum_gd"].rank(
        ascending=False, method="min"
    )
    full_df = full_df.merge(
        trg[["season", "round", "team_name", "league_rank"]],
        on=["season", "round", "team_name"], how="left"
    )

    # Rolling averages — 5 windows
    log("Computing rolling averages (1, 3, 5, 10, 38 matches)...")
    full_df = full_df.sort_values(["player_id", "season", "round"]).reset_index(drop=True)

    roll_core = [
        "total_points", "minutes", "goals_scored", "assists",
        "clean_sheets", "goals_conceded", "bonus", "bps",
        "influence", "creativity", "threat", "ict_index",
        "expected_goals", "expected_assists",
        "expected_goal_involvements", "expected_goals_conceded",
        "saves", "opp_defence_strength",
    ]
    roll_us = [c for c in [
        "us_xG", "us_xGA", "us_npxG", "us_npxGA",
        "us_ppda", "us_ppda_allowed", "us_deep", "us_deep_allowed",
        "opp_us_xG", "opp_us_xGA", "opp_us_ppda", "opp_us_deep",
    ] if c in full_df.columns and full_df[c].notna().sum() > 0]

    roll_cols = [c for c in roll_core + roll_us if c in full_df.columns]

    for window in [1, 3, 5, 10, 38]:
        for col in roll_cols:
            full_df[f"{col}_roll{window}"] = (
                full_df.groupby("player_id")[col]
                .transform(lambda x: x.rolling(window, min_periods=1, closed="left").mean())
            )

    full_df["points_std5"] = (
        full_df.groupby("player_id")["total_points"]
        .transform(lambda x: x.rolling(5, min_periods=2, closed="left").std())
    )
    full_df["minutes_trend"]     = full_df["minutes_roll3"] - full_df["minutes_roll10"]
    full_df["max_points_roll10"] = (
        full_df.groupby("player_id")["total_points"]
        .transform(lambda x: x.rolling(10, min_periods=1, closed="left").max())
    )
    full_df["haul_rate_roll10"] = (
        full_df.groupby("player_id")["total_points"]
        .transform(lambda x: x.rolling(10, min_periods=1, closed="left")
                   .apply(lambda g: (g >= 9).mean(), raw=True))
    )
    full_df["explosive_potential"] = full_df["max_points_roll10"] - full_df["total_points_roll10"]

    log(f"Rolling averages built. Total columns: {len(full_df.columns)}")
    return full_df


def build_players_with_fixtures(players_df, fixture_df, team_stats):
    pwf = players_df.merge(fixture_df, left_on="team", right_on="team_id", how="left")
    pwf = pwf.merge(
        team_stats[["team_id", "cs_rate", "goals_conceded_per_game"]].rename(
            columns={"team_id": "next_opponent_id",
                     "cs_rate": "opp_cs_rate",
                     "goals_conceded_per_game": "opp_goals_conceded_pg"}
        ),
        on="next_opponent_id", how="left"
    )
    return pwf


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def run(workspace: Path):
    print(f"\n{'='*60}")
    print(f"  FPL DATA COLLECTION")
    print(f"{'='*60}\n")

    workspace.mkdir(parents=True, exist_ok=True)

    bootstrap, teams_df, team_id_map, current_gw, next_gw = fetch_fpl_bootstrap()
    players_df  = build_players_df(bootstrap, teams_df)
    fixture_df  = fetch_fixtures(next_gw, team_id_map)
    team_stats  = build_team_stats(players_df, current_gw)
    understat_df = fetch_understat()
    hist_df     = fetch_vaastav()
    current_df  = fetch_current_season_history(players_df)
    full_df     = combine_data(hist_df, current_df, players_df, fixture_df, understat_df, teams_df)
    pwf         = build_players_with_fixtures(players_df, fixture_df, team_stats)

    # Validate
    log("=== VALIDATION ===")
    log(f"Rows: {len(full_df):,} | Seasons: {full_df['season'].value_counts().to_dict()}")
    log(f"team_name nulls: {full_df['team_name'].isna().sum()}")
    log(f"Duplicates: {full_df.duplicated(subset=['player_id','round','season']).sum()}")
    us_cols = [c for c in full_df.columns if c.startswith("us_") or c.startswith("opp_us_")]
    log(f"Understat cols: {len(us_cols)}")

    # Save
    full_df.to_csv(workspace / "fpl_history.csv", index=False)
    pwf.to_csv(workspace / "fpl_players.csv", index=False)
    fixture_df.to_csv(workspace / "fpl_fixtures.csv", index=False)
    if len(understat_df) > 0:
        understat_df.to_csv(workspace / "fpl_understat.csv", index=False)

    log(f"Saved fpl_history.csv    — {len(full_df):,} rows")
    log(f"Saved fpl_players.csv    — {len(pwf)} players")
    log(f"Saved fpl_fixtures.csv   — {len(fixture_df)} teams")
    if len(understat_df) > 0:
        log(f"Saved fpl_understat.csv  — {len(understat_df):,} records")

    print(f"\n✅ Data collection complete → {workspace}")
    return next_gw


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FPL Data Collection")
    parser.add_argument("--workspace", default=str(Path.home() / ".openclaw" / "workspace-cyan"),
                        help="Workspace directory")
    args = parser.parse_args()
    run(Path(args.workspace))
