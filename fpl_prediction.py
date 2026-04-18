"""
fpl_prediction.py — Cyan FPL Pipeline Step 2
=============================================
Trains position-specific XGBoost + Random Forest ensemble and
generates the player shortlist for the optimizer.

Reads:  fpl_history.csv, fpl_players.csv (from fpl_data_collection.py)
Writes: fpl_shortlist.csv

Usage:
  python fpl_prediction.py
  python fpl_prediction.py --workspace /path/to/workspace
"""

import argparse
import subprocess
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

subprocess.run([sys.executable, "-m", "pip", "install", "xgboost", "optuna", "-q"],
               capture_output=True)

import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

optuna.logging.set_verbosity(optuna.logging.WARNING)


def log(msg):
    print(f"[PRED] {msg}", flush=True)


# ══════════════════════════════════════════════════════════════════════════════
# FEATURE DEFINITIONS
# ══════════════════════════════════════════════════════════════════════════════

BASE_FEATURES = [
    "venue_code", "opp_code", "season_code", "round",
    "opp_defence_strength", "league_rank",
]
WINDOWS = [1, 3, 5, 10, 38]

GK_CORE  = ["total_points","minutes","saves","clean_sheets","goals_conceded",
             "bonus","bps","expected_goals_conceded",
             "us_xGA","us_ppda_allowed","us_deep_allowed",
             "opp_us_xG","opp_us_npxG","opp_us_ppda","opp_us_deep"]

DEF_CORE = ["total_points","minutes","clean_sheets","goals_conceded",
             "goals_scored","assists","bonus","bps","yellow_cards",
             "expected_goals","expected_assists","expected_goals_conceded",
             "us_xGA","us_ppda_allowed","us_deep_allowed",
             "opp_us_xG","opp_us_npxG","opp_us_ppda"]

MID_CORE = ["total_points","minutes","goals_scored","assists",
             "clean_sheets","goals_conceded","bonus","bps",
             "influence","creativity","threat","ict_index",
             "expected_goals","expected_assists","expected_goal_involvements",
             "us_xG","us_npxG","us_deep",
             "opp_us_xGA","opp_us_ppda_allowed","opp_us_deep_allowed"]

FWD_CORE = ["total_points","minutes","goals_scored","assists",
             "bonus","bps","threat","ict_index",
             "expected_goals","expected_assists","expected_goal_involvements",
             "us_xG","us_npxG","us_deep",
             "opp_us_xGA","opp_us_ppda_allowed","opp_us_deep_allowed"]

GK_EXTRA  = ["is_pen_taker"]
DEF_EXTRA = ["is_set_piece_taker"]
MID_EXTRA = ["is_pen_taker","is_set_piece_taker","points_std5","minutes_trend",
              "max_points_roll10","haul_rate_roll10","explosive_potential"]
FWD_EXTRA = ["is_pen_taker","points_std5","minutes_trend",
              "max_points_roll10","haul_rate_roll10","explosive_potential"]


def build_features(core_cols, extra_cols, history):
    rolling = [f"{c}_roll{w}" for w in WINDOWS for c in core_cols
               if f"{c}_roll{w}" in history.columns]
    extras  = [c for c in extra_cols if c in history.columns]
    all_f   = list(set(BASE_FEATURES + rolling + extras))
    return [f for f in all_f if f in history.columns]


# ══════════════════════════════════════════════════════════════════════════════
# TRAINING
# ══════════════════════════════════════════════════════════════════════════════

def tune_xgb(X_train, y_train, X_val, y_val, n_trials=30):
    def objective(trial):
        params = {
            "n_estimators":     trial.suggest_int("n_estimators", 200, 800),
            "max_depth":        trial.suggest_int("max_depth", 3, 8),
            "learning_rate":    trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "subsample":        trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 3, 20),
            "gamma":            trial.suggest_float("gamma", 0.0, 0.5),
            "reg_alpha":        trial.suggest_float("reg_alpha", 0.0, 1.0),
            "reg_lambda":       trial.suggest_float("reg_lambda", 0.1, 2.0),
            "random_state": 42, "n_jobs": -1, "verbosity": 0,
        }
        model = xgb.XGBRegressor(**params)
        model.fit(X_train, y_train, verbose=False)
        return mean_absolute_error(y_val, model.predict(X_val).clip(0))

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return study.best_params


def train_models(history, position_features):
    log("Preparing training data...")

    model_data = history.dropna(subset=["total_points"]).copy()
    for pos, feats in position_features.items():
        mask = model_data["position"] == pos
        model_data.loc[mask, feats] = model_data.loc[mask, feats].fillna(0)
    model_data = model_data[model_data["round"] > 1]

    current_season  = "2025-26"
    backtest_season = "2024-25"
    train_season    = "2023-24"
    early_gw        = 10
    holdout_gw      = 24

    train_mask = (
        (model_data["season"] == train_season) |
        (model_data["season"] == backtest_season) |
        ((model_data["season"] == current_season) & (model_data["round"] <= early_gw))
    )
    test_mask = (
        (model_data["season"] == current_season) &
        (model_data["round"] > early_gw) &
        (model_data["round"] < holdout_gw)
    )

    fit_data = model_data[train_mask].copy()
    fit_data["sample_weight"] = fit_data["season"].map({
        train_season: 1.0, backtest_season: 2.0, current_season: 4.0,
    }).fillna(1.0)
    test = model_data[test_mask].copy()

    log(f"Training rows: {len(fit_data):,} | Test rows: {len(test):,}")

    models       = {}
    eval_results = {}

    for pos in ["GK", "DEF", "MID", "FWD"]:
        feats    = position_features[pos]
        pos_fit  = fit_data[fit_data["position"] == pos].copy()
        pos_test = test[test["position"] == pos].copy()

        if len(pos_fit) < 50:
            log(f"  {pos}: insufficient data ({len(pos_fit)} rows) — skipping")
            continue

        pos_fit[feats]  = pos_fit[feats].fillna(0)
        pos_test[feats] = pos_test[feats].fillna(0)

        X_fit, y_fit    = pos_fit[feats], pos_fit["total_points"]
        weights         = pos_fit["sample_weight"]
        X_val, y_val    = pos_test[feats], pos_test["total_points"]

        log(f"  {pos}: {len(pos_fit):,} rows | {len(feats)} features | tuning...")

        best_params = tune_xgb(X_fit, y_fit, X_val, y_val, n_trials=30)
        best_params.update({"random_state": 42, "n_jobs": -1, "verbosity": 0})

        xgb_model = xgb.XGBRegressor(**best_params)
        xgb_model.fit(X_fit, y_fit, sample_weight=weights, verbose=False)

        rf_model = RandomForestRegressor(
            n_estimators=300, max_depth=best_params["max_depth"],
            min_samples_leaf=10, max_features="sqrt",
            random_state=42, n_jobs=-1,
        )
        rf_model.fit(X_fit, y_fit, sample_weight=weights)

        if len(X_val) > 0:
            xgb_p = xgb_model.predict(X_val).clip(0)
            rf_p  = rf_model.predict(X_val).clip(0)
            ens   = 0.6 * xgb_p + 0.4 * rf_p
            mae   = mean_absolute_error(y_val, ens)
            log(f"  {pos}: ensemble MAE={mae:.2f} (avg actual={y_val.mean():.1f})")
            eval_results[pos] = mae

        models[pos] = (xgb_model, rf_model, feats)

    log("All models trained")
    return models, eval_results


# ══════════════════════════════════════════════════════════════════════════════
# PREDICTION
# ══════════════════════════════════════════════════════════════════════════════

def predict_next_gw(players_df, history_df, models, position_features):
    log("Generating predictions...")

    latest = (
        history_df
        .sort_values(["player_id", "season", "round"])
        .groupby("player_id")
        .last()
        .reset_index()
    )

    fixture_cols = [
        "id", "next_fdr", "next_is_home", "next_opponent", "next_opponent_id",
        "opp_cs_rate", "opp_goals_conceded_pg", "price",
        "status", "chance_of_playing_next_round",
        "is_pen_taker", "is_set_piece_taker", "web_name", "position", "team_name"
    ]
    fixture_cols = [c for c in fixture_cols if c in players_df.columns]

    pred_df = latest.merge(
        players_df[fixture_cols],
        left_on="player_id", right_on="id", how="inner",
        suffixes=("_hist", "")
    )

    if "next_is_home"     in pred_df.columns:
        pred_df["venue_code"] = pred_df["next_is_home"].fillna(0).astype(int)
    if "next_opponent_id" in pred_df.columns:
        pred_df["opp_code"]   = pred_df["next_opponent_id"].fillna(0).astype(int) % 20
    if "next_fdr"         in pred_df.columns:
        pred_df["opp_defence_strength"] = pred_df["next_fdr"].fillna(3)

    for flag in ["is_pen_taker", "is_set_piece_taker"]:
        col = flag if flag in pred_df.columns else f"{flag}_hist"
        if col in pred_df.columns:
            pred_df[flag] = pred_df[col].fillna(0).astype(int)

    if "status" in pred_df.columns:
        pred_df = pred_df[pred_df["status"].isin(["a", "d"])]
    if "minutes_roll3" in pred_df.columns:
        pred_df = pred_df[pred_df["minutes_roll3"] > 20]

    pred_df = pred_df.copy()
    pred_df["predicted_points"] = np.nan

    for pos, (xgb_m, rf_m, feats) in models.items():
        mask = pred_df["position"] == pos
        if mask.sum() == 0:
            continue
        pos_df = pred_df[mask].copy()
        for f in feats:
            if f not in pos_df.columns:
                pos_df[f] = 0
        pos_df[feats] = pos_df[feats].fillna(0)
        xgb_p = xgb_m.predict(pos_df[feats]).clip(0)
        rf_p  = rf_m.predict(pos_df[feats]).clip(0)
        pred_df.loc[mask, "predicted_points"] = (0.6 * xgb_p + 0.4 * rf_p).round(1)

    predictions = pred_df.dropna(subset=["predicted_points"]).sort_values(
        "predicted_points", ascending=False
    )
    log(f"Predictions: {len(predictions)} players")
    return predictions


# ══════════════════════════════════════════════════════════════════════════════
# SAVE SHORTLIST
# ══════════════════════════════════════════════════════════════════════════════

def save_shortlist(predictions, workspace):
    shortlist_parts = []
    for pos in ["GK", "DEF", "MID", "FWD"]:
        shortlist_parts.append(predictions[predictions["position"] == pos].head(10))

    shortlist_df = pd.concat(shortlist_parts).reset_index(drop=True)

    save_cols = [
        "web_name", "team_name", "position", "price",
        "predicted_points", "next_opponent", "next_fdr", "next_is_home",
        "total_points_roll5", "max_points_roll10", "haul_rate_roll10",
        "minutes_roll3", "starts_rate_roll5", "is_pen_taker", "is_set_piece_taker",
        "status", "chance_of_playing_next_round",
    ]
    save_cols = [c for c in save_cols if c in shortlist_df.columns]
    shortlist_df[save_cols].to_csv(workspace / "fpl_shortlist.csv", index=False)
    log(f"Saved fpl_shortlist.csv — {len(shortlist_df)} players (top 10 per position)")
    return shortlist_df, predictions


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def run(workspace: Path):
    print(f"\n{'='*60}")
    print(f"  FPL PREDICTION MODEL")
    print(f"{'='*60}\n")

    history = pd.read_csv(workspace / "fpl_history.csv")
    players = pd.read_csv(workspace / "fpl_players.csv")
    log(f"History: {len(history):,} rows | Players: {len(players)}")

    # Feature engineering
    history["venue_code"]    = history["was_home"].astype(int)
    history["opp_code"]      = history["opponent_team"].astype("category").cat.codes
    season_map = {"2023-24": 0, "2024-25": 1, "2025-26": 2}
    history["season_code"]   = history["season"].map(season_map).fillna(0)
    for flag in ["is_pen_taker", "is_set_piece_taker"]:
        if flag not in history.columns:
            history[flag] = 0
        history[flag] = history[flag].fillna(0).astype(int)

    position_features = {
        "GK":  build_features(GK_CORE,  GK_EXTRA,  history),
        "DEF": build_features(DEF_CORE, DEF_EXTRA, history),
        "MID": build_features(MID_CORE, MID_EXTRA, history),
        "FWD": build_features(FWD_CORE, FWD_EXTRA, history),
    }
    for pos, feats in position_features.items():
        log(f"  {pos}: {len(feats)} features")

    models, eval_results = train_models(history, position_features)
    predictions = predict_next_gw(players, history, models, position_features)
    shortlist_df, full_predictions = save_shortlist(predictions, workspace)

    print(f"\n✅ Prediction complete → {workspace / 'fpl_shortlist.csv'}")
    return models, position_features, full_predictions, shortlist_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FPL Prediction Model")
    parser.add_argument("--workspace", default=str(Path.home() / ".openclaw" / "workspace-cyan"),
                        help="Workspace directory")
    args = parser.parse_args()
    run(Path(args.workspace))
