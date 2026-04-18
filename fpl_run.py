"""
fpl_run.py — Cyan FPL Master Pipeline
======================================
Runs all three steps in sequence and produces Cyan's full weekly output.

Steps:
  1. fpl_data_collection.py  — fetch live data, build feature dataset
  2. fpl_prediction.py       — train models, generate predictions
  3. fpl_optimizer.py        — MILP squad selection, sanity checks, report

Output to console (and saved to workspace):
  - Top 20 players by predicted points (model raw ranking)
  - Top 20 players by adj_xP (after qualitative adjustments)
  - Final recommended squad with confidence ratings
  - Cyan's weekly GW report

Usage:
  python fpl_run.py --gw 33
  python fpl_run.py --gw 33 --debug
  python fpl_run.py --gw 33 --skip-data     # reuse today's existing data
  python fpl_run.py --gw 33 --skip-model    # reuse today's existing shortlist

Cyan's heartbeat command:
  python fpl_run.py --gw $(python detect_gw.py)
"""

import argparse
import json
import sys
import warnings
from datetime import datetime, date
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

# ── Workspace ─────────────────────────────────────────────────────────────────
DEFAULT_WORKSPACE = Path.home() / ".openclaw" / "workspace-cyan"

# ── Qualitative adjustment constants (mirrored from fpl_optimizer.py) ─────────
BUDGET_LIMIT   = 100.0
MAX_PER_CLUB   = 3
POS_COUNTS     = {"GK": 2, "DEF": 5, "MID": 5, "FWD": 3}
MIN_PSTART_XI  = 0.60
MIN_PSTART_SQ  = 0.10
ADJ_ROTATION   = 0.60
ADJ_CONSENSUS  = 1.10
ADJ_NEGATIVE   = 0.85
ADJ_DGW        = 1.90
ADJ_PENALTY    = 1.50
ADJ_CORNERS    = 0.80
BENCH_WEIGHT   = 0.15


def banner(title):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}\n")


def log(step, msg):
    print(f"[{step}] {msg}", flush=True)


# ══════════════════════════════════════════════════════════════════════════════
# STEP RUNNERS — import and call each module's run() function
# ══════════════════════════════════════════════════════════════════════════════

def run_data_collection(workspace: Path, debug: bool):
    banner("STEP 1 — DATA COLLECTION")
    try:
        import fpl_data_collection as dc
        next_gw = dc.run(workspace)
        log("OK", f"Data collection complete. Next GW: {next_gw}")
        return next_gw
    except Exception as e:
        log("ERR", f"Data collection failed: {e}")
        if debug:
            import traceback
            traceback.print_exc()
        # Try to detect GW from existing deadline file
        deadline_path = workspace / "fpl_deadline.json"
        if deadline_path.exists():
            with open(deadline_path) as f:
                d = json.load(f)
            gw = d.get("next_gw")
            if gw:
                log("WARN", f"Using GW {gw} from cached deadline file")
                return gw
        raise RuntimeError("Data collection failed and no cached GW found") from e


def run_prediction(workspace: Path, debug: bool):
    banner("STEP 2 — ML MODEL")
    try:
        import fpl_prediction as pred
        models, position_features, full_predictions, shortlist_df = pred.run(workspace)
        log("OK", f"Predictions generated for {len(full_predictions)} players")
        return models, position_features, full_predictions, shortlist_df
    except Exception as e:
        log("ERR", f"Prediction failed: {e}")
        if debug:
            import traceback
            traceback.print_exc()
        raise RuntimeError("Prediction step failed") from e


def run_optimizer(workspace: Path, gw: int, debug: bool):
    banner("STEP 3 — MILP OPTIMIZER")
    try:
        import fpl_optimizer as opt
        shortlist_path = workspace / "fpl_shortlist.csv"
        result = opt.run(gw=gw, shortlist_path=shortlist_path, debug=debug)
        log("OK", "Optimization complete")
        return result
    except Exception as e:
        log("ERR", f"Optimizer failed: {e}")
        if debug:
            import traceback
            traceback.print_exc()
        raise RuntimeError("Optimizer step failed") from e


# ══════════════════════════════════════════════════════════════════════════════
# OUTPUT SECTION 1 — TOP 20 PLAYERS (MODEL RAW RANKING)
# ══════════════════════════════════════════════════════════════════════════════

def print_top20_model(full_predictions: pd.DataFrame, gw: int):
    banner(f"MODEL TOP 20 — GW{gw} (Raw predicted_points, pre-adjustment)")

    top20 = full_predictions[~full_predictions.get("hard_exclude", False)].head(20)

    print(f"  {'#':<3} {'Player':<22} {'Team':<16} {'Pos':<5} {'£':>4}  "
          f"{'Pred':>5}  {'Opp':<14} {'FDR':>3}  {'H/A':>3}  "
          f"{'Form5':>6}  {'Haul%':>6}  {'Pen':>3}")
    print(f"  {'-'*95}")

    for rank, (_, row) in enumerate(top20.iterrows(), 1):
        name   = str(row.get("web_name", ""))[:21]
        team   = str(row.get("team_name", ""))[:14]
        pos    = str(row.get("position", ""))
        price  = row.get("price", 0)
        pred   = row.get("predicted_points", 0)
        opp    = str(row.get("next_opponent", ""))[:12]
        fdr    = row.get("next_fdr", "")
        h_a    = "H" if row.get("next_is_home", 0) else "A"
        form5  = row.get("total_points_roll5", 0)
        haul   = row.get("haul_rate_roll10", 0)
        pen    = "Y" if row.get("is_pen_taker", 0) else "-"

        print(f"  {rank:<3} {name:<22} {team:<16} {pos:<5} £{price:>4.1f}  "
              f"{pred:>5.1f}  {opp+'('+h_a+')':<14} {str(fdr):>3}  "
              f"{'':>3}  {form5:>6.1f}  {haul*100:>5.0f}%  {pen:>3}")

    print()


# ══════════════════════════════════════════════════════════════════════════════
# OUTPUT SECTION 2 — TOP 20 PLAYERS (ADJ_XP POST-ADJUSTMENT)
# ══════════════════════════════════════════════════════════════════════════════

def print_top20_adjusted(df: pd.DataFrame, gw: int):
    banner(f"ADJUSTED TOP 20 — GW{gw} (adj_xP after qualitative adjustments)")

    eligible = df[(df["adj_xp"] > 0) & (~df["hard_exclude"])].nlargest(20, "adj_xp")

    print(f"  {'#':<3} {'Player':<22} {'Team':<16} {'Pos':<5} {'£':>4}  "
          f"{'Model':>6}  {'adj_xP':>7}  {'Δ':>5}  {'Notes'}")
    print(f"  {'-'*95}")

    for rank, (_, row) in enumerate(eligible.iterrows(), 1):
        name   = str(row.get("web_name", ""))[:21]
        team   = str(row.get("team_name", ""))[:14]
        pos    = str(row.get("position", ""))
        price  = row.get("price", 0)
        model  = row.get("predicted_points", 0)
        adj    = row.get("adj_xp", 0)
        delta  = adj - model
        notes  = str(row.get("qual_notes", "")) or "—"
        cap    = " ★" if row.get("captain_candidate") else ""

        print(f"  {rank:<3} {name+cap:<22} {team:<16} {pos:<5} £{price:>4.1f}  "
              f"{model:>6.2f}  {adj:>7.2f}  {delta:>+5.2f}  {notes[:40]}")

    print()


# ══════════════════════════════════════════════════════════════════════════════
# OUTPUT SECTION 3 — FINAL SQUAD (from optimizer result)
# ══════════════════════════════════════════════════════════════════════════════

def print_final_squad(result: dict, gw: int, expert_signals: dict):
    if not result:
        print("[WARN] No optimizer result to display")
        return

    squad_df  = result["squad"]
    xi_df     = result["starting_xi"]
    bench_df  = result["bench"]
    captain   = result["captain"]
    vc        = result["vice_captain"]
    total_cost = result["total_cost"]
    errors    = result.get("errors", [])
    warnings  = result.get("warnings", [])

    def conf(row):
        name = str(row.get("web_name", "")).lower()
        sig  = expert_signals.get(name, {})
        if row.get("adj_xp", 0) == 0 or row.get("hard_exclude"):
            return "🔴"
        if row.get("status") == "d" or row.get("p_start", 1) < MIN_PSTART_XI:
            return "🔴"
        if sig.get("rotation_risk") or sig.get("negative_narrative"):
            return "🔴"
        mentions = sig.get("expert_mentions", 0)
        if mentions >= 2 and row.get("p_start", 0) > 0.80:
            return "🟢"
        if mentions >= 1:
            return "🟡"
        return "🟡"

    d = (xi_df["position"] == "DEF").sum()
    m = (xi_df["position"] == "MID").sum()
    f = (xi_df["position"] == "FWD").sum()
    formation = f"{d}-{m}-{f}"

    banner(f"FINAL SQUAD — GW{gw}  |  Formation {formation}  |  £{total_cost:.1f}m / £{BUDGET_LIMIT:.1f}m")

    if errors:
        for e in errors:
            print(f"  ❌ {e}")
        print()
    else:
        print(f"  ✅ Compliance: PASS\n")

    print(f"  CAPTAIN:      {captain['web_name']} ({captain.get('team_name','')})  "
          f"adj_xP: {captain['adj_xp']:.2f} → {captain['adj_xp']*2:.2f} with armband")
    print(f"  VICE-CAPTAIN: {vc['web_name']} ({vc.get('team_name','')})  "
          f"adj_xP: {vc['adj_xp']:.2f}\n")

    print(f"  STARTING XI ({formation}):")
    print(f"  {'Pos':<5} {'Player':<22} {'Club':<16} {'£':>4}  "
          f"{'Model':>6}  {'adj_xP':>7}  {'p_start':>8}  {'Rating'}")
    print(f"  {'-'*80}")

    for _, row in xi_df.iterrows():
        cap_m  = " ©" if row["web_name"] == captain["web_name"] else (
                 " v" if row["web_name"] == vc["web_name"] else "  ")
        rating = conf(row)
        print(f"  {row['position']:<5} {row['web_name']+cap_m:<22} "
              f"{row['team_name']:<16} £{row['price']:>4.1f}  "
              f"{row.get('predicted_points',0):>6.2f}  {row['adj_xp']:>7.2f}  "
              f"{row['p_start']:>8.2f}  {rating}")

    bench_out = bench_df[bench_df["position"] != "GK"].sort_values("adj_xp", ascending=False)
    bench_gk  = bench_df[bench_df["position"] == "GK"]
    bench_ord = pd.concat([bench_out, bench_gk])

    print(f"\n  BENCH (auto-sub order):")
    for rank, (_, row) in enumerate(bench_ord.iterrows(), 1):
        notes = row.get("qual_notes", "") or "—"
        print(f"  {rank}. {row['web_name']:<22} {row['team_name']:<16} "
              f"£{row['price']:>4.1f}  adj_xP={row['adj_xp']:.2f}  {notes[:35]}")

    dist = dict(squad_df.groupby("team_name").size().sort_values(ascending=False))
    print(f"\n  Club distribution: {dist}")
    print(f"  Budget remaining:  £{BUDGET_LIMIT - total_cost:.1f}m")

    if warnings:
        print(f"\n  ⚠  Warnings:")
        for w in warnings:
            print(f"     - {w}")

    print()


# ══════════════════════════════════════════════════════════════════════════════
# UPDATE DEADLINE FILE
# ══════════════════════════════════════════════════════════════════════════════

def update_deadline_file(workspace: Path, gw: int):
    """Write fpl_deadline.json so Cyan's heartbeat can check timing."""
    import requests
    try:
        events = requests.get(
            "https://fantasy.premierleague.com/api/bootstrap-static/", timeout=15
        ).json().get("events", [])

        for event in events:
            if event.get("id") == gw:
                deadline_raw = event.get("deadline_time", "")
                if deadline_raw:
                    dt = datetime.fromisoformat(deadline_raw.replace("Z", "+00:00"))
                    # Convert to CDT (UTC-5)
                    from datetime import timezone, timedelta
                    cdt = dt.astimezone(timezone(timedelta(hours=-5)))
                    report_day = (cdt - timedelta(days=1)).date().isoformat()

                    payload = {
                        "next_gw":            gw,
                        "deadline_utc":       deadline_raw,
                        "deadline_cdt":       cdt.strftime("%A %d %B %Y %H:%M CDT"),
                        "report_should_run":  report_day,
                        "generated":          date.today().isoformat(),
                    }
                    with open(workspace / "fpl_deadline.json", "w") as f:
                        json.dump(payload, f, indent=2)
                    log("OK", f"Deadline: {payload['deadline_cdt']} | Run report: {report_day}")
                    return
    except Exception as e:
        log("WARN", f"Could not update deadline file: {e}")


# ══════════════════════════════════════════════════════════════════════════════
# CHECK IF DATA / SHORTLIST IS FRESH TODAY
# ══════════════════════════════════════════════════════════════════════════════

def is_fresh_today(path: Path) -> bool:
    if not path.exists():
        return False
    mtime = datetime.fromtimestamp(path.stat().st_mtime).date()
    return mtime == date.today()


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Cyan FPL Master Pipeline")
    parser.add_argument("--gw",         type=int, required=True,  help="Gameweek number")
    parser.add_argument("--workspace",  type=str,
                        default=str(DEFAULT_WORKSPACE),            help="Workspace directory")
    parser.add_argument("--debug",      action="store_true",       help="Verbose debug output")
    parser.add_argument("--skip-data",  action="store_true",
                        help="Skip data collection if fpl_history.csv exists from today")
    parser.add_argument("--skip-model", action="store_true",
                        help="Skip model training if fpl_shortlist.csv exists from today")
    args = parser.parse_args()

    workspace = Path(args.workspace)
    workspace.mkdir(parents=True, exist_ok=True)
    gw        = args.gw

    started = datetime.now()
    print(f"\n{'='*60}")
    print(f"  CYAN FPL MASTER PIPELINE — GW{gw}")
    print(f"  Started: {started.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Workspace: {workspace}")
    print(f"{'='*60}")

    # ── Step 1: Data collection ───────────────────────────────────────────────
    history_path   = workspace / "fpl_history.csv"
    shortlist_path = workspace / "fpl_shortlist.csv"

    if args.skip_data and is_fresh_today(history_path):
        log("SKIP", f"Data collection skipped — {history_path.name} is fresh from today")
    else:
        if args.skip_data:
            log("INFO", f"--skip-data set but {history_path.name} not fresh — running collection")
        run_data_collection(workspace, args.debug)

    update_deadline_file(workspace, gw)

    # ── Step 2: Prediction ────────────────────────────────────────────────────
    if args.skip_model and is_fresh_today(shortlist_path):
        log("SKIP", f"Model training skipped — {shortlist_path.name} is fresh from today")
        full_predictions = pd.read_csv(shortlist_path)
    else:
        if args.skip_model:
            log("INFO", f"--skip-model set but {shortlist_path.name} not fresh — training model")
        _, _, full_predictions, _ = run_prediction(workspace, args.debug)

    # ── Step 3: Optimizer ─────────────────────────────────────────────────────
    result = run_optimizer(workspace, gw, args.debug)

    # ── Load qual-adjusted df for display ─────────────────────────────────────
    # The optimizer builds the adj_xp dataframe internally.
    # We reload it from the shortlist + re-apply adjustments for the top-20 display.
    import fpl_optimizer as opt
    import json as json_mod

    shortlist_df = pd.read_csv(shortlist_path)
    shortlist_df = opt.load_shortlist(shortlist_path, args.debug)

    # Detect DGW
    import requests
    try:
        fixtures_raw = requests.get(
            "https://fantasy.premierleague.com/api/fixtures/", timeout=15
        ).json()
        bootstrap = requests.get(
            "https://fantasy.premierleague.com/api/bootstrap-static/", timeout=15
        ).json()
        gw_fix     = [f for f in fixtures_raw if f.get("event") == gw]
        tc: dict   = {}
        for f in gw_fix:
            for tid in [f["team_h"], f["team_a"]]:
                tc[tid] = tc.get(tid, 0) + 1
        dgw_ids = {tid for tid, cnt in tc.items() if cnt >= 2}
        name_map = {}
        for t in bootstrap["teams"]:
            name_map[t["name"]]       = t["id"]
            name_map[t["short_name"]] = t["id"]
        shortlist_df["is_dgw"] = shortlist_df["team_name"].apply(
            lambda n: name_map.get(str(n)) in dgw_ids
        )
    except Exception:
        shortlist_df["is_dgw"] = False

    # Load signals
    signals_path = workspace / f"expert_signals_gw{gw}.json"
    setpiece_path = workspace / "set_piece_register.json"
    expert_signals, set_pieces = opt.load_signals(gw, workspace, args.debug)

    # Apply adjustments
    shortlist_df = opt.apply_adjustments(shortlist_df, expert_signals, set_pieces, args.debug)

    # ── Print outputs ─────────────────────────────────────────────────────────
    print_top20_model(full_predictions, gw)
    print_top20_adjusted(shortlist_df, gw)
    print_final_squad(result, gw, expert_signals)

    # ── Print the report ──────────────────────────────────────────────────────
    report_path = workspace / f"cyan_report_gw{gw}.md"
    if report_path.exists():
        banner(f"CYAN GW{gw} REPORT")
        print(report_path.read_text())
    else:
        log("WARN", "Report file not found — check optimizer output")

    # ── Summary ───────────────────────────────────────────────────────────────
    elapsed = (datetime.now() - started).seconds
    mins, secs = divmod(elapsed, 60)

    banner("PIPELINE COMPLETE")
    print(f"  GW:         {gw}")
    print(f"  Cost:       £{result['total_cost']:.1f}m / £{BUDGET_LIMIT:.1f}m")
    print(f"  Captain:    {result['captain']['web_name']} "
          f"({result['captain']['adj_xp']:.2f} adj_xP)")
    print(f"  Errors:     {len(result.get('errors', []))}")
    print(f"  Warnings:   {len(result.get('warnings', []))}")
    print(f"  Runtime:    {mins}m {secs}s")
    print(f"  Report:     {report_path}")
    print()


if __name__ == "__main__":
    main()
