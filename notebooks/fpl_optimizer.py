"""
fpl_optimizer.py — Cyan FPL Squad Optimizer v1.0
=================================================
Step 3 in the Cyan pipeline:

    fpl_data_collection.ipynb  →  fpl_history.csv, fpl_players.csv
    fpl_prediction.ipynb       →  fpl_shortlist.csv
    fpl_optimizer.py              →  cyan_report_gw[N].md   ← THIS SCRIPT

What this script does:
  - Reads fpl_shortlist.csv from fpl_prediction
  - Applies qualitative adjustments (Layer 2):
      availability / p_start filtering
      expert signals (rotation risk, injury flag, consensus boost)
      set-piece bonuses
      DGW multiplier
  - Runs MILP optimizer (Layer 4) to select optimal legal 15-player squad
  - Runs sanity checks (Layer 4B)
  - Saves cyan_report_gw[N].md

What this script does NOT touch:
  - Your ML model (XGBoost + RF ensemble)
  - Your data collection (Understat, vaastav, FPL API)
  - Your feature engineering

Usage:
    python fpl_optimizer.py --gw 33
    python fpl_optimizer.py --gw 33 --debug
    python fpl_optimizer.py --gw 33 --shortlist /path/to/fpl_shortlist.csv

Dependencies:
    pip install pulp pandas numpy requests
"""

import argparse
import json
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import requests

warnings.filterwarnings("ignore")

# ── PuLP (MILP solver) ────────────────────────────────────────────────────────
try:
    import pulp
    HAS_PULP = True
except ImportError:
    HAS_PULP = False
    print("[WARN] PuLP not installed. Using greedy fallback.")
    print("       For optimal squad selection: pip install pulp")

# ── Configuration ─────────────────────────────────────────────────────────────
WORKSPACE_DIR  = Path.home() / ".openclaw" / "workspace-cyan"
BUDGET_LIMIT   = 100.0          # £100m
MAX_PER_CLUB   = 3
POS_COUNTS     = {"GK": 2, "DEF": 5, "MID": 5, "FWD": 3}
MIN_PSTART_XI  = 0.60           # min p_start to be in starting XI
MIN_PSTART_SQ  = 0.10           # min p_start to be in squad at all

# Qualitative adjustment factors
ADJ_ROTATION   = 0.60
ADJ_CONSENSUS  = 1.10
ADJ_NEGATIVE   = 0.85
ADJ_DGW        = 1.90
ADJ_PENALTY    = 1.50           # additive
ADJ_CORNERS    = 0.80           # additive
BENCH_WEIGHT   = 0.15           # bench contribution in objective


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — LOAD SHORTLIST
# ══════════════════════════════════════════════════════════════════════════════

def load_shortlist(shortlist_path: Path, debug: bool = False) -> pd.DataFrame:
    """Load fpl_shortlist.csv from fpl_prediction and add optimizer columns."""

    if not shortlist_path.exists():
        raise FileNotFoundError(
            f"Cannot find shortlist at {shortlist_path}\n"
            f"Run fpl_prediction.ipynb first to generate it."
        )

    df = pd.read_csv(shortlist_path)
    print(f"[LOAD] {len(df)} players from {shortlist_path.name}")

    # Normalise position labels
    df["position"] = df["position"].str.upper().str.strip()

    # Add missing columns with safe defaults
    defaults = {
        "chance_of_playing_next_round": 100.0,
        "status":                       "a",
        "is_pen_taker":                 0,
        "is_set_piece_taker":           0,
        "minutes_roll3":                60.0,
        "haul_rate_roll10":             0.0,
        "total_points_roll5":           0.0,
    }
    for col, val in defaults.items():
        if col not in df.columns:
            df[col] = val
            if debug:
                print(f"  [LOAD] Added missing column '{col}' = {val}")

    if "team_name" not in df.columns and "team" in df.columns:
        df["team_name"] = df["team"]

    # Compute p_start
    def compute_pstart(row):
        chance = float(row.get("chance_of_playing_next_round", 100) or 100) / 100.0
        mins   = float(row.get("minutes_roll3", 60) or 60)
        if mins >= 75:   p = 0.90
        elif mins >= 55: p = 0.75
        elif mins >= 35: p = 0.50
        elif mins >= 15: p = 0.30
        else:            p = 0.10
        return round(p * chance, 3)

    df["p_start"]      = df.apply(compute_pstart, axis=1)
    df["hard_exclude"] = (
        df["status"].isin(["i", "s", "u"]) |
        (df["chance_of_playing_next_round"] == 0)
    )
    df["adj_xp"]            = df["predicted_points"].astype(float).copy()
    df["qual_notes"]        = ""
    df["captain_candidate"] = False
    df["is_dgw"]            = False

    if debug:
        print(f"  [LOAD] Positions: {df.groupby('position').size().to_dict()}")
        print(f"  [LOAD] Hard excluded: {df['hard_exclude'].sum()}")

    return df


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 — DGW DETECTION
# ══════════════════════════════════════════════════════════════════════════════

def detect_dgw(df: pd.DataFrame, gw: int, debug: bool = False) -> pd.DataFrame:
    """Pull fixtures from FPL API and mark DGW players."""
    try:
        fixtures_raw = requests.get(
            "https://fantasy.premierleague.com/api/fixtures/",
            timeout=15
        ).json()
        bootstrap = requests.get(
            "https://fantasy.premierleague.com/api/bootstrap-static/",
            timeout=15
        ).json()

        gw_fixtures = [f for f in fixtures_raw if f.get("event") == gw]
        team_counts: dict = {}
        for f in gw_fixtures:
            for tid in [f["team_h"], f["team_a"]]:
                team_counts[tid] = team_counts.get(tid, 0) + 1

        dgw_ids = {tid for tid, cnt in team_counts.items() if cnt >= 2}

        # Build lookup: short_name and full name → id
        id_to_short = {t["id"]: t["short_name"] for t in bootstrap["teams"]}
        name_to_id  = {}
        for t in bootstrap["teams"]:
            name_to_id[t["name"]]       = t["id"]
            name_to_id[t["short_name"]] = t["id"]

        dgw_names = [id_to_short.get(t, str(t)) for t in dgw_ids]
        print(f"[DGW]  Teams with 2 fixtures in GW{gw}: {dgw_names or 'None'}")

        def is_dgw(team_name):
            tid = name_to_id.get(str(team_name))
            return tid in dgw_ids if tid else False

        df["is_dgw"] = df["team_name"].apply(is_dgw)
        dgw_count    = df["is_dgw"].sum()
        print(f"[DGW]  {dgw_count} DGW players in shortlist")
        if debug and dgw_count:
            print(df[df["is_dgw"]][["web_name", "team_name", "position", "predicted_points"]]
                  .sort_values("predicted_points", ascending=False).to_string(index=False))

    except Exception as e:
        print(f"[WARN] DGW detection failed: {e}")
        print("       Set is_dgw manually if needed:")
        print("       df.loc[df['web_name']=='Haaland', 'is_dgw'] = True")

    return df


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 — QUALITATIVE ADJUSTMENTS (LAYER 2)
# ══════════════════════════════════════════════════════════════════════════════

def load_signals(gw: int, workspace: Path, debug: bool = False) -> tuple:
    """Load expert signals and set-piece register from workspace."""

    signals_path  = workspace / f"expert_signals_gw{gw}.json"
    setpiece_path = workspace / "set_piece_register.json"

    # Expert signals
    expert_signals: dict = {}
    if signals_path.exists():
        with open(signals_path) as f:
            raw = json.load(f)
        for entry in (raw if isinstance(raw, list) else []):
            key = entry.get("player_name", "").lower().strip()
            if key:
                expert_signals[key] = entry.get("signals", {})
        print(f"[L2]   Expert signals loaded: {len(expert_signals)} players")
        if debug:
            for name, sig in expert_signals.items():
                print(f"       {name}: {sig}")
    else:
        print(f"[L2]   No expert signals at {signals_path.name}")
        print(f"       Create it for better results (see AGENTS.md)")

    # Set-piece register
    set_pieces: dict = {}
    if setpiece_path.exists():
        with open(setpiece_path) as f:
            raw_sp = json.load(f)
        set_pieces = {k: v for k, v in raw_sp.items() if not k.startswith("_")}
        print(f"[L2]   Set-piece register: {len(set_pieces)} players")
    else:
        print(f"[L2]   No set-piece register at {setpiece_path.name}")
        print(f"       Using is_pen_taker / is_set_piece_taker from model only")

    return expert_signals, set_pieces


def apply_adjustments(
    df: pd.DataFrame,
    expert_signals: dict,
    set_pieces: dict,
    debug: bool = False
) -> pd.DataFrame:
    """Apply Layer 2 qualitative adjustments to adj_xp."""

    df = df.copy()
    df["adj_xp"]            = df["predicted_points"].astype(float).copy()
    df["qual_notes"]        = ""
    df["captain_candidate"] = False

    for idx, row in df.iterrows():
        name_key = str(row.get("web_name", "")).lower().strip()
        sig  = expert_signals.get(name_key, {})
        adj  = float(row["adj_xp"])
        notes: list = []

        # ── Hard excludes ─────────────────────────────────────────────────────
        if row["hard_exclude"]:
            df.at[idx, "adj_xp"]     = 0.0
            df.at[idx, "qual_notes"] = "HARD_EXCLUDE: injured/suspended/unavailable"
            continue

        if row["p_start"] < MIN_PSTART_SQ:
            df.at[idx, "adj_xp"]     = 0.0
            df.at[idx, "qual_notes"] = f"EXCLUDED: p_start={row['p_start']:.2f}"
            continue

        if sig.get("injury_flag"):
            df.at[idx, "adj_xp"]     = 0.0
            df.at[idx, "qual_notes"] = "HARD_EXCLUDE: expert injury flag"
            continue

        # ── Multiplier adjustments ────────────────────────────────────────────
        if sig.get("rotation_risk"):
            adj   *= ADJ_ROTATION
            notes.append(f"rotation×{ADJ_ROTATION}")

        if sig.get("negative_narrative"):
            adj   *= ADJ_NEGATIVE
            notes.append(f"negative×{ADJ_NEGATIVE}")

        if sig.get("expert_mentions", 0) >= 3:
            adj   *= ADJ_CONSENSUS
            notes.append(f"consensus×{ADJ_CONSENSUS}")

        if sig.get("captain_recommendation"):
            df.at[idx, "captain_candidate"] = True
            notes.append("cap_candidate")

        # ── Set-piece bonuses (additive) ──────────────────────────────────────
        sp          = set_pieces.get(row.get("web_name", ""), {})
        pen_taker   = sp.get("penalty", False) or bool(row.get("is_pen_taker", 0))
        corner_taker = sp.get("corners", False) or bool(row.get("is_set_piece_taker", 0))

        if pen_taker:
            adj   += ADJ_PENALTY
            notes.append(f"+{ADJ_PENALTY}pen")

        if corner_taker and not pen_taker:
            adj   += ADJ_CORNERS
            notes.append(f"+{ADJ_CORNERS}corners")

        # ── DGW multiplier (last — scales fully adjusted base) ────────────────
        if row["is_dgw"] or sig.get("is_dgw", False):
            adj   *= ADJ_DGW
            notes.append(f"DGW×{ADJ_DGW}")

        df.at[idx, "adj_xp"]     = round(adj, 3)
        df.at[idx, "qual_notes"] = "; ".join(notes)

    n_adj  = df[(df["qual_notes"] != "") & (~df["qual_notes"].str.startswith("EXCL"))].shape[0]
    n_excl = (df["adj_xp"] == 0).sum()
    n_cap  = df["captain_candidate"].sum()
    print(f"[L2]   Adjustments: {n_adj} modified  |  {n_excl} excluded  |  {n_cap} captain candidates")

    return df


# ══════════════════════════════════════════════════════════════════════════════
# STEP 4 — MILP OPTIMIZER (LAYER 4)
# ══════════════════════════════════════════════════════════════════════════════

def run_milp(eligible: pd.DataFrame, gw: int, debug: bool = False) -> tuple:
    """
    MILP optimizer using PuLP.
    Selects the optimal legal 15-player squad in a single solve.
    All FPL constraints enforced simultaneously.
    Returns (squad_df, xi_df, bench_df, captain_row)
    """
    n_e       = len(eligible)
    adj_xp    = eligible["adj_xp"].values.astype(float)
    prices    = eligible["price"].values.astype(float)
    teams     = eligible["team_name"].values
    positions = eligible["position"].values
    p_start   = eligible["p_start"].values
    cap_cand  = eligible["captain_candidate"].values

    prob  = pulp.LpProblem(f"FPL_GW{gw}", pulp.LpMaximize)

    # Binary decision variables
    x     = [pulp.LpVariable(f"squad_{i}",   cat="Binary") for i in range(n_e)]
    start = [pulp.LpVariable(f"start_{i}",   cat="Binary") for i in range(n_e)]
    cap   = [pulp.LpVariable(f"captain_{i}", cat="Binary") for i in range(n_e)]
    bench = [pulp.LpVariable(f"bench_{i}",   cat="Binary") for i in range(n_e)]

    # Objective: XI xP + captain bonus (doubles) + weighted bench
    prob += (
        pulp.lpSum(start[i] * adj_xp[i]               for i in range(n_e))
      + pulp.lpSum(cap[i]   * adj_xp[i]               for i in range(n_e))
      + pulp.lpSum(bench[i] * adj_xp[i] * BENCH_WEIGHT for i in range(n_e))
    )

    # Budget
    prob += pulp.lpSum(x[i] * prices[i] for i in range(n_e)) <= BUDGET_LIMIT

    # Squad size
    prob += pulp.lpSum(x[i] for i in range(n_e)) == 15

    # Position counts in squad
    for pos, cnt in POS_COUNTS.items():
        prob += pulp.lpSum(x[i] for i in range(n_e) if positions[i] == pos) == cnt

    # Club limit
    for club in set(teams):
        prob += pulp.lpSum(x[i] for i in range(n_e) if teams[i] == club) <= MAX_PER_CLUB

    # Starting XI: 11 from squad
    prob += pulp.lpSum(start[i] for i in range(n_e)) == 11
    for i in range(n_e):
        prob += start[i] <= x[i]

    # Formation
    prob += pulp.lpSum(start[i] for i in range(n_e) if positions[i] == "GK")  == 1
    prob += pulp.lpSum(start[i] for i in range(n_e) if positions[i] == "DEF") >= 3
    prob += pulp.lpSum(start[i] for i in range(n_e) if positions[i] == "DEF") <= 5
    prob += pulp.lpSum(start[i] for i in range(n_e) if positions[i] == "MID") >= 2
    prob += pulp.lpSum(start[i] for i in range(n_e) if positions[i] == "MID") <= 5
    prob += pulp.lpSum(start[i] for i in range(n_e) if positions[i] == "FWD") >= 1
    prob += pulp.lpSum(start[i] for i in range(n_e) if positions[i] == "FWD") <= 3

    # Captain: one, must be starter
    prob += pulp.lpSum(cap[i] for i in range(n_e)) == 1
    for i in range(n_e):
        prob += cap[i] <= start[i]

    # Bench = squad minus starters
    for i in range(n_e):
        prob += bench[i] == x[i] - start[i]

    # Bench GK
    prob += pulp.lpSum(bench[i] for i in range(n_e) if positions[i] == "GK") == 1

    # Captain from expert candidates if any flagged
    if cap_cand.any():
        prob += pulp.lpSum(cap[i] for i in range(n_e) if cap_cand[i]) >= 1

    # Block low-p_start from starting XI
    for i in range(n_e):
        if p_start[i] < MIN_PSTART_XI:
            prob += start[i] == 0

    # Solve
    solver = pulp.PULP_CBC_CMD(msg=0, timeLimit=120)
    prob.solve(solver)
    status = pulp.LpStatus[prob.status]
    print(f"[MILP] Solver status: {status}")

    if status != "Optimal":
        print("[MILP] Non-optimal solve — check eligible pool and constraints")

    squad_idx = [i for i in range(n_e) if pulp.value(x[i])     == 1]
    start_idx = [i for i in range(n_e) if pulp.value(start[i]) == 1]
    cap_idx   = [i for i in range(n_e) if pulp.value(cap[i])   == 1]
    bench_idx = [i for i in range(n_e) if pulp.value(bench[i]) == 1]

    squad_df = eligible.iloc[squad_idx].copy()
    xi_df    = eligible.iloc[start_idx].copy().sort_values(
        ["position", "adj_xp"], ascending=[True, False]
    )
    bench_df = eligible.iloc[bench_idx].copy()
    captain  = eligible.iloc[cap_idx[0]] if cap_idx else xi_df.nlargest(1, "adj_xp").iloc[0]

    return squad_df, xi_df, bench_df, captain


def run_greedy(eligible: pd.DataFrame, debug: bool = False) -> tuple:
    """Greedy fallback when PuLP is not installed. Not guaranteed optimal."""
    print("[GRDY] Greedy fallback — install PuLP for optimal results")
    el = eligible.copy()
    el["value"] = el["adj_xp"] / el["price"].clip(lower=0.1)

    selected, club_c, pos_c, cost = [], {}, {p: 0 for p in POS_COUNTS}, 0.0
    for _, row in el.sort_values("value", ascending=False).iterrows():
        if len(selected) == 15:
            break
        pos = row["position"]
        if pos_c.get(pos, 0) >= POS_COUNTS.get(pos, 0):
            continue
        if club_c.get(row["team_name"], 0) >= MAX_PER_CLUB:
            continue
        if cost + row["price"] > BUDGET_LIMIT:
            continue
        selected.append(row.name)
        pos_c[pos]                  = pos_c.get(pos, 0) + 1
        club_c[row["team_name"]]    = club_c.get(row["team_name"], 0) + 1
        cost                       += row["price"]

    squad_df = el.loc[selected].copy()

    # Pick starting XI respecting minimum formation rules
    xi_parts, remaining = [], squad_df.copy()
    for pos, min_cnt in [("GK", 1), ("DEF", 3), ("MID", 2), ("FWD", 1)]:
        picks = remaining[remaining["position"] == pos].nlargest(min_cnt, "adj_xp")
        xi_parts.append(picks)
        remaining = remaining.drop(picks.index)
    fill = remaining[remaining["p_start"] >= MIN_PSTART_XI].nlargest(
        11 - sum(len(p) for p in xi_parts), "adj_xp"
    )
    xi_parts.append(fill)
    xi_df    = pd.concat(xi_parts).sort_values(["position", "adj_xp"], ascending=[True, False])
    bench_df = squad_df.drop(xi_df.index)
    captain  = xi_df.nlargest(1, "adj_xp").iloc[0]

    return squad_df, xi_df, bench_df, captain


# ══════════════════════════════════════════════════════════════════════════════
# STEP 5 — SANITY CHECKS (LAYER 4B)
# ══════════════════════════════════════════════════════════════════════════════

def run_sanity_checks(
    squad_df: pd.DataFrame,
    xi_df:    pd.DataFrame,
    bench_df: pd.DataFrame,
    captain,
    total_cost: float
) -> tuple:
    """
    Run post-solve validation.
    Returns (errors, warnings) — errors are hard failures, warnings are advisory.
    """
    errors:   list = []
    warnings: list = []

    # 1. Budget (hard)
    if total_cost > BUDGET_LIMIT:
        errors.append(f"BUDGET BREACH: £{total_cost:.1f}m > £{BUDGET_LIMIT:.1f}m")

    # 2. Unavailable player in XI (hard)
    unavail = xi_df[xi_df["chance_of_playing_next_round"] == 0]
    if not unavail.empty:
        errors.append(f"UNAVAILABLE IN XI: {unavail['web_name'].tolist()}")

    # 3. Club limit (hard)
    club_counts = squad_df.groupby("team_name").size()
    violations  = club_counts[club_counts > MAX_PER_CLUB]
    if not violations.empty:
        errors.append(f"CLUB LIMIT BREACH: {violations.to_dict()}")

    # 4. Position counts (hard)
    pos_actual = squad_df.groupby("position").size().to_dict()
    for pos, req in POS_COUNTS.items():
        cnt = pos_actual.get(pos, 0)
        if cnt != req:
            errors.append(f"POSITION COUNT: {pos}={cnt} (need {req})")

    # 5. Low p_start in XI (warning — the Setford check)
    low_p = xi_df[xi_df["p_start"] < MIN_PSTART_XI]
    for _, row in low_p.iterrows():
        warnings.append(
            f"LOW p_start IN XI: {row['web_name']} "
            f"({row['p_start']:.2f}) — may not start"
        )

    # 6. Bench player outscoring starter (warning — the Thiago check)
    for pos in ["DEF", "MID", "FWD"]:
        xi_pos    = xi_df[xi_df["position"] == pos]
        bench_pos = bench_df[bench_df["position"] == pos]
        if xi_pos.empty or bench_pos.empty:
            continue
        xi_min    = xi_pos["adj_xp"].min()
        bench_max = bench_pos["adj_xp"].max()
        if bench_max > xi_min:
            bn = bench_pos.nlargest(1, "adj_xp")["web_name"].values[0]
            xw = xi_pos.nsmallest(1, "adj_xp")["web_name"].values[0]
            warnings.append(
                f"BENCH BEATS STARTER ({pos}): "
                f"{bn} ({bench_max:.2f}) > {xw} ({xi_min:.2f}) — consider swap"
            )

    # 7. Captaincy (warning)
    max_xi_xp = xi_df["adj_xp"].max()
    if float(captain["adj_xp"]) < max_xi_xp - 0.5:
        best = xi_df.nlargest(1, "adj_xp")["web_name"].values[0]
        warnings.append(
            f"CAPTAIN adj_xP not highest: {captain['web_name']} "
            f"({captain['adj_xp']:.2f}) vs {best} ({max_xi_xp:.2f})"
        )

    # 8. Doubtful starters (warning)
    doubtful_xi = xi_df[xi_df["status"] == "d"]
    for _, row in doubtful_xi.iterrows():
        chance = row.get("chance_of_playing_next_round", 75)
        warnings.append(
            f"DOUBTFUL IN XI: {row['web_name']} — {chance}% chance. Check news."
        )

    return errors, warnings


# ══════════════════════════════════════════════════════════════════════════════
# STEP 6 — REPORT GENERATION
# ══════════════════════════════════════════════════════════════════════════════

def build_report(
    gw:         int,
    squad_df:   pd.DataFrame,
    xi_df:      pd.DataFrame,
    bench_df:   pd.DataFrame,
    captain,
    total_cost: float,
    errors:     list,
    warnings:   list,
    expert_signals: dict,
    df_full:    pd.DataFrame
) -> str:
    """Build the markdown report string."""

    def confidence(row):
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

    # Vice-captain
    vc_df = xi_df[xi_df["web_name"] != captain["web_name"]].nlargest(1, "adj_xp")
    vc    = vc_df.iloc[0] if len(vc_df) else captain

    # Formation
    d = (xi_df["position"] == "DEF").sum()
    m = (xi_df["position"] == "MID").sum()
    f = (xi_df["position"] == "FWD").sum()
    formation = f"{d}-{m}-{f}"

    # Bench order: outfield adj_xp desc, GK last
    bench_out = bench_df[bench_df["position"] != "GK"].sort_values("adj_xp", ascending=False)
    bench_gk  = bench_df[bench_df["position"] == "GK"]
    bench_ord = pd.concat([bench_out, bench_gk])

    lines = []
    lines.append(f"# CYAN WEEKLY REPORT — GW{gw}")
    lines.append(f"_Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S CDT')}_")
    lines.append(
        f"Squad cost: £{total_cost:.1f}m / £{BUDGET_LIMIT:.1f}m  |  "
        f"Budget remaining: £{BUDGET_LIMIT - total_cost:.1f}m"
    )
    lines.append("")

    # Compliance
    lines.append(f"## Compliance: {'✅ PASS' if not errors else '❌ FAIL'}")
    for e in errors:
        lines.append(f"- ❌ {e}")
    lines.append("")

    # Captain / VC
    cap_opp = captain.get("next_opponent", "?")
    cap_ha  = "H" if captain.get("next_is_home", 0) else "A"
    cap_fdr = captain.get("next_fdr", "?")
    lines.append(
        f"## Captain: {captain['web_name']} ({captain.get('team_name','?')}) "
        f"vs {cap_opp} ({cap_ha}) FDR:{cap_fdr}"
    )
    lines.append(
        f"adj_xP: {captain['adj_xp']:.2f} → "
        f"{captain['adj_xp'] * 2:.2f} with armband"
    )
    lines.append("")
    lines.append(
        f"## Vice-Captain: {vc['web_name']} ({vc.get('team_name','?')}) "
        f"adj_xP: {vc['adj_xp']:.2f}"
    )
    lines.append("")

    # Starting XI
    lines.append(f"## Starting XI — {formation}")
    lines.append("")
    lines.append("| Pos | Player | Club | Price | adj_xP | p_start | Rating | Notes |")
    lines.append("|-----|--------|------|-------|--------|---------|--------|-------|")
    for _, row in xi_df.iterrows():
        cap_m  = " ©" if row["web_name"] == captain["web_name"] else ""
        rating = confidence(row)
        notes  = row.get("qual_notes", "") or "—"
        lines.append(
            f"| {row['position']} | {row['web_name']}{cap_m} | {row['team_name']} | "
            f"£{row['price']:.1f}m | {row['adj_xp']:.2f} | "
            f"{row['p_start']:.2f} | {rating} | {notes} |"
        )
    lines.append("")

    # Bench
    lines.append("## Bench (auto-sub order)")
    lines.append("")
    lines.append("| # | Player | Club | Price | adj_xP | Notes |")
    lines.append("|---|--------|------|-------|--------|-------|")
    for rank, (_, row) in enumerate(bench_ord.iterrows(), 1):
        notes = row.get("qual_notes", "") or "—"
        lines.append(
            f"| {rank} | {row['web_name']} | {row['team_name']} | "
            f"£{row['price']:.1f}m | {row['adj_xp']:.2f} | {notes} |"
        )
    lines.append("")

    # Qualitative adjustments
    adj_players = squad_df[
        (squad_df["qual_notes"] != "") &
        (~squad_df["qual_notes"].str.startswith("EXCL"))
    ]
    if not adj_players.empty:
        lines.append("## Qualitative Adjustments Applied")
        lines.append("")
        for _, row in adj_players.iterrows():
            lines.append(
                f"- **{row['web_name']}** ({row['position']}, {row['team_name']}): "
                f"{row['qual_notes']}"
            )
        lines.append("")

    # Warnings
    if warnings:
        lines.append("## ⚠ Warnings — Review Before Deadline")
        lines.append("")
        for w in warnings:
            lines.append(f"- {w}")
        lines.append("")

    # Model top picks
    lines.append("## Model Top Picks by adj_xP")
    lines.append("")
    for pos in ["GK", "DEF", "MID", "FWD"]:
        top   = df_full[df_full["position"] == pos].nlargest(3, "adj_xp")
        picks = "  |  ".join(
            [f"{r['web_name']} ({r['adj_xp']:.1f})" for _, r in top.iterrows()]
        )
        lines.append(f"**{pos}:** {picks}")
    lines.append("")

    # Club distribution
    dist = dict(squad_df.groupby("team_name").size().sort_values(ascending=False))
    lines.append("## Club Distribution")
    lines.append("")
    lines.append("  ".join([f"{k}×{v}" for k, v in dist.items()]))

    return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def run(gw: int, shortlist_path: Path, debug: bool = False):
    print(f"\n{'='*60}")
    print(f"  FPL OPTIMIZER v1.0  —  GW{gw}")
    print(f"{'='*60}\n")

    # Step 1 — Load
    print("[ STEP 1 — LOAD SHORTLIST ]")
    df = load_shortlist(shortlist_path, debug)

    # Step 2 — DGW
    print("\n[ STEP 2 — DGW DETECTION ]")
    df = detect_dgw(df, gw, debug)

    # Step 3 — Qualitative adjustments
    print("\n[ STEP 3 — QUALITATIVE ADJUSTMENTS ]")
    expert_signals, set_pieces = load_signals(gw, WORKSPACE_DIR, debug)
    df = apply_adjustments(df, expert_signals, set_pieces, debug)

    # Filter eligible
    eligible = df[
        (~df["hard_exclude"]) &
        (df["adj_xp"] > 0) &
        (df["p_start"] >= MIN_PSTART_SQ)
    ].copy().reset_index(drop=True)

    print(f"\n[ STEP 4 — MILP OPTIMIZER ]")
    print(f"  Eligible pool: {len(eligible)} players")
    print(f"  By position: {eligible.groupby('position').size().to_dict()}")

    if len(eligible) < 15:
        print(f"  ERROR: Only {len(eligible)} eligible players — need 15.")
        sys.exit(1)

    # Step 4 — Optimize
    if HAS_PULP:
        squad_df, xi_df, bench_df, captain = run_milp(eligible, gw, debug)
    else:
        squad_df, xi_df, bench_df, captain = run_greedy(eligible, debug)

    total_cost = squad_df["price"].sum()

    # Step 5 — Sanity checks
    print("\n[ STEP 5 — SANITY CHECKS ]")
    errors, warnings = run_sanity_checks(squad_df, xi_df, bench_df, captain, total_cost)

    if not errors and not warnings:
        print("  ✅ All checks passed")
    for e in errors:
        print(f"  ❌ ERROR:   {e}")
    for w in warnings:
        print(f"  ⚠  WARNING: {w}")

    if errors:
        print("\n  Hard errors found — fix before saving report.")
        sys.exit(1)

    # Step 6 — Report
    print("\n[ STEP 6 — REPORT ]")
    report = build_report(
        gw, squad_df, xi_df, bench_df, captain,
        total_cost, errors, warnings, expert_signals, df
    )

    report_path = WORKSPACE_DIR / f"cyan_report_gw{gw}.md"
    WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as f:
        f.write(report)
    print(f"  Report saved → {report_path}")

    # Vice captain
    vc_df = xi_df[xi_df["web_name"] != captain["web_name"]].nlargest(1, "adj_xp")
    vc    = vc_df.iloc[0] if len(vc_df) else captain

    print(f"\n{'='*60}")
    print(f"  GW{gw} COMPLETE")
    print(f"  Cost:    £{total_cost:.1f}m  |  Remaining: £{BUDGET_LIMIT - total_cost:.1f}m")
    print(f"  Captain: {captain['web_name']} ({captain['adj_xp']:.2f} → {captain['adj_xp']*2:.2f})")
    print(f"  VC:      {vc['web_name']} ({vc['adj_xp']:.2f})")
    print(f"  Warnings: {len(warnings)}")
    print(f"{'='*60}\n")

    return {
        "squad":       squad_df,
        "starting_xi": xi_df,
        "bench":       bench_df,
        "captain":     captain,
        "vice_captain": vc,
        "total_cost":  total_cost,
        "errors":      errors,
        "warnings":    warnings,
        "adj_df":      df,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FPL Optimizer v1.0")
    parser.add_argument("--gw",       type=int, required=True,
                        help="Gameweek number")
    parser.add_argument("--shortlist", type=str,
                        default=str(WORKSPACE_DIR / "fpl_shortlist.csv"),
                        help="Path to fpl_shortlist.csv")
    parser.add_argument("--debug",    action="store_true",
                        help="Verbose debug output")
    args = parser.parse_args()

    run(
        gw=args.gw,
        shortlist_path=Path(args.shortlist),
        debug=args.debug
    )
