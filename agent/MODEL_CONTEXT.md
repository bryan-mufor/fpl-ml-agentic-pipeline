# FPL Model Context — For Cyan's Reference

## What the Model Does

The statistical model predicts how many FPL points each player will
score in the next gameweek. It is a position-specific ensemble of
XGBoost and Random Forest models (GK, DEF, MID, FWD), with Optuna
hyperparameter tuning running 30 trials per position.

Training data: 3 seasons of FPL data (2023-24, 2024-25, 2025-26)
plus Understat team-level stats (xG, xGA, PPDA, deep completions)
for 2023-24 and 2024-25. Sample weighting gives recent seasons
more influence: 2023-24 = 1.0×, 2024-25 = 2.0×, 2025-26 = 4.0×.

The model retrains on fresh data every week via `fpl_prediction.py`
rather than using a fixed saved model.

**The full pipeline has three scripts:**
- `fpl_data_collection.py` — fetches live FPL API data, vaastav
  history, and Understat stats. Builds rolling feature windows.
  Outputs: fpl_history.csv, fpl_players.csv, fpl_fixtures.csv
- `fpl_prediction.py` — trains position-specific ensemble, generates
  predicted_points per player.
  Output: fpl_shortlist.csv (top 10 per position)
- `fpl_optimizer.py` — applies qualitative adjustments to produce
  adj_xp, runs MILP squad selection, runs sanity checks.
  Output: cyan_report_gw[N].md

**Important:** The ML model produces `predicted_points` as its raw
output. Qualitative adjustments (DGW, rotation risk, expert signals,
set-piece bonuses) are applied in `fpl_optimizer.py` AFTER the model
runs, producing `adj_xp`. The model itself is never modified — this
keeps predictions clean and unbiased.

---

## What the Model Is Good At

- Identifying players with strong underlying form over 1, 3, 5, 10,
  and 38-game rolling windows
- Accounting for fixture difficulty (FDR 1-5) and home vs away advantage
- Flagging penalty takers and set-piece specialists who have additional
  scoring routes
- Identifying players with high haul potential via haul_rate_roll10
  and explosive_potential features
- Ranking players by statistical quality within their position
- Detecting rotation risk via starts_rate_roll5
- Detecting players whose minutes are trending up or down via
  minutes_trend (minutes_roll3 minus minutes_roll10)
- Incorporating opponent defensive quality via Understat PPDA and
  opponent xGA (where available)

---

## What the Model Cannot See

These are the gaps Cyan must fill in Phase 2 (expert research and
news) before running the pipeline:

- **Injury news** that emerged after the last GW's data was collected
- **Rotation decisions** hinted at in press conferences this week
- **Tactical changes** a manager has recently announced
- **Midweek fatigue** from European or cup games after data collection
- **New signings** with limited FPL historical data
- **Managerial changes** that alter a team's style and player roles
- **Exact minutes projections** — the model assumes available players
  will play but cannot predict exact minutes
- **Set-piece role changes** — penalty and corner taker changes must
  be maintained manually in set_piece_register.json

DGW and BGW are handled automatically. DGW players get ×1.90 applied
to their predicted_points in the optimizer. BGW players are
hard-excluded from the starting XI. You do not need to manually
adjust for these.

---

## How to Interpret the Output Columns

| Column | What it means | Red flag |
|--------|--------------|----------|
| `adj_xp` | **Primary column** — predicted_points after qualitative adjustments. Use this for all squad decisions. | — |
| `predicted_points` | Raw ML model output before any adjustments | — |
| `qual_notes` | Adjustments applied in optimizer (e.g. "DGW×1.90", "rotation×0.60") | HARD_EXCLUDE = never pick |
| `p_start` | Probability of starting (0–1), from vaastav starts + chance_of_playing | <0.60 = cannot be in XI |
| `haul_rate_roll10` | % of last 10 games with 9+ pts | >40% = boom/bust player |
| `total_points_roll5` | Average actual points last 5 games | <2.0 = poor recent form |
| `minutes_roll3` | Average minutes last 3 games | <60 = rotation risk |
| `starts_rate_roll5` | % of last 5 games started (>60 mins) | <0.6 = bench risk |
| `starts_trend` | starts_rate_roll5 minus starts_rate_roll10 | Negative = losing role |
| `next_fdr` | Fixture difficulty: 1=easy, 5=hard | >4 = tough fixture |
| `next_is_home` | 1=home, 0=away | — |
| `is_pen_taker` | 1=confirmed penalty taker (from model or set_piece_register) | — |
| `is_set_piece_taker` | 1=corner/FK taker | — |
| `status` | a=available, d=doubtful | d = check news before picking |
| `chance_of_playing_next_round` | FPL's own availability estimate | <75 = concern |
| `is_dgw` | True = player's team has two fixtures this GW | ×1.90 already in adj_xp |

---

## Model Performance (Back-tested on 2025-26 GW11-23)

- Average MAE: 2.13 points per player per gameweek
- Top-15 overlap (strict): ~12% — model picks 1-2 of actual top 15 scorers
- Top-25 overlap (lenient): ~20% — model's top 25 contains ~3 of the actual top 15
- Hauler RMSE: 5.5 (OpenFPL state-of-art benchmark: 5.14)

**What this means in practice:**
The model reliably identifies the right pool of players — its top 25
contains roughly 20% of the actual GW top scorers. It cannot reliably
rank them in exact order within that pool. Expert opinion and
injury/rotation news are what narrow the shortlist from 25 to 15.

---

## Known Limitations

**1. No 2025-26 Understat data**
Understat PPDA and deep completion features are only available for
2023-24 and 2024-25. Current season team stats are missing. This
slightly weakens predictions for attacking vs defensive matchups.
Will improve when vaastav publishes 2025-26 Understat files.

**2. Minutes probability**
The model flags rotation risk via starts_rate_roll5 but cannot
predict exact minutes. Always verify high-value players are expected
to start via news research in Phase 2.

**3. New season transfers**
Players who moved clubs in summer 2025 have limited current-season
data. Their predictions lean on historical patterns from their
previous club which may not reflect their new role.

**4. Early season GW1-10**
Rolling averages are less stable in the first 10 gameweeks.
Predictions become more reliable as the season progresses.

---

## What Cyan Should Do With This

The model's job is prediction quality. Cyan's job is to combine that
output with expert intelligence and then let the MILP optimizer make
the final squad decision.

1. **Before running the pipeline (Phase 2):** research experts and
   news, write all signals to expert_signals_gw[N].json. This is the
   only way qualitative adjustments get applied — they must be in the
   file before fpl_run.py is called.

2. **After the pipeline runs (Phase 4):** review the three output
   sections that fpl_run.py prints — Model Top 20, Adjusted Top 20,
   and Final Squad. Use these to:
   - Apply 🟢🟡🟠🔴 confidence ratings to each MILP player
   - Flag any 🔴 players the MILP included where expert warnings exist
     (MILP only sees adj_xp, not full expert narrative)
   - Surface any 🟠 differentials experts named that the MILP missed
   - Write the captain reasoning sentence combining adj_xp,
     haul_rate_roll10, expert conviction, and fixture context

3. **Things that must never happen again (GW32 lessons):**
   - A player with p_start < 0.60 in the starting XI
   - A bench player with higher adj_xp than a same-position starter
   - Squad total cost > £100.0m
   - More than 3 players from one club
   - Expert signals written after the pipeline runs
