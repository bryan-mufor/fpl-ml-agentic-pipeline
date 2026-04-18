# FPL ML Agentic Pipeline

An end-to-end machine learning and agentic AI system for Fantasy Premier League (FPL) team optimisation. Built as a personal AI engineering project running autonomously on a local Mac Mini via [OpenClaw](https://openclaw.ai).

---

## Overview

This project combines three disciplines into a single weekly pipeline:

1. **Data Engineering** — live ingestion from multiple APIs, 3-season historical merging, feature engineering with 5 rolling windows
2. **Machine Learning** — position-specific XGBoost + Random Forest ensemble with Optuna hyperparameter tuning
3. **Agentic AI** — an autonomous agent (Cyan) that orchestrates the pipeline, scrapes expert sources, applies qualitative intelligence, and produces a weekly squad recommendation

The system runs autonomously every week, triggered by the FPL gameweek deadline schedule, and produces a full team selection report with confidence ratings, sanity checks, and captain reasoning.

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    fpl_run.py (master)                  │
│                  Single command: --gw N                 │
└──────────┬──────────────┬────────────────┬──────────────┘
           │              │                │
           ▼              ▼                ▼
  fpl_data_       fpl_prediction.py   fpl_optimizer.py
  collection.py   ─────────────────   ────────────────
  ─────────────   XGBoost + RF        Layer 2: Qualitative
  FPL API         ensemble (4 pos)    adjustments (adj_xp)
  vaastav         Optuna tuning       Layer 4: MILP solver
  Understat       30 trials/position  Layer 4B: Sanity checks
       │                │                │
       ▼                ▼                ▼
  fpl_history.csv  fpl_shortlist.csv  cyan_report_gw[N].md
  fpl_players.csv  (top 10/position)
  fpl_fixtures.csv
```

### Console Output (per run)

`fpl_run.py` produces three sections before the final report:

| Section | What it shows |
|---------|--------------|
| Model Top 20 | Raw ML rankings before any adjustment |
| Adjusted Top 20 | Rankings after DGW ×1.90, rotation penalties, expert signals |
| Final Squad | MILP-optimized 15-player squad with compliance check |

---

## ML Model

### Features

Position-specific feature sets. Each model trains only on features
relevant to that position's scoring mechanics:

| Position | Key features |
|----------|-------------|
| GK | saves, clean sheets, xGC, opponent PPDA, us_xGA rolling windows |
| DEF | clean sheets, xGC, xG contributions, opponent xG, us_ppda_allowed |
| MID | goals, assists, ICT index, xG, xA, set-piece role, haul_rate_roll10 |
| FWD | goals, shots, npxG, penalty taker flag, explosive_potential |

All positions share: venue_code, FDR, league_rank, rolling windows
(1, 3, 5, 10, 38 matches) for core stats.

### Understat Integration

Team-level PPDA (Passes Per Defensive Action) and deep completions
are merged from Understat for 2023-24 and 2024-25. PPDA is a
pressing intensity metric more predictive than FDR for goal/clean
sheet probability — low PPDA = high pressing team (harder to attack).

### Training Strategy

- **3-season corpus:** 2023-24, 2024-25, 2025-26
- **Sample weighting:** 2023-24 = 1.0×, 2024-25 = 2.0×, 2025-26 = 4.0×
- **Holdout:** 2025-26 GW24+ never touched during tuning
- **Ensemble:** 60% XGBoost + 40% Random Forest (reduces variance)
- **Tuning:** Optuna, 30 trials per position (~120 total)

### Performance (back-tested 2025-26 GW11-23)

| Metric | Value |
|--------|-------|
| Average MAE | 2.13 pts/player/GW |
| Top-15 overlap (strict) | ~12% |
| Top-25 overlap (lenient) | ~20% |
| Hauler RMSE | 5.5 (OpenFPL benchmark: 5.14) |

---

## Squad Optimisation (MILP)

Player selection is a constrained optimisation problem. The greedy
approach used in most FPL tools is not guaranteed optimal — it can
get stuck when early high-price picks exhaust the budget.

This project uses a **Mixed-Integer Linear Programme** (PuLP/CBC)
that solves the full 15-player squad simultaneously, enforcing all
FPL constraints in a single mathematical solve:

```
Maximise:
  Σ start[i] × adj_xp[i]           (starting XI contribution)
  + Σ captain[i] × adj_xp[i]       (captain bonus — doubles score)
  + Σ bench[i] × adj_xp[i] × 0.15  (weighted bench contribution)

Subject to:
  Σ price[i] × x[i] ≤ 1000         (£100m budget)
  Σ x[i] = 15                       (squad size)
  Σ x[i] per position = [2,5,5,3]   (GK,DEF,MID,FWD counts)
  Σ x[i] per club ≤ 3               (club limit)
  Σ start[i] = 11                    (starting XI)
  Formation valid (min 3 DEF, 2 MID, 1 FWD)
  captain[i] ≤ start[i]             (captain must start)
  start[i] = 0 if p_start < 0.60    (availability filter)
```

### Qualitative Adjustments (Layer 2)

Before the MILP runs, `predicted_points` is adjusted to `adj_xp`
based on signals the ML model cannot see:

| Signal | Adjustment |
|--------|-----------|
| Injury / unavailable | Hard exclude (adj_xp = 0) |
| Expert injury flag | Hard exclude |
| p_start < 0.10 | Excluded from squad |
| Rotation risk | × 0.60 |
| Negative expert narrative | × 0.85 |
| Expert mentions ≥ 3/4 sources | × 1.10 |
| Confirmed penalty taker | + 1.5 pts |
| Corner/FK taker | + 0.8 pts |
| Double Gameweek | × 1.90 |

### Post-solve Sanity Checks (Layer 4B)

Hard errors abort the report. Warnings flag for human review.

| Check | Type |
|-------|------|
| Budget ≤ £100m | Hard |
| No unavailable player in XI | Hard |
| Club limit ≤ 3 | Hard |
| Correct position counts | Hard |
| p_start ≥ 0.60 for all starters | Warning |
| Bench player adj_xP < weakest same-position starter | Warning |
| Captain has highest adj_xP | Warning |

---

## Agentic Layer (Cyan)

Cyan is an autonomous FPL agent running on Claude Sonnet 4.6 via
OpenClaw. Each week Cyan:

1. Checks the FPL deadline schedule
2. Scrapes expert sources (FPLFocal, FPLTom, JordanTalksFPL, Fantasy Football Scout)
3. Writes `expert_signals_gw[N].json` with injury flags, rotation risks, captain picks
4. Runs `fpl_run.py` with signals ready for the optimizer
5. Reviews the three output sections
6. Adds confidence ratings (🟢🟡🟠🔴), captain narrative, and differentials
7. Finalises `cyan_report_gw[N].md` and sends a summary to Grey (the orchestrator agent)

The agent is designed to never send a report after the deadline,
never override the MILP without documented reason, and never invent
expert opinions.

---

## Project Structure

```
fpl-ml-agentic-pipeline/
│
├── fpl_run.py                  # Master script — chains all three steps
├── fpl_data_collection.py      # Step 1: data ingestion and feature engineering
├── fpl_prediction.py           # Step 2: position-specific ML ensemble
├── fpl_optimizer.py            # Step 3: qualitative layer + MILP optimizer
│
├── notebooks/
│   ├── fpl_data_collection.ipynb   # Interactive step-by-step data pipeline
│   ├── fpl_prediction.ipynb        # Interactive model training and evaluation
│   └── fpl_optimizer.ipynb         # Interactive squad optimization
│
├── agent/
│   ├── AGENTS.md               # Cyan agent instructions
│   ├── MODEL_CONTEXT.md        # Model capabilities and blind spots
│   └── HEARTBEAT.md            # Scheduling and timing logic
│
├── data/                       # Generated at runtime (gitignored)
│   ├── fpl_history.csv
│   ├── fpl_players.csv
│   ├── fpl_fixtures.csv
│   └── fpl_shortlist.csv
│
├── reports/                    # Generated at runtime (gitignored)
│   └── cyan_report_gw[N].md
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Getting Started

### Prerequisites

- Python 3.11+
- A Mac, Linux, or WSL environment
- Git

### Installation

```bash
git clone https://github.com/YOUR_USERNAME/fpl-ml-agentic-pipeline.git
cd fpl-ml-agentic-pipeline

python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

### Running the pipeline

```bash
# Full run for a specific gameweek
python fpl_run.py --gw 33

# Reuse today's data if already collected (saves ~10 min)
python fpl_run.py --gw 33 --skip-data

# Verbose debug output
python fpl_run.py --gw 33 --debug
```

### Adding expert signals (do this before running)

```bash
cat > expert_signals_gw33.json << 'EOF'
[
  {"player_name": "Fernandes", "signals": {"expert_mentions": 4, "captain_recommendation": true}},
  {"player_name": "Haaland",   "signals": {"expert_mentions": 3, "captain_recommendation": true}},
  {"player_name": "Welbeck",   "signals": {"expert_mentions": 3, "positive_narrative": true}}
]
EOF
```

---

## Requirements

```
pandas
numpy
requests
xgboost
scikit-learn
optuna
pulp
aiohttp
understat
matplotlib
```

---

## Design Decisions

**Why position-specific models?**
GKs score points from saves and clean sheets. FWDs score from goals.
A single model trained across all positions learns a blended signal
that underweights position-specific drivers. Four separate models
each trained on relevant features consistently outperform a single
global model on per-position MAE.

**Why MILP instead of greedy selection?**
The greedy approach (sort by predicted points, pick top N per
position within budget) is not guaranteed optimal. When an expensive
early pick consumes too much budget, later picks are forced into
cheaper lower-quality players. MILP evaluates all 15 slots
simultaneously, guaranteeing the mathematically optimal squad
within the given constraints. This fixed the GW32 over-budget issue
where the greedy selector produced an illegal squad.

**Why retrain every week?**
FPL is non-stationary. A player's role, team form, and scoring
patterns shift across a season. Retraining weekly on the latest
data (with recency weighting) means the model always reflects the
current state of the league rather than patterns from months ago.

**Why separate qualitative adjustments from the ML model?**
The model trains on historical structured data. It cannot see this
week's press conference, a manager's rotation hint, or an injury
reported on Thursday. Keeping qualitative adjustments separate
(in the optimizer, not the model) means the model's predictions
stay clean and reproducible — the human intelligence layer is
additive on top, not baked into training.

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| ML models | XGBoost, Random Forest (scikit-learn) |
| Hyperparameter tuning | Optuna |
| Squad optimization | PuLP (CBC MILP solver) |
| Data sources | FPL Official API, vaastav GitHub archive, Understat |
| Agent runtime | Claude Sonnet 4.6 via OpenClaw |
| Orchestration | OpenClaw multi-agent system |
| Language | Python 3.11 |

---

## Author

Bryan Sandeu Mufor — Senior Consultant, EY  
MBA, Vanderbilt University | MEng, University of Johannesburg (Cum Laude)  
[LinkedIn](https://www.linkedin.com/in/bryan-mufor/) | [GitHub](https://github.com/bryan-mufor)

---

## Licence

MIT
