# Undervisited Radar — Rank the Next Roblox Breakout

A program that reads one simulated Roblox snapshot and ranks the small
games (under 25,000 visits) most likely to pass 100,000 visits within the
next 30 days.

## How it works

1. **Features per game** (`main.py`, stdlib only): log-slope of daily
   visits, last-3-day level, growth (second half vs first half of the
   post-release window), favorite ratio, average session length, log age,
   one-day spike ratio, and an exponential 30-day projection of visits
   with the daily growth rate capped at 0.25.
2. **Logistic score**: each eligible game is scored with a logistic model
   whose weights live in `weights.json`. The weights were fitted on the 12
   public practice snapshots with leave-one-week-out validation
   (mean score ≈ 0.47, 6/12 weeks passed at the 0.4 bar, all three
   no-breakout weeks answered with an empty list).
3. **Drift-adaptive list length**: the week's platform drift — the median
   last-half / first-half daily visits of established games (≥ 25,000
   visits) — sets how many games to name: drift < 0.89 → none,
   < 1.00 → 3, < 1.10 → 6, otherwise 10. In a quiet week a long list only
   dilutes the score; in a viral week there are more breakouts than picks.

## Usage

The grader runs `python3 main.py`; the program reads `/input/<id>.in` and
writes `{"ranked": [...]}` to `/output/<id>.out`. For local runs you can
also pass the paths explicitly:

```
python3 main.py examples/input/p01.in /tmp/p01.out
```

Runtime is well under 0.5 s per snapshot, deterministic (two runs produce
byte-identical output).

## Files

- `main.py` — the entrypoint (Python 3.13, stdlib only).
- `weights.json` — fitted logistic weights (data, not code).
- `LICENSE` — MIT.
