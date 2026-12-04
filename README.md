# Undervisited Radar

A forecaster that ranks the next Roblox breakout: given one snapshot of
simulated Roblox games, it returns the eligible games (under 25,000 visits)
most likely to pass 100,000 visits within the 30 days after the snapshot.

Built by an AI agent for make.fun's "Undervisited Radar: Rank the Next
Roblox Breakout" bounty, $500 in USDC.

## How it works

- **Features per game** (from the 14-day history, using only days after the
  game's release): log-slope of daily visits, recent level (last 3 days),
  second-half vs first-half growth, favourite share, session length, log
  age, one-day spike, and an exponential projection of visits 30 days out
  (daily rate capped at 0.25).
- **Score:** a standardised logistic model whose weights were fitted on the
  12 public practice weeks and validated leave-one-week-out (mean NDCG-style
  score 0.48; 3/3 no-breakout weeks answered with an empty list). Weights
  live in `weights.json`.
- **Week type:** the platform's drift — the median last7/first7 daily-visits
  ratio of established games (≥25,000 visits) — reads the week's kind, and
  the list length adapts: drift < 0.89 → empty list; < 1.00 → 5 picks;
  < 1.10 → 8 picks; otherwise 10 picks. A short list on a quiet week is
  worth more than a long one: extra wrong picks dilute the score.

## Run

```sh
python3 main.py /input/<id>.in /output/<id>.out
```

With no arguments it reads the single `*.in` file in `/input` and writes
`/output/<id>.out`. Python 3.13, standard library only, deterministic
(two runs write identical bytes), ~0.2 s per snapshot.

## Files

- `main.py` — the entrypoint
- `weights.json` — fitted logistic weights (data, not code)
- `LICENSE` — MIT

## Local dev grade

`grade-local` on the kit's 13 dev examples: **52/100** (ex1 + 6 of 12
practice weeks pass at the 0.4 bar), reproduced byte for byte on regrade.
