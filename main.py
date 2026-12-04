#!/usr/bin/env python3
"""Undervisited Radar — rank the Roblox games most likely to break out.

Reads one snapshot JSON from /input/<id>.in, writes {"ranked": [...]} to
/output/<id>.out. Python 3.13, standard library only, fully deterministic.

Method (from the research design in REPORT.md section 7):
  * per eligible game (< 25,000 visits) compute eight features from its
    14-day history: log-slope of daily visits, last-3-day level, growth
    (second half vs first half of the post-release window), favorite ratio,
    average session length, log age, one-day spike ratio, and an exponential
    30-day projection of visits with the growth rate capped at 0.25/day;
  * score each game with a logistic model whose fitted weights live in
    weights.json (data file, fitted in-session on the 12 practice weeks);
  * read the week's platform drift from the established games (>= 25,000
    visits): the median of last-half / first-half daily visits. The drift
    band sets the list length, because in a quiet week a long list dilutes
    the score while in a viral week there are more breakouts than 10 picks:
    drift < 0.89 -> empty list, < 1.00 -> 3 picks, < 1.10 -> 6 picks,
    otherwise 10 picks.
"""
import glob
import json
import math
import os
import sys

ELIGIBLE_MAX_VISITS = 25000
ESTABLISHED_MIN_VISITS = 25000
MAX_PICKS = 10

# Feature order must match weights.json.
FEATURE_NAMES = ("r", "log_last3", "growth", "fav_ratio", "session",
                 "age_log", "spike", "log_proj")


def _mean(values):
    return sum(values) / len(values) if values else 0.0


def _median(values):
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        return 1.0
    if n % 2:
        return ordered[n // 2]
    return 0.5 * (ordered[n // 2 - 1] + ordered[n // 2])


def _ols_slope(xs, ys):
    n = len(xs)
    if n < 2:
        return 0.0
    mx = _mean(xs)
    my = _mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den else 0.0


def game_features(game, r_cap):
    """Eight features for one game, in FEATURE_NAMES order."""
    daily = [int(v) for v in game.get("daily_visits") or []]
    if not daily:
        daily = [0]
    visits = int(game.get("visits", 0))
    age = max(1, int(game.get("days_since_release", len(daily))))
    # Post-release days only: the trailing min(len, age) counts.
    active_n = min(len(daily), age)
    active = daily[len(daily) - active_n:] if active_n > 0 else daily[-1:]
    if not active:
        active = [0]

    # 1. log-slope of daily visits across the post-release window.
    log_daily = [math.log(v + 1.0) for v in active]
    r = _ols_slope(list(range(len(active))), log_daily)

    # 2. current level: mean of the last three days.
    last3 = _mean(active[-3:])

    # 3. growth: second half of the window vs its first half.
    half = len(active) // 2
    if half >= 1:
        first = _mean(active[:half])
        second = _mean(active[half:])
        if first > 0:
            growth = second / first
        else:
            growth = 1.0 if second == 0 else 2.0
    else:
        growth = 1.0

    # 4. favorite ratio, 5. session length, 6. log age.
    fav_ratio = float(game.get("favorites", 0)) / max(1, visits)
    session = float(game.get("avg_session_min", 0.0))
    age_log = math.log(age)

    # 7. one-day spike: max day over the window mean.
    window_mean = _mean(active)
    spike = (max(active) / window_mean) if window_mean > 0 else 1.0

    # 8. exponential projection: today's rate, growing at r (capped),
    #    summed over the next 30 days, plus visits so far.
    rc = min(r, r_cap)
    projected = float(visits)
    if last3 > 0:
        projected += last3 * sum(math.exp(rc * t) for t in range(1, 31))
    log_proj = math.log1p(projected)

    return [r, math.log1p(last3), growth, fav_ratio, session,
            age_log, spike, log_proj]


def platform_drift(games):
    """Median last-half / first-half daily visits over established games."""
    ratios = []
    for game in games:
        if int(game.get("visits", 0)) < ESTABLISHED_MIN_VISITS:
            continue
        daily = [int(v) for v in game.get("daily_visits") or []]
        half = len(daily) // 2
        if half < 1:
            continue
        first = _mean(daily[:half])
        second = _mean(daily[half:])
        if first > 0:
            ratios.append(second / first)
    return _median(ratios) if ratios else 1.0


def list_length(drift, bands, default_k):
    for bound, k in bands:
        if drift < bound:
            return k
    return default_k


def logistic_score(features, weights):
    means = weights["mean"]
    stds = weights["std"]
    coefs = weights["coef"]
    total = weights["bias"]
    for value, mean, std, coef in zip(features, means, stds, coefs):
        total += coef * (value - mean) / std
    if total >= 0:
        return 1.0 / (1.0 + math.exp(-total))
    exp_total = math.exp(total)
    return exp_total / (1.0 + exp_total)


# Fallback used only if weights.json cannot be read: rank by the projected
# visits feature alone (standardized with mean 0, std 1).
_FALLBACK_WEIGHTS = {
    "mean": [0.0] * len(FEATURE_NAMES),
    "std": [1.0] * len(FEATURE_NAMES),
    "coef": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    "bias": 0.0,
    "r_cap": 0.25,
    "drift_bands": [[0.89, 0], [1.00, 3], [1.10, 6]],
    "drift_default_k": 10,
}


def load_weights():
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "weights.json")
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        if data.get("features", list(FEATURE_NAMES)) != list(FEATURE_NAMES):
            return dict(_FALLBACK_WEIGHTS)
        return data
    except (OSError, ValueError, KeyError, TypeError):
        return dict(_FALLBACK_WEIGHTS)


def rank_games(games, weights):
    """Return the ranked list of eligible game ids for one snapshot."""
    r_cap = float(weights.get("r_cap", 0.25))
    bands = [(float(bound), int(k))
             for bound, k in weights.get("drift_bands", [])]
    default_k = int(weights.get("drift_default_k", MAX_PICKS))
    drift = platform_drift(games)
    k = list_length(drift, bands, default_k)
    if k <= 0:
        return []
    scored = []
    for game in games:
        if int(game.get("visits", 0)) >= ELIGIBLE_MAX_VISITS:
            continue
        features = game_features(game, r_cap)
        prob = logistic_score(features, weights)
        scored.append((-prob, str(game["id"])))
    # Highest probability first; id breaks ties so output is deterministic.
    scored.sort()
    return [game_id for _, game_id in scored[:min(k, MAX_PICKS)]]


def find_input_path(argv):
    if len(argv) >= 2:
        return argv[1]
    # The sandbox names the mounted input directory through the
    # environment (under docker it is /input); honor it first.
    for directory in (os.environ.get("MAKEFUN_INPUT_DIR", ""),
                      "/input", "input"):
        if not directory:
            continue
        matches = sorted(glob.glob(os.path.join(directory, "*.in")))
        if matches:
            return matches[0]
    raise SystemExit("no input snapshot found")


def output_path_for(input_path, argv):
    if len(argv) >= 3:
        return argv[2]
    stem = os.path.splitext(os.path.basename(input_path))[0]
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "") or "/output"
    return os.path.join(out_dir, stem + ".out")


def main(argv):
    input_path = find_input_path(argv)
    with open(input_path, "r", encoding="utf-8") as handle:
        snapshot = json.load(handle)
    games = snapshot.get("games", []) if isinstance(snapshot, dict) else []
    weights = load_weights()
    ranked = rank_games(games, weights)
    out_path = output_path_for(input_path, argv)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as handle:
        handle.write(json.dumps({"ranked": ranked}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
