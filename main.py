#!/usr/bin/env python3
"""Undervisited Radar v3 — rank the next Roblox breakout.

Reads one snapshot JSON (240-340 games) and writes a ranked shortlist of
at most 10 eligible game ids (< 25,000 visits) most likely to pass 100,000
visits within 30 days.

Method (fitted in-session on the 12 public practice weeks; see fit.py and
weights.json):
  * Per-game features: log-slope of daily visits, log of last-3-day volume,
    log growth last-3 vs first-3, favorite ratio, session length, log age,
    log exponential 30-day projection, and a spike ratio. A logistic
    regression turns them into a breakout probability.
  * Week type is read from platform drift: the median over established
    games (>= 25,000 visits) of mean(last 7 days) / mean(first 7 days).
    Low drift means a no-breakout week -> answer with an empty list.
  * List length is adaptive: a smooth drift -> expected-breakout curve
    blended 50/50 with the model's own expected count (sum of predicted
    probabilities), rounded and capped at 10. Short lists on quiet weeks
    score far better than padded ones.

I/O: the sandbox mounts one case at /input/<id>.in (or a directory named
by MAKEFUN_INPUT_DIR) and expects /output/<id>.out (or MAKEFUN_OUTPUT_DIR).
An explicit input path may also be passed as argv[1] (and an output path
as argv[2]); stdin is the last-resort input. Pure Python 3 stdlib, no
network, fully deterministic (ties break by game id).
"""
import json
import math
import os
import sys

ELIGIBLE_MAX = 25000
DRIFT_NONE_CUTOFF = 0.89


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def log1p(x):
    return math.log(1.0 + x)


def ols_slope(xs, ys):
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den > 0 else 0.0


def game_features(g):
    """Feature dict for one game record. Snapshot data only."""
    daily = [float(v) for v in g.get("daily_visits", []) or []]
    visits = float(g.get("visits", 0) or 0)
    age = max(1, int(g.get("days_since_release", 1) or 1))
    # Post-release window: last min(len(daily), age) entries.
    n = min(len(daily), age)
    win = daily[-n:] if n > 0 else [0.0]
    if not win:
        win = [0.0]
    n = len(win)
    logs = [log1p(v) for v in win]
    r = ols_slope(list(range(n)), logs) if n >= 3 else 0.0
    last3 = sum(win[-3:]) / min(3, n)
    first3 = sum(win[:3]) / min(3, n)
    growth = math.log((last3 + 1.0) / (first3 + 1.0))
    fav = float(g.get("favorites", 0) or 0) / max(visits, 1.0)
    sess = float(g.get("avg_session_min", 0.0) or 0.0)
    mean_d = sum(win) / n
    spike = max(win) / (mean_d + 1.0)
    # Exponential 30-day projection, daily slope capped.
    rc = clamp(r, -0.05, 0.25)
    if rc > 0.005:
        proj = visits + last3 * (math.exp(30.0 * rc) - 1.0) / rc
    else:
        proj = visits + 30.0 * last3
    return {
        "age": math.log(age),
        "log_last3": log1p(last3),
        "r": r,
        "fav": fav,
        "sess": sess,
        "log_proj": log1p(proj),
        "growth": growth,
        "spike": spike,
    }


def platform_drift(established):
    """Median over established games of mean(last7)/mean(first7)."""
    ratios = []
    for g in established:
        d = [float(v) for v in g.get("daily_visits", []) or []]
        if len(d) < 4:
            continue
        first = sum(d[:7]) / min(7, len(d))
        last = sum(d[-7:]) / min(7, len(d))
        if first > 0:
            ratios.append(last / first)
    if not ratios:
        return 1.0
    ratios.sort()
    m = len(ratios)
    return ratios[m // 2] if m % 2 else 0.5 * (ratios[m // 2 - 1] + ratios[m // 2])


def drift_expected(drift):
    """Smooth piecewise-linear map: platform drift -> expected breakouts."""
    pts = [(0.89, 0.0), (0.95, 1.5), (1.00, 3.0),
           (1.10, 6.0), (1.20, 10.0)]
    if drift <= pts[0][0]:
        return 0.0
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if drift <= x1:
            t = (drift - x0) / (x1 - x0)
            return y0 + t * (y1 - y0)
    return 10.0


def load_weights():
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "weights.json")) as f:
        return json.load(f)


def breakout_probability(feat, w):
    names = w["features"]
    means = w["means"]
    stds = w["stds"]
    coefs = w["weights"]
    z = w["bias"]
    for coef, name, mean, std in zip(coefs, names, means, stds):
        z += coef * (feat[name] - mean) / std
    if z > 30:
        return 1.0
    if z < -30:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def pick_length(drift, n_est, exp_model, max_p):
    """Adaptive list length for policy D (drift gate + blended estimate)."""
    if drift < DRIFT_NONE_CUTOFF:
        return 0
    if n_est < 10:
        # Too few established games: drift is noise, trust the model sum.
        # Still list the single best candidate when it looks plausible.
        k = int(round(exp_model))
        if k == 0 and max_p >= 0.25:
            k = 1
        return min(10, max(0, k))
    expected = 0.5 * drift_expected(drift) + 0.5 * exp_model
    return min(10, max(1, int(round(expected))))


def rank_games(games, w):
    eligible = [g for g in games if float(g.get("visits", 0) or 0) < ELIGIBLE_MAX]
    established = [g for g in games
                   if float(g.get("visits", 0) or 0) >= ELIGIBLE_MAX]
    drift = platform_drift(established)
    scored = []
    exp_model = 0.0
    max_p = 0.0
    for g in eligible:
        p = breakout_probability(game_features(g), w)
        exp_model += p
        max_p = max(max_p, p)
        scored.append((-p, str(g["id"])))
    scored.sort()
    k = pick_length(drift, len(established), exp_model, max_p)
    return [gid for _, gid in scored[:k]]


def resolve_input(argv):
    """Return (snapshot_dict, case_stem)."""
    if len(argv) > 1 and os.path.isfile(argv[1]):
        with open(argv[1]) as f:
            snap = json.load(f)
        return snap, os.path.splitext(os.path.basename(argv[1]))[0]
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    if os.path.isdir(in_dir):
        names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
        if names:
            path = os.path.join(in_dir, names[0])
            with open(path) as f:
                snap = json.load(f)
            return snap, os.path.splitext(names[0])[0]
    # Last resort: snapshot on stdin.
    raw = sys.stdin.read()
    if raw.strip():
        return json.loads(raw), "stdin"
    raise SystemExit("no input snapshot found")


def write_output(ranked, stem, argv):
    payload = json.dumps({"ranked": ranked}, separators=(",", ":"))
    if len(argv) > 2:
        with open(argv[2], "w") as f:
            f.write(payload + "\n")
        return
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    try:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, stem + ".out"), "w") as f:
            f.write(payload + "\n")
    except OSError:
        sys.stdout.write(payload + "\n")


def main(argv):
    snap, stem = resolve_input(argv)
    games = snap.get("games", []) if isinstance(snap, dict) else []
    weights = load_weights()
    ranked = rank_games(games, weights)
    write_output(ranked, stem, argv)


if __name__ == "__main__":
    main(sys.argv)
