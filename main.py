#!/usr/bin/env python3
"""Undervisited Radar — rank the next Roblox breakout.

Reads one simulated snapshot ({"snapshot_date": ..., "games": [...]}) and
writes {"ranked": [...]} with at most 10 eligible game ids (<25,000 visits)
most likely to pass 100,000 visits within 30 days.

Method (fitted offline on the 12 public practice weeks, validated
leave-one-week-out):
  * per-game features from the 14-day history: log-slope of daily visits,
    recent level (last 3 days), second-half vs first-half growth, favourite
    share, session length, log age, one-day spike, and an exponential
    projection of visits 30 days out (daily rate capped at 0.25/day);
  * a standardised logistic score with weights stored in weights.json;
  * the week's kind is read off platform drift — the median last7/first7
    ratio of established games (>=25,000 visits) — and the list length
    adapts to it: a flat/cold platform means few breakouts, so a short
    list; a hot platform means many, so a long list. On a very cold
    platform (drift below the lowest band) the answer is the empty list,
    which is the only passing answer for a week with no breakout.
Standard library only. Deterministic: ties break by game id.
"""

import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ELIGIBLE_MAX = 25000


def load_weights():
    with open(os.path.join(HERE, "weights.json"), "r", encoding="utf-8") as fh:
        return json.load(fh)


def game_features(game):
    """Feature dict for one game. Only days after release carry signal:
    the zeros before a young game's release would otherwise dominate the
    slope and growth measures."""
    daily = game["daily_visits"]
    age_days = int(game.get("days_since_release") or 1)
    active = max(1, min(len(daily), age_days))
    window = daily[-active:]
    n = len(window)
    logs = [math.log(v + 1.0) for v in window]

    # Least-squares slope of log daily visits over the active window.
    mean_x = (n - 1) / 2.0
    mean_y = sum(logs) / n
    denom = sum((i - mean_x) ** 2 for i in range(n))
    slope = 0.0
    if denom:
        slope = sum((i - mean_x) * (y - mean_y)
                    for i, y in enumerate(logs)) / denom
    slope = max(-1.0, min(1.0, slope))

    last3 = sum(daily[-3:]) / 3.0

    # Growth: second half of the active window vs the first half.
    growth = 0.0
    if n >= 4:
        half = n // 2
        first = sum(window[:half]) / half + 1.0
        second = sum(window[half:]) / (n - half) + 1.0
        growth = math.log(second / first) if first > 0 else 0.0
        growth = max(-2.5, min(2.5, growth))

    visits = game["visits"]
    fav_ratio = (game["favorites"] / visits) if visits else 0.0
    mean_day = sum(window) / n
    spike = 0.0
    if mean_day > 0:
        spike = math.log(max(window) / mean_day)
        spike = max(0.0, min(2.0, spike))

    # Exponential projection 30 days out, daily rate capped at 0.25.
    rate = min(max(slope, 0.0), 0.25)
    if rate > 1e-9:
        projected = visits + last3 * (math.exp(30.0 * rate) - 1.0) / rate
    else:
        projected = visits + 30.0 * last3

    return {
        "r": slope,
        "log_last3": math.log(last3 + 1.0),
        "growth": growth,
        "fav_ratio": fav_ratio,
        "session": float(game["avg_session_min"]),
        "age_log": math.log(max(1, age_days)),
        "spike": spike,
        "log_proj": math.log(projected + 1.0),
    }


def platform_drift(games):
    """Median last7/first7 daily-visits ratio over established games.

    Established games (>=25,000 visits) are the platform's thermometer:
    when the whole platform drifts up, breakout counts rise with it.
    Returns 1.0 when there is nothing to measure."""
    ratios = []
    for game in games:
        if game["visits"] < ELIGIBLE_MAX:
            continue
        daily = game["daily_visits"]
        if len(daily) < 2:
            continue
        first = sum(daily[:7]) / 7.0
        last = sum(daily[-7:]) / 7.0
        if first > 0:
            ratios.append(last / first)
    if not ratios:
        return 1.0
    ratios.sort()
    mid = len(ratios) // 2
    if len(ratios) % 2:
        return ratios[mid]
    return 0.5 * (ratios[mid - 1] + ratios[mid])


def list_length(drift, bands):
    """Adaptive list length from drift bands [(threshold, length), ...]."""
    for threshold, length in bands:
        if drift < threshold:
            return length
    return 10


def rank(snapshot, weights):
    games = snapshot["games"]
    names = weights["features"]
    coefs = weights["weights"]
    mu = weights["mu"]
    sd = weights["sd"]
    bias = weights["bias"]

    scored = []
    for game in games:
        if game["visits"] >= ELIGIBLE_MAX:
            continue
        feats = game_features(game)
        z = bias
        for name in names:
            scale = sd.get(name) or 1.0
            z += coefs[name] * (feats[name] - mu[name]) / scale
        # Higher score first; game id breaks ties deterministically.
        scored.append((-z, game["id"]))
    scored.sort()

    drift = platform_drift(games)
    count = list_length(drift, weights["drift_bands"])
    return [gid for _, gid in scored[:count]]


def find_case():
    """Locate the input snapshot and its output path.

    The harness mounts one case at /input/<id>.in and expects
    /output/<id>.out. Explicit argv paths and MAKEFUN_* env vars win
    when present, so the program is also runnable by hand."""
    if len(sys.argv) >= 3:
        return sys.argv[1], sys.argv[2]
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    if os.path.isdir(input_dir):
        names = sorted(f for f in os.listdir(input_dir) if f.endswith(".in"))
        if names:
            stem = names[0][:-3]
            return (os.path.join(input_dir, names[0]),
                    os.path.join(output_dir, stem + ".out"))
    if len(sys.argv) >= 2:
        return sys.argv[1], os.path.join(output_dir, "answer.out")
    raise SystemExit("no input snapshot found in %s" % input_dir)


def main():
    in_path, out_path = find_case()
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    weights = load_weights()
    ranked = rank(snapshot, weights)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}, separators=(",", ":")))
        fh.write("\n")


if __name__ == "__main__":
    main()
