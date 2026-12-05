#!/usr/bin/env python3
"""Undervisited Radar v3 — fitting script (written fresh in this session).

Fits a logistic-regression breakout ranker on the 12 public practice weeks
(kit examples p01..p12) and validates it with leave-one-week-out (LOWO).
Writes weights.json (data only) for main.py.

Design notes (v3 vs v2):
  * New features: second-half acceleration (r2 - r1), last-7 level, and
    consistency (share of recent days with any visits).
  * Interaction terms on standardized features: slope x volume,
    favorites x session, slope x age.
  * List length: smooth drift -> expected-breakout curve blended with the
    model's own expected count (sum of calibrated probabilities), instead
    of hard 0/3/6/10 bands. A drift gate still empties the list on
    no-breakout weeks, with a small-sample fallback (too few established
    games -> trust the model sum instead of the drift estimate).
"""
import json
import math
import os
import sys

KIT = os.path.expanduser(
    "~/workspace/makefun/undervisited-radar-20261204/kit/examples")
WEEKS = ["p%02d" % i for i in range(1, 13)]
ELIGIBLE_MAX = 25000
BREAKOUT_MIN = 100000


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def log1p(x):
    return math.log(1.0 + x)


def ols_slope(xs, ys):
    """Least-squares slope of ys on xs (lists of equal length)."""
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den > 0 else 0.0


def features(g):
    """Feature dict for one game record. Pure functions of the snapshot."""
    daily = [float(v) for v in g.get("daily_visits", [])]
    visits = float(g.get("visits", 0))
    age = max(1, int(g.get("days_since_release", 1)))
    # Post-release window: last min(len(daily), age) entries.
    n = min(len(daily), age)
    win = daily[-n:] if n > 0 else [0.0]
    if len(win) == 0:
        win = [0.0]
    n = len(win)
    xs = list(range(n))
    logs = [log1p(v) for v in win]
    r = ols_slope(xs, logs) if n >= 3 else 0.0
    # Acceleration: second-half slope minus first-half slope.
    accel = 0.0
    if n >= 6:
        h = n // 2
        r1 = ols_slope(xs[:h], logs[:h])
        r2 = ols_slope(xs[h:], logs[h:])
        accel = r2 - r1
    last3 = sum(win[-3:]) / min(3, n)
    last7 = sum(win[-7:]) / min(7, n)
    first3 = sum(win[:3]) / min(3, n)
    growth = math.log((last3 + 1.0) / (first3 + 1.0))
    fav = float(g.get("favorites", 0)) / max(visits, 1.0)
    sess = float(g.get("avg_session_min", 0.0))
    age_log = math.log(age)
    mean_d = sum(win) / n
    spike = (max(win) / (mean_d + 1.0)) if n else 0.0
    cons = sum(1 for v in win[-7:] if v > 0) / min(7, n)
    # Exponential projection over the next 30 days, slope capped.
    rc = clamp(r, -0.05, 0.25)
    if rc > 0.005:
        proj = visits + last3 * (math.exp(30.0 * rc) - 1.0) / rc
    else:
        proj = visits + 30.0 * last3
    return {
        "r": r,
        "accel": accel,
        "log_last3": log1p(last3),
        "log_last7": log1p(last7),
        "growth": growth,
        "fav": fav,
        "sess": sess,
        "age": age_log,
        "spike": spike,
        "cons": cons,
        "log_proj": log1p(proj),
    }


# Feature sets under comparison. Base names are raw features; names with
# "_x_" are products of the two standardized base features.
BASE = ["age", "log_last3", "r", "fav", "sess", "log_proj", "growth", "spike"]
SETS = {
    "S1": BASE,
    "S2": BASE + ["accel", "cons", "log_last7"],
    "S3": BASE + ["accel", "cons", "log_last7",
                  "r_x_log_last3", "fav_x_sess", "r_x_age"],
}


def expand(feat, names):
    """Build the (standardized-space) feature vector for one game."""
    out = {}
    for k, v in feat.items():
        out[k] = v
    out["r_x_log_last3"] = feat["r"] * feat["log_last3"]
    out["fav_x_sess"] = feat["fav"] * feat["sess"]
    out["r_x_age"] = feat["r"] * feat["age"]
    return [out[k] for k in names]


def load_week(w):
    snap = json.load(open(os.path.join(KIT, "input", w + ".in")))
    ref = json.load(open(os.path.join(KIT, "reference", w + ".out")))
    breakouts = set(ref.get("breakouts", []))
    games = snap["games"]
    elig = [g for g in games if g["visits"] < ELIGIBLE_MAX]
    est = [g for g in games if g["visits"] >= ELIGIBLE_MAX]
    drift = platform_drift(est)
    rows = []
    for g in elig:
        rows.append((g["id"], features(g), 1 if g["id"] in breakouts else 0))
    return {"id": w, "drift": drift, "n_est": len(est),
            "breakouts": breakouts, "rows": rows}


def platform_drift(established):
    """Median over established games of mean(last7)/mean(first7)."""
    ratios = []
    for g in established:
        d = [float(v) for v in g.get("daily_visits", [])]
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


def ndcg_score(picks, breakouts):
    if not breakouts:
        return 1.0 if not picks else 0.0
    if not picks:
        return 0.0
    bset = set(breakouts)
    denom_n = max(len(picks), min(len(breakouts), 10))
    denom = sum(1.0 / math.log2(i + 1) for i in range(1, denom_n + 1))
    numer = sum(1.0 / math.log2(i + 1)
                for i, p in enumerate(picks, 1) if p in bset)
    return numer / denom if denom > 0 else 0.0


def fit_logreg(X, y, l2=0.002, iters=600, lr=0.5):
    """Logistic regression by full-batch gradient descent (numpy, this
    fitting script only — main.py stays stdlib-only). Returns plain
    lists (means, stds, weights, bias)."""
    import numpy as np
    Xa = np.asarray(X, dtype=float)
    ya = np.asarray(y, dtype=float)
    n, d = Xa.shape
    means = Xa.mean(axis=0)
    stds = Xa.std(axis=0)
    stds = np.where(stds > 1e-12, stds, 1.0)
    Z = (Xa - means) / stds
    w = np.zeros(d)
    b = float(math.log(max(1e-9, ya.mean() / max(1e-9, 1.0 - ya.mean()))))
    for _ in range(iters):
        z = Z @ w + b
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        err = p - ya
        gw = (Z.T @ err) / n + l2 * w
        gb = float(err.mean())
        w -= lr * gw
        b -= lr * gb
    return ([float(v) for v in means], [float(v) for v in stds],
            [float(v) for v in w], float(b))


def predict_proba(model, names, feat):
    means, stds, w, b = model
    vec = expand(feat, names)
    z = b + sum(wj * (v - m) / s
                for wj, v, m, s in zip(w, vec, means, stds))
    if z > 30:
        return 1.0
    if z < -30:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


# ---- list-length policies (drift + model expected count) ----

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


def pick_length(policy, drift, n_est, exp_model, max_p=0.0):
    """How many games to list. exp_model = sum of predicted probabilities,
    max_p = highest single-game probability."""
    if policy == "A":  # v2 hard bands
        if drift < 0.89:
            return 0
        if drift < 1.00:
            return 3
        if drift < 1.10:
            return 6
        return 10
    if policy == "B":  # smooth drift curve only
        if drift < 0.89:
            return 0
        return min(10, max(0, int(round(drift_expected(drift)))))
    drift_ok = drift >= 0.89
    if n_est < 10:
        # Too few established games: drift is noise, trust the model sum.
        # Still list the single best candidate when it looks plausible.
        k = int(round(exp_model))
        if k == 0 and max_p >= 0.25:
            k = 1
        return min(10, max(0, k))
    if policy == "C":  # drift gate + model expected count
        if not drift_ok:
            return 0
        return min(10, max(1, int(round(exp_model))))
    if policy == "D":  # drift gate + blend of drift/model expectations
        if not drift_ok:
            return 0
        e = 0.5 * drift_expected(drift) + 0.5 * exp_model
        return min(10, max(1, int(round(e))))
    raise ValueError(policy)


def rank_week(model, names, week, policy):
    scored = []
    exp_model = 0.0
    max_p = 0.0
    for gid, feat, _ in week["rows"]:
        p = predict_proba(model, names, feat)
        exp_model += p
        max_p = max(max_p, p)
        scored.append((-p, gid))
    scored.sort()
    k = pick_length(policy, week["drift"], week["n_est"], exp_model, max_p)
    return [gid for _, gid in scored[:k]], exp_model


def evaluate(weeks, names, policy, train_weeks=None):
    """LOWO when train_weeks is None (fit on all but the held-out week);
    otherwise fit once on train_weeks and score the rest (in-sample dev)."""
    scores = {}
    for held in weeks:
        train = [w for w in weeks if w["id"] != held["id"]] \
            if train_weeks is None else train_weeks
        X, y = [], []
        for w in train:
            for _, feat, label in w["rows"]:
                X.append(expand(feat, names))
                y.append(label)
        model = fit_logreg(X, y)
        picks, _ = rank_week(model, names, held, policy)
        scores[held["id"]] = ndcg_score(picks, held["breakouts"])
    return scores


def main():
    weeks = [load_week(w) for w in WEEKS]
    print("week  type-ish  drift   n_est  breakouts")
    for w in weeks:
        print("%s  %8.3f  %5d  %3d" % (w["id"], w["drift"], w["n_est"],
                                       len(w["breakouts"])))
    print()
    results = {}
    for sname, names in SETS.items():
        for policy in ["A", "B", "C", "D"]:
            sc = evaluate(weeks, names, policy)
            mean = sum(sc.values()) / len(sc)
            p04 = sum(1 for v in sc.values() if v >= 0.4)
            p02 = sum(1 for v in sc.values() if v >= 0.2)
            results[(sname, policy)] = (mean, p04, p02)
            print("LOWO %-3s pol %s  mean %.3f  @0.4 %2d/12  @0.2 %2d/12  %s"
                  % (sname, policy, mean, p04, p02,
                     " ".join("%s:%.2f" % (k, v) for k, v in sorted(sc.items()))))
    print()
    best = max(results, key=lambda k: (results[k][0], results[k][1]))
    print("BEST LOWO:", best, "mean %.3f @0.4 %d/12"
          % (results[best][0], results[best][1]))
    sname, policy = best
    names = SETS[sname]
    # Final fit on all 12 weeks with the winning set/policy.
    X, y = [], []
    for w in weeks:
        for _, feat, label in w["rows"]:
            X.append(expand(feat, names))
            y.append(label)
    means, stds, wts, bias = fit_logreg(X, y)
    # In-sample dev check (what the live dev grade will roughly see).
    model = (means, stds, wts, bias)
    dev_pts = 0
    per = {}
    for w in weeks:
        picks, exp_m = rank_week(model, names, w, policy)
        s = ndcg_score(picks, w["breakouts"])
        per[w["id"]] = round(s, 3)
        if s >= 0.4:
            dev_pts += 8
    ex1 = load_ex1(model, names, policy)
    dev_pts += ex1
    print("IN-SAMPLE per-week:", per)
    print("IN-SAMPLE dev estimate: %d/100 (ex1 contributes %d)"
          % (dev_pts, ex1))
    weights = {
        "version": 3,
        "features": names,
        "means": means,
        "stds": stds,
        "weights": wts,
        "bias": bias,
        "policy": policy,
        "lowo_mean": round(results[best][0], 4),
        "lowo_pass04": results[best][1],
        "dev_estimate": dev_pts,
    }
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "weights.json")
    with open(out, "w") as f:
        json.dump(weights, f, indent=1, sort_keys=True)
        f.write("\n")
    print("wrote", out, "policy", policy, "features", names)
    print("coefs:", {k: round(v, 3) for k, v in zip(names, wts)},
          "bias", round(bias, 3))


def load_ex1(model, names, policy):
    """Score the 2-game ex1 case with the fitted model (4 pts if exact)."""
    snap = json.load(open(os.path.join(KIT, "input", "ex1.in")))
    games = snap["games"]
    elig = [g for g in games if g["visits"] < ELIGIBLE_MAX]
    est = [g for g in games if g["visits"] >= ELIGIBLE_MAX]
    drift = platform_drift(est)
    scored = []
    exp_model = 0.0
    max_p = 0.0
    for g in elig:
        p = predict_proba(model, names, features(g))
        exp_model += p
        max_p = max(max_p, p)
        scored.append((-p, g["id"]))
    scored.sort()
    k = pick_length(policy, drift, len(est), exp_model, max_p)
    picks = [gid for _, gid in scored[:k]]
    s = ndcg_score(picks, {"g114"})
    print("ex1 drift %.3f n_est %d exp_model %.2f k %d picks %s score %.2f"
          % (drift, len(est), exp_model, k, picks, s))
    return 4 if s >= 1.0 else 0


if __name__ == "__main__":
    main()
