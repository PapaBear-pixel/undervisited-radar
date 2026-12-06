#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot of Roblox game records from /input/<id>.in and writes
{"ranked": [...]} to /output/<id>.out: the eligible games (under 25,000 total
visits) most likely to pass 100,000 visits within the 30 days after the
snapshot, likeliest first, at most 10.

Method (fitted on the 12 public practice snapshots):
  * a binned logistic model over each eligible game's 14-day visit curve:
    growth slopes over 3 / 7 / 14 days (on a trailing 3-day moving average),
    recent level, spike shape, fit quality, favorites share, session length,
    age, last-day level, a capped exponential projection (as a feature),
    days with data, total visits, and the share of visits in the last 3 days.
    Steady 10-30%/day growth is the sweet spot; one-day spikes and games
    older than ~90 days almost never break out.
  * the model's ranking is combined by percentile rank with a gentle capped
    exponential projection of the next 30 days (growth capped at 7%/day,
    base = median of the last 7 days). The projection alone would rank
    one-day spikes at the top, so it only gets 40% of the combined rank.
  * only games with model probability >= 0.20 are picked, at most 10.
  * a week-level gate: when the whole platform looks too weak for anything
    to break out (median 7-day growth ratio across eligible games with a
    full 14-day history below 0.95), the answer is an empty list. An empty
    list is the only passing answer on a no-breakout week.

Stdlib only, deterministic: no network, no clock, no randomness.
"""

import json
import math
import os
import sys

# --- fitted model (binned logistic, L2=3.0, fitted on the 12 practice weeks) ---
FEATURES = ["s3", "s7", "s14", "lvl", "spike", "r2", "fav", "sess", "age",
            "last", "logproj", "ndays", "logvisits", "recshare"]
EDGES = [
    [-0.0754114, -0.0171747, 0.0416908, 0.161256],
    [-0.0405536, 0, 0.0426155, 0.292584],
    [-0.017435, 0.0102594, 0.0851121, 0.254392],
    [3.3673, 4.38618, 5.21675, 6.13267],
    [1.30667, 1.47892, 1.92638, 4.29169],
    [0.200915, 0.469686, 0.656503, 0.869074],
    [0.0263086, 0.0396267, 0.055772, 0.0752028],
    [6.8, 10.9, 14.9, 19.8],
    [2.30259, 3.17805, 3.8712, 5.19296],
    [3.3673, 4.40672, 5.21494, 6.12905],
    [3.33203, 3.78576, 4.1677, 4.4704],
    [10, 14],
    [6.92166, 7.8336, 8.53366, 9.28998],
    [0.178581, 0.213532, 0.263158, 0.497076],
]
WEIGHTS = [
    [-0.814134, -0.240745, -0.105811, -0.1173, 0.270623],
    [-0.673634, -0.0122527, -0.109116, 0.256813, -0.469178],
    [-0.543626, -0.150253, -0.488614, 0.393756, -0.21863],
    [-0.477127, -0.512771, -0.523613, 0.194419, 0.311724],
    [-0.263542, -0.171067, -0.369167, 0.141313, -0.344905],
    [0.0705102, -0.656864, -0.365278, -0.524438, 0.468703],
    [-0.744508, -0.422484, -0.454698, 0.18853, 0.425793],
    [-0.733238, -0.265727, -0.285781, -0.0619226, 0.3393],
    [-0.230968, 0.0570133, 0.246973, -0.554786, -0.525601],
    [-0.464195, -0.537734, -0.496822, -0.182691, 0.674075],
    [-0.104514, -0.368517, -0.402619, -0.263461, 0.131744],
    [-0.230968, -0.7764, 0],
    [-0.404616, 0.102283, -0.238744, -0.0632138, -0.403077],
    [-0.560841, -0.0960639, -0.133177, -0.4227, 0.205414],
]
BIAS = -1.57812

# --- decision constants ---
THRESH = 0.20        # minimum model probability to be picked
WMODEL = 0.6         # weight of the model's rank in the combined rank
RCAP = 0.07          # projection growth cap, per day
GATE_THRESHOLD = 0.95  # median 7-day growth ratio below this -> empty list
GATE_MIN_GAMES = 10  # games with a full 14-day history needed to trust the gate
ELIGIBLE_MAX = 25000
MAX_PICKS = 10


def median(xs):
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return 0.0
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def smooth(d, w=3):
    """Trailing w-day moving average (shorter window at the start)."""
    if len(d) < w:
        return list(d)
    out = []
    for i in range(len(d)):
        lo = max(0, i - w + 1)
        out.append(sum(d[lo:i + 1]) / (i + 1 - lo))
    return out


def loglin_slope(d):
    """Slope and R^2 of log1p(daily) against the day index."""
    n = len(d)
    if n < 2:
        return 0.0, 0.0
    xs = list(range(n))
    ys = [math.log1p(v) for v in d]
    xm = sum(xs) / n
    ym = sum(ys) / n
    denom = sum((x - xm) ** 2 for x in xs)
    if denom == 0:
        return 0.0, 0.0
    slope = sum((x - xm) * (y - ym) for x, y in zip(xs, ys)) / denom
    ss_res = sum((y - (ym + slope * (x - xm))) ** 2 for x, y in zip(xs, ys))
    ss_tot = sum((y - ym) ** 2 for y in ys)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return slope, r2


def features(g):
    d = [max(0, int(v)) for v in g["daily_visits"]]
    n = len(d)
    sm = smooth(d, 3)
    d3 = sm[-3:]
    d7 = sm[-7:]
    s3, _ = loglin_slope(d3)
    s7, _ = loglin_slope(d7)
    s14, r2 = loglin_slope(sm)
    mean_d = sum(d) / max(1, n)
    lvl = math.log1p(sum(d[-3:]) / max(1, min(3, n)))
    spike = (max(d) / (mean_d + 1.0)) if d else 0.0
    fav = g["favorites"] / max(1, g["visits"])
    sess = float(g["avg_session_min"])
    age = math.log(max(1, g["days_since_release"]))
    last = math.log1p(d[-1]) if d else 0.0
    base = median(d7) if d7 else 0.0
    r = min(s14, RCAP)
    proj = g["visits"] + base * sum((1.0 + r) ** t for t in range(1, 31))
    logproj = math.log10(max(1.0, proj))
    ndays = sum(1 for v in d if v > 0)
    logvisits = math.log(max(1, g["visits"]))
    recshare = (sum(d[-3:]) / sum(d)) if sum(d) > 0 else 0.0
    return [s3, s7, s14, lvl, spike, r2, fav, sess, age, last, logproj,
            ndays, logvisits, recshare]


def proj_total(g):
    """Capped exponential projection of total visits 30 days out."""
    d = [max(0, int(v)) for v in g["daily_visits"]]
    d7 = d[-7:]
    s14, _ = loglin_slope(smooth(d, 3))
    base = median(d7) if d7 else 0.0
    r = min(s14, RCAP)
    return g["visits"] + base * sum((1.0 + r) ** t for t in range(1, 31))


def model_prob(feats):
    z = BIAS
    for j, v in enumerate(feats):
        edges = EDGES[j]
        b = sum(1 for t in edges if v > t)
        z += WEIGHTS[j][b]
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def gate_fires(games):
    """True when the platform looks too weak for anything to break out.

    Median 7-day growth ratio (last 7 days / first 7 days) across eligible
    games with a full 14-day history. Needs at least GATE_MIN_GAMES such
    games, otherwise the gate does not fire (e.g. the 7-day brief example).
    """
    ratios = []
    for g in games:
        if g["visits"] >= ELIGIBLE_MAX:
            continue
        d = g["daily_visits"]
        if len(d) < 14:
            continue
        first = sum(d[:7])
        if first > 0:
            ratios.append(sum(d[7:]) / first)
    if len(ratios) < GATE_MIN_GAMES:
        return False
    return median(ratios) < GATE_THRESHOLD


def rank(games):
    elig = [g for g in games if g["visits"] < ELIGIBLE_MAX]
    if gate_fires(games):
        return []
    probs = [model_prob(features(g)) for g in elig]
    projs = [proj_total(g) for g in elig]
    n = len(elig)

    def pct(order):
        out = [0.0] * n
        for r, idx in enumerate(order):
            out[idx] = 1.0 - r / max(1, n - 1)
        return out

    mp = pct(sorted(range(n), key=lambda i: -probs[i]))
    pp = pct(sorted(range(n), key=lambda i: -projs[i]))
    comb = [WMODEL * mp[i] + (1.0 - WMODEL) * pp[i] for i in range(n)]
    order = sorted([i for i in range(n) if probs[i] >= THRESH],
                   key=lambda i: -comb[i])
    return [elig[i]["id"] for i in order[:MAX_PICKS]]


def find_input():
    """Locate the snapshot: explicit argv paths, else the mounted input dir.

    Under the server's docker sandbox the case is mounted at /input and the
    answer goes to /output; under grade-local's process driver those mounts
    are stand-ins given by MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR.
    """
    if len(sys.argv) > 1:
        return sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else None)
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    if not names:
        raise SystemExit("no .in file in %s" % in_dir)
    case = names[0][:-3]
    return os.path.join(in_dir, names[0]), os.path.join(out_dir, case + ".out")


def main():
    in_path, out_path = find_input()
    with open(in_path, encoding="utf-8") as fh:
        snap = json.load(fh)
    ranked = rank(snap["games"])
    if out_path is None:
        out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
        out_path = os.path.join(out_dir, os.path.basename(in_path)[:-3] + ".out")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"ranked": ranked}, fh)
        fh.write("\n")
    try:
        os.chmod(out_path, 0o644)
    except OSError:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
