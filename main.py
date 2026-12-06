"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot of Roblox game records from the input directory
($MAKEFUN_INPUT_DIR, falling back to /input) and writes
{"ranked": [...]} to the output directory ($MAKEFUN_OUTPUT_DIR,
falling back to /output), one <id>.out per <id>.in found.

Model: a binned logistic regression over each eligible game's 14-day
visit curve, fitted on the kit's 12 public practice snapshots
(68 breakouts among 2,325 eligible games).  Features are the growth
slopes over 3 days and over the two halves of the window, the recent
daily level, the spike shape, the last-day share, the favorites share,
the session length, the game's age, a capped 30-day exponential
projection (plus the same projection at the observed, uncapped rate),
the concentration of the last 3 days in a single day, and total
visits.  Slopes and levels use only the days since release, so a new
launch's pre-release zeros do not drag them down.  The ranked list is
the top 10 eligible games with predicted breakout probability >= 0.30,
likeliest first.  The 0.30 cut was tuned on the practice weeks: 0.15
lets too many low-confidence picks dilute quiet weeks, where a wrong
pick costs more than a right one gains.

A week-level gate outputs an empty list when the platform looks too
weak: the median 7-day growth ratio (mean of the last 7 daily visits
over the mean of the first 7) across eligible games with a full
14-day history is below 0.93.  The brief's suggested 1.02 does not
separate the public data -- quiet weeks that did break out sit at
0.95-0.97 while dead weeks sit at 0.87-0.92 -- so the gate uses the
fitted 0.93, which separates the 12 practice weeks cleanly.

Stdlib only.  Deterministic: no network, no clock, no randomness;
ties break by game id.
"""

import json
import math
import os
import sys

# ---------------------------------------------------------------- features

# Bin edges per feature.  Each feature maps to one bin index; a missing
# value (new launch with too little history for a slope) maps to bin 0.
BINS = {
    "s_half":   [-0.30, 0.10, 0.50, 1.00, 1.50, 2.00],    # 0=missing, 1..7
    "s3":       [-0.20, 0.15, 0.40, 0.70],             # 0=missing, 1..5
    "log_base": [2.0, 4.0, 5.0, 6.0, 7.0],             # 0..5
    "spike":    [1.30, 1.70, 2.50, 4.00],              # 0..4
    "lds":      [0.12, 0.17, 0.25, 0.35],              # 0..4
    "fav":      [0.03, 0.05, 0.07, 0.10],              # 0..4
    "sess":     [7.0, 12.0, 17.0, 22.0],               # 0..4
    "log_age":  [1.50, 2.50, 3.50, 4.50],              # 0..4
    "log_proj": [-2.50, -1.50, -0.50, 0.50],           # 0..4
    "log_proj_raw": [-2.50, -1.50, -0.50, 0.50],       # 0..4
    "conc3": [1.20, 1.50, 2.00],                       # 0..3
    "n_hist": [1.5, 3.5, 6.5, 13.5],                   # 0..4
    "log_visits": [7.0, 8.50, 9.50],                   # 0..3
}

FEATURE_ORDER = [
    "s_half", "s3", "log_base", "spike", "lds",
    "fav", "sess", "log_age", "log_proj", "log_proj_raw", "conc3",
    "n_hist", "log_visits",
]

# Fitted weights, one per one-hot bin, in FEATURE_ORDER, bins in order.
# Fitted by L2-regularised logistic regression (lambda 1.0) on the
# kit's 12 public practice snapshots: 2,325 eligible games, 68
# breakouts.  See README for the fit and the honest validation numbers.
WEIGHTS = [
    0.5418, -0.851, -0.688, -0.5024, -0.2662, 0.519, 0.6926, -0.5166,
    -0.0084, -1.1561, 0.277, -0.3896, 0.1987, 0.0075,
    0.0, -0.2542, -1.0388, -0.5475, 0.0965, 0.8957, -0.2226,
    0.0, 0.1459, 0.4066, 0.1353, -0.359, -1.3997,
    0.0, -1.1796, -0.4002, 0.0662, 0.4386, 0.0041,
    0.0, -1.1689, -0.5874, 0.0737, 0.4708, 0.141,
    0.0, -1.028, -0.3089, -0.2924, 0.4149, 0.1435,
    0.0, 0.0368, -0.1751, 0.049, 0.1934, -1.175,
    0.0, -0.9766, -0.9872, 0.2837, 0.6129, -0.0039,
    0.0, -0.3916, -0.8736, -0.6618, -0.2858, 1.1419,
    0.0, -0.0611, -0.1497, -0.3457, -0.5145,
    0.0, 0.5418, -0.6361, -0.2541, -0.3512, -0.3713,
    0.0, -0.563, 0.1183, -0.275, -0.3512,
]
INTERCEPT = -1.6087

PROB_THRESHOLD = 0.30
MAX_PICKS = 10
GATE_MEDIAN_RATIO = 0.93
GATE_MIN_GAMES = 10


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _median(xs):
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return 0.0
    return xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2.0


def _bin(value, edges):
    """Bin index for a value, or 0 when the value is missing (None).

    Missing values get their own bin (index 0); present values start
    at index 1 so a missing slope is never confused with a flat one.
    """
    if value is None:
        return 0
    idx = 1
    for edge in edges:
        if value >= edge:
            idx += 1
        else:
            break
    return idx


def features(game):
    """Feature dict for one game record, or None if not a dict."""
    dv_all = game.get("daily_visits") or []
    visits = game.get("visits") or 0
    if not dv_all:
        return None
    # Only the days since release carry signal: a game released fewer
    # than 14 days ago has zeros before its release, which must not
    # drag down its recent level or inflate its slopes.
    age = game.get("days_since_release") or 1
    dv = dv_all[-min(len(dv_all), max(age, 1)):] if age < 14 else dv_all
    n = len(dv)
    half = n // 2
    s_half = None
    if half >= 1:
        first = _mean(dv[:half])
        second = _mean(dv[half:])
        if first > 0 and second > 0:
            s_half = math.log(second / first)
    s3 = None
    if n >= 6:
        prev = _mean(dv[-6:-3])
        last = _mean(dv[-3:])
        if prev > 0 and last > 0:
            s3 = math.log(last / prev)
    last7 = dv[-7:]
    base = _median(last7)
    spike = min(max(dv) / base, 10.0) if base > 0 else 10.0
    total7 = sum(last7)
    lds = dv[-1] / total7 if total7 > 0 else 0.0
    fav = (game.get("favorites") or 0) / visits if visits > 0 else 0.0
    sess = game.get("avg_session_min") or 0.0
    log_age = math.log(max(age, 1))
    # Concentration of the last 3 days in a single day: near 1 for a
    # smooth ramp, near 3 when one day's spike does all the work.
    last3 = dv[-3:]
    conc3 = max(last3) / _mean(last3) if last3 and _mean(last3) > 0 else 1.0
    # Gentle capped exponential 30-day projection from the recent level:
    # daily log-rate from the half-window slope, floored at 0, capped at
    # ~7% a day, base = median of the last 7 days; plus the same
    # projection at the observed (uncapped) rate, so a fast grower is
    # not judged only by the capped rate.
    need = 100000 - visits

    def _proj(rate):
        if rate > 0:
            return base * ((1.0 + rate) ** 30 - 1.0) / rate
        return base * 30.0

    rate_capped = 0.0
    rate_raw = 0.0
    if s_half is not None:
        rate_raw = max(math.exp(s_half / 7.0) - 1.0, 0.0)
        rate_capped = min(rate_raw, 0.07)
    log_proj = max(-3.0, min(3.0,
                             math.log(max(_proj(rate_capped), 1.0)
                                      / max(need, 1))))
    log_proj_raw = max(-3.0, min(3.0,
                                 math.log(max(_proj(rate_raw), 1.0)
                                          / max(need, 1))))
    return {
        "s_half": s_half,
        "s3": s3,
        "log_base": math.log(base + 1.0),
        "spike": spike,
        "lds": lds,
        "fav": fav,
        "sess": sess,
        "log_age": log_age,
        "log_proj": log_proj,
        "log_proj_raw": log_proj_raw,
        "conc3": conc3,
        "n_hist": float(n),
        "log_visits": math.log(max(visits, 1)),
    }


def _one_hot(feat):
    """One-hot vector (as a list of bin indices) for a feature dict."""
    out = []
    offset = 0
    for name in FEATURE_ORDER:
        edges = BINS[name]
        idx = _bin(feat[name], edges)
        out.append(offset + idx)
        offset += len(edges) + 2  # +1 for the missing bin, +1 for overflow
    return out


def predict_proba(feat):
    """Breakout probability from the binned logistic model."""
    z = INTERCEPT
    for pos in _one_hot(feat):
        z += WEIGHTS[pos]
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def rank_snapshot(snapshot):
    """Return the ranked list of game ids for one snapshot dict."""
    games = snapshot.get("games") or []
    eligible = [g for g in games
                if isinstance(g, dict) and (g.get("visits") or 0) < 25000]
    # Week-level gate: only games with a full 14-day history count.
    ratios = []
    for g in eligible:
        if (g.get("days_since_release") or 0) >= 14:
            dv = g.get("daily_visits") or []
            if len(dv) >= 14:
                first = _mean(dv[:7])
                second = _mean(dv[-7:])
                if first > 0:
                    ratios.append(second / first)
    if len(ratios) >= GATE_MIN_GAMES:
        if _median(ratios) < GATE_MEDIAN_RATIO:
            return []
    scored = []
    for g in eligible:
        feat = features(g)
        if feat is None:
            continue
        p = predict_proba(feat)
        if p >= PROB_THRESHOLD:
            scored.append((-p, g.get("id"), p))
    scored.sort(key=lambda t: (t[0], t[1]))
    return [gid for _, gid, _ in scored[:MAX_PICKS]]


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    try:
        names = sorted(os.listdir(input_dir))
    except OSError as exc:
        sys.stderr.write("cannot list input dir %s: %s\n" % (input_dir, exc))
        return 1
    os.makedirs(output_dir, exist_ok=True)
    for name in names:
        if not name.endswith(".in"):
            continue
        case_id = name[:-3]
        in_path = os.path.join(input_dir, name)
        out_path = os.path.join(output_dir, case_id + ".out")
        try:
            with open(in_path, "r", encoding="utf-8") as fh:
                snapshot = json.load(fh)
        except (OSError, ValueError) as exc:
            sys.stderr.write("cannot read %s: %s\n" % (in_path, exc))
            continue
        ranked = rank_snapshot(snapshot)
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": ranked}, separators=(",", ":")))
            fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
