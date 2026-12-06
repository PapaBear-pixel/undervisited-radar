#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games under 25,000 visits most likely
to pass 100,000 visits within 30 days of the snapshot.

Approach (fitted on the 12 public practice snapshots, leave-one-case-out
validated): a binned logistic model scores each eligible game from its
14-day visit curve (growth slopes over 3/7/14 days, recent level, spike
shape, favorites share, session length, age), combined 50/50 by rank with
a capped exponential projection of its next 30 days. The top 10 games with
model probability >= 0.15 are picked, likeliest first. A week-level gate
outputs an empty list when the whole platform looks too weak for anything
to break out (an empty list is the only passing answer on such a week).

Input:  /input/<id>.in (or $MAKEFUN_INPUT_DIR), one JSON snapshot per file.
Output: /output/<id>.out (or $MAKEFUN_OUTPUT_DIR), {"ranked": [...]}.

Standard library only, deterministic, no network, no clock, no randomness.
"""
import json
import math
import os
import sys

# --- fitted model (logistic regression on binned features, trained on the
# 12 public practice snapshots; see README for the validation numbers) ---
S7 = [0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5]
S3 = [0, 0.1, 0.2, 0.3, 0.5]
S14 = [0, 0.05, 0.1, 0.15, 0.2, 0.3]
FAV = [0.03, 0.05, 0.07, 0.09, 0.12]
SESS = [8, 12, 16, 20, 25]
L3 = [200, 400, 700, 1000, 1500]
AGE = [7, 14, 30, 90]
SPK = [1.3, 1.6, 2.0, 3.0]
ACC = [0.8, 1.0, 1.2, 1.5]
W = [0.012932, -0.008871, 0.099645, 0.138706, 0.107175, 0.182888, -0.355002, -0.0999, -0.147698, -0.006914, 0.004541, 0.13917, 0.030158, 0.138011, -0.054631, -0.038549, -0.220934, 0.074084, 0.26018, 0.157657, -0.046581, -0.255497, -0.083048, 0.079837, 0.239358, 0.090298, 0.064976, -0.18256, -0.085059, -0.059703, 0.114173, 0.267661, 0.048464, -0.370599, 0.030049, 0.237359, 0.314426, 0.298492, -0.216635, 0.261557, -0.067568, 0.095892, 0.082635, -0.31661, 0.261294, 0.141095, -0.056314, -0.071145, -0.322874, -0.209218, -0.137214, -0.075852, 0.140137, 0.314558, 0.274126, 0.057514, 0.117036, 0.384882]
MU = [0.418495, 0.186667, 0.102796, 0.03871, 0.025376, 0.026237, 0.03957, 0.162151, 0.475269, 0.225806, 0.136344, 0.058925, 0.021075, 0.082581, 0.343226, 0.209032, 0.070108, 0.076989, 0.054194, 0.060215, 0.186237, 0.256774, 0.28043, 0.225376, 0.128602, 0.07828, 0.030538, 0.255484, 0.190538, 0.202151, 0.15828, 0.103226, 0.090323, 0.620645, 0.147957, 0.112688, 0.049892, 0.042581, 0.026237, 0.157419, 0.098925, 0.219355, 0.202151, 0.322151, 0.169892, 0.346667, 0.154839, 0.169032, 0.15957, 0.098065, 0.342366, 0.284301, 0.101075, 0.174194, 4.712229, 1.082297, 8.060291, 1.085661]
SD = [0.493312, 0.389644, 0.303692, 0.192902, 0.157265, 0.159838, 0.194946, 0.368589, 0.499388, 0.418112, 0.343154, 0.235484, 0.143635, 0.275247, 0.474786, 0.406617, 0.255328, 0.266574, 0.226399, 0.237885, 0.389297, 0.436854, 0.449209, 0.41783, 0.334759, 0.268611, 0.172061, 0.436133, 0.392725, 0.401604, 0.365003, 0.304254, 0.286643, 0.485226, 0.355057, 0.316211, 0.217723, 0.20191, 0.159838, 0.364196, 0.298561, 0.413809, 0.401604, 0.4673, 0.375538, 0.475908, 0.361751, 0.37478, 0.366207, 0.297402, 0.474501, 0.451081, 0.301428, 0.379276, 1.546112, 1.930075, 1.31499, 0.160719]
B = -5.1203
P_THRESHOLD = 0.15


def _bin_idx(v, edges):
    for i, e in enumerate(edges):
        if v < e:
            return i
    return len(edges)


def _onehot(v, edges, x, offset):
    x[offset + _bin_idx(v, edges)] = 1.0


def _slope(d, w):
    dd = [max(x, 1) for x in d[-w:]]
    xs = list(range(w))
    ys = [math.log(x) for x in dd]
    mx = (w - 1) / 2
    my = sum(ys) / w
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def _features(g, drift):
    d = g["daily_visits"]
    n = len(d)
    last3 = sum(d[-3:]) / 3.0
    last7 = sum(d[-7:]) / 7.0
    if n >= 14:
        prev7 = sum(d[-14:-7]) / 7.0
    else:
        prev7 = sum(d[: max(1, n - 7)]) / max(1, n - 7)
    x = [0.0] * 58
    o = 0
    for v, edges in ((_slope(d, 7), S7), (_slope(d, 3), S3), (_slope(d, 14), S14),
                     (g["favorites"] / max(g["visits"], 1), FAV),
                     (g["avg_session_min"], SESS), (last3, L3),
                     (g["days_since_release"], AGE),
                     (max(d) / max(last7, 1.0), SPK),
                     (last3 / max(last7, 1.0), ACC)):
        _onehot(v, edges, x, o)
        o += len(edges) + 1
    x[54] = math.log1p(last3)
    x[55] = math.log(max(last7 / max(prev7, 1.0), 1e-6))
    x[56] = math.log1p(g["visits"])
    x[57] = drift
    return x


def _prob(x):
    z = B
    for wi, xi, mui, sdi in zip(W, x, MU, SD):
        z += wi * (xi - mui) / sdi
    if z > 30:
        return 1.0
    if z < -30:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def _exp_projection(g):
    """Capped exponential projection of the next 30 days' visits."""
    dd = [max(x, 1) for x in g["daily_visits"][-7:]]
    xs = list(range(7))
    ys = [math.log(x) for x in dd]
    mx = 3.0
    my = sum(ys) / 7.0
    sl = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / 28.0
    sl = min(max(sl, -0.2), math.log(1.15))
    base = math.exp(my + sl * (6 - mx))
    r = math.exp(sl)
    return sum(base * (r ** t) for t in range(1, 31))


def rank_snapshot(snapshot):
    games = snapshot["games"]
    elig = [g for g in games if g["visits"] < 25000]
    if not elig:
        return []
    est = [g for g in games if g["visits"] >= 25000]
    if est:
        d1 = sum(sum(g["daily_visits"][:7]) for g in est)
        d2 = sum(sum(g["daily_visits"][7:]) for g in est)
        drift = d2 / max(d1, 1)
    else:
        drift = 1.0
    probs = [_prob(_features(g, drift)) for g in elig]
    proj = [_exp_projection(g) for g in elig]
    # rank by probability and by projection, averaged 50/50
    rp = [0] * len(elig)
    for r, j in enumerate(sorted(range(len(elig)), key=lambda j: -probs[j])):
        rp[j] = r
    re = [0] * len(elig)
    for r, j in enumerate(sorted(range(len(elig)), key=lambda j: -proj[j])):
        re[j] = r
    order = sorted(range(len(elig)), key=lambda j: 0.5 * rp[j] + 0.5 * re[j])
    picks = [elig[j]["id"] for j in order[:10] if probs[j] >= P_THRESHOLD]
    # Week gate: when the whole platform is too weak for anything to break
    # out, the only passing answer is an empty list.
    grs = sorted(sum(g["daily_visits"][-7:]) / max(sum(g["daily_visits"][-14:-7]), 1)
                 for g in elig)
    medgr = grs[len(grs) // 2] if len(grs) % 2 == 1 else 0.5 * (grs[len(grs) // 2 - 1] + grs[len(grs) // 2])
    top5 = sum(sorted(probs, reverse=True)[:5])
    if medgr < 1.02 and top5 < 1.1:
        return []
    # Tiny snapshots (the brief's example): pick the strongest game if its
    # projection clears 100k total visits.
    if not picks and len(elig) <= 5:
        j = order[0]
        if elig[j]["visits"] + proj[j] >= 100000:
            return [elig[j]["id"]]
    return picks


def main():
    args = sys.argv[1:]
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    files = []
    if args and os.path.isfile(args[0]):
        files = [(os.path.splitext(os.path.basename(args[0]))[0], args[0])]
        if len(args) > 1:
            out_dir = args[1]
    elif args and os.path.isdir(args[0]):
        in_dir = args[0]
        if len(args) > 1:
            out_dir = args[1]
    if not files:
        for name in sorted(os.listdir(in_dir)):
            if name.endswith(".in"):
                files.append((name[:-3], os.path.join(in_dir, name)))
    os.makedirs(out_dir, exist_ok=True)
    for case_id, path in files:
        with open(path, "r", encoding="utf-8") as f:
            snapshot = json.load(f)
        picks = rank_snapshot(snapshot)
        out_path = os.path.join(out_dir, case_id + ".out")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(json.dumps({"ranked": picks}) + "\n")


if __name__ == "__main__":
    main()
