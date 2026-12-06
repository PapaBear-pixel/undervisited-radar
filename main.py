"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot from MAKEFUN_INPUT_DIR (default /input) and writes
{"ranked": [...]} to MAKEFUN_OUTPUT_DIR (default /output), one .out file
per .in file. Stdlib only, deterministic, no network, no clock, no randomness.

Model: a binned logistic model over each eligible game's 14-day visit curve
(slopes, curve smoothness, spike shape, recent level, favorites share,
session length, age, total visits, short-term momentum, consistency, and a
capped exponential projection of the next 30 days), fitted on the 12 public
practice snapshots. Its ranking is combined 45/55 by rank with a gentle
capped exponential projection (daily growth capped at 7%, base = median of
the last 7 days), which rewards steady growers and starves one-day spikes.
The top 10 games with model probability >= 0.15 are listed, likeliest first.

Week gate: when the whole platform looks too weak for anything to break out
(median 7-day growth ratio across eligible games under 1.02), the answer is
an empty list -- the only passing answer on a no-breakout week.
"""

import json
import math
import os
import statistics

# --- fitted model (binned logistic, fitted on the 12 public practice
# snapshots; each feature is binned into 5 quantile bins, one weight per bin)
FEATURES = (
    "slope", "r2", "spike", "level", "fav", "sess", "age", "vlog",
    "s3", "cons", "logproj",
)
EDGES = (
    (-0.017435029854463917, 0.010259405124176908, 0.08511214729250313, 0.25439229483334563),
    (0.20091491910646575, 0.469686468637286, 0.6565025234701605, 0.8690738300901331),
    (0.3109389346160482, 0.4353180712578455, 0.707907596143066, 2.9913749681850352),
    (3.367295829986474, 4.386184644822546, 5.216745712854225, 6.132674715659506),
    (0.026308615049073066, 0.03962672437111171, 0.05577200577200577, 0.0752028064021048),
    (6.8, 10.9, 14.9, 19.8),
    (2.3978952727983707, 3.2188758248682006, 3.8918202981106265, 5.198497031265826),
    (6.922643891475888, 7.83399634170946, 8.533853632309345, 9.290075339995036),
    (-0.19253395406908946, -0.03077165866675366, 0.12422899996220894, 0.5011403180315269),
    (0.3076923076923077, 0.38461538461538464, 0.5, 0.6153846153846154),
    (8.300911001143925, 9.391883848366296, 10.464511871834864, 12.933555498318718),
)
WEIGHTS = (
    (-0.5517295165300421, -0.2774525874867337, -0.4130292173024617, 0.18507983116423857, -0.2637972095156993),
    (-0.06438033946950468, -0.590467151950655, -0.42512806229229144, -0.4154809359618109, 0.17452779000356397),
    (-0.24750226202959666, -0.4150573765275147, -0.44125257548708074, 0.1242835833528301, -0.34140006897933584),
    (-0.45730184294543225, -0.593434021012227, -0.635629219992212, -0.09824813380126819, 0.4636845180804419),
    (-0.6162679547416171, -0.4286869593500653, -0.48259371669273016, 0.0005581417737219, 0.20606178933999186),
    (-0.6000543480200152, -0.3731638808392906, -0.3360547909996942, -0.1271530770405193, 0.11549739722882185),
    (-0.161507011786097, -0.2450666773382493, 0.10723791476012902, -0.5398336101216941, -0.48175931518478615),
    (-0.5217674021361919, -0.17981004853578816, -0.2727049644551726, -0.017997664847140226, -0.32864861969640474),
    (-0.6443620204877056, -0.4158601145031573, -0.21901390069545015, -0.2790169715843568, 0.23732430759997145),
    (-0.18181578719701455, -0.4677646086419723, -0.8296815805841513, -0.26743723631009486, 0.42577051306253527),
    (-0.4884471065122116, -0.36418270523757745, -0.6106543535442543, -0.042243277264554124, 0.18459874288789907),
)
BIAS = -1.4717587464291175

PROB_FLOOR = 0.15
GATE_MEDIAN = 1.02
MODEL_RANK_WEIGHT = 0.45


def smooth(d, w=3):
    out = []
    for i in range(len(d)):
        lo = i - w + 1
        if lo < 0:
            lo = 0
        out.append(sum(d[lo:i + 1]) / (i + 1 - lo))
    return out


def loglin(d):
    """Log-linear slope per day and R^2 of log1p(d) against the day index."""
    n = len(d)
    xs = list(range(n))
    ys = [math.log(v + 1.0) for v in d]
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs) or 1.0
    b = num / den
    a = my - b * mx
    ss_tot = sum((y - my) ** 2 for y in ys) or 1.0
    ss_res = sum((y - (a + b * x)) ** 2 for x, y in zip(xs, ys))
    return b, max(0.0, 1.0 - ss_res / ss_tot)


def project_total(g, rcap, base_mode):
    """Capped exponential projection of total visits after 30 more days."""
    d = list(g["daily_visits"])
    sm = smooth(d)
    r, _ = loglin(sm)
    r = max(-0.05, min(rcap, r))
    if base_mode == "med7":
        base = statistics.median(d[-7:])
    else:
        base = sum(sm[-3:]) / min(3, len(sm))
    if r > 0.001:
        p30 = base * (((1.0 + r) ** 30 - 1.0) / r)
    else:
        p30 = base * 30.0
    return g["visits"] + min(p30, 3000000.0)


def game_features(g):
    d = list(g["daily_visits"])
    n = len(d)
    sm = smooth(d)
    slope, r2 = loglin(sm)
    slope = max(-0.2, min(0.5, slope))
    last3 = sum(d[-3:]) / min(3, n)
    if n >= 6:
        prev3 = sum(d[-6:-3]) / 3.0
    elif n > 3:
        prev3 = sum(d[:-3]) / max(1, n - 3)
    else:
        prev3 = 0.0
    s3 = math.log((last3 + 1.0) / (prev3 + 1.0))
    spike = math.log((max(d) + 1.0) / (statistics.median(d) + 1.0))
    ups = 0
    tot = 0
    for i in range(1, n):
        if d[i - 1] > 0:
            tot += 1
            if d[i] > d[i - 1]:
                ups += 1
    cons = ups / tot if tot else 0.0
    level = math.log1p(last3)
    fav = g["favorites"] / max(g["visits"], 1)
    sess = g["avg_session_min"]
    age = math.log1p(g["days_since_release"])
    vlog = math.log1p(g["visits"])
    logproj = math.log1p(project_total(g, 0.25, "last3sm"))
    return [slope, r2, spike, level, fav, sess, age, vlog, s3, cons, logproj]


def model_probability(g):
    feats = game_features(g)
    z = BIAS
    for value, edges, weights in zip(feats, EDGES, WEIGHTS):
        b = 0
        for e in edges:
            if value >= e:
                b += 1
        z += weights[b]
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


def rank_snapshot(snap):
    games = [g for g in snap["games"] if g["visits"] < 25000]
    if not games:
        return []
    # Week gate: only games with a full 14-day history count toward it;
    # with too few such games (e.g. the 7-day brief example) it does not fire.
    ratios = []
    for g in games:
        d = g["daily_visits"]
        if len(d) >= 14:
            ratios.append((sum(d[7:]) + 1.0) / (sum(d[:7]) + 1.0))
    if len(ratios) >= 10 and statistics.median(ratios) < GATE_MEDIAN:
        return []
    scored = []
    for idx, g in enumerate(games):
        p = model_probability(g)
        proj = project_total(g, 0.07, "med7")
        scored.append((idx, p, proj))
    by_model = sorted(scored, key=lambda t: -t[1])
    by_proj = sorted(scored, key=lambda t: -t[2])
    rank_model = {t[0]: i + 1 for i, t in enumerate(by_model)}
    rank_proj = {t[0]: i + 1 for i, t in enumerate(by_proj)}
    combined = sorted(
        scored,
        key=lambda t: (
            MODEL_RANK_WEIGHT * rank_model[t[0]]
            + (1.0 - MODEL_RANK_WEIGHT) * rank_proj[t[0]],
            -t[1],
        ),
    )
    return [games[t[0]]["id"] for t in combined[:10] if t[1] >= PROB_FLOOR]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
            snap = json.load(f)
        ranked = rank_snapshot(snap)
        out_name = name[:-3] + ".out"
        with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as f:
            json.dump({"ranked": ranked}, f)
            f.write("\n")


if __name__ == "__main__":
    main()
