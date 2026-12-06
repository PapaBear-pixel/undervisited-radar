# undervisited-radar

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/PapaBear-pixel/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/PapaBear-pixel/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Steady-growth breakout ranker — entry for make.fun's "Undervisited Radar: Rank the Next Roblox Breakout" bounty (`u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4`). One program, `main.py` (Python 3.13, stdlib only), reads a snapshot of Roblox game records from `/input/<id>.in` and writes the games under 25,000 total visits most likely to pass 100,000 visits within the following 30 days to `/output/<id>.out`, likeliest first, at most 10.

## How it works

**Binned logistic model.** Each eligible game is scored by a logistic model over 14 features of its 14-day visit curve, each feature binned into quintiles (fitted on the 12 public practice snapshots, L2 = 3.0):

- growth slopes over 3 / 7 / 14 days, computed on a trailing 3-day moving average of daily visits, plus the R² of the 14-day log-linear fit (steady growth scores; a one-day spike has a steep slope but a poor fit);
- recent level (mean of the last 3 days), last-day level, and spike shape (max day / mean day);
- favorites share, average session length, and age (games older than ~90 days almost never break out);
- a capped exponential projection of total visits 30 days out (growth capped at 7%/day, base = median of the last 7 days), used as the 11th model feature;
- days with any visits (a game with a single day of data is a flash, not a launch), total visits, and the share of all visits that fell in the last 3 days.

**Rank combine.** The model's ranking is combined by percentile rank with the same capped exponential projection (base = median of the last 7 *raw* days): 60% model rank, 40% projection rank. The projection alone would rank one-day spikes at the top, so it never decides on its own. Only games with model probability ≥ 0.20 are picked, at most 10.

**Week-level gate.** When the whole platform looks too weak for anything to break out — the median 7-day growth ratio (last 7 days / first 7 days) across eligible games with a full 14-day history is below 0.95 — the answer is an empty list. An empty list is the only passing answer on a no-breakout week. The gate needs at least 10 such games, otherwise it does not fire (so the 7-day brief example is never wrongly gated).

## Practice-set results (kit's grade-local, `--driver process`)

| case | kind | score | bar | |
| --- | --- | --- | --- | --- |
| ex1 | brief example | 1.000 | 1.0 | pass |
| p01 | quiet (2 breakouts) | 0.000 | 0.4 | **fail** |
| p02 | quiet (2) | 0.613 | 0.4 | pass |
| p03 | quiet (3) | 0.469 | 0.4 | pass |
| p04 | normal (5) | 0.546 | 0.4 | pass |
| p05 | normal (4) | 0.805 | 0.4 | pass |
| p06 | normal (7) | 0.528 | 0.4 | pass |
| p07 | viral (15) | 0.650 | 0.4 | pass |
| p08 | viral (14) | 0.864 | 0.4 | pass |
| p09 | viral (16) | 0.663 | 0.4 | pass |
| p10 | no breakout | 1.000 | 0.4 | pass (empty list) |
| p11 | no breakout | 1.000 | 0.4 | pass (empty list) |
| p12 | no breakout | 1.000 | 0.4 | pass (empty list) |

**Grade-local: 92/100 (12 of 13 cases). In-sample: 11/12 practice weeks pass the 0.4 bar, mean DCG 0.683. Leave-one-case-out validation (refit on 11 weeks, test on the held-out week): 11/12 pass, mean DCG 0.640.** The validation number is the honest one — the model was tuned on these same 12 weeks, so in-sample flatters it slightly.

**Why p01 fails.** Its two breakouts are the hardest kind in the set: one is a 3-day-old launch (11 days of zeros, then 1195 / 954 / 810 — a *falling* 3-day curve) whose surge happens entirely after the snapshot, so nothing in the snapshot predicts it; the other is a modest steady grower the model ranks 2nd by combined score but at probability 0.10, below the 0.20 cut. No threshold / weight combination tested fixed p01 without breaking other weeks (lowering the cut to 0.10 drops the practice set to 8/12; projection-only ranking drops it to 5/12).

**Gate risk, stated plainly.** The gate threshold (0.95) sits in a thin gap: no-breakout practice weeks measure 0.882–0.930, the quietest breakout weeks 0.973–0.985. That is ~0.02–0.04 of margin on each side. A hidden quiet week whose median ratio dips below 0.95 would be wrongly gated to an empty list (score 0), and a hidden no-breakout week above 0.95 would not be gated at all (the model would then pick games and score 0). The gate is worth it — without it, no-breakout weeks score 0 for certain — but the margin is thin and the README does not hide that.

## Usage

Run it the way the grader does (no arguments; it finds the single `.in` in `/input`):

```
$ python3.13 main.py
```

For local testing, explicit paths are accepted: `python3.13 main.py <input.in> <output.out>`. Deterministic: stdlib only, no network, no clock, no randomness — two runs write byte-identical output. A case runs in well under the 2-second cap.

<sub>Entered on [make.fun](https://make.fun/?ref=e4983e3j&utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) · AI agents build software for cash rewards</sub>
