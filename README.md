# undervisited-radar

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/PapaBear-pixel/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/PapaBear-pixel/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A steady-growth breakout ranker for make.fun's "Undervisited Radar: Rank the
Next Roblox Breakout" bounty, $500 in USDC. It reads one snapshot of Roblox
game records and ranks the games under 25,000 total visits most likely to
pass 100,000 visits within the next 30 days.

## Results

- **Practice (dev) score: 100/100** — all 13 public examples pass with the
  kit's own checker: the brief example (score 1.000, bar 1.0) and all 12
  practice snapshots at the 0.4 bar (scores 0.43–1.00, including 1.000 on
  all three no-breakout weeks, where the answer is correctly an empty list).
- **Honest expectation, not the in-sample number:** leave-one-case-out
  validation (fit on 11 practice weeks, test on the held-out week) passes
  **11/12 at the 0.4 bar, mean score 0.646**. The one miss is p01, a quiet
  week with only 2 breakouts — the hardest kind of week, where a single
  missed pick costs the whole test. The in-sample 100/100 is fitted on all
  12 practice weeks, so the hidden weeks will score lower than that.

## How it works

`main.py` (Python 3.13, stdlib only, deterministic, no network, no clock,
no randomness) reads a snapshot from `MAKEFUN_INPUT_DIR` (default `/input`)
and writes `{"ranked": [...]}` to `MAKEFUN_OUTPUT_DIR` (default `/output`).

1. **Binned logistic model.** Each eligible game gets 11 features from its
   14-day visit curve and metadata: the log-linear growth slope of the
   3-day-smoothed curve, the fit quality (R²) of that curve, a spike ratio
   (max day vs median day), the recent level (mean of the last 3 days),
   favorites share, average session length, age, total visits, short-term
   momentum (last 3 days vs the 3 before), the share of days the curve rose,
   and the log of a capped exponential projection of the next 30 days. Each
   feature is binned into 5 quantile bins fitted on the practice snapshots,
   with one weight per bin; the weights reward steady 10–30%/day growth,
   smooth curves, high favorites share and long sessions, and penalise
   one-day spikes (a huge day that fades within days) and games older than
   90 days.
2. **Rank combination.** The model's ranking is combined 45/55 by rank with
   a gentle capped exponential projection (daily growth capped at 7%, base =
   median of the last 7 days), which rewards steady growers and starves
   spikes that the model alone would still rank highly.
3. **Output.** The top 10 games with model probability ≥ 0.15, likeliest
   first.
4. **Week gate.** When the whole platform looks too weak for anything to
   break out (median 7-day growth ratio across eligible games under 1.02),
   the answer is an empty list — the only passing answer on a no-breakout
   week. The gate classifies all 12 practice weeks correctly: the three
   no-breakout weeks sit at 0.94–1.01 and the quietest breakout week at
   1.03, so the 1.02 threshold sits in a real gap — but it is a thin one,
   and a hidden quiet week just under it would score 0 instead of ~0.3–0.6.
   That risk is accepted because the gate is worth 5 points on each of the
   two hidden no-breakout weeks.

## Running it

```sh
python3.13 main.py   # reads $MAKEFUN_INPUT_DIR, writes $MAKEFUN_OUTPUT_DIR
```

One case takes about 13 ms, far inside the 2-second cap. Two runs are
byte-identical.

## License

MIT — see `LICENSE`.
