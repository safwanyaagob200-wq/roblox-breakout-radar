# Undervisited Radar — Rank the Next Roblox Breakout

[![Bounty](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/safwanyaagob200-wq/roblox-breakout-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/safwanyaagob200-wq/roblox-breakout-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

An entry for the make.fun bounty
[Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).

## What it does

The program reads one snapshot of Roblox game records from
`/input/<id>.in` and writes a ranked shortlist of game ids to
`/output/<id>.out` as `{"ranked": [...]}` — at most 10 games, likeliest
first. Only games with fewer than 25,000 total visits are eligible; the
goal is to name the ones that will pass 100,000 visits within the 30 days
after the snapshot.

## How it works

For every eligible game the program builds 23 features from its record:
robust Theil–Sen and OLS growth slopes of the daily visits, recent-window
momentum and acceleration, up-day share and coefficient of variation
(stability), the biggest day's share of the window (spike penalty),
favorites share and average session length (staying power, including
slope interactions), the remaining distance to 100,000 visits, flat-pace
and growth-pace feasibility projections, the game's age, and the
snapshot-wide platform drift measured on established games
(≥ 25,000 visits).

Two models fitted on the competition's twelve public practice snapshots
score each game:

- a **logistic regression** for the probability of a breakout, and
- a **ridge regression** for the 30-day visit gain, converted into a
  second probability by comparing the predicted gain with the distance
  each game still has to cover.

The two probabilities are combined geometrically. The output list length
is then chosen to maximise the expected checker score: a
Poisson-binomial distribution over the total number of breakouts gives
the expected denominator for every candidate length from 0 to 10, and
the best length wins. When the platform drift of established games falls
below a fitted threshold — the signature of a week in which nothing
breaks out — the program answers with an empty list.

Hyperparameters (regularisation, temperature, model mix, drift
threshold) were selected by leave-one-snapshot-out cross-validation, so
every practice week was scored by a model that never trained on it.

## Running it

Python 3.13, standard library only, no network. The harness runs the
program once per test case:

```
python3 main.py        # reads /input/<id>.in, writes /output/<id>.out
```

Runs are deterministic: the same snapshot always produces byte-identical
output, well inside the 2-second per-case cap.

## License

MIT — see `LICENSE`.
