# Undervisited Radar — Roblox Breakout Ranker

[![bounty](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/safwanyaagob200-wq/roblox-breakout-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/safwanyaagob200-wq/roblox-breakout-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the make.fun bounty
[Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).

## What it does

`main.py` (Python 3.13, standard library only) reads one snapshot of Roblox
game records from `/input/<id>.in` and writes a ranked shortlist of at most 10
game ids to `/output/<id>.out`: the games under 25,000 total visits it judges
most likely to pass 100,000 visits within the next 30 days, likeliest first.
An empty list is a valid answer and is what the program returns for a week it
judges to be a no-breakout week.

## How it ranks

Ranking quality is the whole game here, so each eligible game is scored by an
ensemble of two small models fitted on the competition's public practice
snapshots (a logistic model of breakout probability and a ridge model of the
30-day visit gain, combined geometrically). Both models read the same feature
vector, which combines the ingredients that separate real breakouts from
one-day wonders:

- **growth speed** — a robust (Theil–Sen) log-slope of the daily visits, over
  the full window and over the last 7 days;
- **acceleration** — how the recent slope compares with the early slope, and
  the last week's share of the fortnight;
- **growth persistence** — staying power proxied by the favorites-to-visits
  ratio and the average session length, including their interaction with the
  growth slope;
- **growth stability** — the fraction of up days and the coefficient of
  variation of the daily series;
- **spike penalty** — the share of the fortnight's visits concentrated in the
  single biggest day (one-day wonders rank down);
- **feasibility** — the remaining distance to 100,000 visits relative to the
  game's current daily pace;
- **week context** — the platform-wide drift of established games' visits,
  which separates viral, normal, quiet and dead weeks; in a dead week
  (established-game drift below a fitted threshold) the program answers with
  an empty list.

The shortlist length is chosen per snapshot by maximising the expected
contest score (discounted by rank, as the checker scores it) under the
model's own probabilities, so quiet weeks get short, careful lists and viral
weeks get full ones. The program is deterministic: two runs on the same
snapshot write identical bytes.

## Layout

- `main.py` — the whole entry: feature extraction, the two fitted models
  (weights inline), pick selection, and the harness file I/O.
- `LICENSE` — MIT.
