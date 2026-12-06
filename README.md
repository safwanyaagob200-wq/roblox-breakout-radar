# Undervisited Radar — Roblox Breakout Ranker

`main.py` reads one snapshot of Roblox game records and writes a ranked
list of the eligible games (under 25,000 visits) most likely to pass
100,000 visits within the 30 days after the snapshot. It implements the
make.fun *program/v1* file contract: it reads `<id>.in` from the input
directory (`MAKEFUN_INPUT_DIR`, else `/input`, else `./input`) and writes
`{"ranked": [...]}` to the matching `<id>.out` in the output directory.
Pure Python 3.13 standard library, fully deterministic, ~0.2 s per
snapshot — well inside the 2-second cap.

**Revision v2.1.** The feature code was hardened against malformed or
partial snapshots: a snapshot with no games, a game with an empty or
missing `daily_visits` history, and records missing optional fields
(`favorites`, `avg_session_min`, `days_since_release`) no longer raise —
they fall back to neutral defaults, and a snapshot with no eligible
games yields the empty list. Model parameters and ranking behaviour on
well-formed snapshots are unchanged.

**Revision v3.** The per-game model is now the plain average of two
gradient-boosted ensembles (200 and 300 depth-3 trees) trained at a
higher learning rate (0.10 instead of 0.06), a configuration chosen by
leave-one-snapshot-out cross-validation rather than in-sample fit —
see Validation. The input path was hardened further: game records
that are not objects or carry no `id` are dropped before the feature
pass, and an unreadable or malformed input file now produces an
empty ranking for that file instead of aborting the batch. The
week-kind model, calibration and list-choice stages are unchanged.

## How it works

**Per-game model.** Each game is described by 39 features: its current
visit level versus the visits still needed to reach 100k, recent daily
rates over several windows (3/5/7/14 days) expressed as a ratio to the
daily rate a breakout requires, log-scale growth slopes and acceleration,
spike/fade shape statistics, staying-power signals (favorites share,
average session length, and their interaction), age, and
snapshot-relative percentile ranks of the key quantities. Two "physics"
features project the game's final visits under a flat and a
growth-compounded continuation of its last week. Two gradient-boosted
tree ensembles (200 and 300 depth-3 trees, histogram splits, learning
rate 0.10) fitted on the twelve public practice snapshots — using
every game, eligible or not, labelled by whether it actually reached
100k — turn those features into breakout probabilities; the shipped
probability is the plain average of the two ensembles, which proved
more stable under cross-validation than either one alone or than the
single 300-tree ensemble at learning rate 0.06 shipped in v2.
Gradient boosting replaced a logistic/ridge ensemble after a large,
consistent leave-one-snapshot-out gain.

**Week-kind model.** The simulation's weeks come in kinds (dead, quiet,
normal, viral) that show up in platform-wide drift. Five snapshot-level
statistics (established-game drift, median per-game growth, fraction of
games rising, overall drift, share of eligible games with positive
slope) feed a nearest-centroid kind classifier and a ridge count
regression. Their blend estimates how many breakouts the week holds,
λ̂. In a dead week λ̂ collapses toward zero; in a viral week it rises
toward the teens.

**Calibration.** Raw model probabilities are shifted on the logit scale
(a single bisection-searched constant) so that they sum to λ̂. This makes
the probability that *nothing* breaks out — the quantity that decides
the dead weeks — come out right, and sizes every other week's list
correctly.

**List choice.** The scoring rule rewards a correct pick by its rank and
divides by a term that grows with both the list length and the true
number of breakouts, and each hidden test passes at a bar (0.2/0.4/0.6,
or 1.0-by-empty-list for dead weeks). The program therefore chooses the
list length k = 0..10 (prefixes of the probability ranking) that
maximises the exact expected pass rate over those bars, computed by
enumerating every subset of the candidate picks against a
Poisson-binomial distribution of the remaining breakouts. In a dead week
the empty list wins this comparison on its own; no hard-coded rule is
needed.

## Validation

Leave-one-snapshot-out over the 12 practice snapshots (the full
pipeline refit each fold, week-kind model included): the v3 two-model
average scores a mean of **0.729**, all 12 cases at or above the 0.4
bar, worst case 0.44 — up from **0.688** for the v2.1 configuration
(300 trees, learning rate 0.06) under the same protocol. The search
that selected v3 also tried, and rejected on the same LOSO numbers:
deeper or shallower trees, stronger shrinkage, fewer trees, synthetic
-week augmentation (resampled weeks with jittered features and
model-drawn outcomes — it regressed monotonically with dose), and
subsampled seed ensembles over feature/row subsets (also a
regression; only the full-strength two-size average helped). Fitted
on all twelve snapshots, the shipped program scores **100/100** on
the dev set (the sponsor example plus all twelve practice cases),
in-sample mean 0.992 with every week at 0.908 or better, and
grade-local passes **13/13** cases, deterministic across repeated
runs.

## Layout

Everything lives in `main.py`: the fitted trees, bin edges and count
model are embedded as data in the `ART` literal; there is no runtime
training and no file access beyond the snapshot input and the answer
output.
