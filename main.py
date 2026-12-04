#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot of game records from /input/<id>.in and writes a ranked
shortlist of at most 10 game ids to /output/<id>.out: the games under 25,000
total visits most likely to pass 100,000 visits within the 30 days after the
snapshot, likeliest first. An empty list is a valid answer.

Scoring is an ensemble of two small models fitted on the competition's
public practice snapshots (weights inline below): a logistic model of
breakout probability and a ridge model of the 30-day visit gain, combined
geometrically. Both read one feature vector per game that mixes growth
speed, acceleration, persistence (favorites share, session length),
stability, a spike penalty, the remaining distance to 100,000 visits, and
the platform-wide drift of the week. List length is picked per snapshot by
maximising the expected contest score under the model's probabilities.

Standard library only. Deterministic: same snapshot in, same bytes out.
"""

import json
import math
import os
import sys

TARGET = 100000.0
ELIGIBLE_BELOW = 25000
MAX_PICKS = 10
# Rank discounts of the contest score: a correct pick at rank i (1-based)
# earns 1 / log2(i + 1).
W = [1.0 / math.log2(i + 2) for i in range(MAX_PICKS)]

# --- Fitted model parameters (fitted on the 12 public practice snapshots) ---
# Logistic model of P(breakout): z = ((x - MU) / SD) . W + B, p = sigmoid(z).
LOGREG_MU = [4.69608, 0.0080996, 0.000801185, -0.00160208, 1.0811, 0.205903, 0.0524672, 13.88, 3.65168, 8.06029, 3.37997, 0.389075, 0.455682, 0.0983802, 0.352264, 0.00538057, 0.852258, 0.632627, 4.68318, 0.168825, 8.65933, 0.0154419, 0.185287]
LOGREG_SD = [1.50406, 0.0929996, 0.139711, 0.117523, 1.93133, 0.183199, 0.029847, 7.67515, 1.48091, 1.31499, 1.57784, 0.441532, 0.193915, 0.229769, 0.341341, 0.0550838, 0.287697, 0.215339, 1.5134, 0.629467, 8.33774, 0.153151, 0.376598]
LOGREG_W = [0.707538, -0.166973, 0.280229, -0.21723, -0.320144, 0.677279, 0.93987, 0.824542, -0.541911, -0.0189862, -0.556523, -1.67073, -0.0973376, 1.07579, -0.365425, 0.0267585, 2.24628, 1.74809, 0.574545, 0.279585, -0.771515, -0.143823, 0.655954]
LOGREG_B = -6.32363855649053
# Ridge model of log1p(30-day gain): pred = ((x - MU) / SD) . W + TMEAN.
RIDGE_MU = [4.69608, 0.0080996, 0.000801185, -0.00160208, 1.0811, 0.205903, 0.0524672, 13.88, 3.65168, 8.06029, 3.37997, 0.389075, 0.455682, 0.0983802, 0.352264, 0.00538057, 0.852258, 0.632627, 4.68318, 0.168825, 8.65933, 0.0154419, 0.185287]
RIDGE_SD = [1.50406, 0.0929996, 0.139711, 0.117523, 1.93133, 0.183199, 0.029847, 7.67515, 1.48091, 1.31499, 1.57784, 0.441532, 0.193915, 0.229769, 0.341341, 0.0550838, 0.287697, 0.215339, 1.5134, 0.629467, 8.33774, 0.153151, 0.376598]
RIDGE_W = [0.113837, -0.10063, 0.15979, -0.246423, -0.219281, 0.223265, 0.118347, 0.0997625, -0.329239, 0.117684, -0.320565, -0.446924, 0.105445, 0.161935, -0.0268095, 0.134649, 0.456928, 0.354357, 0.885211, 0.145353, -0.0966977, -0.0132712, 0.112003]
RIDGE_TMEAN = 8.00946972607484
# Ensemble: p = p_logreg ** MIX * p_ridge ** (1 - MIX), where p_ridge is a
# logistic squash of the ridge model's projected total visits.
TEMP = 0.35
MIX = 0.3
# A week whose established games drift down past this is judged a week in
# which nothing breaks out; the answer is an empty list.
EMPTY_DRIFT = -0.08


def median(xs):
    s = sorted(xs)
    m = len(s)
    return s[m // 2] if m % 2 else 0.5 * (s[m // 2 - 1] + s[m // 2])


def ts_slope(ys):
    """Theil-Sen slope: the median pairwise slope, robust to one-day spikes."""
    slopes = []
    for a in range(len(ys)):
        for b in range(a + 1, len(ys)):
            slopes.append((ys[b] - ys[a]) / (b - a))
    return median(slopes) if slopes else 0.0


def game_features(g, drift_est, drift_all):
    """The 23-feature vector both models read. See README for the groups."""
    d = [float(v) for v in g["daily_visits"]]
    L = len(d)
    age = g.get("days_since_release", L)
    # Days before release are recorded as 0; drop that prefix so a young
    # game's trend is read from its real history only.
    start = max(0, L - age) if age < L else 0
    dd = d[start:] or d[:]
    n = len(dd)
    med = median(dd)
    mean = sum(dd) / n
    # Spike-cleaned level: no single day may exceed 3x the median (or 1.5x
    # the mean), so one freak day cannot fake a high level.
    cap = max(med * 3.0, mean * 1.5, 1.0)
    clean = [min(v, cap) for v in dd]
    last3 = sum(clean[-3:]) / min(3, n)
    last1 = clean[-1]
    s7b = sum(dd[-7:])
    s7a = sum(dd[-14:-7]) if n > 7 else sum(dd[:max(0, n - 7)])
    ly = [math.log1p(v) for v in dd]
    slope = ts_slope(ly)
    slope7 = ts_slope(ly[-7:]) if n >= 4 else slope
    slope1h = ts_slope(ly[: n // 2]) if n >= 6 else slope
    spike = max(dd) / max(1.0, sum(dd))
    favr = min(0.30, g.get("favorites", 0) / max(1.0, float(g["visits"])))
    sess = min(40.0, float(g.get("avg_session_min", 0.0)))
    var = sum((v - mean) ** 2 for v in dd) / n
    cv = math.sqrt(var) / max(1.0, mean)
    ups = sum(1 for i in range(1, n) if dd[i] > dd[i - 1]) / max(1, n - 1)
    need = max(1.0, TARGET - float(g["visits"]))
    feas = math.log(need / (30.0 * max(last3, 1.0)))
    lifepace = float(g["visits"]) / max(1, age)
    return [
        math.log1p(last3),                      # recent level
        slope,                                  # growth speed (robust)
        slope7,                                 # growth speed, last week
        slope7 - slope1h,                       # acceleration
        math.log((s7b + 7.0) / (s7a + 7.0)),    # week-over-week momentum
        spike,                                  # one-day concentration (penalty)
        favr,                                   # favorites share: staying power
        sess,                                   # session length: staying power
        math.log1p(age),
        math.log1p(float(g["visits"])),
        feas,                                   # distance to 100k vs pace
        cv,                                     # instability
        ups,                                    # share of up days: consistency
        drift_est,                              # week context (established games)
        drift_all,                              # week context (all games)
        slope * favr * 10.0,                    # quality growth
        n / 14.0,                               # history length
        s7b / (s7a + s7b + 1.0),                # recent share of the fortnight
        math.log1p(last1),
        math.log1p(last3) - math.log1p(lifepace),  # recent vs lifetime pace
        sess * favr * 10.0,                     # engaged-audience interaction
        slope * sess / 10.0,
        max(0.0, slope) * math.log1p(last3),    # growth at scale
    ]


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def breakout_probability(x, visits):
    """Ensemble probability that one game passes 100,000 visits in 30 days."""
    z = LOGREG_B
    for xi, mu, sd, w in zip(x, LOGREG_MU, LOGREG_SD, LOGREG_W):
        z += (xi - mu) / sd * w
    p_logreg = sigmoid(z)
    t = RIDGE_TMEAN
    for xi, mu, sd, w in zip(x, RIDGE_MU, RIDGE_SD, RIDGE_W):
        t += (xi - mu) / sd * w
    gain = math.expm1(t)
    projected_total = max(visits + gain, 1.0)
    p_ridge = sigmoid((math.log(projected_total) - math.log(TARGET)) / TEMP)
    return (p_logreg ** MIX) * (p_ridge ** (1.0 - MIX))


def platform_drift(games, established_only):
    """Growth of the platform itself: last 3 days vs first 3 days of daily
    visits, summed over the chosen population. Viral weeks lift even the
    established games; dead weeks drag them down."""
    pop = [g for g in games
           if not established_only or (g["visits"] >= ELIGIBLE_BELOW
                                       and len(g["daily_visits"]) >= 14)]
    if not pop:
        return 0.0
    first = sum(sum(g["daily_visits"][:3]) for g in pop)
    last = sum(sum(g["daily_visits"][-3:]) for g in pop)
    return last / max(1.0, float(first)) - 1.0


def choose_picks(scored):
    """scored: [(probability, id)] sorted best first. Returns the prefix
    length (0..10) that maximises the expected contest score: the expected
    discounted gain of the prefix, over the discount mass of the longer of
    the list itself and the expected number of breakouts."""
    expected_total = sum(p for p, _ in scored)
    denom_n = int(max(1, min(round(expected_total), MAX_PICKS)))
    best_k, best_v = 0, -1.0
    # A snapshot may hold fewer eligible games than the pick cap (the
    # sponsor's two-game example holds one); never reach past the list.
    for k in range(0, min(MAX_PICKS, len(scored)) + 1):
        if k == 0:
            v = 0.0
        else:
            gain = sum(scored[j][0] * W[j] for j in range(k))
            v = gain / sum(W[:max(k, denom_n)])
        if v > best_v:
            best_v, best_k = v, k
    return [gid for _, gid in scored[:best_k]]


def rank_snapshot(snapshot):
    games = snapshot["games"]
    drift_est = platform_drift(games, True)
    if drift_est < EMPTY_DRIFT:
        return []  # a dead week: nothing breaks out, and any pick scores 0
    drift_all = platform_drift(games, False)
    scored = []
    for g in games:
        if g["visits"] >= ELIGIBLE_BELOW:
            continue
        x = game_features(g, drift_est, drift_all)
        scored.append((breakout_probability(x, float(g["visits"])), str(g["id"])))
    # Best first; the id tie-break keeps ties deterministic.
    scored.sort(key=lambda r: (-r[0], r[1]))
    return choose_picks(scored)


def find_case():
    """Locate the one input file for this run: /input/<id>.in (the harness
    mounts exactly one case there). Falls back to a local input/ directory,
    an environment override, or standard input for off-harness runs."""
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    try:
        names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    except OSError:
        names = []
    if names:
        path = os.path.join(in_dir, names[0])
        with open(path, "r", encoding="utf-8") as f:
            return names[0][:-3], f.read()
    if os.path.isdir("input"):
        names = sorted(n for n in os.listdir("input") if n.endswith(".in"))
        if names:
            with open(os.path.join("input", names[0]), "r", encoding="utf-8") as f:
                return names[0][:-3], f.read()
    return "case", sys.stdin.read()


def write_answer(case_id, picks):
    text = json.dumps({"ranked": picks}) + "\n"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, case_id + ".out"), "w", encoding="utf-8") as f:
            f.write(text)
        return
    except OSError:
        pass
    try:
        os.makedirs("output", exist_ok=True)
        with open(os.path.join("output", case_id + ".out"), "w", encoding="utf-8") as f:
            f.write(text)
        return
    except OSError:
        pass
    sys.stdout.write(text)


def main():
    case_id, text = find_case()
    snapshot = json.loads(text)
    write_answer(case_id, rank_snapshot(snapshot))


if __name__ == "__main__":
    main()
