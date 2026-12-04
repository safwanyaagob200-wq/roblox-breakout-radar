#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot of game records from /input/<id>.in and writes a
ranked shortlist of game ids to /output/<id>.out as {"ranked": [...]}.
Only games under 25,000 total visits are eligible; the list names the
games most likely to pass 100,000 visits within 30 days of the snapshot,
likeliest first, at most 10 of them.

Method: 30 features per eligible game feed two models fitted on the
competition's twelve public practice snapshots -- a logistic regression
for breakout probability and a ridge regression for the 30-day visit
gain. Their probabilities are combined geometrically, and the list
length maximises the expected checker score under a Poisson-binomial
model of the total breakout count. A snapshot whose established games
drift down past a fitted threshold is a dead week: the answer is empty.

Python 3.13, standard library only, deterministic.
"""

import json
import math
import os

# --------------------------------------------------------------------------
# Fitted parameters (logistic + ridge over standardised features).
# Fit on the 12 public practice snapshots; hyperparameters chosen by
# leave-one-snapshot-out cross-validation (LOSO mean 0.667, 11/12 pass).
# --------------------------------------------------------------------------

MU = [
    3.5005397248293693, 0.03698600886047198, 0.12352616154429859, 0.17914760628792847,
    0.8400307491485582, 4.712228743890272, 0.5018527708850312, 0.7400379318677398,
    0.20590270507484632, 0.14268488142006847, 0.1477419354838709, 0.052467210006016916,
    13.898709677419369, 0.002032421970171027, 0.5026597360475298, 4.971365836495155,
    -3.4513794555428023, -2.9701966504347954, 1.551636308641951, 0.601462396010138,
    -0.0010822143158891184, 0.0003855578243169323, 0.055621444743630406, 0.007058888431833157,
    0.08678214957649823, -3.333877277086776, 0.3435490081916043, 0.8522580645161282,
    0.5000000000000001, 0.5000000000000006,
]

SD = [
    0.5710929919093934, 0.11970697110219693, 0.20431918363770768, 0.4147385926011858,
    1.4607908173149347, 1.5461124279882394, 0.12218089033565574, 0.7916489275275261,
    0.18319944135857952, 0.17875909370336152, 0.28769713814976694, 0.029846974926636672,
    7.748135707201991, 0.0078076162413236805, 1.9375851858275823, 0.031041608085822892,
    1.5826879537651173, 2.6204236146247357, 0.6869423068513243, 1.7139246756892148,
    0.01843273716976771, 0.0023391968679415233, 0.3224639234630725, 0.07737444508385063,
    0.08428996265822372, 1.578947801376227, 0.23197188537744887, 0.2876971381497669,
    0.2901689995518807, 0.29016899955188047,
]

LOGIT_W = [
    0.1187289314853026, -0.05966846433598821, -0.08144330666612638, 0.01462235709891374,
    -0.13235643331817964, 0.15763680418017162, 0.24261591391474283, -0.03981109902066763,
    -0.01954215866400476, 0.18228255683295388, 0.03050890958043139, 0.16698400622322374,
    0.10324261731549542, 0.10281567731935, 0.014491311750653503, 0.06806735137673313,
    0.12867808531017805, 0.1815255229792391, -0.11891994643706467, 0.05281006497875609,
    0.24318813222596167, 0.12194927285957988, 0.0704106229641398, 0.36534945716582584,
    0.045301333876905686, 0.15127842307437103, -0.09880834711767898, -0.030508909580442223,
    -0.10174197411833465, 0.009347217147492957,
]
LOGIT_B = -3.508432236876235

RIDGE_W = [
    0.001125143182368103, -0.08307465872406825, 0.04155472618759143, -0.013581007278421698,
    -0.3738711249671684, 0.06212845877077377, 0.07101848896627706, -0.3771540700625635,
    0.015072312798244778, 0.27664429055584655, 0.2917342853056052, 0.0605243632596218,
    0.06408713380556949, 0.018977570393721742, 0.03657248780058042, 0.0719552549459406,
    0.7121326830257318, 0.12963465554670156, -0.0278855107437866, -0.0016198492471314848,
    0.0880956219961971, 0.029279301364392697, -0.04379713371930946, 0.21464254182282436,
    -0.050646471414400644, 0.05757676541859304, -0.13882139231399915, -0.2917342853063064,
    0.037234301002683275, 0.06515545992438664,
]
RIDGE_TMEAN = 8.00946972607484
RIDGE_TSD = 1.7301195861704182

TEMP = 1.5          # temperature applied to the logistic score
MIX = 0.5           # geometric weight of the ridge probability
S_R = 0.35          # scale turning predicted gain into a probability
DRIFT_THRESH = -0.017   # below this established-game drift: dead week

ELIGIBLE_BELOW = 25000
TARGET = 100000

# --------------------------------------------------------------------------
# Feature extraction
# --------------------------------------------------------------------------


def _ts_slope(x):
    """Theil-Sen slope: median of pairwise slopes of x against its index."""
    n = len(x)
    sl = []
    for i in range(n):
        xi = x[i]
        for j in range(i + 1, n):
            sl.append((x[j] - xi) / (j - i))
    if not sl:
        return 0.0
    sl.sort()
    m = len(sl)
    return sl[m // 2] if m % 2 else 0.5 * (sl[m // 2 - 1] + sl[m // 2])


def _ols_slope(x):
    n = len(x)
    if n < 2:
        return 0.0
    mx = (n - 1) / 2.0
    my = sum(x) / n
    num = sum((i - mx) * (v - my) for i, v in enumerate(x))
    den = sum((i - mx) ** 2 for i in range(n))
    return num / den if den else 0.0


def _mean(v):
    return sum(v) / len(v) if v else 0.0


def snapshot_drift(games):
    """Median Theil-Sen log-slope of the established games' daily visits."""
    slopes = []
    for g in games:
        if g["visits"] >= ELIGIBLE_BELOW:
            slopes.append(_ts_slope([math.log1p(v) for v in g["daily_visits"]]))
    if not slopes:
        return 0.0
    slopes.sort()
    m = len(slopes)
    return slopes[m // 2] if m % 2 else 0.5 * (slopes[m // 2 - 1] + slopes[m // 2])


def game_features(g, drift):
    """The 28 per-game features (snapshot rank features are added later)."""
    d = [float(v) for v in g["daily_visits"]]
    n = len(d)
    x = [math.log1p(v) for v in d]
    visits = float(g["visits"])
    favorites = float(g["favorites"])
    session = float(g["avg_session_min"])
    age = float(g["days_since_release"])
    total = sum(d)
    mean_d = total / n if n else 0.0

    ts = _ts_slope(x)
    ols = _ols_slope(x)
    slope_recent = _ols_slope(x[-7:]) if n >= 4 else ols
    half = n // 2
    accel = (_mean(x[half:]) - _mean(x[:half])) if half else 0.0
    recent_rate = _mean(d[-3:])
    if n >= 2:
        ups = sum(1.0 if d[i + 1] > d[i] else (0.5 if d[i + 1] == d[i] else 0.0)
                  for i in range(n - 1)) / (n - 1)
    else:
        ups = 0.0
    if mean_d > 0:
        var = sum((v - mean_d) ** 2 for v in d) / n
        cv = math.sqrt(var) / mean_d
        spike = max(d) / total
        last_share = d[-1] / total
        top2 = sum(sorted(d, reverse=True)[:2]) / total
    else:
        cv, spike, last_share, top2 = 0.0, 0.0, 0.0, 0.0
    zero_share = sum(1 for v in d if v == 0) / n if n else 0.0
    fav_share = favorites / max(visits, 1.0)
    need = TARGET - visits
    flat_gain = _mean(d[-7:]) * 30.0
    feas_flat = math.log((flat_gain + 1.0) / (need + 1.0))
    # damped geometric projection of the next 30 days
    gr = math.exp(max(-0.05, min(ts, 0.30)))
    proj = 0.0
    rate = recent_rate
    for _ in range(30):
        proj += rate
        rate *= gr * 0.98
    feas_growth = math.log((proj + 1.0) / (need + 1.0))
    if n >= 6:
        recent_ratio = math.log((_mean(d[-3:]) + 1.0) / (_mean(d[-6:-3]) + 1.0))
    else:
        recent_ratio = math.log((recent_rate + 1.0) / (mean_d + 1.0))
    # trend over the active window only, so a new launch's leading zero
    # days do not dilute it
    first_nz = next((i for i, v in enumerate(d) if v > 0), n)
    active = d[first_nz:]
    slope_active = (_ts_slope([math.log1p(v) for v in active])
                    if len(active) >= 3 else 0.0)
    fav_x_session = fav_share * session / 10.0
    last3_vs_need = math.log((recent_rate + 1.0) / (need / 30.0 + 1.0))
    active_share = sum(1 for v in d if v > 0) / n if n else 0.0

    return [
        math.log10(visits + 1.0),   # 0  size
        ts,                         # 1  Theil-Sen log slope
        ols,                        # 2  OLS log slope
        slope_recent,               # 3  last-window slope
        accel,                      # 4  second half minus first half level
        math.log1p(recent_rate),    # 5  recent daily rate (log)
        ups,                        # 6  up-day share
        cv,                         # 7  coefficient of variation
        spike,                      # 8  biggest day's share of the window
        last_share,                 # 9  last day's share of the window
        zero_share,                 # 10 zero-day share
        fav_share,                  # 11 favorites per visit
        session,                    # 12 average session minutes
        ts * fav_share,             # 13 slope x favorites share
        ts * session,               # 14 slope x session length
        math.log10(need + 1.0),     # 15 log distance to the target
        feas_flat,                  # 16 flat-pace feasibility (log)
        feas_growth,                # 17 growth-pace feasibility (log)
        math.log10(age),            # 18 log days since release
        recent_ratio,               # 19 last-3 vs prior-3 momentum (log)
        drift,                      # 20 platform drift (snapshot level)
        drift * ts,                 # 21 drift x slope
        slope_recent - ols,         # 22 slope acceleration
        slope_active,               # 23 slope over the active window
        fav_x_session,              # 24 favorites share x session
        last3_vs_need,              # 25 freshest rate vs required rate (log)
        top2,                       # 26 two biggest days' share of window
        active_share,               # 27 share of days with any visits
    ]


def snapshot_features(games, drift):
    """Feature rows for the eligible games, with two snapshot-relative
    percentile-rank features (growth slope, growth feasibility) appended."""
    rows = []
    for g in games:
        if g["visits"] < ELIGIBLE_BELOW:
            rows.append((g["id"], game_features(g, drift),
                         TARGET - g["visits"]))
    for idx in (1, 17):
        order = sorted(range(len(rows)), key=lambda i: rows[i][1][idx])
        for rank, i in enumerate(order):
            rows[i][1].append(rank / max(len(rows) - 1, 1))
    return rows

# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------


def _sigmoid(z):
    if z < -30.0:
        return 0.0
    if z > 30.0:
        return 1.0
    return 1.0 / (1.0 + math.exp(-z))


def breakout_probability(feat, need):
    """Geometric mix of the logistic breakout probability and the ridge
    gain model's probability of covering the distance to the target."""
    z = [(feat[j] - MU[j]) / SD[j] for j in range(len(MU))]
    logit = LOGIT_B + sum(w * v for w, v in zip(LOGIT_W, z))
    p_log = _sigmoid(logit / TEMP)
    gain_log = sum(w * v for w, v in zip(RIDGE_W, z)) * RIDGE_TSD + RIDGE_TMEAN
    pred_gain = math.expm1(gain_log)
    ratio = math.log((pred_gain + 1.0) / (need + 1.0))
    p_ridge = _sigmoid(ratio / S_R)
    return math.exp((1.0 - MIX) * math.log(max(p_log, 1e-9))
                    + MIX * math.log(max(p_ridge, 1e-9)))


_W = [1.0 / math.log2(i + 2) for i in range(10)]   # rank weights 1..10
_WCUM = [0.0]
for _v in _W:
    _WCUM.append(_WCUM[-1] + _v)


def choose_k(probs_sorted):
    """List length maximising the expected checker score.

    A Poisson-binomial distribution over the total number of breakouts
    (built from every eligible game's probability) gives the expected
    score denominator for each candidate length; the numerator is the
    probability-weighted rank credit of the picks themselves.
    """
    dist = [1.0] + [0.0] * 10
    for p in probs_sorted:
        nd = [0.0] * 11
        for t in range(11):
            stay = dist[t] * (1.0 - p)
            if t < 10:
                nd[t] += stay
                nd[t + 1] += dist[t] * p
            else:
                nd[10] += stay + dist[t] * p
        dist = nd
    best_k, best_e = 1, -1.0
    num = 0.0
    for k in range(1, min(10, len(probs_sorted)) + 1):
        num += probs_sorted[k - 1] * _W[k - 1]
        eden = sum(dist[t] * _WCUM[max(k, min(t, 10))] for t in range(11))
        e = num / eden if eden > 0 else 0.0
        if e > best_e:
            best_e, best_k = e, k
    return best_k


def rank_snapshot(games):
    """The ranked shortlist of ids for one snapshot (possibly empty)."""
    drift = snapshot_drift(games)
    if drift < DRIFT_THRESH:
        return []   # dead week: nothing breaks out
    rows = snapshot_features(games, drift)
    if not rows:
        return []
    scored = [(breakout_probability(feat, need), gid)
              for gid, feat, need in rows]
    scored.sort(key=lambda t: (-t[0], t[1]))
    k = choose_k([p for p, _ in scored])
    return [gid for _, gid in scored[:k]]


# --------------------------------------------------------------------------
# Entry point: one case per run, /input/<id>.in -> /output/<id>.out
# --------------------------------------------------------------------------


def main():
    # The harness mounts the case at /input and /output; its local
    # process driver passes the same locations as environment variables.
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    if not os.path.isdir(in_dir):
        in_dir, out_dir = "input", "output"
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
            snap = json.load(f)
        ranked = rank_snapshot(snap["games"])
        out_name = name[:-3] + ".out"
        with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as f:
            f.write(json.dumps({"ranked": ranked}) + "\n")


if __name__ == "__main__":
    main()
