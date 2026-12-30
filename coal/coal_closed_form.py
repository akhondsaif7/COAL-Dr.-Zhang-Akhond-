"""
Closed-form version-space quantities for the ridge-regularised linear class,
and a fast replay of the COAL query loop built on them.

For the linear class used throughout this repo (coal_common.fast_fit),

    R(theta) = ||X theta - y||^2 + reg * ||theta||^2

is a quadratic with Hessian 2A, A = reg*I + X'X, minimised at
theta_hat = Ainv b. So, EXACTLY (no small-beta approximation):

    R(theta) = Rmin + (theta - theta_hat)' A (theta - theta_hat)

The version space {R <= Rmin + beta} is an ellipsoid, and every quantity
BINSEARCH computes has a closed form. With m = theta_hat'x, q = x' Ainv x:

    High / Low          m +/- sqrt(beta * q)
    plateau(r)          (r - m)^2 / q
    oracle at weight w  v = w/2 (Algorithm 3 step 4), c = r - m,
                        s = v c / (1 + v q)
                        z(w)      = m + s q
                        excess(w) = s^2 q

The oracle's solution moves along the single ray theta_hat + s * Ainv x.

This is not new: coal_cheat.py's docstring already calls its interval
"exact for the linear class" and attributes the LinUCB equivalence to Foster
et al. (2018), footnote 6. CheatCOAL with delta = beta computes the same
interval (and makes identical query decisions -- the sentinel clip below never
changes one; checked over 378,000 cases). BINSEARCH exists for classes with no
such form. Here the closed form is used as ground truth to
verify the implementation, and to run the COAL loop at horizons the direct
implementation cannot reach (it re-evaluates R over the whole history on every
oracle call and refits from scratch every 10 queries).

All COAL models in this repo share ONE design matrix -- a query appends the
same x to all K buffers -- hence one A and one q(x) for every class.
"""

import os

import numpy as np

HIGH_R, LOW_R = 2.0, -1.0      # Algorithm 3 step 2 sentinels (coal_rigorous)
W_CAP = 1e10                   # coal_rigorous W_NUMERICAL_SAFE_MAX


# ---------------------------------------------------------------- state ----

def model_state(models):
    """
    (Theta, Ainv) from a list of fitted IncrementalLinearRegression models:
    Theta is d x K with column k = theta_hat_k. Checks the design is shared.
    """
    Ainv = models[0].Ainv
    for m in models[1:]:
        if not np.allclose(m.Ainv, Ainv, rtol=1e-10, atol=1e-12):
            raise ValueError("models do not share one design matrix")
    Theta = np.column_stack([m.Ainv.dot(m.b) for m in models])
    return Theta, Ainv


def fit_from_gram(G, B):
    """(Theta, Ainv) from G = reg*I + X'X and B = X'Y (Y one-hot, n x K)."""
    Ainv = np.linalg.inv(G)
    return Ainv.dot(B), Ainv


def gram(Xa, y, K, reg=1.0):
    """G = reg*I + X'X and B = X'onehot(y), as coal_common.fast_fit builds them."""
    d = Xa.shape[1]
    G = reg * np.eye(d) + Xa.T.dot(Xa)
    B = Xa.T.dot(np.eye(K)[np.asarray(y)])   # B[:, k] = sum of x labelled k
    return G, B


def leverage(Ainv, X):
    """q(x) = x' Ainv x, for every row of X."""
    return np.einsum('ij,jk,ik->i', X, Ainv, X)


# --------------------------------------------------------------- bounds ----

def exact_bounds(M, q, beta, clip_sentinels=True):
    """
    Exact version-space (LCB, UCB), each (n, K). M: (n, K) predictions,
    q: (n,) leverages. Clipped to the sentinels [-1, 2] by default -- the
    range BINSEARCH's output lies in. (A saturated bound does not return r
    itself: every finite weight is feasible, so BINSEARCH returns
    z(w_H) = r - (r - m)/(1 + v_H q), just inside the sentinel.)
    """
    h = np.sqrt(beta * np.asarray(q))[:, None]
    lcb, ucb = M - h, M + h
    if clip_sentinels:
        lcb, ucb = np.maximum(lcb, LOW_R), np.minimum(ucb, HIGH_R)
    return lcb, ucb


def oracle_closed_form(m, q, r, w):
    """Closed form of coal_rigorous._oracle_call at paper weight w: (z, excess)."""
    v = 0.5 * w
    s = v * (r - m) / (1.0 + v * q)
    return m + s * q, s * s * q


def plateau(m, q, r):
    """Excess at the constrained optimum f(x,a) = r."""
    return (r - m) ** 2 / q


def binsearch_closed_form(m, q, r, beta, alpha):
    """
    Replays coal_rigorous._binsearch_algorithm3 step for step -- same weights,
    same Delta, same branch test, same 200-iteration cap, same return value --
    with every oracle call replaced by its closed form. Vectorised: m, r
    (and q) may be arrays of equal shape, one entry per bound.

    Returns (z, bisect_iters). Oracle calls per bound = 3 + bisect_iters
    (w_L, w_H, the plateau diagnostic, then one per bisection step).
    """
    m = np.asarray(m, float)
    r = np.broadcast_to(np.asarray(r, float), m.shape)
    q = np.broadcast_to(np.asarray(q, float), m.shape)

    wL, zL = np.zeros(m.shape), m.copy()                      # steps 5-6
    wH = np.full(m.shape, min(beta / alpha, W_CAP))           # step 5
    zH, _ = oracle_closed_form(m, q, r, wH)                   # step 7
    denom = (r - zL) ** 3                                     # step 9
    safe = np.where(denom != 0, denom, 1.0)
    Delta = np.where(denom != 0, np.abs(alpha * beta / safe), 0.0)

    iters = np.zeros(m.shape, dtype=int)
    active = (np.abs(zH - zL) > alpha) & (np.abs(wH - wL) > Delta)
    while active.any():                                       # step 10
        w = 0.5 * (wH + wL)                                   # step 11
        z, ex = oracle_closed_form(m, q, r, w)                # step 12
        over = active & (ex >= beta)                          # step 13
        under = active & ~(ex >= beta)                        # step 15
        wH, zH = np.where(over, w, wH), np.where(over, z, zH)
        wL, zL = np.where(under, w, wL), np.where(under, z, zL)
        iters += active
        active = (active & (np.abs(zH - zL) > alpha)
                  & (np.abs(wH - wL) > Delta) & (iters < 200))
    return zH, iters                                          # step 19


def binsearch_bounds(M, q, beta, alpha):
    """BINSEARCH's actual (LCB, UCB) for every row of M, via the replay."""
    q2 = np.broadcast_to(np.asarray(q)[:, None], M.shape)
    ucb, _ = binsearch_closed_form(M, q2, HIGH_R, beta, alpha)
    lcb, _ = binsearch_closed_form(M, q2, LOW_R, beta, alpha)
    return lcb, ucb


# ------------------------------------------------------------ query rules ----

def possibly_optimal_interval(lcb, ucb):
    """COAL's set {k : UCB_k >= max_j LCB_j}, as a boolean (n, K) mask."""
    return ucb >= lcb.max(axis=1, keepdims=True)


def joint_promotion_cost(M):
    """
    For every row and class k: the least  sum_j t_j^2  of prediction shifts
    that makes k the argmax. Shifting class j's prediction by t_j costs
    t_j^2 / q of excess loss (support function of the ellipsoid), and costs
    add across classes because R is separable over classes, so

        k can be the argmax inside the JOINT version space
            sum_j (theta_j - theta_hat_j)' A (theta_j - theta_hat_j) <= beta
        <=>  joint_promotion_cost(M)[:, k] <= beta * q.

    Raising k by a and lowering each class above it to m_k + a costs
    g(a) = a^2 + sum_j (d_j - a)_+^2,  d_j = m_j - m_k. g is convex, and its
    minimiser is a KKT point a = sum_{j in J} d_j / (1 + |J|) for the top-|J|
    classes, so evaluating g at every such candidate (and a = 0) and taking
    the minimum is exact -- no consistency test, so ties cannot break it.
    """
    n, K = M.shape
    cost = np.empty((n, K))
    for k in range(K):
        pos = np.clip(np.delete(M, k, axis=1) - M[:, [k]], 0.0, None)  # (n, K-1)
        ds = -np.sort(-pos, axis=1)                                     # descending
        cands = np.cumsum(ds, axis=1) / np.arange(2, K + 1)             # |J| = 1..K-1
        cands = np.concatenate([np.zeros((n, 1)), cands], axis=1)       # and a = 0
        g = cands ** 2 + np.sum(
            np.clip(pos[:, None, :] - cands[:, :, None], 0.0, None) ** 2, axis=2)
        cost[:, k] = g.min(axis=1)
    return cost


def possibly_optimal_joint(M, q, beta):
    """The joint-version-space set: classes that some single model inside the
    joint ellipsoid makes the argmax. Never larger than the interval set."""
    return joint_promotion_cost(M) <= beta * np.asarray(q)[:, None] * (1 + 1e-12)


# ------------------------------------------------------- the COAL replay ----

def simulate_coal(Xa, y, K, beta, rule='exact', alpha=0.01, reg=1.0,
                  burn_in=20, refit_every=10, checkpoints=()):
    """
    Replays COALBase.observe over the stream (Xa, y) with closed-form bounds.

    Semantics copied from coal_common.COALBase.observe: query unconditionally
    while step <= burn_in or before the first fit; otherwise decide with the
    CURRENT (possibly stale) fit; on a query, append x to all K buffers and
    refit every `refit_every` queries.

    rule
      'binsearch' : query rule on BINSEARCH's actual output (binsearch_bounds),
                    i.e. RigorousCOAL's decisions with prec = alpha.
      'exact'     : same interval rule on exact version-space bounds --
                    CheatCOAL with delta = beta (identical decisions).
      'joint'     : query iff some non-leader can be made the argmax by ONE
                    model inside the joint version space. With the shared
                    design this is  margin <= sqrt(2 beta q).

    checkpoints: stream lengths N at which to snapshot (G, B, n_queries) --
    the state a run of length N would have, before run_one's final _fit_all.

    Returns dict(queried (T,) bool, leader (T,) int [-1 when forced],
                 snapshots {N: (G, B, n_queries)}).
    """
    T, d = Xa.shape
    G = reg * np.eye(d)
    B = np.zeros((d, K))
    Theta = Ainv = None
    nq = 0
    queried = np.zeros(T, dtype=bool)
    leader = np.full(T, -1, dtype=int)
    cps = set(int(c) for c in checkpoints)
    snaps = {}
    sqrt2b = np.sqrt(2.0 * beta)

    for t in range(T):
        x = Xa[t]
        if t + 1 <= burn_in or Theta is None:
            ask = True
        else:
            m = x.dot(Theta)
            qx = x.dot(Ainv).dot(x)
            leader[t] = int(np.argmax(m))
            if rule == 'exact':
                h = np.sqrt(beta * qx)
                ucb = np.minimum(m + h, HIGH_R)
                lcb = np.maximum(m - h, LOW_R)
                ask = np.count_nonzero(ucb >= lcb.max()) > 1
            elif rule == 'binsearch':
                zz, _ = binsearch_closed_form(np.concatenate([m, m]), qx,
                                              np.r_[[HIGH_R] * K, [LOW_R] * K],
                                              beta, alpha)
                ucb, lcb = zz[:K], zz[K:]
                ask = np.count_nonzero(ucb >= lcb.max()) > 1
            elif rule == 'joint':
                top2 = np.partition(m, K - 2)[K - 2:]
                ask = (top2[1] - top2[0]) <= sqrt2b * np.sqrt(qx)
            else:
                raise ValueError(f"unknown rule {rule!r}")

        if ask:
            G += np.outer(x, x)
            B[:, y[t]] += x
            nq += 1
            queried[t] = True
            if nq % refit_every == 0:
                Theta, Ainv = fit_from_gram(G, B)
        if (t + 1) in cps:
            snaps[t + 1] = (G.copy(), B.copy(), nq)

    return dict(queried=queried, leader=leader, snapshots=snaps)


# ------------------------------------------------------ coverage metrics ----

def coverage_curves(M, q, F, betas, bounds='exact', alpha=0.01):
    """
    Coverage of f* on a test set at each beta. M, F: (n, K) predictions and
    true probabilities; q: (n,). Returns a dict of arrays over betas:

      marginal   fraction of (point, class) intervals containing f*
      joint      fraction of points where all K intervals contain f*
      decision   fraction of points whose Bayes-optimal class stays in COAL's
                 possibly-optimal set -- all the query rule needs
      decision_joint   same, for the joint-version-space set
      width_raw  mean UCB - LCB (sentinel-clipped, as BINSEARCH reports it)
      width_01   mean width after intersecting with [0, 1], where f* lives
    """
    kstar = np.argmax(F, axis=1)
    rows = np.arange(len(F))
    out = {k: [] for k in ('marginal', 'joint', 'decision', 'decision_joint',
                           'width_raw', 'width_01')}
    jcost = joint_promotion_cost(M)[rows, kstar]
    for beta in betas:
        if bounds == 'exact':
            lcb, ucb = exact_bounds(M, q, beta)
        elif bounds == 'binsearch':
            lcb, ucb = binsearch_bounds(M, q, beta, alpha)
        else:
            raise ValueError(bounds)
        inside = (lcb <= F) & (F <= ucb)
        S = possibly_optimal_interval(lcb, ucb)
        out['marginal'].append(inside.mean())
        out['joint'].append(inside.all(axis=1).mean())
        out['decision'].append(S[rows, kstar].mean())
        out['decision_joint'].append(np.mean(jcost <= beta * q * (1 + 1e-12)))
        out['width_raw'].append((ucb - lcb).mean())
        out['width_01'].append(np.clip(np.minimum(ucb, 1) - np.maximum(lcb, 0),
                                       0, None).mean())
    return {k: np.array(v) for k, v in out.items()}


def joint_statistic(M, q, F):
    """T(x) = max_k (f*_k - m_k)^2 / q: joint coverage(beta) = P(T <= beta)."""
    return np.max((F - M) ** 2, axis=1) / q


# ------------------------------------------------------------ self-check ----

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')


def self_check(out_json=os.path.join(RESULTS, 'coal_closed_form_check.json')):
    """
    Verifies everything above against the real code (python coal/coal_closed_form.py).
    Steps 2-4 of the controlled study rely on the replay, so
    this is what licenses them. Takes a few minutes:

      1. every _oracle_call vs oracle_closed_form, w in [0, 1e10], both sentinels
      2. real BINSEARCH vs binsearch_closed_form, every test point and beta
      3. real BINSEARCH vs the exact version-space bound: how far off, and where
      4. the whole active-learning loop, real RigorousCOAL vs simulate_coal,
         decision for decision
      5. the 'joint' rule's margin test vs the joint set, and the sentinel clip
         vs no clip in the interval rule (decisions must agree)
    """
    import json
    import time
    from coal_rigorous import RigorousCOAL
    from experiment_linear_synthetic_filtered import generate_filtered_dataset

    K, D, N, SPLIT, REG, ALPHA = 5, 20, 2000, 1600, 1.0, 0.01
    betas = [2.0 ** e for e in range(-10, 11)]
    w_grid = np.concatenate([[0.0], np.logspace(-4, 10, 57)])
    t0 = time.perf_counter()
    res = {'oracle_max_abs_dz': 0.0, 'oracle_max_rel_dR': 0.0,
           'binsearch_replay_max_abs': 0.0, 'loop': [],
           'joint_rule_mismatches': 0, 'clip_mismatches': 0, 'rule_cases': 0}
    errs, nears, sats = [], [], []

    for seed in (1, 2, 3, 4, 5):
        X, y, U, _, _, _ = generate_filtered_dataset(K=K, d=D, N=N, seed=seed)
        Xa = np.hstack([X, np.ones((N, 1))])
        P = Xa.dot(U.T)

        # 4. the loop
        for beta in [2.0 ** e for e in (-10, -6, -2, 0, 2)]:
            coal = RigorousCOAL(K=K, d=D + 1, reg=REG, burn_in=20, strict_version_space=False)
            real = np.zeros(SPLIT, dtype=bool)
            for i in range(SPLIT):
                before = coal.n_queries
                coal.observe(Xa[i], y[i], active=True, beta=beta, prec=ALPHA)
                real[i] = coal.n_queries > before
            sim = simulate_coal(Xa[:SPLIT], y[:SPLIT], K, beta, rule='binsearch', alpha=ALPHA)
            res['loop'].append({'seed': seed, 'beta': beta, 'real_queries': int(real.sum()),
                                'differing_decisions': int(np.sum(sim['queried'] != real))})
        if seed > 3:
            continue

        coal = RigorousCOAL(K=K, d=D + 1, reg=REG, burn_in=20, strict_version_space=False)
        for i in range(SPLIT):
            coal.observe(Xa[i], y[i], active=False)
        coal._fit_all()
        Theta, Ainv = model_state(coal.models)
        Xte = Xa[SPLIT:]
        M, q = Xte.dot(Theta), leverage(Ainv, Xte)
        q2 = np.broadcast_to(q[:, None], M.shape)

        # 1. oracle calls
        for x in Xte[:20]:
            qx = x.dot(Ainv).dot(x)
            for k in range(K):
                mdl, m = coal.models[k], x.dot(Theta[:, k])
                _, Rmin = coal._oracle_call(mdl, x, 2.0, 0.0)
                for r in (HIGH_R, LOW_R):
                    for w in w_grid:
                        z, R = coal._oracle_call(mdl, x, r, w)
                        zc, ex = oracle_closed_form(m, qx, r, w)
                        res['oracle_max_abs_dz'] = max(res['oracle_max_abs_dz'], abs(z - zc))
                        res['oracle_max_rel_dR'] = max(res['oracle_max_rel_dR'],
                                                       abs(R - (Rmin + ex)) / abs(R))

        # 2-3. real BINSEARCH on every test point and beta
        for b in betas:
            ucb = np.empty_like(M); lcb = np.empty_like(M)
            for i, x in enumerate(Xte):
                ucb[i], lcb[i] = coal.get_ucb_lcb_algorithm3(x, beta=b, prec=ALPHA)
            lo_r, hi_r = binsearch_bounds(M, q, b, ALPHA)
            res['binsearch_replay_max_abs'] = max(res['binsearch_replay_max_abs'],
                                                  float(np.abs(ucb - hi_r).max()),
                                                  float(np.abs(lcb - lo_r).max()))
            lo_e, hi_e = exact_bounds(M, q, b)
            errs += [(ucb - hi_e).ravel(), (lo_e - lcb).ravel()]       # + = outward
            nears += [np.sqrt(b / plateau(M, q2, HIGH_R)).ravel(),
                      np.sqrt(b / plateau(M, q2, LOW_R)).ravel()]
            sats += [(plateau(M, q2, HIGH_R) <= b).ravel(),
                     (plateau(M, q2, LOW_R) <= b).ravel()]

        # 5. query-rule properties, on realistic predictions and leverages
        Mt = Xa.dot(Theta)
        srt = np.sort(Mt, axis=1)
        for scale in (1, 10, 100):
            qt = leverage(Ainv, Xa) * scale
            for b in betas:
                joint_set = possibly_optimal_joint(Mt, qt, b).sum(1) > 1
                margin = (srt[:, -1] - srt[:, -2]) <= np.sqrt(2 * b * qt)
                res['joint_rule_mismatches'] += int(np.sum(joint_set != margin))
                d1 = possibly_optimal_interval(*exact_bounds(Mt, qt, b, True)).sum(1) > 1
                d2 = possibly_optimal_interval(*exact_bounds(Mt, qt, b, False)).sum(1) > 1
                res['clip_mismatches'] += int(np.sum(d1 != d2))
                res['rule_cases'] += len(Mt)
        print(f"seed {seed} checked [{time.perf_counter()-t0:.0f}s]", flush=True)

    err, near, sat = np.concatenate(errs), np.concatenate(nears), np.concatenate(sats)
    over = (~sat) & (np.abs(err) > ALPHA)
    res.update({
        'binsearch_vs_exact_max_abs_away_from_sentinel':
            float(np.abs(err[(~sat) & (near < 0.95)]).max()),
        'binsearch_vs_exact_unsaturated_over_alpha': int(over.sum()),
        'binsearch_vs_exact_unsaturated': int((~sat).sum()),
        'binsearch_vs_exact_min_sqrt_beta_over_plateau_when_over_alpha':
            float(near[over].min()) if over.any() else None,
        'binsearch_vs_exact_max_abs_saturated': float(np.abs(err[sat]).max()) if sat.any() else 0.0,
        'runtime_s': round(time.perf_counter() - t0)})
    with open(out_json, 'w') as f:
        json.dump(res, f, indent=1)
    loop_diff = sum(r['differing_decisions'] for r in res['loop'])
    print(f"\n1. oracle vs closed form: max|dz| = {res['oracle_max_abs_dz']:.2e}, "
          f"max rel|dR| = {res['oracle_max_rel_dR']:.2e}")
    print(f"2. BINSEARCH replay vs real: max |diff| = {res['binsearch_replay_max_abs']:.2e}")
    print(f"3. real BINSEARCH vs exact bound: max |error| {res['binsearch_vs_exact_max_abs_away_from_sentinel']:.4f} "
          f"away from the sentinel (alpha = {ALPHA}); {res['binsearch_vs_exact_unsaturated_over_alpha']} of "
          f"{res['binsearch_vs_exact_unsaturated']} unsaturated bounds beyond alpha, all with "
          f"sqrt(beta/plateau) >= {res['binsearch_vs_exact_min_sqrt_beta_over_plateau_when_over_alpha']}; "
          f"saturated bounds up to {res['binsearch_vs_exact_max_abs_saturated']:.4f}")
    print(f"4. AL loop replay vs real: {loop_diff} differing decisions over "
          f"{len(res['loop'])} runs x {SPLIT} steps")
    print(f"5. joint margin test: {res['joint_rule_mismatches']} mismatches; sentinel clip: "
          f"{res['clip_mismatches']} mismatches; over {res['rule_cases']} cases each")
    print(f"Saved {out_json}")
    return res


if __name__ == '__main__':
    self_check()
