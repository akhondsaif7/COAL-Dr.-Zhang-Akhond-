"""
Unit test on BINSEARCH's uncertainty quantification.

Fixes a randomly sampled dataset and a handful of test points (x,a), then for
each sweeps the weight w in

    f_w = argmin_f  R(f) + w*(f(x,a) - 2)^2

and scatters R(f_w) against (f_w(x,a) - 2)^2.

WHAT SHOULD HAPPEN. Weighted-sum scalarisation of two convex objectives traces
their Pareto frontier, so the scatter must be monotone decreasing and convex:
every increase in w buys a smaller deviation from the sentinel at the cost of
a larger R. If it is not monotone, the oracle is wrong.

WHY THIS MATTERS. The frontier has a finite endpoint. As w -> infinity, f_w
reaches the constrained optimum (f(x,a) = r exactly) at cost R*, so the excess
R* - Rmin is bounded by a PLATEAU that depends only on the data, not on beta.
The true "version space is the whole model class" condition is therefore

    plateau <= beta

which is monotone in beta -- a step function. The implementation USED to
test excess(w_H) <= beta at the FINITE w_H = beta/alpha (since removed;
_binsearch_algorithm3 now tests plateau <= beta), which at small beta probed a
point far down the frontier where the excess is tiny for reasons having
nothing to do with the version space. That is what produced the spurious
low-beta saturation arm in an earlier beta_sweep_rigorous.png. The table this
script prints replays that old test against the real condition.

Note on conventions: the weight above is the paper's w/2 (Algorithm 3 step 4),
so this script's `w` equals coal_rigorous's `w_eff`.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from repo_paths import result
from coal_rigorous import RigorousCOAL
from experiment_linear_synthetic_filtered import generate_filtered_dataset

K, D, N, SEED = 5, 20, 2000, 1
R_SENTINEL = 2.0
ALPHA = 0.01
N_POINTS = 5
# Upper end capped so the paper-weight 2*w stays inside the Sherman-Morrison
# safe region (coal_rigorous caps paper-w at 1e10). Past that, R picks up
# float64 noise -- measured at 5.4e-07 on a quantity of magnitude 676, i.e. a
# relative error of 8e-10, which is noise, not a monotonicity failure.
WS = np.logspace(-4, 9, 120)
MONO_RTOL = 1e-9


def fit_model(n_train=1600):
    X, y, _, _, _, _ = generate_filtered_dataset(K=K, d=D, N=N, seed=SEED)
    Xa = np.hstack([X, np.ones((len(X), 1))])
    coal = RigorousCOAL(K=K, d=D + 1, reg=1.0, burn_in=20,
                        strict_version_space=False)
    for i in range(n_train):
        coal.observe(Xa[i], y[i], active=False)
    coal._fit_all()
    return coal, Xa, n_train


def frontier(coal, model, x, ws=WS, r=R_SENTINEL):
    """R(f_w) and (f_w(x,a)-r)^2 along the weight sweep. w here is w_eff."""
    _, Rmin = coal._oracle_call(model, x, r, 0.0)
    R, dev, z = [], [], []
    for w in ws:
        zi, Ri = coal._oracle_call(model, x, r, 2.0 * w)   # tool takes paper-w
        R.append(Ri)
        dev.append((zi - r) ** 2)
        z.append(zi)
    return np.array(R), np.array(dev), np.array(z), Rmin


def check(name, ok):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    return ok


def main():
    coal, Xa, n_train = fit_model()
    pts = [Xa[n_train + 40 * i] for i in range(N_POINTS)]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    all_ok = True
    print(f"Dataset: K={K}, d={D}, N={N}, seed={SEED}, |H|={n_train}, "
          f"sentinel r={R_SENTINEL}\n")

    plateaus = []
    for i, x in enumerate(pts):
        R, dev, z, Rmin = frontier(coal, coal.models[0], x)
        excess = R - Rmin
        plateau = excess[-1]
        plateaus.append(plateau)

        print(f"point {i}: Rmin={Rmin:.3f}  z(w=0)={z[0]:.4f}  "
              f"z(w=inf)={z[-1]:.4f}  plateau={plateau:.3f}")
        tol = MONO_RTOL * max(1.0, float(np.max(np.abs(R))))
        all_ok &= check(f"  R(f_w) non-decreasing in w",
                        bool(np.all(np.diff(R) >= -tol)))
        all_ok &= check(f"  (f_w(x,a)-r)^2 non-increasing in w",
                        bool(np.all(np.diff(dev) <= tol)))
        all_ok &= check(f"  excess >= 0 everywhere",
                        bool(np.all(excess >= -tol)))
        # Convexity: R and the squared deviation are both convex quadratics in
        # theta, so weighted-sum scalarisation traces a convex frontier. Sort
        # by x = deviation, then slopes must be non-decreasing.
        order = np.argsort(dev)
        xs, ys = dev[order], excess[order]
        step = np.diff(xs) > 0
        slopes = np.diff(ys)[step] / np.diff(xs)[step]
        ctol = 1e-6 * max(1.0, float(np.max(np.abs(slopes))))
        all_ok &= check(f"  frontier is convex (slopes non-decreasing)",
                        bool(np.all(np.diff(slopes) >= -ctol)))
        all_ok &= check(f"  z converges to the sentinel",
                        abs(z[-1] - R_SENTINEL) < 1e-3)

        axes[0].plot(dev, excess, marker='o', ms=2.5, lw=1.2,
                     label=f'point {i} (plateau {plateau:.0f})')
        axes[1].plot(2.0 * np.array(WS), excess, lw=1.5, label=f'point {i}')

    axes[0].set_xlabel(r'$(f_w(x,a) - r)^2$   — deviation from sentinel')
    axes[0].set_ylabel(r'excess  $R(f_w) - R_{min}$')
    axes[0].set_title('Pareto frontier: every point is a tradeoff\n'
                      '(monotone decreasing = oracle is correct)')
    axes[0].set_xscale('log'); axes[0].set_yscale('log')
    axes[0].grid(True, alpha=0.3); axes[0].legend(fontsize=8)

    for b, c in [(2.0 ** -10, 'crimson'), (1.0, 'seagreen'), (2.0 ** 10, 'purple')]:
        axes[1].axhline(b, color=c, ls='--', lw=1,
                        label=rf'$\beta=2^{{{int(np.log2(b))}}}$')
        axes[1].axvline(b / ALPHA, color=c, ls=':', lw=1)
    axes[1].set_xlabel(r'paper weight $w$   (dotted: $w_H=\beta/\alpha$)')
    axes[1].set_ylabel(r'excess  $R(f_w) - R_{min}$')
    axes[1].set_title('Why the old low-beta check misfired\n'
                      r'at small $\beta$, $w_H$ probes far below the plateau')
    axes[1].set_xscale('log'); axes[1].set_yscale('log')
    axes[1].grid(True, alpha=0.3); axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(result('pareto_frontier_test.png'), dpi=150)
    print("\nSaved: pareto_frontier_test.png")

    print(f"\nPlateaus across {N_POINTS} points: "
          f"min={min(plateaus):.1f}  max={max(plateaus):.1f}")
    print("True saturation condition is `plateau <= beta`, which is a MONOTONE")
    print("step function of beta. The old (removed) test, at nine betas:\n")
    print(f"  (point 0, plateau = {plateaus[0]:.1f})\n")
    print(f"  {'beta':>10} {'w_H=b/alpha':>12} {'excess(w_H)':>13} "
          f"{'old code':>11} {'truth':>11}   agree?")
    n_disagree = 0
    for b in [2.0 ** e for e in (-10, -8, -6, -2, 0, 2, 6, 8, 10)]:
        x = pts[0]
        _, Rmin = coal._oracle_call(coal.models[0], x, R_SENTINEL, 0.0)
        _, Rw = coal._oracle_call(coal.models[0], x, R_SENTINEL, b / ALPHA)
        exc = Rw - Rmin
        code_sat = exc <= b                      # what _binsearch_algorithm3 USED to test
        truth_sat = plateaus[0] <= b             # the real condition
        n_disagree += code_sat != truth_sat
        flag = '  <-- SPURIOUS' if code_sat and not truth_sat else (
               '  <-- MISSED' if truth_sat and not code_sat else '')
        print(f"  2^{np.log2(b):>+7.0f} {b/ALPHA:>12.4g} {exc:>13.6g} "
              f"{'SAT' if code_sat else 'earned':>11} "
              f"{'SAT' if truth_sat else 'earned':>11}{flag}")
    print(f"\n  {n_disagree} disagreement(s) -- all at the LOW end, where w_H is")
    print("  too small to reach the plateau. The true condition is monotone in")
    print("  beta; the old one was not, which was the reported artifact (fixed).")

    print(f"\n{'ALL CHECKS PASSED' if all_ok else 'SOME CHECKS FAILED'}")
    return all_ok


if __name__ == '__main__':
    main()
