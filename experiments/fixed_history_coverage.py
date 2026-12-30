"""
Step 1 of the controlled study: coverage of the version-space interval with the
HISTORY HELD FIXED, so that beta is the only thing that varies -- measured with
the real BINSEARCH (RigorousCOAL.get_ucb_lcb_algorithm3), nothing else.

WHY A FIXED HISTORY. beta_sweep_rigorous.py trains with active learning AT
each beta, so beta changes two things at once: the version-space radius, and
which points got labelled (query rate runs 14% -> 100% across its grid, so the
history behind each bound runs from ~224 to 1600 points). Here every beta sees
the same history -- the full, passively labelled training split -- and only
the radius moves.

WHAT IS MEASURED, per beta, from the real BINSEARCH bounds on every test point:
  marginal    fraction of (point, class) intervals containing f*
  joint       fraction of points with all K intervals containing f*
  decision    fraction of points whose Bayes-optimal class stays in COAL's
              possibly-optimal set -- the only thing the query rule needs
  width       raw (as BINSEARCH reports it) and intersected with [0, 1]
  saturation  RigorousCOAL's own n_saturated / n_bounds
  oracle calls per bound, counted on the real _oracle_call

THEORY OVERLAY (a reference curve, not a measurement). With the training
contexts fixed, the error e_k(x) = f*_k(x) - theta_hat_k'x is a weighted sum
of n independent label noises, so it is Gaussian to high accuracy with known
mean (the ridge bias) and known K x K covariance sum_s a_s^2 (diag(p_s) -
p_s p_s'), a_s = x_s' Ainv x. That predicts the coverage of the EXACT
version-space interval theta_hat'x +- sqrt(beta q); BINSEARCH approximates
that interval to within about alpha (coal_closed_form.py's self-check).

Writes results/fixed_history_coverage.json and .png.
Run: python experiments/fixed_history_coverage.py (10-15 minutes; all of it BINSEARCH).
     python experiments/fixed_history_coverage.py --load  redraws the figure from the JSON.
The figure has four panels against beta: joint coverage, marginal coverage,
interval width and accuracy. Saturation, decision coverage, oracle calls and
the Gaussian theory are still computed and saved in the JSON, but not plotted.
"""

import json
import time

import numpy as np
from scipy.stats import norm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from repo_paths import result
import coal_closed_form as cf
from coal_rigorous import RigorousCOAL
from experiment_linear_synthetic_filtered import generate_filtered_dataset

K, D, N = 5, 20, 2000
SPLIT = 1600                      # same split as beta_sweep_rigorous.run_one
REG, ALPHA = 1.0, 0.01
BETAS = [2.0 ** e for e in range(-10, 11)]
SEEDS = tuple(range(1, 21))
MC_DRAWS = 2000
TARGET = 0.95
OUT_JSON, OUT_PNG = result('fixed_history_coverage.json'), result('fixed_history_coverage.png')


def load_seed(seed):
    X, y, U, true_probs, _, _ = generate_filtered_dataset(K=K, d=D, N=N, seed=seed)
    Xa = np.hstack([X, np.ones((N, 1))])
    P = Xa.dot(U.T)               # f*(x, .) for every point (rows sum to 1)
    return Xa, y, P


def passive_model(Xa, y):
    """RigorousCOAL fitted on the whole training split, labelled passively."""
    coal = RigorousCOAL(K=K, d=D + 1, reg=REG, burn_in=20, strict_version_space=False)
    for i in range(SPLIT):
        coal.observe(Xa[i], y[i], active=False)
    coal._fit_all()
    return coal


def gaussian_theory(Xtr, Ptr, Xte, Fte, betas, rng):
    """Fixed-design Gaussian prediction of marginal / joint / decision coverage
    of the exact version-space interval. Also used by adaptivity_study.py."""
    Ainv = np.linalg.inv(REG * np.eye(Xtr.shape[1]) + Xtr.T.dot(Xtr))
    Em = Xte.dot(Ainv).dot(Xtr.T.dot(Ptr))            # E[theta_hat'x] per class
    bias = Fte - Em                                   # E[e]
    a2 = (Xtr.dot(Ainv.dot(Xte.T))) ** 2              # (n_tr, n_te)
    Sig = (np.einsum('tk,kj->tkj', a2.T.dot(Ptr), np.eye(K))
           - np.einsum('st,sk,sj->tkj', a2, Ptr, Ptr, optimize=True))
    q = cf.leverage(Ainv, Xte)
    sd = np.sqrt(np.clip(np.einsum('tkk->tk', Sig), 1e-300, None))

    lam, V = np.linalg.eigh(Sig)
    L = V * np.sqrt(np.clip(lam, 0, None))[:, None, :]
    Z = rng.standard_normal((len(Xte), MC_DRAWS, K))
    E = bias[:, None, :] + np.einsum('tkj,tsj->tsk', L, Z)     # draws of e
    T = np.max(E ** 2, axis=2) / q[:, None]                     # joint statistic
    Mdraw = Fte[:, None, :] - E
    kstar = np.argmax(Fte, axis=1)
    gap = Mdraw.max(axis=2) - Mdraw[np.arange(len(Fte)), :, kstar]
    Dstat = gap ** 2 / (4 * q[:, None])                         # decision statistic

    out = {'marginal': [], 'joint': [], 'decision': []}
    for b in betas:
        h = np.sqrt(b * q)[:, None]
        out['marginal'].append(float(np.mean(norm.cdf((h - bias) / sd)
                                             - norm.cdf((-h - bias) / sd))))
        out['joint'].append(float(np.mean(T <= b)))
        out['decision'].append(float(np.mean(Dstat <= b)))
    return {k: np.array(v) for k, v in out.items()}, T.ravel()


def quantile_threshold(stat, level=TARGET):
    """Smallest beta with P(stat <= beta) >= level, on a sample."""
    return float(np.quantile(stat, level, method='higher'))


def crossing(curve, betas=BETAS, level=TARGET):
    """beta at which a coverage curve first reaches `level`, interpolated
    linearly in log2(beta) between grid points; None if it never does."""
    lb = np.log2(betas)
    for i, c in enumerate(curve):
        if c >= level:
            if i == 0:
                return float(betas[0])
            c0 = curve[i - 1]
            t = (level - c0) / (c - c0)
            return float(2 ** (lb[i - 1] + t * (lb[i] - lb[i - 1])))
    return None


def measure(coal, Xte, Fte):
    """Real BINSEARCH bounds on every test point at every beta, and what they give."""
    calls = [0]
    orig = coal._oracle_call
    def counted(*a, **kw):
        calls[0] += 1
        return orig(*a, **kw)
    coal._oracle_call = counted
    kstar = np.argmax(Fte, axis=1)
    rows = np.arange(len(Fte))
    out = {k: [] for k in ('marginal', 'joint', 'decision', 'width_raw',
                           'width_01', 'saturation', 'calls_per_bound')}
    try:
        for b in BETAS:
            calls[0] = 0
            coal.n_bounds = coal.n_saturated = coal.n_negative = 0
            lcb = np.empty((len(Xte), K)); ucb = np.empty((len(Xte), K))
            for i, x in enumerate(Xte):
                ucb[i], lcb[i] = coal.get_ucb_lcb_algorithm3(x, beta=b, prec=ALPHA)
            assert coal.n_negative == 0
            inside = (lcb <= Fte) & (Fte <= ucb)
            S = ucb >= lcb.max(axis=1, keepdims=True)        # possibly-optimal set
            out['marginal'].append(float(inside.mean()))
            out['joint'].append(float(inside.all(axis=1).mean()))
            out['decision'].append(float(S[rows, kstar].mean()))
            out['width_raw'].append(float((ucb - lcb).mean()))
            out['width_01'].append(float(np.clip(np.minimum(ucb, 1) - np.maximum(lcb, 0),
                                                 0, None).mean()))
            out['saturation'].append(coal.n_saturated / coal.n_bounds)
            out['calls_per_bound'].append(calls[0] / coal.n_bounds)
    finally:
        coal._oracle_call = orig
    return out


def main():
    t_start = time.perf_counter()
    rng = np.random.default_rng(0)
    per_seed = []
    for seed in SEEDS:
        Xa, y, P = load_seed(seed)
        coal = passive_model(Xa, y)
        Xte, Fte = Xa[SPLIT:], P[SPLIT:]
        rec = {'seed': seed, **measure(coal, Xte, Fte)}
        th, _ = gaussian_theory(Xa[:SPLIT], P[:SPLIT], Xte, Fte, BETAS, rng)
        for k, v in th.items():
            rec['theory_' + k] = v.tolist()
        for k in ('joint', 'decision', 'marginal'):
            rec['cross_' + k] = crossing(rec[k])
        rec['acc'] = float(np.mean(np.argmax(Xte.dot(np.column_stack(
            [m.theta for m in coal.models])), axis=1) == np.argmax(Fte, axis=1)))
        per_seed.append(rec)
        print(f"seed {seed:2d}: joint 95% at beta={rec['cross_joint']:.3f}  "
              f"decision 95% at beta={rec['cross_decision']:.3f}  "
              f"[{time.perf_counter()-t_start:.0f}s]", flush=True)

    summary = {'betas': BETAS}
    for k in ('marginal', 'joint', 'decision', 'width_raw', 'width_01', 'saturation',
              'calls_per_bound', 'theory_marginal', 'theory_joint', 'theory_decision'):
        a = np.array([r[k] for r in per_seed], dtype=float)
        summary[k] = a.mean(axis=0).tolist()
        summary[k + '_sd'] = a.std(axis=0).tolist()
    for k in ('cross_joint', 'cross_decision', 'cross_marginal', 'acc'):
        a = np.array([r[k] for r in per_seed], dtype=float)
        summary[k] = float(a.mean()); summary[k + '_sd'] = float(a.std())

    def smallest_valid(key):
        ok = [b for b, c in zip(BETAS, summary[key]) if c >= TARGET]
        return min(ok) if ok else None
    summary['valid_beta_joint'] = smallest_valid('joint')
    summary['valid_beta_decision'] = smallest_valid('decision')
    summary['valid_beta_marginal'] = smallest_valid('marginal')

    try:
        with open(result('beta_sweep_rigorous.json')) as f:
            orig = json.load(f)['rows']
        original = {'betas': [r['beta'] for r in orig],
                    'joint_cov': [r['joint_cov'] for r in orig],
                    'width': [r['width'] for r in orig],
                    'test_sat': [r['test_sat'] for r in orig]}
    except (OSError, KeyError):
        original = None

    blob = {'meta': dict(K=K, D=D, N=N, split=SPLIT, reg=REG, alpha=ALPHA,
                         seeds=list(SEEDS), bounds='real BINSEARCH (get_ucb_lcb_algorithm3)',
                         mc_draws=MC_DRAWS, target=TARGET,
                         runtime_s=round(time.perf_counter() - t_start)),
            'summary': summary, 'original_sweep': original,
            'per_seed': [{k: r[k] for k in ('seed', 'cross_joint', 'cross_decision',
                                            'cross_marginal', 'acc')} for r in per_seed]}
    with open(OUT_JSON, 'w') as f:
        json.dump(blob, f, indent=1)
    print(f"\nSaved {OUT_JSON}")
    report(blob)
    plot(blob)


def report(blob):
    s, orig = blob['summary'], blob['original_sweep']
    print(f"\n{'beta':>7} {'marg':>6} {'joint':>6} {'dec':>6} | {'th.jnt':>6} {'orig':>6} | "
          f"{'width':>6} {'w01':>6} {'sat':>6} {'calls':>5}")
    for i, beta in enumerate(s['betas']):
        oj = (orig['joint_cov'][orig['betas'].index(beta)]
              if orig and beta in orig['betas'] else float('nan'))
        print(f"2^{np.log2(beta):>+4.0f} {s['marginal'][i]:6.3f} {s['joint'][i]:6.3f} "
              f"{s['decision'][i]:6.3f} | {s['theory_joint'][i]:6.3f} {oj:6.3f} | "
              f"{s['width_raw'][i]:6.3f} {s['width_01'][i]:6.3f} "
              f"{s['saturation'][i]:6.3f} {s['calls_per_bound'][i]:5.1f}")
    print(f"\nbeta where coverage reaches {TARGET:.0%} (per seed, interpolated in log2 beta):")
    for k in ('marginal', 'joint', 'decision'):
        print(f"  {k:<9} {s['cross_' + k]:.3f} +- {s['cross_' + k + '_sd']:.3f}")
    print(f"smallest valid grid beta: joint {s['valid_beta_joint']}, "
          f"decision {s['valid_beta_decision']}, marginal {s['valid_beta_marginal']}")
    print(f"accuracy of the fit vs Bayes: {s['acc']:.3f} +- {s['acc_sd']:.3f}")


def plot(blob):
    """Four panels against beta: joint coverage, marginal coverage, interval
    width, accuracy. Points are the mean over seeds; bars are +- 1 sd."""
    s = blob['summary']
    be = np.array(s['betas'])
    fig, ax = plt.subplots(2, 2, figsize=(14, 10))

    for a, key, col, title in ((ax[0, 0], 'joint', 'tab:orange',
                                'Joint coverage (all K intervals contain $f^*$)'),
                               (ax[0, 1], 'marginal', 'tab:blue',
                                'Marginal coverage (one class interval contains $f^*$)')):
        a.errorbar(be, s[key], yerr=s[key + '_sd'], color=col, marker='o', ms=4, lw=2,
                   capsize=2, label='real BINSEARCH')
        a.axhline(TARGET, color='crimson', ls=':', lw=1, label=f'{TARGET:.0%}')
        c, sd = s['cross_' + key], s['cross_' + key + '_sd']
        a.axvline(c, color=col, ls=':', lw=1,
                  label=fr'reaches {TARGET:.0%} at $\beta$ = {c:.2f} $\pm$ {sd:.2f}')
        a.set_ylim(-0.03, 1.03); a.set_ylabel('coverage')
        a.set_title(title); a.legend(fontsize=8, loc='lower right')

    a = ax[1, 0]
    a.errorbar(be, s['width_raw'], yerr=s['width_raw_sd'], marker='o', ms=4, lw=2,
               capsize=2, color='tab:purple', label='as BINSEARCH reports it')
    a.errorbar(be, s['width_01'], yerr=s['width_01_sd'], marker='s', ms=4, lw=1.5,
               capsize=2, color='tab:cyan', label=r'intersected with $[0,1]$')
    a.set_yscale('log'); a.set_ylabel('mean interval width (UCB - LCB)')
    a.set_title('Interval width'); a.legend(fontsize=8, loc='lower right')

    a = ax[1, 1]
    acc, acc_sd = s['acc'], s['acc_sd']
    a.errorbar(be, np.full(len(be), acc), yerr=np.full(len(be), acc_sd), color='tab:green',
               marker='o', ms=4, lw=2, capsize=2, label=f'{acc:.3f} $\\pm$ {acc_sd:.3f}')
    a.set_ylim(0, 1.03); a.set_ylabel('test accuracy vs Bayes-optimal label')
    a.set_title(r'Accuracy (argmax of the ridge fit: the same at every $\beta$)')
    a.legend(fontsize=8, loc='lower right')

    for a in ax.flat:
        a.set_xscale('log', base=2); a.set_xlabel(r'$\beta$')
        a.grid(True, alpha=0.3, which='both')
    m = blob['meta']
    fig.suptitle(f"Fixed passive history (n={m['split']}), real BINSEARCH, only beta varies   "
                 f"K={m['K']}, d={m['D']}, reg={m['reg']}, alpha={m['alpha']}, "
                 f"{len(m['seeds'])} seeds, mean $\\pm$ sd", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=140)
    print(f"Saved {OUT_PNG}")


if __name__ == '__main__':
    import sys
    if '--load' in sys.argv:          # redraw from the saved JSON, no rerun
        with open(OUT_JSON) as f:
            saved = json.load(f)
        report(saved)
        plot(saved)
    else:
        main()
