"""
How do coverage, width, accuracy and query rate change with the dimension d
and the number of classes K, at one fixed radius delta = 1?

Uses CheatCOAL, whose interval is the exact version-space interval at
beta = delta (coal_closed_form.py), so this is also the d- and K-dependence of
rigorous mode at beta = 1. delta is the same for every K, so the three curves
differ only in K. The delta that reaches 95% joint coverage does depend on K:
delta = 1 is about enough at K = 5 but falls short at K = 2 and K = 3.

sigma is rescaled per d (sigma_for_d) to hold ||v_k|| roughly constant.
Otherwise a smaller d would also mean a weaker signal, and the two effects
could not be told apart.

  coverage    fraction of test points with all K intervals containing f*
  accuracy    against the Bayes-optimal class (the JSON also has accuracy
              against the realized noisy label, as 'acc_noisy')

Error bars are mean +- std across seeds. A seed redraws the data and refits
the model, so the seed is the independent unit; test points within a seed
share one fitted model, and pooling them would understate the uncertainty.

Writes results/d_comparison.json and d_comparison.png.
Run: python experiments/d_comparison_fixed_delta.py          (runs seeds in parallel)
     python experiments/d_comparison_fixed_delta.py --load   redraws from the JSON
"""

import os
# One BLAS thread per worker: the matrices are tiny and the seeds already run
# in parallel. Must be set before numpy is imported.
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from repo_paths import result
from coal_cheat import CheatCOAL
from experiment_linear_synthetic_filtered import generate_filtered_dataset

KS = (2, 3, 5)
DS = (2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 18, 20)
SEEDS = tuple(range(1, 21))
DELTA, N = 1.0, 2000
BASELINE_D, BASELINE_SIGMA = 20, 0.02
METRICS = ('coverage', 'width', 'acc', 'acc_noisy', 'query_rate')
OUT_JSON, OUT_PNG = result('d_comparison.json'), result('d_comparison.png')


def sigma_for_d(d):
    """sigma(d) such that sqrt(d)*sigma(d) == sqrt(BASELINE_D)*BASELINE_SIGMA."""
    return BASELINE_SIGMA * np.sqrt(BASELINE_D / d)


def run_one(job):
    """Train CheatCOAL on one seed and measure it on that seed's test split."""
    K, d, seed = job
    X, y, _, true_probs, _, _ = generate_filtered_dataset(
        K=K, d=d, N=N, seed=seed, sigma=sigma_for_d(d))
    Xa = np.hstack([X, np.ones((N, 1))])
    T = int(0.8 * N)

    coal = CheatCOAL(K=K, d=d + 1, reg=1.0, delta=DELTA, burn_in=20)
    for i in range(T):
        coal.observe(Xa[i], y[i], active=True)
    pred = coal.predict_batch(Xa[T:])

    coal._fit_all()
    F = np.array([true_probs(x) for x in X[T:]])
    bounds = [coal.get_ucb_lcb(x) for x in Xa[T:]]
    ucb = np.array([b[0] for b in bounds])
    lcb = np.array([b[1] for b in bounds])
    return {'K': K, 'd': d, 'seed': seed,
            'coverage': float(np.mean(np.all((lcb <= F) & (F <= ucb), axis=1))),
            'width': float(np.mean(ucb - lcb)),
            'acc': float(np.mean(pred == np.argmax(F, axis=1))),
            'acc_noisy': float(np.mean(pred == y[T:])),
            'query_rate': coal.n_queries / T}


def run():
    t0 = time.perf_counter()
    jobs = [(K, d, s) for K in KS for d in DS for s in SEEDS]
    with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) - 2)) as ex:
        runs = list(ex.map(run_one, jobs, chunksize=4))
    rows = []
    for K in KS:
        for d in DS:
            sub = [r for r in runs if r['K'] == K and r['d'] == d]
            row = {'K': K, 'd': d}
            for m in METRICS:
                v = np.array([r[m] for r in sub])
                row[m], row[m + '_sd'] = float(v.mean()), float(v.std())
            rows.append(row)
    blob = {'meta': dict(delta=DELTA, N=N, seeds=list(SEEDS), baseline_d=BASELINE_D,
                         baseline_sigma=BASELINE_SIGMA,
                         runtime_s=round(time.perf_counter() - t0)),
            'rows': rows, 'per_seed': runs}
    with open(OUT_JSON, 'w') as f:
        json.dump(blob, f, indent=1)
    print(f"Saved {OUT_JSON} ({blob['meta']['runtime_s']}s)")
    return blob


def report(blob):
    print(f"{'K':>2} {'d':>3}  {'coverage':>15} {'width':>15} {'accuracy':>15} {'query rate':>15}")
    for r in blob['rows']:
        print(f"{r['K']:>2} {r['d']:>3}  " + ' '.join(
            f"{r[m]:7.3f} +- {r[m + '_sd']:.3f}"
            for m in ('coverage', 'width', 'acc', 'query_rate')))


def plot(blob):
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    panels = (('coverage', 'Joint coverage (all K intervals contain $f^*$)', 'coverage'),
              ('width', 'Interval width', 'mean width (UCB - LCB)'),
              ('acc', 'Accuracy vs Bayes-optimal class', 'test accuracy'),
              ('query_rate', 'Query rate', 'fraction of training points queried'))
    for a, (key, title, ylabel) in zip(ax.flat, panels):
        for K, col in zip(KS, ('tab:blue', 'tab:orange', 'tab:green')):
            rows = [r for r in blob['rows'] if r['K'] == K]
            a.errorbar([r['d'] for r in rows], [r[key] for r in rows],
                       yerr=[r[key + '_sd'] for r in rows], color=col, marker='o',
                       ms=4, lw=2, capsize=2, label=f'K={K}')
        if key == 'coverage':
            a.axhline(0.95, color='crimson', ls=':', lw=1, label='95%')
        a.set_ylim(0, None if key == 'width' else 1.05)
        a.set_xticks(range(2, 21, 2))
        a.set_title(title); a.set_xlabel('d'); a.set_ylabel(ylabel)
        a.grid(True, alpha=0.3); a.legend(fontsize=9, loc='lower right')
    m = blob['meta']
    fig.suptitle(f"Effect of d and K at fixed delta = {m['delta']:g}   N={m['N']}, "
                 f"{len(m['seeds'])} seeds, mean $\\pm$ sd", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=140)
    print(f"Saved {OUT_PNG}")


if __name__ == '__main__':
    if '--load' in sys.argv:
        with open(OUT_JSON) as f:
            blob = json.load(f)
    else:
        blob = run()
    report(blob)
    plot(blob)
