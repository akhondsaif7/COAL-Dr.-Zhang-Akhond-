"""
Is the valid beta window from beta_sweep_rigorous.py an artifact of alpha?

alpha (the paper's precision parameter, `prec` in the code) does two jobs in
Algorithm 3, which is why it cannot just be left at 0.01 and forgotten:

  step 5:  w_H = beta/alpha      -- the largest probe weight tried
  step 10: while |zH - zL| > alpha  -- the convergence tolerance on the bound

So alpha sets both how hard BINSEARCH pushes toward the sentinel and how
precisely it resolves the answer.

PREDICTION going in: the version space is {f : R(f) <= Rmin + beta}, which
depends on beta ALONE. alpha cannot change which models are admissible, only
how accurately BINSEARCH locates the extreme one.

RESULT (K=5, d=20, N=2000, 3 seeds; `python experiments/alpha_sweep_rigorous.py --load`
reprints it from the saved JSON):

  - Saturation is IDENTICAL for every alpha (0.027 at beta = 2^6, 0.756 at
    2^8, 0 below): the test is plateau <= beta, which has no alpha in it.
  - alpha acts only through BINSEARCH's resolution. At beta = 1:

        alpha    joint coverage   width
        0.1      0.789 +- 0.038   0.1885   <- undercovers
        0.03     0.973 +- 0.019   0.2506
        0.01     0.961 +- 0.026   0.2366
        0.003    0.958 +- 0.025   0.2316
        0.001    0.955 +- 0.027   0.2302

    Width converges toward the exact version-space value as alpha shrinks.
    BINSEARCH's error is up to about alpha: outward (wider) while
    w_H = beta/alpha lies outside the version space, inward (narrower) once
    it lies inside -- which at alpha = 0.1 happens for many bounds around
    beta = 1, hence the undercoverage. coal_closed_form.py's self-check
    measures this bias against the closed form.
  - Valid window on this grid: [2^0, 2^4] for every alpha <= 0.03, and
    [2^2, 2^4] at alpha = 0.1. The window is not an alpha artifact, provided
    alpha is fine enough to resolve the interval.

HISTORY. An earlier run of this script found saturation moving with alpha
("alpha moves the floor, not the ceiling") -- e.g. 0.809 at alpha = 0.1,
beta = 1, which made that cell look VACUOUS. That came from an early exit in
BINSEARCH, since removed, that tested excess(w_H) <= beta at the finite
w_H = beta/alpha: a test that does depend on alpha. See
coal_rigorous._binsearch_algorithm3.

Run directly; prints a verdict grid. Costs ~5 minutes.
"""

import time

import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

from repo_paths import result
from beta_sweep_rigorous import run_one, verdict, COVERAGE_TARGET, K, D, N

ALPHAS = (0.1, 0.03, 0.01, 0.003, 0.001)
BETAS = [2.0 ** e for e in (-4, -2, 0, 2, 4, 6, 8)]
SEEDS = (1, 2, 3)

CODE = {'VALID': 'V', 'UNDERCOVERS': 'u', 'VACUOUS': '.', 'BELOW-REG-FLOOR': 'n'}

RESULTS_JSON = result('alpha_sweep_rigorous.json')
OUT_PNG = result('alpha_sweep_rigorous.png')

# Verdict -> integer for the heatmap, plus its colour.
VORDER = ['VALID', 'UNDERCOVERS', 'VACUOUS', 'BELOW-REG-FLOOR']
VCOLOR = ['#2b7a4b', '#e0a030', '#9a9a9a', '#8b2252']


def save_grid(grid, path=RESULTS_JSON, meta=None):
    """
    Persist every cell, so a long run is never lost to stdout again and
    the figure can be rebuilt without recomputing.
    """
    blob = {
        'meta': dict(K=K, D=D, N=N, seeds=list(SEEDS),
                     coverage_target=COVERAGE_TARGET, **(meta or {})),
        'alphas': list(ALPHAS),
        'betas': list(BETAS),
        # JSON keys must be strings; repr keeps the float exact enough to re-parse.
        'cells': {f"{a!r}|{b!r}": v for (a, b), v in grid.items()},
    }
    with open(path, 'w') as f:
        json.dump(blob, f, indent=1)
    print(f"Saved results: {path} ({len(grid)} cells)")


def load_grid(path=RESULTS_JSON):
    with open(path) as f:
        blob = json.load(f)
    grid = {}
    for key, v in blob['cells'].items():
        a, b = key.split('|')
        grid[(float(a), float(b))] = v
    return grid, blob


def plot(grid, alphas=ALPHAS, betas=BETAS, out=OUT_PNG):
    b = np.array(betas)
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))

    # --- verdict heatmap -------------------------------------------------
    M = np.array([[VORDER.index(grid[(a, bb)]['verdict']) for bb in betas]
                  for a in alphas])
    cmap = ListedColormap(VCOLOR)
    norm = BoundaryNorm(np.arange(-0.5, len(VORDER) + 0.5), cmap.N)
    a0 = ax[0, 0]
    a0.imshow(M, cmap=cmap, norm=norm, aspect='auto')
    a0.set_xticks(range(len(betas)),
                  [f"$2^{{{np.log2(bb):+.0f}}}$" for bb in betas])
    a0.set_yticks(range(len(alphas)), [f"{a:g}" for a in alphas])
    a0.set_xlabel(r'$\beta$ (raw loss budget)')
    a0.set_ylabel(r'$\alpha$ (precision)')
    a0.set_title('Verdict: is the uncertainty valid?')
    # '.' reads as missing data against the grey fill, so the figure uses its
    # own glyphs; the text report keeps the compact CODE letters.
    GLYPH = {'VALID': 'V', 'UNDERCOVERS': 'u', 'VACUOUS': '×',
             'BELOW-REG-FLOOR': 'n'}
    for i in range(len(alphas)):
        for j in range(len(betas)):
            a0.text(j, i, GLYPH[grid[(alphas[i], betas[j])]['verdict']],
                    ha='center', va='center', color='white', fontweight='bold')
    a0.legend(handles=[Patch(facecolor=c, label=v)
                       for v, c in zip(VORDER, VCOLOR)],
              loc='upper center', bbox_to_anchor=(0.5, -0.16),
              ncol=2, fontsize=8, frameon=False)

    # --- the three line panels -------------------------------------------
    def lines(a, key, title, ylabel, hline=None, hlabel=None, logy=False):
        for alpha, col in zip(alphas, plt.cm.viridis(np.linspace(0, .85, len(alphas)))):
            y = [grid[(alpha, bb)][key] for bb in betas]
            a.plot(b, y, marker='o', lw=2, color=col, label=rf'$\alpha$={alpha:g}')
        a.set_xscale('log', base=2)
        if logy:
            a.set_yscale('log')
        if hline is not None:
            a.axhline(hline, color='crimson', ls='--', lw=1, label=hlabel)
        a.set_xlabel(r'$\beta$ (raw loss budget)')
        a.set_ylabel(ylabel)
        a.set_title(title)
        a.grid(True, alpha=0.3)
        a.legend(fontsize=8)

    lines(ax[0, 1], 'joint_cov',
          r'Joint coverage of $f^*$ — flat once $\alpha \leq 0.03$',
          'coverage', hline=COVERAGE_TARGET,
          hlabel=f'target {COVERAGE_TARGET:.0%}')
    ax[0, 1].set_ylim(-0.05, 1.08)

    lines(ax[1, 0], 'width',
          r'Mean interval width — converges as $\alpha\to0$',
          'width', hline=3.0, hlabel='trivial [-1,2]', logy=True)

    lines(ax[1, 1], 'test_sat',
          r'Saturation — identical for every $\alpha$',
          'fraction of bounds that are trivial')
    ax[1, 1].set_ylim(-0.05, 1.08)

    fig.suptitle(r'RigorousCOAL: does the valid $\beta$ window depend on $\alpha$?'
                 f'\nK={K}, d={D}, N={N}, {len(SEEDS)} seeds '
                 r'($w_H=\beta/\alpha$ couples the two)', fontsize=12)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"Saved figure: {out}")


def run_grid(alphas=ALPHAS, betas=BETAS, seeds=SEEDS, save_every_row=True):
    grid = {}
    t_start = time.perf_counter()
    for alpha in alphas:
        for beta in betas:
            per_seed = [run_one(beta, s, prec=alpha) for s in seeds]
            agg = {}
            for key in ('joint_cov', 'width', 'test_sat', 'test_neg',
                        'query_rate', 'trivial_rate'):
                agg[key] = float(np.mean([r[key] for r in per_seed]))
                agg[key + '_sd'] = float(np.std([r[key] for r in per_seed]))
            agg['verdict'] = verdict(agg)
            agg['w_H'] = beta / alpha
            grid[(alpha, beta)] = agg
            # flush: this run is long, and unflushed stdout is lost output
            print(f"  alpha={alpha:<7g} beta=2^{np.log2(beta):>+5.1f}  "
                  f"cov={agg['joint_cov']:.3f} width={agg['width']:7.4f} "
                  f"sat={agg['test_sat']:.3f} -> {agg['verdict']}", flush=True)
        if save_every_row:
            # Partial save after each alpha row, so a crash or a kill 20
            # minutes in still leaves everything computed so far on disk.
            save_grid(grid, meta={'partial': True,
                                  'elapsed_s': round(time.perf_counter() - t_start)})
    print(f"\ntotal {time.perf_counter()-t_start:.0f}s", flush=True)
    return grid


def report(grid, alphas=ALPHAS, betas=BETAS):
    print(f"\nVerdict grid  (V=valid, u=undercovers, .=vacuous)")
    print(f"{'alpha':>8} | " + " ".join(f"2^{np.log2(b):>+3.0f}" for b in betas))
    print("-" * (10 + 6 * len(betas)))
    for a in alphas:
        row = " ".join(f"{CODE[grid[(a,b)]['verdict']]:>5}" for b in betas)
        print(f"{a:>8g} | {row}")

    print(f"\nValid beta window per alpha:")
    for a in alphas:
        v = [b for b in betas if grid[(a, b)]['verdict'] == 'VALID']
        if v:
            print(f"  alpha={a:<7g} beta in [2^{np.log2(min(v)):+.0f}, "
                  f"2^{np.log2(max(v)):+.0f}]  "
                  f"(w_H in [{min(v)/a:.0f}, {max(v)/a:.0f}])")
        else:
            print(f"  alpha={a:<7g} NO valid beta on this grid")

    print(f"\nIs width alpha-independent where the bound is earned?")
    print(f"{'beta':>8} | " + " ".join(f"{a:>8g}" for a in alphas))
    print("-" * (10 + 9 * len(alphas)))
    for b in betas:
        cells = []
        for a in alphas:
            g = grid[(a, b)]
            cells.append(f"{g['width']:8.4f}" if g['test_sat'] < 0.01 else "   (sat)")
        print(f"2^{np.log2(b):>+5.1f} | " + " ".join(cells))


if __name__ == '__main__':
    # --load re-reads the saved JSON and rebuilds the report and figure
    # without recomputing, which takes ~5 minutes.
    if '--load' in sys.argv:
        if not os.path.exists(RESULTS_JSON):
            sys.exit(f"no saved results at {RESULTS_JSON} -- run without --load first")
        g, blob = load_grid()
        print(f"Loaded {len(g)} cells from {RESULTS_JSON}  meta={blob['meta']}")
    else:
        print(f"alpha x beta grid, K={K} d={D} N={N}, {len(SEEDS)} seeds, "
              f"coverage target {COVERAGE_TARGET:.0%}\n", flush=True)
        g = run_grid()
        save_grid(g)

    report(g)
    plot(g)
