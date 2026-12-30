"""
Step 2 of the controlled study: does ACTIVE collection of the history break the
calibration of the version-space interval, beyond what its size explains?

beta_sweep_rigorous.py confounds three things: the radius beta, the number of
labels n (beta sets the query rate), and HOW the labels were chosen (adaptively,
by a rule that looked at earlier labels). Step 1 fixed the history to isolate
beta. This script separates the other two. For each collection radius beta_0:

  active H        the points RigorousCOAL actually queried at beta_0
                  (replayed exactly -- see coal_closed_form.py's self-check)
  passive, same n the first n points of the same stream, all labelled
  passive, full   all 1600 training points (step 1's history)

and evaluates the exact version-space interval over the WHOLE beta grid on
each, so the collection radius and the evaluation radius are decoupled.

  active vs passive-same-n   = the adaptivity effect (same label budget)
  passive-same-n vs full     = the sample-size effect

A sharper reference for the first: the fixed-design Gaussian theory evaluated
ON THE ACTIVELY CHOSEN X (as if those same points had been picked without
looking at labels). Measured-active minus that is the effect of the selection
having depended on earlier labels -- the "price of adaptivity" (Praharaj &
Khamaru, arXiv:2512.20368) -- with the geometry of the chosen points held fixed.

Also reproduces the original sweep's query rate and joint coverage at
beta_0 from the replay, as a check that this is the same experiment.

Writes results/adaptivity_study.json and .png. Run: python experiments/adaptivity_study.py (~1 min);
--load redraws the figure from the JSON. The figure shows only the beta needed for
95% joint coverage; the coverage curves behind it are in the JSON.
"""

import json
import time

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from repo_paths import result
import coal_closed_form as cf
from fixed_history_coverage import load_seed, gaussian_theory, quantile_threshold

K, D, SPLIT = 5, 20, 1600
REG, ALPHA = 1.0, 0.01
BETAS = [2.0 ** e for e in range(-10, 11)]          # evaluation radii
BETA0S = [2.0 ** e for e in (-10, -8, -6, -4, -2, 0)]  # collection radii
SEEDS = tuple(range(1, 11))
ORIG_SEEDS = (1, 2, 3, 4, 5)                         # beta_sweep_rigorous's seeds
TARGET = 0.95
HISTS = ('active', 'passive_n', 'passive_full')
OUT_JSON, OUT_PNG = result('adaptivity_study.json'), result('adaptivity_study.png')


def evaluate(Xh, yh, Xte, Fte):
    """Coverage curves, thresholds and diagnostics for one labelled history."""
    G, B = cf.gram(Xh, yh, K, REG)
    Theta, Ainv = cf.fit_from_gram(G, B)
    M, q = Xte.dot(Theta), cf.leverage(Ainv, Xte)
    cur = cf.coverage_curves(M, q, Fte, BETAS, bounds='exact')
    kstar = np.argmax(Fte, axis=1)
    out = {'n': int(len(Xh)),
           'joint': cur['joint'].tolist(), 'decision': cur['decision'].tolist(),
           'marginal': cur['marginal'].tolist(), 'width': cur['width_raw'].tolist(),
           'thr_joint': quantile_threshold(cf.joint_statistic(M, q, Fte)),
           'thr_decision': quantile_threshold(
               (M.max(axis=1) - M[np.arange(len(M)), kstar]) ** 2 / (4 * q)),
           'mean_q': float(q.mean()),
           'acc': float(np.mean(np.argmax(M, axis=1) == kstar))}
    return out, (Theta, Ainv, M, q)


def main():
    t0 = time.perf_counter()
    rng = np.random.default_rng(0)
    rows = []          # one per (seed, beta0)
    repro = []         # original-sweep reproduction, seeds 1-5
    for seed in SEEDS:
        Xa, y, P = load_seed(seed)
        Xtr, ytr, Ptr = Xa[:SPLIT], y[:SPLIT], P[:SPLIT]
        Xte, Fte = Xa[SPLIT:], P[SPLIT:]
        full, _ = evaluate(Xtr, ytr, Xte, Fte)
        for b0 in BETA0S:
            sim = cf.simulate_coal(Xtr, ytr, K, b0, rule='binsearch', alpha=ALPHA, reg=REG)
            sel = sim['queried']
            n_a = int(sel.sum())
            act, (_, _, M_a, q_a) = evaluate(Xtr[sel], ytr[sel], Xte, Fte)
            pas, _ = evaluate(Xtr[:n_a], ytr[:n_a], Xte, Fte)

            # fixed-design theory on the SAME points: actively chosen, and passive
            th_a, Td_a = gaussian_theory(Xtr[sel], Ptr[sel], Xte, Fte, BETAS, rng)
            th_p, Td_p = gaussian_theory(Xtr[:n_a], Ptr[:n_a], Xte, Fte, BETAS, rng)
            act['theory_joint'] = th_a['joint'].tolist()
            act['thr_joint_theory'] = quantile_threshold(Td_a)
            pas['theory_joint'] = th_p['joint'].tolist()
            pas['thr_joint_theory'] = quantile_threshold(Td_p)

            rows.append({'seed': seed, 'beta0': b0, 'query_rate': n_a / SPLIT,
                         'active': act, 'passive_n': pas, 'passive_full': full})

            if seed in ORIG_SEEDS:
                lcb, ucb = cf.binsearch_bounds(M_a, q_a, b0, ALPHA)
                repro.append({'seed': seed, 'beta0': b0, 'query_rate': n_a / SPLIT,
                              'joint_cov': float(np.all((lcb <= Fte) & (Fte <= ucb),
                                                        axis=1).mean())})
        print(f"seed {seed:2d} done [{time.perf_counter()-t0:.0f}s]", flush=True)

    # ---- aggregate over seeds, per beta0 and history ----
    summary = {'betas': BETAS, 'beta0s': BETA0S, 'per_beta0': []}
    for b0 in BETA0S:
        sub = [r for r in rows if r['beta0'] == b0]
        ent = {'beta0': b0,
               'query_rate': float(np.mean([r['query_rate'] for r in sub])),
               'query_rate_sd': float(np.std([r['query_rate'] for r in sub]))}
        for h in HISTS:
            for key in ('joint', 'decision', 'marginal', 'width', 'theory_joint',
                        'thr_joint', 'thr_decision', 'thr_joint_theory', 'mean_q',
                        'acc', 'n'):
                if key not in sub[0][h]:
                    continue
                arr = np.array([r[h][key] for r in sub], dtype=float)
                ent[f'{h}_{key}'] = arr.mean(axis=0).tolist()
                ent[f'{h}_{key}_sd'] = arr.std(axis=0).tolist()
        # paired difference in the 95% joint threshold: active - passive same n
        d = np.array([r['active']['thr_joint'] - r['passive_n']['thr_joint'] for r in sub])
        ent['thr_joint_active_minus_passive'] = float(d.mean())
        ent['thr_joint_active_minus_passive_sd'] = float(d.std())
        ent['thr_joint_active_minus_passive_npos'] = int(np.sum(d > 0))
        dt = np.array([r['active']['thr_joint'] - r['active']['thr_joint_theory'] for r in sub])
        ent['thr_joint_active_minus_theory'] = float(dt.mean())
        ent['thr_joint_active_minus_theory_sd'] = float(dt.std())
        summary['per_beta0'].append(ent)

    # ---- reproduction of the original sweep ----
    try:
        with open(result('beta_sweep_rigorous.json')) as f:
            orig = {r['beta']: r for r in json.load(f)['rows']}
    except OSError:
        orig = {}
    rep = []
    for b0 in BETA0S:
        sub = [r for r in repro if r['beta0'] == b0]
        mine_q = float(np.mean([r['query_rate'] for r in sub]))
        mine_c = float(np.mean([r['joint_cov'] for r in sub]))
        o = orig.get(b0)
        rep.append({'beta0': b0, 'replay_query_rate': mine_q, 'replay_joint_cov': mine_c,
                    'orig_query_rate': o['query_rate'] if o else None,
                    'orig_joint_cov': o['joint_cov'] if o else None})
    summary['reproduction'] = rep

    blob = {'meta': dict(K=K, D=D, split=SPLIT, reg=REG, alpha=ALPHA, seeds=list(SEEDS),
                         collection_rule='binsearch (RigorousCOAL, replayed)',
                         target=TARGET, runtime_s=round(time.perf_counter() - t0)),
            'summary': summary}
    with open(OUT_JSON, 'w') as f:
        json.dump(blob, f, indent=1)
    print(f"Saved {OUT_JSON}")
    report(blob)
    plot(blob)


def report(blob):
    s = blob['summary']
    print("\nReproduction of beta_sweep_rigorous.json (seeds 1-5):")
    for r in s['reproduction']:
        if r['orig_query_rate'] is None:
            continue
        print(f"  beta0=2^{np.log2(r['beta0']):+.0f}: query rate {r['replay_query_rate']:.4f} "
              f"vs {r['orig_query_rate']:.4f}, joint cov {r['replay_joint_cov']:.4f} "
              f"vs {r['orig_joint_cov']:.4f}")
    print(f"\n{'beta0':>7} {'query':>6} {'n':>6} | {'95% joint threshold':^38} | "
          f"{'mean q (x1e3)':^20} | {'accuracy':^20}")
    print(f"{'':>7} {'':>6} {'':>6} | {'active':>8} {'as-if-fix':>9} {'pass n':>8} "
          f"{'full':>8} | {'act':>6} {'pas':>6} {'full':>6} | {'act':>6} {'pas':>6} {'full':>6}")
    for e in s['per_beta0']:
        print(f"2^{np.log2(e['beta0']):>+4.0f} {100*e['query_rate']:5.0f}% "
              f"{e['active_n']:6.0f} | {e['active_thr_joint']:8.3f} "
              f"{e['active_thr_joint_theory']:9.3f} {e['passive_n_thr_joint']:8.3f} "
              f"{e['passive_full_thr_joint']:8.3f} | {1e3*e['active_mean_q']:6.2f} "
              f"{1e3*e['passive_n_mean_q']:6.2f} {1e3*e['passive_full_mean_q']:6.2f} | "
              f"{e['active_acc']:6.3f} {e['passive_n_acc']:6.3f} {e['passive_full_acc']:6.3f}")
    print("\nPaired (same seed) difference in the 95% joint threshold, active - passive same n:")
    for e in s['per_beta0']:
        print(f"  beta0=2^{np.log2(e['beta0']):+.0f}: {e['thr_joint_active_minus_passive']:+.3f} "
              f"+- {e['thr_joint_active_minus_passive_sd']:.3f}   "
              f"(active higher in {e['thr_joint_active_minus_passive_npos']}/{len(blob['meta']['seeds'])} seeds);"
              f"  active - as-if-fixed theory: {e['thr_joint_active_minus_theory']:+.3f} "
              f"+- {e['thr_joint_active_minus_theory_sd']:.3f}")


def plot(blob):
    """The beta that reaches 95% joint coverage, by how the history was collected.
    The full coverage curves, leverage and accuracy are in the JSON."""
    s = blob['summary']
    b0 = np.array(s['beta0s'])
    fig, a = plt.subplots(figsize=(8.5, 6))
    for h, col, lab in (('active', 'tab:red', 'active history'),
                        ('passive_n', 'tab:blue', 'passive, same number of labels'),
                        ('passive_full', 'gray', 'passive, all labels')):
        a.errorbar(b0, [e[f'{h}_thr_joint'] for e in s['per_beta0']],
                   yerr=[e[f'{h}_thr_joint_sd'] for e in s['per_beta0']],
                   color=col, marker='o', lw=2, capsize=3, label=lab)
    for e in s['per_beta0']:
        a.annotate(f"{100 * e['query_rate']:.0f}%", (e['beta0'], 0.02),
                   xycoords=('data', 'axes fraction'), ha='center', fontsize=9)
    a.set_xscale('log', base=2)
    a.set_xlabel(r'collection $\beta_0$ (percentages: query rate at that $\beta_0$)')
    a.set_ylabel(r'$\beta$ needed for 95% joint coverage')
    m = blob['meta']
    a.set_title(f"$\\beta$ needed for 95% coverage, by how the labels were collected\nK={m['K']}, d={m['D']}, "
                f"{len(m['seeds'])} seeds, mean $\\pm$ sd")
    a.legend(fontsize=9); a.grid(True, alpha=0.3)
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
