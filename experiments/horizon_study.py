"""
Step 3 of the controlled study: is "no beta gives both valid uncertainty and
real label savings" a property of COAL, or of stopping at N = 2000?

With all K models sharing one design matrix, every class's interval at x has
the same width 2*sqrt(beta*q(x)), so COAL's query rule reduces to a margin
test:  query  <=>  (top predicted score - runner-up) <= 2*sqrt(beta * q(x)).
q ~ d/n shrinks as labels accumulate while (step 1) the beta needed for
coverage does not depend on n, so the threshold should eventually fall below
most points' margins and the query rate should drop -- if adaptivity (step 2)
does not push the needed beta up faster than q falls.

Runs the COAL loop (closed-form replay, exact up to float -- see
coal_closed_form.py's self-check) on one long stream per seed and snapshots the state
at doubling stream lengths N, at the smallest grid beta that step 1 found valid
for JOINT coverage and for DECISION coverage. Two query rules:

  exact      interval rule on the exact version-space bounds (= CheatCOAL
             with delta = beta): what the algorithm intends
  binsearch  the same rule on BINSEARCH's output with alpha = 0.01
             (= RigorousCOAL): what the code does. alpha is FIXED while the
             intervals shrink like 1/sqrt(n), so its resolution error grows
             relative to the interval as N grows.

Per checkpoint N: query rate in the doubling segment (N/2, N]; coverage of
the final fit on a fixed 2000-point test set (joint, decision, and the
beta needed for 95% joint coverage); skip error = fraction of skipped points
whose predicted leader was not the Bayes-optimal class; accuracy against the
Bayes-optimal class, for the active learner and for a passive learner given
the same number of labels.

Writes results/horizon_study.json and .png. Run: python experiments/horizon_study.py (~5 min);
--load redraws the figure from the JSON. The figure shows query rate, coverage,
skip error and accuracy; the beta needed for 95% coverage and the query
threshold are in the JSON.
"""

import json
import time

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from repo_paths import result
import coal_closed_form as cf
from difficulty import margins
from experiment_linear_synthetic_filtered import generate_filtered_dataset
from fixed_history_coverage import quantile_threshold

K, D = 5, 20
REG, ALPHA = 1.0, 0.01
CHECKPOINTS = [1600 * 2 ** i for i in range(8)]      # 1600 ... 204800
N_TEST = 2000
SEEDS = (1, 2, 3, 4, 5)
RULES = ('exact', 'binsearch')
TARGET = 0.95
STEP1_JSON = result('fixed_history_coverage.json')
OUT_JSON, OUT_PNG = result('horizon_study.json'), result('horizon_study.png')


def chosen_betas():
    """Smallest grid betas step 1 found valid (joint, decision); fallback 1, 1/4."""
    try:
        with open(STEP1_JSON) as f:
            s = json.load(f)['summary']
        return {'joint-valid': s['valid_beta_joint'],
                'decision-valid': s['valid_beta_decision']}
    except (OSError, KeyError):
        return {'joint-valid': 1.0, 'decision-valid': 0.25}


def load_stream(seed, n_train=CHECKPOINTS[-1]):
    """One long stream per seed. The generator draws points sequentially, so
    its first 2000 points are exactly beta_sweep_rigorous's dataset."""
    X, y, U, _, _, _ = generate_filtered_dataset(K=K, d=D, N=n_train + N_TEST, seed=seed)
    Xa = np.hstack([X, np.ones((len(X), 1))])
    P = Xa.dot(U.T)
    return (Xa[:n_train], y[:n_train], P[:n_train]), (Xa[n_train:], P[n_train:])


def passive_accuracy(Xtr, ytr, n, Xte, kstar):
    Theta, _ = cf.fit_from_gram(*cf.gram(Xtr[:n], ytr[:n], K, REG))
    return float(np.mean(np.argmax(Xte.dot(Theta), axis=1) == kstar))


def run_horizon(train, test, beta, rule):
    """One COAL run over the stream; per-checkpoint metrics."""
    (Xtr, ytr, Ptr), (Xte, Fte) = train, test
    sim = cf.simulate_coal(Xtr, ytr, K, beta, rule=rule, alpha=ALPHA, reg=REG,
                           checkpoints=CHECKPOINTS)
    kstar_tr = np.argmax(Ptr, axis=1)
    kstar_te = np.argmax(Fte, axis=1)
    out, prev = [], 0
    for N in CHECKPOINTS:
        G, B, nq = sim['snapshots'][N]
        Theta, Ainv = cf.fit_from_gram(G, B)          # run_one's final _fit_all()
        M, q = Xte.dot(Theta), cf.leverage(Ainv, Xte)
        cur = cf.coverage_curves(M, q, Fte, [beta], bounds='exact')
        seg = slice(prev, N)
        skipped = ~sim['queried'][seg]
        allskip = ~sim['queried'][:N]
        rec = {'N': N, 'n_queries': int(nq),
               'query_rate': nq / N,
               'segment_query_rate': float(sim['queried'][seg].mean()),
               'joint': float(cur['joint'][0]), 'decision': float(cur['decision'][0]),
               'marginal': float(cur['marginal'][0]),
               'thr_joint': quantile_threshold(cf.joint_statistic(M, q, Fte)),
               'mean_q': float(q.mean()),
               'query_threshold': float(2 * np.sqrt(beta * np.median(q))),
               'skip_error_segment': (float(np.mean(sim['leader'][seg][skipped]
                                                    != kstar_tr[seg][skipped]))
                                      if skipped.any() else None),
               'skip_error_cumulative': (float(np.mean(sim['leader'][:N][allskip]
                                                       != kstar_tr[:N][allskip]))
                                         if allskip.any() else None),
               'n_skipped_segment': int(skipped.sum()),
               'acc': float(np.mean(np.argmax(M, axis=1) == kstar_te)),
               'acc_passive_same_labels': passive_accuracy(Xtr, ytr, nq, Xte, kstar_te),
               'acc_passive_all': passive_accuracy(Xtr, ytr, N, Xte, kstar_te)}
        if rule == 'binsearch':
            bc = cf.coverage_curves(M, q, Fte, [beta], bounds='binsearch', alpha=ALPHA)
            rec['joint_binsearch_bounds'] = float(bc['joint'][0])
            rec['decision_binsearch_bounds'] = float(bc['decision'][0])
        out.append(rec)
        prev = N
    return out


def main():
    t0 = time.perf_counter()
    betas = chosen_betas()
    runs = []
    margin_q = []
    for seed in SEEDS:
        train, test = load_stream(seed)
        margin_q.append(np.quantile(margins(test[1]), [0.25, 0.5, 0.75]).tolist())
        for name, beta in betas.items():
            for rule in RULES:
                ts = time.perf_counter()
                res = run_horizon(train, test, beta, rule)
                runs.append({'seed': seed, 'beta_name': name, 'beta': beta,
                             'rule': rule, 'checkpoints': res})
                last = res[-1]
                print(f"seed {seed} {name:>14} (beta={beta:g}) {rule:>9}: "
                      f"segment query rate at N={last['N']}: "
                      f"{100*last['segment_query_rate']:.1f}%  joint={last['joint']:.3f} "
                      f"decision={last['decision']:.3f}  [{time.perf_counter()-ts:.0f}s]",
                      flush=True)

    # aggregate over seeds
    keys = ('query_rate', 'segment_query_rate', 'joint', 'decision', 'marginal',
            'thr_joint', 'mean_q', 'query_threshold', 'skip_error_segment',
            'skip_error_cumulative', 'acc', 'acc_passive_same_labels',
            'acc_passive_all', 'joint_binsearch_bounds', 'decision_binsearch_bounds',
            'n_queries')
    agg = []
    for name, beta in betas.items():
        for rule in RULES:
            sub = [r for r in runs if r['beta_name'] == name and r['rule'] == rule]
            ent = {'beta_name': name, 'beta': beta, 'rule': rule, 'N': CHECKPOINTS}
            for k in keys:
                if k not in sub[0]['checkpoints'][0]:
                    continue
                vals = np.array([[np.nan if c[k] is None else c[k] for c in r['checkpoints']]
                                 for r in sub], dtype=float)
                ent[k] = np.nanmean(vals, axis=0).tolist()
                ent[k + '_sd'] = np.nanstd(vals, axis=0).tolist()
            agg.append(ent)

    blob = {'meta': dict(K=K, D=D, reg=REG, alpha=ALPHA, seeds=list(SEEDS),
                         checkpoints=CHECKPOINTS, n_test=N_TEST, betas=betas,
                         target=TARGET, runtime_s=round(time.perf_counter() - t0)),
            'test_margin_quartiles': np.mean(margin_q, axis=0).tolist(),
            'summary': agg}
    with open(OUT_JSON, 'w') as f:
        json.dump(blob, f, indent=1)
    print(f"Saved {OUT_JSON}")
    report(blob)
    plot(blob)


def report(blob):
    print(f"\ntrue top-two margin on the test set, quartiles: "
          f"{', '.join(f'{v:.3f}' for v in blob['test_margin_quartiles'])}")
    for e in blob['summary']:
        print(f"\n{e['beta_name']} beta={e['beta']:g}, rule={e['rule']}")
        print(f"{'N':>8} {'seg.query':>9} {'overall':>8} {'thresh':>7} {'joint':>6} "
              f"{'decis':>6} {'95%thr':>7} {'skipErr':>7} {'acc':>6} {'pasSame':>7} {'pasAll':>6}")
        for i, N in enumerate(e['N']):
            se = e['skip_error_segment'][i]
            print(f"{N:>8} {100*e['segment_query_rate'][i]:8.1f}% "
                  f"{100*e['query_rate'][i]:7.1f}% {e['query_threshold'][i]:7.3f} "
                  f"{e['joint'][i]:6.3f} {e['decision'][i]:6.3f} {e['thr_joint'][i]:7.3f} "
                  f"{'   -  ' if np.isnan(se) else f'{se:7.3f}'} {e['acc'][i]:6.3f} "
                  f"{e['acc_passive_same_labels'][i]:7.3f} {e['acc_passive_all'][i]:6.3f}")


def plot(blob):
    S = blob['summary']
    fig, ax = plt.subplots(2, 2, figsize=(14, 10))
    style = {('joint-valid', 'exact'): ('tab:red', '-'),
             ('joint-valid', 'binsearch'): ('tab:red', '--'),
             ('decision-valid', 'exact'): ('tab:blue', '-'),
             ('decision-valid', 'binsearch'): ('tab:blue', '--')}

    def lab(e):
        return f"beta={e['beta']:g} ({e['beta_name']}), {e['rule']}"

    def line(a, key, e, **kw):
        col, ls = style[(e['beta_name'], e['rule'])]
        a.errorbar(e['N'], e[key], yerr=e[key + '_sd'], color=col, ls=ls, marker='o',
                   ms=3.5, lw=1.8, capsize=2, label=kw.pop('label', lab(e)), **kw)

    a = ax[0, 0]
    for e in S:
        line(a, 'segment_query_rate', e)
    a.set_title('Query rate in each doubling segment (N/2, N]')
    a.set_ylabel('fraction of points queried'); a.set_ylim(-0.02, 1.02)

    a = ax[0, 1]
    for e in S:
        line(a, 'joint', e, label=lab(e) + ', joint')
    for e in S:
        if e['rule'] == 'exact':
            col, _ = style[(e['beta_name'], e['rule'])]
            a.plot(e['N'], e['decision'], color=col, ls=':', marker='s', ms=3, lw=1.5,
                   label=f"beta={e['beta']:g}, exact, decision")
    a.axhline(TARGET, color='crimson', ls='--', lw=1)
    a.set_title('Coverage of the fit at N, exact bounds at the run\'s beta')
    a.set_ylabel('coverage on the test set'); a.set_ylim(-0.02, 1.02)

    a = ax[1, 0]
    for e in S:
        line(a, 'skip_error_segment', e)
    a.set_title('Skip error: skipped points whose leader was not Bayes-optimal')
    a.set_ylabel('fraction of skipped points'); a.set_ylim(-0.005, None)

    a = ax[1, 1]
    for e in S:
        if e['rule'] != 'exact':
            continue
        col, _ = style[(e['beta_name'], e['rule'])]
        a.plot(e['N'], e['acc'], color=col, marker='o', lw=2, label=f"active, beta={e['beta']:g}")
        a.plot(e['N'], e['acc_passive_same_labels'], color=col, ls=':', marker='s', lw=1.5,
               label=f"passive, same #labels as beta={e['beta']:g}")
    a.plot(S[0]['N'], S[0]['acc_passive_all'], color='k', lw=1.2, label='passive, all N labelled')
    a.set_title('Accuracy vs Bayes-optimal class (exact rule)')
    a.set_ylabel('test accuracy')

    for a in ax.flat:
        a.set_xscale('log', base=2); a.set_xlabel('stream length N')
        a.grid(True, alpha=0.3, which='both'); a.legend(fontsize=7)
    m = blob['meta']
    fig.suptitle(f"Step 3 - does COAL start saving labels at larger N?   K={m['K']}, d={m['D']}, "
                 f"reg={m['reg']}, alpha={m['alpha']}, {len(m['seeds'])} seeds, "
                 f"test n={m['n_test']}", fontsize=12)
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
