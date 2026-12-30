"""
Step 4 of the controlled study: the tighter query rule.

COAL asks for a label when |{k : UCB_k >= max_j LCB_j}| > 1. Each UCB and LCB
spends the WHOLE budget beta on one class, but no single model in the version
space attains UCB_k and LCB_j at once. The version space is one joint set,

    sum_k (theta_k - theta_hat_k)' A (theta_k - theta_hat_k) <= beta,

(R is separable across classes), and the exact question is whether ONE model
inside it makes some non-leader the argmax. With the shared design matrix
(all K classes see the same x's, so one A and one q for every class), the
cheapest way to promote the runner-up is to split the budget between it and
the leader, which gives

    interval rule (current):  query iff margin <= 2*sqrt(beta*q) = sqrt(4 beta q)
    joint rule (exact):       query iff margin <= sqrt(2 beta q)

so the joint rule at beta makes EXACTLY the interval rule's decisions at
beta/2 (checked here decision by decision). It is valid whenever f* lies in
the joint version space -- the kind of guarantee the paper's analysis gives
(f* inside the version space with high probability). With an empirically
tuned beta that guarantee is not what was calibrated: step 1
calibrated per-point interval coverage, so this script measures the cost of
the tighter rule directly -- skip error (skipped points whose leader was not
the Bayes-optimal class), decision coverage under each rule's own set, and
accuracy per label -- against the labels it saves.

Uses the same streams, betas and checkpoints as horizon_study.py.
Writes results/tighter_query_rule.json and .png. Run: python experiments/tighter_query_rule.py (~1 min).
"""

import json
import time

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from repo_paths import result
import coal_closed_form as cf
from horizon_study import (K, REG, ALPHA, CHECKPOINTS, SEEDS, TARGET,
                           chosen_betas, load_stream, passive_accuracy)

OUT_JSON, OUT_PNG = result('tighter_query_rule.json'), result('tighter_query_rule.png')
RULES = ('exact', 'joint')


def run(train, test, beta, rule):
    (Xtr, ytr, Ptr), (Xte, Fte) = train, test
    sim = cf.simulate_coal(Xtr, ytr, K, beta, rule=rule, alpha=ALPHA, reg=REG,
                           checkpoints=CHECKPOINTS)
    kstar_tr, kstar_te = np.argmax(Ptr, axis=1), np.argmax(Fte, axis=1)
    out, prev = [], 0
    for N in CHECKPOINTS:
        G, B, nq = sim['snapshots'][N]
        Theta, Ainv = cf.fit_from_gram(G, B)
        M, q = Xte.dot(Theta), cf.leverage(Ainv, Xte)
        cur = cf.coverage_curves(M, q, Fte, [beta], bounds='exact')
        seg = slice(prev, N)
        sk = ~sim['queried'][seg]
        out.append({
            'N': N, 'n_queries': int(nq), 'query_rate': nq / N,
            'segment_query_rate': float(sim['queried'][seg].mean()),
            'skip_error_segment': (float(np.mean(sim['leader'][seg][sk] != kstar_tr[seg][sk]))
                                   if sk.any() else None),
            # decision coverage under the rule's OWN possibly-optimal set
            'decision_own': float(cur['decision' if rule == 'exact' else 'decision_joint'][0]),
            'joint': float(cur['joint'][0]),
            'acc': float(np.mean(np.argmax(M, axis=1) == kstar_te)),
            'acc_passive_same_labels': passive_accuracy(Xtr, ytr, nq, Xte, kstar_te)})
        prev = N
    return out, sim['queried']


def main():
    t0 = time.perf_counter()
    betas = chosen_betas()
    runs, equiv = [], []
    for seed in SEEDS:
        train, test = load_stream(seed)
        for name, beta in betas.items():
            masks = {}
            for rule in RULES:
                res, masks[rule] = run(train, test, beta, rule)
                runs.append({'seed': seed, 'beta_name': name, 'beta': beta,
                             'rule': rule, 'checkpoints': res})
            # joint rule at beta vs interval rule at beta/2: same decisions?
            half = cf.simulate_coal(train[0], train[1], K, beta / 2, rule='exact',
                                    alpha=ALPHA, reg=REG)['queried']
            equiv.append({'seed': seed, 'beta': beta,
                          'differing_decisions': int(np.sum(half != masks['joint'])),
                          'steps': int(len(half))})
            e = runs[-1]['checkpoints'][-1]; x = runs[-2]['checkpoints'][-1]
            print(f"seed {seed} beta={beta:g}: last-segment query rate exact "
                  f"{100*x['segment_query_rate']:.1f}% vs joint {100*e['segment_query_rate']:.1f}%; "
                  f"joint==exact(beta/2) mismatches: {equiv[-1]['differing_decisions']}  "
                  f"[{time.perf_counter()-t0:.0f}s]", flush=True)

    keys = ('query_rate', 'segment_query_rate', 'skip_error_segment', 'decision_own',
            'joint', 'acc', 'acc_passive_same_labels', 'n_queries')
    agg = []
    for name, beta in betas.items():
        for rule in RULES:
            sub = [r for r in runs if r['beta_name'] == name and r['rule'] == rule]
            ent = {'beta_name': name, 'beta': beta, 'rule': rule, 'N': CHECKPOINTS}
            for k in keys:
                v = np.array([[np.nan if c[k] is None else c[k] for c in r['checkpoints']]
                              for r in sub], dtype=float)
                ent[k] = np.nanmean(v, axis=0).tolist()
                ent[k + '_sd'] = np.nanstd(v, axis=0).tolist()
            agg.append(ent)
        # paired accuracy difference, joint - exact, at every checkpoint
        ex = [r for r in runs if r['beta_name'] == name and r['rule'] == 'exact']
        jo = [r for r in runs if r['beta_name'] == name and r['rule'] == 'joint']
        d = np.array([[cj['acc'] - ce['acc'] for cj, ce in zip(rj['checkpoints'], re['checkpoints'])]
                      for rj, re in zip(jo, ex)])
        agg.append({'beta_name': name, 'beta': beta, 'rule': 'joint-minus-exact',
                    'N': CHECKPOINTS, 'acc_diff': d.mean(axis=0).tolist(),
                    'acc_diff_sd': d.std(axis=0).tolist()})

    blob = {'meta': dict(K=K, reg=REG, alpha=ALPHA, seeds=list(SEEDS), betas=betas,
                         checkpoints=CHECKPOINTS, target=TARGET,
                         runtime_s=round(time.perf_counter() - t0)),
            'equivalence_joint_vs_interval_half_beta': equiv,
            'summary': agg}
    with open(OUT_JSON, 'w') as f:
        json.dump(blob, f, indent=1)
    print(f"Saved {OUT_JSON}")
    report(blob)
    plot(blob)


def report(blob):
    eq = blob['equivalence_joint_vs_interval_half_beta']
    print(f"\njoint(beta) vs interval(beta/2): {sum(e['differing_decisions'] for e in eq)} "
          f"differing decisions over {len(eq)} runs x {eq[0]['steps']} steps")
    S = [e for e in blob['summary'] if e['rule'] in RULES]
    D = {e['beta_name']: e for e in blob['summary'] if e['rule'] == 'joint-minus-exact'}
    for name in dict.fromkeys(e['beta_name'] for e in S):
        ex = next(e for e in S if e['beta_name'] == name and e['rule'] == 'exact')
        jo = next(e for e in S if e['beta_name'] == name and e['rule'] == 'joint')
        print(f"\n{name} (beta={ex['beta']:g}):  exact | joint")
        print(f"{'N':>8} {'seg.query':>17} {'skip err':>15} {'decision(own)':>15} "
              f"{'accuracy':>15} {'acc j-e':>14} {'labels':>15}")
        for i, N in enumerate(ex['N']):
            def f(v):
                return '   -  ' if np.isnan(v) else f'{v:6.3f}'
            print(f"{N:>8} {100*ex['segment_query_rate'][i]:7.1f}% {100*jo['segment_query_rate'][i]:7.1f}% "
                  f"{f(ex['skip_error_segment'][i])} {f(jo['skip_error_segment'][i])} "
                  f"{ex['decision_own'][i]:6.3f} {jo['decision_own'][i]:6.3f}   "
                  f"{ex['acc'][i]:6.3f} {jo['acc'][i]:6.3f} "
                  f"{D[name]['acc_diff'][i]:+7.3f}+-{D[name]['acc_diff_sd'][i]:.3f} "
                  f"{ex['n_queries'][i]:7.0f} {jo['n_queries'][i]:7.0f}")


def plot(blob):
    S = [e for e in blob['summary'] if e['rule'] in RULES]
    col = {'joint-valid': 'tab:red', 'decision-valid': 'tab:blue'}
    ls = {'exact': '-', 'joint': '--'}
    fig, ax = plt.subplots(2, 3, figsize=(18, 10))

    def lab(e):
        return f"beta={e['beta']:g}, {'interval' if e['rule'] == 'exact' else 'joint'} rule"

    for a, key, title, ylab in (
            (ax[0, 0], 'segment_query_rate', 'Query rate in each doubling segment', 'fraction queried'),
            (ax[0, 1], 'skip_error_segment', 'Skip error (leader not Bayes-optimal)', 'fraction of skipped points'),
            (ax[0, 2], 'decision_own', "Decision coverage under the rule's own set", 'coverage')):
        for e in S:
            a.errorbar(e['N'], e[key], yerr=e[key + '_sd'], color=col[e['beta_name']],
                       ls=ls[e['rule']], marker='o', ms=3.5, lw=1.8, capsize=2, label=lab(e))
        a.set_title(title); a.set_ylabel(ylab)
    ax[0, 2].axhline(TARGET, color='crimson', ls=':', lw=1)

    a = ax[1, 0]
    for e in S:
        a.plot(e['N'], e['acc'], color=col[e['beta_name']], ls=ls[e['rule']], marker='o',
               ms=3.5, lw=1.8, label=lab(e))
    a.set_title('Test accuracy vs Bayes-optimal class'); a.set_ylabel('accuracy')

    a = ax[1, 1]
    for e in S:
        a.plot(e['N'], e['n_queries'], color=col[e['beta_name']], ls=ls[e['rule']],
               marker='o', ms=3.5, lw=1.8, label=lab(e))
    a.plot(S[0]['N'], S[0]['N'], color='k', lw=1, label='passive (every point)')
    a.set_yscale('log', base=2)
    a.set_title('Labels used'); a.set_ylabel('labels queried')

    a = ax[1, 2]
    for e in S:
        a.plot(e['n_queries'], e['acc'], color=col[e['beta_name']], ls=ls[e['rule']],
               marker='o', ms=3.5, lw=1.8, label=lab(e))
        a.plot(e['n_queries'], e['acc_passive_same_labels'], color=col[e['beta_name']],
               ls=':', lw=1, alpha=0.7)
    a.set_xscale('log', base=2)
    a.set_title('Accuracy per label (dotted: passive, same labels)')
    a.set_xlabel('labels queried'); a.set_ylabel('accuracy')
    for a in ax.flat:
        if a is not ax[1, 2]:
            a.set_xscale('log', base=2); a.set_xlabel('stream length N')
        a.grid(True, alpha=0.3, which='both'); a.legend(fontsize=7.5)
    eq = blob['equivalence_joint_vs_interval_half_beta']
    m = blob['meta']
    fig.suptitle(f"Step 4 - joint-version-space query rule vs COAL's interval rule   "
                 f"({len(m['seeds'])} seeds; joint(beta) vs interval(beta/2): "
                 f"{sum(e['differing_decisions'] for e in eq)} differing decisions)", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=140)
    print(f"Saved {OUT_PNG}")


if __name__ == '__main__':
    main()
