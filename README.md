# COAL

Active learning for contextual bandits with regression oracles: when can a
learner *skip* asking for a label, because its own confidence intervals already
identify the best action?

The query rule, shared by every strategy here, is the possibly-optimal-set test
from Foster et al. 2018 / Krishnamurthy et al. 2019:

    query  iff  |{ k : UCB_k >= max_j LCB_j }| > 1

i.e. ask for the label only when more than one action could still be best.

## Layout

| Folder | Contents |
| --- | --- |
| `coal/` | The algorithms and the synthetic data generator |
| `experiments/` | One runnable script per experiment |
| `results/` | What those scripts write: a `.json` with the numbers and a `.png` figure, named after the script |
| `docs/` | Notes on the paper |
| `oracle_cb/` | Inherited code, with its own `data/`, `results/`, `figs/` and `logs/`. It runs, but see *Rough edges* |

COAL descends from [akshaykr/oracle_cb](https://github.com/akshaykr/oracle_cb)
and reuses only `Incremental.IncrementalLinearRegression` from it.

## Setup

    python -m pip install -r requirements.txt

Tested on Python 3.13.17 with numpy 2.5.5, scipy 1.18.1, scikit-learn 1.9.1,
matplotlib 3.11.2. **No configuration step** — every path is derived from the
scripts' own location, so the checkout works wherever it lives, whatever the
folder is called, and from any working directory. Only cluster runs need
`oracle_cb/settings.py` edited; see below.

## COAL

### Core (`coal/`)

| File | Role |
| --- | --- |
| `coal_common.py` | `COALBase` — K per-class ridge regressors, buffers, fitting, the `_should_query` rule |
| `coal_passive.py` | `PassiveCOAL` — always queries (the baseline) |
| `coal_cheat.py` | `CheatCOAL` — closed-form interval, free `delta` hyperparameter |
| `coal_rigorous.py` | `RigorousCOAL` — Algorithm 3 (BINSEARCH) from Foster et al. 2018, with either the Theorem 2 `eps_m` schedule or a flat `beta` |
| `coal_closed_form.py` | Closed forms of every BINSEARCH quantity for the linear class, and an exact replay of the COAL loop — ground truth for the above, and fast enough for long horizons |
| `difficulty.py` | Margin between the top two true class probabilities |

Each subclass implements only `_get_ucb_lcb`; everything else is shared.

Cheat vs rigorous is the central comparison. Cheat's `delta` is a tuned free
parameter — cheap and fast-shrinking, but not provably calibrated. Rigorous
derives its radius from the paper and pays for it in interval width.
For this linear class the two compute the same interval for the same radius
(see below), so the comparison is really between ways of choosing the radius.

### Synthetic data

Crammer and Gentile (ICML 2011) linear multiclass model,
`P(y=a|x) = u_a . [x,1]`, built so class probabilities sum to 1 by construction
with no softmax anywhere.

`experiment_linear_synthetic_filtered.py` generates it. It rejects any `x` with
a negative raw probability, so the true model stays exactly linear everywhere.

Features are augmented with a constant 1 throughout (`x -> [x,1]`), because
`IncrementalLinearRegression` fits through the origin and otherwise cannot
represent the true model's `1/K` intercept. This matters: without it, joint
coverage at `delta` = 1 is 0.000; with it, 0.950 ± 0.038 (K=5, d=20, 10 seeds).

### Running things (`experiments/`)

    python experiments/beta_sweep_rigorous.py           # run it
    python experiments/beta_sweep_rigorous.py --load    # only redraw the figure

Scripts are standalone — run them directly, there is no driver. Each prints its
numbers and, except where noted, writes a `.json` and a `.png` to `results/`.
Running one **overwrites those files**. The ones marked † accept `--load`, which
redraws the figure from the saved `.json` without rerunning.

Data and algorithms are seeded, so a rerun reproduces the saved numbers up to
floating-point rounding (runtimes aside). Four scripts read saved
results of others, so to rebuild everything from scratch, run them in this order:
`beta_sweep_rigorous.py`, then `fixed_history_coverage.py` and
`adaptivity_study.py`, then `horizon_study.py` and `tighter_query_rule.py`. The
rest are independent.

| Script | Question | Time |
| --- | --- | --- |
| `fixed_history_coverage.py` † | Which `beta` gives valid intervals, with the history held fixed? | ~10–15 min |
| `beta_sweep_rigorous.py` † | How does the query rate change with `beta`? (coverage, width and saturation are in the JSON) | ~8 min |
| `adaptivity_study.py` † | Do actively collected labels need a larger `beta` than passive ones? | ~1 min |
| `horizon_study.py` † | Does the query rate fall at larger N, and does coverage hold? | ~5 min |
| `d_comparison_fixed_delta.py` † | How do the dimension d and the number of classes K change the picture? Writes `d_comparison.*` | ~1 min on 10 cores |
| `mnist_experiment.py` | Passive vs rigorous on real data, K=10, T=60000, flat `beta`. JSON only | long; try `--train 5000` first |
| `pareto_frontier_test.py` | Is the oracle's loss-vs-deviation trade-off correct? Figure only | seconds |
| `skip_bands_diagram.py` | What do the intervals behind each skipped label look like? One seed, illustration only. Figure only | seconds |
| `coal/coal_closed_form.py` | Self-check: the oracle, BINSEARCH and the whole loop against the closed form. JSON only | ~3–5 min |
| `alpha_sweep_rigorous.py` † | Does the valid `beta` window depend on BINSEARCH's precision `alpha`? | ~5 min |
| `tighter_query_rule.py` | The exact joint-version-space query rule vs COAL's interval rule | ~1 min |

Error bars are **mean ± std over seeds**, not over test points: a seed redraws
the data and refits the model, so the seed is the independent unit.

`mnist_experiment.py` downloads MNIST through `fetch_openml` on first run and is
by far the most expensive script here: `_fit_all()` does a full batch refit every
10 queries, which is `O(T^2 d^2)` overall if most labels are queried. Its default
`beta` = 1 is not calibrated for MNIST. The full run has not been done with the
flat `beta`.

`docs/foster_experiments_section.md` summarizes Foster et al.'s own Section 5 —
notably that the paper does *not* use its theoretical `beta_m` schedule in the
experiments, but tunes a single flat constant instead.

Earlier `delta`, d and K sweeps, single-seed diagnostics and timing scripts were
removed because the scripts above cover the same questions. They are in git
history at commit `18a0f74`.

### Is rigorous mode's uncertainty valid?

What the scripts above found, at K=5, d=20 unless stated:

- The Theorem 2 `eps_m` schedule asks for `beta` = 331–2979 (T=480) against a
  valid ceiling of 32, so every bound saturates and every interval is the
  trivial [-1, 2]. Rigorous-mode results that used the schedule are vacuous.
- For the ridge-regularised linear class the version space is an ellipsoid and
  the bounds are closed-form, `theta_hat'x ± sqrt(beta * x'Ainv x)` — the
  interval `CheatCOAL` computes with `delta = beta`. BINSEARCH matches it to
  within `alpha` except for bounds on the verge of saturation, using 3 to 13
  oracle calls per bound.
- With the history fixed, BINSEARCH's joint coverage reaches 95% at
  `beta` = 1.01 ± 0.22 (Gaussian theory for the exact interval: 1.00).
  Keeping the best class in the possibly-optimal set, which is all the query
  rule needs, takes only `beta` = 0.13.
- Actively collected histories need about 25–35% more `beta` for 95% joint
  coverage at query rates of 42% or less (the price of adaptivity), and none
  at full querying.
- At `beta` = 1 the query rate falls with N — 38% in the latest segment at
  N = 204,800 — while joint coverage stays at 0.945–0.974. But at a matched
  number of labels the active learner is no more accurate than a passive one
  (within ±0.005): the rule stops asking, it does not ask better questions.
- The exact joint-version-space rule queries about 19% less (it is the
  interval rule at `beta/2`), again with no accuracy gain per label.
- BINSEARCH's precision `alpha` does not change the valid `beta` window at or
  below 0.03; at 0.1 the intervals undercover at `beta` = 1.
- The valid `beta` depends on K but not noticeably on d. At `beta` = 1 and d = 20,
  joint coverage is 0.855 for K=2, 0.898 for K=3 and 0.949 for K=5, so fewer
  classes need a larger `beta`. Interval width grows with d.

## The inherited code (`oracle_cb/`)

Run it from inside its folder; its output paths are relative.

    cd oracle_cb
    python Semibandits.py --T 200 --dataset mq2008 --alg lin --param 0.1

Writes rewards, held-out validation and timing to
`oracle_cb/results/<dataset>_T=<T>_L=1_e=0.0/`. It is **not seeded**, so two runs
give different rewards, and it skips a run whose output file already exists.

- `--alg` is one of `lin` (LinUCB), `eps` (epsilon-greedy), `mini` (MiniMonster),
  `rucb` (RegressorUCB). `--learning_alg` is one of `lin`, `tree`, `gb2`, `gb5`,
  `gb5fast`. `--param` is the algorithm's scalar hyperparameter; `--I` is the
  iteration index used in output filenames.
- **`--L` no longer exists.** It is commented out of the parser and hard-coded to
  `Args.L = 1`. `experiments.txt` still shows `--L 3`, which now fails as an
  unrecognized argument.
- `--dataset` accepts `mq2008`, `mq2007`, `mslr`, `mslrsmall`, `mslr30k`,
  `yahoo`, `xor`, `static_linear`. Only `mq2008`, `xor` and `static_linear` work
  out of the box; the rest need data files that are not in this repo.

## Data (`oracle_cb/data/`)

Only the inherited code reads these files; the COAL experiments generate their
own data.

**`MQ2008_train.npz` and `MQ2008_val.npz` are synthetic, not real
LETOR MQ2008.** They are the output of `generate_synthetic_mq2008.py`: 800 train
and 200 validation queries, 40 docs, 47 features, relevances binned by quartile
from a planted linear scoring function. Real MQ2008 has 46 features. Both files
and the generator landed in the same commit. So anything measured on
`--dataset mq2008` is measured against a planted linear signal, not real
relevance judgements.

Regenerate them with:

    python oracle_cb/generate_synthetic_mq2008.py

Two dead files were removed from the old top-level `data/` and are recoverable
from git history if ever wanted: `MQ2008.rar`, which was not an archive at all but 1.3 KB of HTML
from a failed download, and `pendigits.npz`, which no code referenced (the
`letter` iterator that would have consumed it is commented out at
`Simulators.py:370`).

For the real MSLR-WEB30K and Yahoo LTR datasets, `PreloadMSLR.py` and
`PreloadYahoo.py` still exist and expect raw data under `settings.DATA_DIR`
(`mslr/`, `yahoo/`), named as `ContextIterators.py` expects. Neither path has
been exercised recently.

## Running on a cluster

From inside `oracle_cb/`, uncomment and fill in `REMOTE_PATH_TO_PYTHON` and `REMOTE_BASE_DIR` in
`settings.py` — `parallel.py` and `remote_job.py` read them and raise
`AttributeError` while they stay commented out. Then:

    python parallel.py | parallel -S <threads>/<login>@<server>

Memory-bound rather than CPU-bound; roughly 4 jobs per machine.

## Rough edges

Known and unfixed. Worth reading before trusting a number or extending a path.

**Performance**

- The K per-class regressors are all fit on the *same* design matrix — every
  query appends the same `x` to all K buffers — so `fast_fit` recomputes an
  identical `X.T @ X` and an identical `pinv` K times. One shared `A`/`Ainv` with
  K distinct `b` vectors would cut fitting time and memory by roughly K.
- `coal_common.fast_fit` assigns `IncrementalLinearRegression`'s internals from
  outside the class; it belongs as a method on it.
- `la.pinv` (SVD) is used where `A` is positive definite whenever `reg > 0`, so a
  Cholesky solve would serve.

**Correctness**

- `Incremental.fit_incremental`'s `past_mse` is wrong; `coal_rigorous.py`'s
  docstring records the verification. `coal_rigorous` routes around it by
  evaluating the loss directly against stored data, but
  `Semibandits.RegressorUCB._binary_search` still relies on it. Latent only
  because `init()` sets `self.cheat = True`.
- `RegressorUCB.get_action` passes `self.prec` (0.001) to `pred_range`, whose
  second argument is `delta`. `self.radius` (0.01) goes unused.
- `Semibandits.py:389` drops into `from IPython import embed; embed()` when
  `r_upper < r_lower`, which hangs an unattended run instead of failing it.
- Models refit only every 10 queries, so an accuracy reading can be up to 9
  queries stale.
- `COALBase.predict` scores unfit models 0.0 and `argmax` breaks ties toward
  index 0, biasing cold-start predictions to class 0.

**Dead or broken**

- `scipy.misc.comb` and `scipy.misc.factorial` have been removed from SciPy, so
  `Util.mixture_decomp` and `Logger.py:31` raise `AttributeError` when called
  (they still *import* fine, which is why this is easy to miss). `scipy.misc`
  itself goes away in SciPy 2.0. This reaches `Evaluators.py`, `OfflineExp.py`
  and `RegretExp.py`.
- `LearningAlgs.py` imports `keras`, which is not a dependency. Nothing imports
  `LearningAlgs`.
- `Semibandits2.py` is a near-duplicate of `Semibandits.py` (452-line diff; adds
  an `Experiment` pickle class and `--outdir`/`--name`, comments out
  `update_confidence`). Nothing imports it and nothing records which is
  canonical.
- `plotting_script.py` has a hard-coded `./results/mslr30k_T=12000_L=1_e=0.0/`
  and fails at import time without it.
- No tests. `fast_fit`, `_binsearch_algorithm3` and `_should_query` are small,
  pure and cheap to pin down.

## License

See `LICENSE`.
