"""
Rigorous mode -- Algorithm 3 (BINSEARCH), matching Foster et al. 2018
("Practical Contextual Bandits with Regression Oracles").

Two ways to set the version-space radius beta:

  - the paper's own eps_m epoch schedule (Theorem 2), via eff_radius_paper();
  - a flat, swept beta, passed as `beta=` -- which is what the paper's own
    Section 5 actually does ("we set beta_m = beta for all m and tune beta").

Either way beta is a RAW, UNNORMALIZED sum-of-squares budget, in the same units
as BINSEARCH's own R(f) (see _oracle_call), not a per-round average.
"""

import numpy as np

from coal_common import COALBase


class VersionSpaceSaturated(AssertionError):
    """
    Raised when BINSEARCH's version space is the entire model class.

    The condition is `plateau <= beta`, where the plateau is the excess
    empirical loss at the constrained optimum f(x,a) = r -- the most the
    budget could ever be asked to absorb. When it holds, some f matches the
    sentinel exactly while staying within budget, so High = r, nothing is
    excluded, and the interval carries no information about f*.

    The plateau depends on the data and not on beta, so this condition is
    MONOTONE in beta, as it must be: a larger budget can only make the
    version space larger. An earlier version tested excess(w_H) <= beta at
    the finite w_H = beta/alpha instead, which is not monotone and fired
    spuriously at small beta -- see the note in _binsearch_algorithm3 and
    pareto_frontier_test.py.
    """


class RigorousCOAL(COALBase):
    """
    Parameters
    ----------
    strict_version_space : if True (default), a bound that cannot be earned
        raises instead of silently returning the trivial sentinel --
        VersionSpaceSaturated when the version space is the whole model
        class, or a bare AssertionError ("INVARIANT VIOLATED") when the raw
        excess comes out negative, which since R(f) gained the ridge penalty
        should be unreachable. Set False to count them instead, in
        n_saturated and n_negative; the sweeps need the counts rather than
        the exceptions.
    """

    def __init__(self, *args, strict_version_space=True, **kwargs):
        # Set before super().__init__, which calls _reset().
        self.strict_version_space = strict_version_space
        super().__init__(*args, **kwargs)

    def _reset(self):
        super()._reset()
        self.n_bounds = 0          # BINSEARCH calls made (2 per class per decision)
        self.n_saturated = 0       # of those, how many saturated (plateau <= beta)
        self.n_negative = 0        # of those, how many had excess < 0

    @property
    def saturation_rate(self):
        """Fraction of BINSEARCH calls whose version space was the whole class."""
        return self.n_saturated / self.n_bounds if self.n_bounds else float('nan')

    @property
    def negative_rate(self):
        """Fraction of BINSEARCH calls whose excess came out negative. Impossible
        by construction now that R(f) includes the ridge penalty, so a nonzero
        rate means R(f) and the oracle's objective have gone out of sync."""
        return self.n_negative / self.n_bounds if self.n_bounds else float('nan')

    @property
    def trivial_rate(self):
        """Fraction of BINSEARCH calls that returned the trivial sentinel, either way."""
        if not self.n_bounds:
            return float('nan')
        return (self.n_saturated + self.n_negative) / self.n_bounds

    def _oracle_call(self, model, x, r, w):
        """
        f <- argmin_{f~} R(f~, w),  z <- f(x,a)

        Uses the Sherman-Morrison update from IncrementalLinearRegression
        (verified correct: theta_new/pred match a from-scratch weighted
        refit exactly at every weight tested). But computes R(f) by DIRECT
        evaluation against the stored (model.X, model.y), rather than
        trusting fit_incremental's own 'past_mse' shortcut, which is a
        separate, confirmed-wrong formula (verified: at w=0 it returns 13.19
        instead of the true Rmin=10.61 on a toy fit, and stays off by a
        growing amount at every other w tested).

        TWO conventions matter here, and both were wrong before:

        1. WEIGHT. Step 4 of Algorithm 3 defines
               R~(f, w) = R(f) + (w/2)*(f(x,a) - r)^2
           so the weight placed on the probe point is w/2, not w. This code
           previously used w, which is a factor-2 reparametrisation of the
           search variable -- harmless for the bisection itself, since w is
           searched over, but it silently rescaled the relationship between
           the paper's closed-form w_H = beta/alpha (step 5) and the actual
           weight applied, and so shifted every beta-dependent result.

        2. PENALTY. R(f) now INCLUDES reg*||theta||^2, i.e. it is the exact
           objective this oracle minimises. Previously R(f) was the raw sum
           of squares while theta came from the ridge normal equations
           (A = reg*I + X'X), so Rmin = R(f_L) was the raw loss *evaluated
           at* the ridge solution rather than the minimum of the quantity it
           was the reference point for. That let R(f) < Rmin -- a negative
           "excess" -- for f that partially undo the ridge shrinkage. With
           the penalty included, f_L is the true argmin of exactly this
           expression, so R(f) >= Rmin for every f in the class by
           definition, and the excess is non-negative by construction.

        Returns (z, R_f).
        """
        w_eff = 0.5 * w          # step 4: the weight is w/2
        z_vec = model.Ainv.dot(x)
        Ainv_new = model.Ainv - w_eff * np.outer(z_vec, z_vec) / (1 + w_eff * x.dot(z_vec))
        b_new = model.b + w_eff * x * r
        theta_new = Ainv_new.dot(b_new)
        z = theta_new.dot(x)
        # Raw sum over H, unnormalized (step 3), PLUS the ridge penalty the
        # oracle actually minimises -- see note 2 above.
        R_f = float(np.sum((model.X.dot(theta_new) - model.y) ** 2)
                    + model.reg * theta_new.dot(theta_new))
        return z, R_f

    def _binsearch_algorithm3(self, model, x, bound_type, radius, prec):
        """
        Faithful port of Algorithm 3 (BINSEARCH), Foster et al. 2018, page 4.

        Paper's inputs -> ours: radius == beta, prec == alpha.

        Steps, verbatim:
          2: r = 2 if HIGH else -1
          3: R(f) := sum over history of (f(x',a')-r')^2
          4: R~(f,w) := R(f) + (w/2)*(f(x,a)-r)^2
          5: wL <- 0, wH <- beta/alpha              <- closed form, NOT a doubling search
          6: fL <- argmin R~(f,wL), zL <- fL(x,a)
          7: fH <- argmin R~(f,wH), zH <- fH(x,a)
          8: Rmin <- R(fL)
          9: Delta <- alpha*beta/(r-zL)^3            <- second stopping threshold, not an
                                                         initial-weight device (see below)
          10: while |zH-zL|>alpha and |wH-wL|>Delta:
          11:   w <- (wH+wL)/2
          12:   f <- argmin R~(f,w), z <- f(x,a)
          13:   if R(f) >= Rmin+beta: wH<-w, zH<-z
          15:   else:                 wL<-w, zL<-z
          19: return zH

        Step 9's Delta is what bounds the number of oracle calls to
        O(log(1/alpha)): without it, the z-only convergence test could loop
        forever if z barely moves as w changes. Its magnitude is what
        matters (it's a threshold on |wH-wL|, which is always >= 0), so we
        take abs() -- (r-zL)^3 can be negative (e.g. LOW: r=-1, zL>=0) and
        the paper's derivation implicitly assumes the positive form.

        Branch direction at 13/15 matches the box exactly: R(f) exceeding
        budget -> w is "too constraining" -> becomes the new wH.
        """
        r = 2.0 if bound_type == 'HIGH' else -1.0

        # Sherman-Morrison update loses precision past ~1e14-1e15 (w*x.z terms
        # overwhelm float64's ~15-17 significant digits, causing catastrophic
        # cancellation). Cap wH well inside the numerically stable region;
        # beta/alpha can be huge (eff_radius in the hundreds / prec=0.01).
        # The cap is on w, while the applied weight is w/2, so the effective
        # ceiling is 5e9 -- conservative, deliberately.
        W_NUMERICAL_SAFE_MAX = 1e10

        wL = 0.0
        zL, Rmin = self._oracle_call(model, x, r, wL)   # step 6, 8: Rmin <- R(fL)

        wH = min(radius / prec, W_NUMERICAL_SAFE_MAX)   # step 5: wH <- beta/alpha, closed form
        zH, R_wH = self._oracle_call(model, x, r, wH)   # step 7

        # The excess empirical loss the bisection is supposed to bracket. The
        # whole algorithm presumes this breaks the beta budget at w_H; if it
        # does not, nothing in the model class has been ruled out.
        #
        # Since R(f) now includes the ridge penalty (see _oracle_call), f_L is
        # the true argmin of R over the class and this is non-negative BY
        # CONSTRUCTION. The clamp below is retained from Semibandits.py's
        # max(past_mse - min_mse, 0) only as a float-noise guard; n_negative
        # counts any breach, and should stay 0. A nonzero n_negative means the
        # R(f)/oracle-objective correspondence has been broken again.
        raw_excess = R_wH - Rmin
        tol = 1e-8 * max(1.0, abs(Rmin))
        self.n_bounds += 1
        if raw_excess < -tol:
            self.n_negative += 1
            assert not self.strict_version_space, (
                f"INVARIANT VIOLATED: R(f_H) - Rmin = {raw_excess:.6g} < 0 "
                f"beyond tolerance {tol:.3g}, but R(f) includes the ridge "
                f"penalty, so Rmin must be the true minimum of R over the "
                f"class. R(f) and the oracle's objective have gone out of "
                f"sync -- check _oracle_call."
            )
            # Return here so n_negative and n_saturated stay DISJOINT: without
            # it the clamped 0 falls through into `excess <= radius`, which is
            # true for every radius > 0, and the call lands in both counters --
            # inflating trivial_rate above 1. The sentinel is the right answer
            # either way, since a broken invariant cannot earn a bound.
            return r
        ctx = (f"(w_H = {wH:.6g}, beta = {radius:.6g}, alpha = {prec:.6g}, "
               f"bound = {bound_type}, |H| = {model.n}, reg = {model.reg:.6g})")

        # SATURATION, measured correctly. There used to be an early exit here
        # returning the sentinel whenever excess(w_H) <= beta. That test is
        # wrong, and the paper's main-text Algorithm 3 has no early exit at
        # all. Two reasons:
        #
        #   1. w_H = beta/alpha is a CONVERGENCE guarantee (step 5), not a
        #      saturation test. From the optimality of f_w against the true
        #      maximiser, non-convergence (z_w < High - alpha) forces
        #      w <= beta/alpha, so any w > beta/alpha puts z within alpha of
        #      High. (The argument needs (r - z_w) + (r - High) >= 2, i.e. the
        #      sentinel well above High; within ~1% of saturation the gap
        #      reaches ~2*alpha -- measured by coal_closed_form.py's self-check.)
        #      It says nothing about whether the version space is the whole
        #      class.
        #   2. If excess(w_H) <= beta then f_{w_H} is FEASIBLE, so
        #      z(w_H) <= High; combined with (1), z(w_H) is in
        #      [High - alpha, High] -- i.e. it is the answer. Returning the
        #      sentinel instead threw away a correct bound. Measured: at
        #      beta=2^-10 the exit returned UCB=2.0 where the correct value
        #      was 0.0467.
        #
        # The real condition is `plateau <= beta`, where the plateau is the
        # excess at the constrained optimum f(x,a) = r. It depends on the
        # data, not on beta, so it is monotone in beta as it must be -- the
        # old test was not, which produced a spurious low-beta saturation arm
        # in the sweep. See pareto_frontier_test.py.
        _, R_plateau = self._oracle_call(model, x, r, W_NUMERICAL_SAFE_MAX)
        plateau = max(R_plateau - Rmin, 0.0)
        if plateau <= radius:
            self.n_saturated += 1
            if self.strict_version_space:
                raise VersionSpaceSaturated(
                    f"version space is the entire model class: the excess at "
                    f"the constrained optimum (f(x,a) = r) is only "
                    f"{plateau:.6g} <= beta = {radius:.6g} {ctx}, so some f "
                    f"matches the sentinel r = {r} exactly while staying "
                    f"within budget and High = r. beta exceeds what this "
                    f"history can rule out."
                )

        denom = (r - zL) ** 3
        Delta = abs(prec * radius / denom) if denom != 0 else 0.0   # step 9

        bisect_iters = 0
        while abs(zH - zL) > prec and abs(wH - wL) > Delta and bisect_iters < 200:  # step 10 + safety cap
            w = (wH + wL) / 2.0                                     # step 11
            z, R_f = self._oracle_call(model, x, r, w)               # step 12
            # Same clamp as above. Equivalent to the unclamped test for any
            # radius > 0 (a negative excess fails both), written this way so
            # the comparison is against a non-negative excess throughout.
            if max(R_f - Rmin, 0.0) >= radius:                       # step 13: budget exceeded
                wH, zH = w, z                                        # -> lower the known-unsafe ceiling
            else:
                wL, zL = w, z                                        # -> raise the known-safe floor
            bisect_iters += 1

        return zH                                                    # step 19

    def _epoch_of(self, t):
        """Doubling epoch schedule (paper, Sec 3): epoch m begins at time 2^(m-1).
        Returns the largest m with 2^(m-1) <= t."""
        m = 1
        while 2 ** m <= t:
            m += 1
        return m

    def eff_radius_paper(self, T, delta=0.05):
        """
        Exact eps_m schedule from Theorem 2 (Foster et al. 2018):
            eps_m = (M-m+1)*C / (tau_m-1),   C = 16*log(2|G|*K*T^2/delta)
        where m is the current epoch (doubling schedule), tau_m=2^(m-1) is
        the epoch's start time, and M = total epochs for horizon T.

        BINSEARCH's own R(f) (see _oracle_call) is a RAW, unnormalized sum
        over the history H_m = {(x_s,a_s,r_s)}_{s=1}^{tau_m-1} (Theorem 1),
        while eps_m bounds the NORMALIZED risk R_hat_m = R(f)/(tau_m-1). So
        the raw-sum radius to actually pass into BINSEARCH is
        eps_m*(tau_m-1) = (M-m+1)*C -- the (tau_m-1) cancels exactly,
        regardless of its value, which is why this returns (M-m+1)*C
        directly rather than dividing by (tau_m-1) first.

        |G| has no literal meaning for our continuous linear class; substituted
        by self.d, the standard covering-number-style proxy for a bounded linear
        hypothesis class (this substitution is ours, not quoted from the paper).
        """
        M = self._epoch_of(T)
        m = min(self._epoch_of(self.step), M)
        C = 16.0 * np.log(2.0 * self.d * self.K * T**2 / delta)
        if m <= 1:
            return M * C   # epoch 1: tau_1-1=0, division undefined; use the loosest (m=1) budget
        return (M - m + 1) * C

    def get_ucb_lcb_algorithm3(self, x, T=None, prec=0.01, delta=0.05, beta=None):
        """
        UCB/LCB via Algorithm 3.

        beta : if given, a flat radius used at every round, overriding the
               eps_m schedule -- the paper's own Section 5 protocol. Raw
               sum-of-squares units, same as R(f). T is then unused.
        beta=None : fall back to the Theorem 2 eps_m schedule, which needs T.
        """
        if beta is None:
            if T is None:
                raise ValueError("pass either beta=<flat radius> or T=<horizon> "
                                 "(the eps_m schedule needs T)")
            eff_radius = self.eff_radius_paper(T, delta=delta)
        else:
            eff_radius = float(beta)

        ucb = np.empty(self.K)
        lcb = np.empty(self.K)
        for k in range(self.K):
            model = self.models[k]
            if not model.is_fit:
                lcb[k], ucb[k] = 0.0, 1.0
                continue
            ucb[k] = self._binsearch_algorithm3(model, x, 'HIGH', eff_radius, prec)
            lcb[k] = self._binsearch_algorithm3(model, x, 'LOW', eff_radius, prec)
        return ucb, lcb

    def _get_ucb_lcb(self, x, T=None, prec=0.01, delta=0.05, beta=None, **kwargs):
        if T is None and beta is None:
            raise ValueError("RigorousCOAL needs either beta (flat radius) or T "
                             "(horizon, for the eps_m schedule) -- pass it via "
                             "observe(..., beta=...) or observe(..., T=T)")
        return self.get_ucb_lcb_algorithm3(x, T=T, prec=prec, delta=delta, beta=beta)
