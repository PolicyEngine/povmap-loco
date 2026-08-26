"""Area-level comparator: the benchmark paper's estimators, US reduction.

Mirrors DESIGN.md section "A. Area-level comparator". Every paper claim
below is as recorded in NOTES/paper_notes.md (Sections 2.2-2.4 and the
"US mapping" section); deviations are flagged inline.

The paper's primary estimator (its Section 2.3) is an ordered beta
regression (glmmTMB; Kubinec 2023): a mixture of point masses at 0/1 and
an interior Beta reached through cutpoints, with interior outcome
y ~ Beta(mu*phi, (1-mu)*phi), mu = F(eta), and linear predictor
eta = x'beta + u_c + v_c * ntl for a country random intercept and random
slope on ntl_mean, (u_c, v_c) ~ N(0, Sigma). In US data there is no
boundary mass (all SAIPE county rates are interior — NOTES "US mapping"),
so the ordered beta reduces to a beta regression with state random
effects: the cutpoint machinery is inactive and is NOT implemented here.
`BetaMultilevel` is that reduction.

Documented deviations from the paper shared by this module:
- Fitting route: the paper fits with glmmTMB; here the marginal
  likelihood is maximized directly in torch (float64, CPU) with
  Gauss-Hermite quadrature over the random effects — the substitution
  DESIGN.md A specifies.
- The random forest uses sklearn's RandomForestRegressor in place of
  ranger (same B = 1,000 trees; NOTES 2.3).
- Inner-LOCO mtry tuning subsamples inner folds and uses 500 trees
  (see `tune_mtry_inner_loco`).
- The in-state reference tunes mtry once on the full state (see
  `in_state_reference`).

No file I/O here: inputs are arrays/DataFrames; the fold runner
(povmap.loco) owns files and the leakage discipline.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import torch
from numpy.polynomial.hermite import hermgauss
from scipy.special import expit
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold

from povmap.features import FoldScaler

__all__ = [
    "BetaFitError",
    "BetaMultilevel",
    "fit_rf",
    "in_state_reference",
    "tune_mtry_inner_loco",
]

_SQRT2 = math.sqrt(2.0)
_ETA_CLAMP = 30.0
_MU_EPS = 1e-10
# Numerical guardrails on log-scale parameters (keep exp() finite under
# line-search trial steps); wide enough to never bind at a sane optimum.
_LOG_PHI_RANGE = (-3.0, 10.0)
_LOG_SD_RANGE = (-8.0, 3.0)


class BetaFitError(RuntimeError):
    """A beta-regression fit ended non-finite (loss or parameters)."""


class BetaMultilevel:
    """Beta regression with state random effects — the paper's primary
    estimator reduced to US data (no boundary mass, cutpoints inactive).

    Model (paper Section 2.3, states playing countries):

        y_c ~ Beta(mu_c * phi, (1 - mu_c) * phi)
        logit(mu_c) = intercept + x_c'beta + u_s + v_s * ntl_c
        (u_s, v_s) ~ N(0, Sigma),  Sigma Cholesky-parameterized (2x2)

    with ntl_c one designated column of X (`ntl_idx`; the caller passes
    the index of the standardized ntl_mean column, the variable the
    paper's random slope rides on).

    Fitting maximizes the MARGINAL likelihood: the random effects are
    integrated out per state with 2-D Gauss-Hermite quadrature (`n_quad`
    nodes per dimension, default 9, transformed by chol(Sigma)); torch
    float64 on CPU, Adam warm start then LBFGS polish, seeded and
    deterministic.

    Weighting (DOCUMENTED DEVIATION, decided after verification finding
    AM-01 in tests/verify/AREA_MODEL_LOCO_FINDINGS.md): the paper passes
    per-area weights 1/n_c to glmmTMB, which multiplies per-observation
    log-likelihood contributions. Placing those fractional weights INSIDE
    the marginal-likelihood integrand is structurally biased toward zero
    random-effect variance and collapsed sigma_u on synthetic recovery
    (true 0.4 -> 0.0003). This module therefore implements the paper's
    equal-state-influence INTENT in the RE-safe form: each state's
    conditional likelihood enters its integral UNWEIGHTED (counties fully
    inform that state's random effect), and each state's marginal
    log-likelihood is then multiplied by the state's MEAN per-county
    weight (with the paper's 1/n_s scheme that is 1/n_s, so every state's
    marginal log-likelihood is per-county-normalized and states influence
    (beta, Sigma, phi) equally). Synthetic recovery holds under this form.

    Convergence fallback (the paper's own — NOTES 2.3, where the slope
    spec failing to converge fired for MLI, MOZ, RWA): if the
    random-slope fit ends non-finite, refit with an intercept-only
    random effect. `spec_used` on the fitted object records which spec
    produced the stored parameters: "random_slope", "intercept_only",
    or "none".

    Parameters
    ----------
    re : "slope" (default; random intercept + random slope on ntl, with
        automatic intercept-only fallback), "intercept" (intercept-only
        random effect, the fallback spec fit directly), or "none" (plain
        fixed-effects beta regression for in-state use; `predict` gives
        the beta-mean prediction sigmoid(intercept + X beta)).
    seed : seeds torch; the fit is deterministic given inputs.
    n_quad, adam_iter, adam_lr, lbfgs_iter : optimizer/quadrature knobs
        (implementation details, not paper mechanisms).
    """

    def __init__(
        self,
        re: str = "slope",
        seed: int = 0,
        *,
        n_quad: int = 9,
        adam_iter: int = 300,
        adam_lr: float = 0.05,
        lbfgs_iter: int = 150,
    ):
        if re not in ("slope", "intercept", "none"):
            raise ValueError(f"re must be 'slope', 'intercept' or 'none', got {re!r}")
        self.re = re
        self.seed = int(seed)
        self.n_quad = int(n_quad)
        self.adam_iter = int(adam_iter)
        self.adam_lr = float(adam_lr)
        self.lbfgs_iter = int(lbfgs_iter)

    # ------------------------------------------------------------------ fit

    def fit(self, X, y, state_ids=None, ntl_idx=None, weights=None):
        """Fit by maximum marginal likelihood on training-state counties.

        X : (C, F) standardized features (frozen training-fold scaler —
            paper Section 2.2 discipline, the fold runner's job).
        y : (C,) county poverty rates, strictly inside (0, 1) — the US
            reduction's interior-rates contract (NOTES "US mapping": all
            SAIPE county rates interior). Boundary values raise.
        state_ids : (C,) state labels (any hashable dtype). Required for
            the random-effects specs; ignored for re='none'.
        ntl_idx : column index of standardized ntl_mean in X (carries
            the random slope). Required for re='slope'; stored for
            transfer_predict. Ignored for re='none'.
        weights : (C,) per-county likelihood weights; the caller passes
            the paper's 1/n_s vector (NOTES 2.3). None = uniform
            (appropriate within a single state, where 1/n_s is a
            constant rescale of uniform).
        """
        X = np.ascontiguousarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError(f"X must be 2-D, got shape {X.shape}")
        n = X.shape[0]
        if y.shape != (n,):
            raise ValueError("y must be (C,) matching X")
        if not np.all((y > 0.0) & (y < 1.0)):
            raise ValueError(
                "y must be strictly inside (0, 1): the US reduction has no "
                "boundary mass and no cutpoint machinery (module docstring)"
            )
        if weights is None:
            w = np.ones(n)
        else:
            w = np.asarray(weights, dtype=np.float64)
            if w.shape != (n,) or np.any(w <= 0):
                raise ValueError("weights must be (C,) and strictly positive")

        if self.re == "none":
            state_inv = np.zeros(n, dtype=np.int64)
            n_states = 1
            ntl = np.zeros(n)
        else:
            if state_ids is None:
                raise ValueError("state_ids is required for the random-effects specs")
            if self.re == "slope" and ntl_idx is None:
                raise ValueError("ntl_idx is required for re='slope' (AM-06)")
            _, state_inv = np.unique(np.asarray(state_ids), return_inverse=True)
            state_inv = state_inv.astype(np.int64)
            n_states = int(state_inv.max()) + 1
            if ntl_idx is not None:
                if not 0 <= int(ntl_idx) < X.shape[1]:
                    raise ValueError(f"ntl_idx {ntl_idx} outside feature range")
                ntl = X[:, int(ntl_idx)]
            else:
                ntl = np.zeros(n)

        self.n_features_ = X.shape[1]
        self.ntl_idx_ = None if ntl_idx is None else int(ntl_idx)
        self.fallback_reason_ = None

        if self.re == "slope":
            # AM-03 guard: a slope on a (near-)constant ntl column is
            # unidentified — go straight to the paper's intercept-only spec.
            if float(np.std(ntl)) < 1e-8:
                self._fit_spec("intercept", X, y, state_inv, n_states, ntl, w)
                self.spec_used = "intercept_only"
                self.fallback_reason_ = "ntl has no variance (slope unidentified)"
                return self
            try:
                self._fit_spec("slope", X, y, state_inv, n_states, ntl, w)
                self.spec_used = "random_slope"
            except BetaFitError as err:
                # The paper's own fallback (NOTES 2.3): intercept-only RE.
                self._fit_spec("intercept", X, y, state_inv, n_states, ntl, w)
                self.spec_used = "intercept_only"
                self.fallback_reason_ = str(err)
        elif self.re == "intercept":
            self._fit_spec("intercept", X, y, state_inv, n_states, ntl, w)
            self.spec_used = "intercept_only"
        else:
            self._fit_spec("none", X, y, state_inv, n_states, ntl, w)
            self.spec_used = "none"
        return self

    def _fit_spec(self, spec, X, y, state_inv, n_states, ntl, w):
        """One maximum-marginal-likelihood fit; raises BetaFitError if the
        optimum ends non-finite (the fallback trigger)."""
        torch.manual_seed(self.seed)
        n, _ = X.shape

        # Deterministic warm start (implementation detail, not a paper
        # mechanism): weighted least squares of logit(y) on X, then
        # moment-matched starting values for phi and the random-effect
        # scales so the optimizer starts near the honest basin.
        yc = np.clip(y, 1e-4, 1 - 1e-4)
        z0 = np.log(yc) - np.log1p(-yc)
        design = np.column_stack([np.ones(n), X]) * np.sqrt(w)[:, None]
        coef, *_ = np.linalg.lstsq(design, z0 * np.sqrt(w), rcond=None)
        resid = z0 - (coef[0] + X @ coef[1:])  # logit-scale residuals
        if spec == "none":
            state_shift = np.zeros(n)
            su_init = 0.3
        else:
            means = np.zeros(n_states)
            np.add.at(means, state_inv, resid)
            counts = np.bincount(state_inv, minlength=n_states).astype(float)
            means /= np.maximum(counts, 1.0)
            state_shift = means[state_inv]
            su_init = float(np.clip(np.std(means, ddof=1), 0.05, 3.0))
        mu0 = expit(coef[0] + X @ coef[1:] + state_shift)
        mvar = float(np.mean((y - mu0) ** 2))
        phi_init = float(np.clip(np.mean(mu0 * (1 - mu0)) / max(mvar, 1e-12) - 1, 2.0, 500.0))

        dt = torch.float64
        Xt = torch.from_numpy(X)
        wt = torch.from_numpy(w)
        ntl_t = torch.from_numpy(np.ascontiguousarray(ntl, dtype=np.float64))
        state_t = torch.from_numpy(state_inv)
        log_y = torch.from_numpy(np.log(y))
        log1m_y = torch.from_numpy(np.log1p(-y))

        # AM-05: initialize from the computed warm starts, not constants.
        beta = torch.tensor(coef[1:], dtype=dt, requires_grad=True)
        intercept = torch.tensor(float(coef[0]), dtype=dt, requires_grad=True)
        log_phi = torch.tensor(math.log(phi_init), dtype=dt, requires_grad=True)
        params = [beta, intercept, log_phi]
        if spec == "slope":
            l11 = torch.tensor(math.log(su_init), dtype=dt, requires_grad=True)
            l21 = torch.tensor(0.0, dtype=dt, requires_grad=True)
            l22 = torch.tensor(
                math.log(max(su_init / 2.0, 0.05)), dtype=dt, requires_grad=True
            )
            params += [l11, l21, l22]
        elif spec == "intercept":
            log_su = torch.tensor(math.log(su_init), dtype=dt, requires_grad=True)
            params += [log_su]

        # AM-01 state weighting: each state's marginal log-likelihood gets
        # its MEAN per-county weight (1/n_s under the paper's scheme);
        # counties enter the integrand unweighted (module docstring).
        w_sum = np.zeros(n_states)
        np.add.at(w_sum, state_inv, w)
        cnt = np.bincount(state_inv, minlength=n_states).astype(float)
        state_w = torch.from_numpy(w_sum / np.maximum(cnt, 1.0))

        # Gauss-Hermite nodes: E[g(Z)] = pi^{-d/2} sum_i w_i g(sqrt(2) t_i).
        gh_t, gh_w = hermgauss(self.n_quad)
        if spec == "slope":
            t1, t2 = np.meshgrid(gh_t, gh_t, indexing="ij")
            tq = torch.from_numpy(
                np.column_stack([t1.ravel(), t2.ravel()]).astype(np.float64)
            )
            w1, w2 = np.meshgrid(gh_w, gh_w, indexing="ij")
            logwq = torch.from_numpy(
                np.log(w1.ravel()) + np.log(w2.ravel()) - math.log(math.pi)
            )
        elif spec == "intercept":
            tq = torch.from_numpy(gh_t.astype(np.float64))
            logwq = torch.from_numpy(np.log(gh_w) - 0.5 * math.log(math.pi))

        def loss_fn():
            eta0 = intercept + Xt @ beta  # (C,)
            phi = torch.exp(log_phi.clamp(*_LOG_PHI_RANGE))
            if spec == "none":
                eta = eta0.unsqueeze(0)  # (1, C)
            elif spec == "intercept":
                su = torch.exp(log_su.clamp(*_LOG_SD_RANGE))
                u = _SQRT2 * su * tq  # (Q,)
                eta = eta0.unsqueeze(0) + u.unsqueeze(1)
            else:
                low = torch.stack(
                    [
                        torch.stack(
                            [torch.exp(l11.clamp(*_LOG_SD_RANGE)), l11.new_zeros(())]
                        ),
                        torch.stack([l21, torch.exp(l22.clamp(*_LOG_SD_RANGE))]),
                    ]
                )
                uv = _SQRT2 * (tq @ low.T)  # (Q, 2)
                eta = (
                    eta0.unsqueeze(0)
                    + uv[:, :1]
                    + uv[:, 1:] * ntl_t.unsqueeze(0)
                )
            mu = torch.sigmoid(eta.clamp(-_ETA_CLAMP, _ETA_CLAMP)).clamp(
                _MU_EPS, 1.0 - _MU_EPS
            )
            a = mu * phi
            b = (1.0 - mu) * phi
            logf = (
                torch.lgamma(phi)
                - torch.lgamma(a)
                - torch.lgamma(b)
                + (a - 1.0) * log_y
                + (b - 1.0) * log1m_y
            )
            if spec == "none":
                # No integral: per-observation weights apply directly.
                return -(wt.unsqueeze(0) * logf).sum()
            # AM-01: counties UNWEIGHTED inside the state integrand; the
            # state marginal log-likelihood is weighted outside.
            per_state = torch.zeros(eta.shape[0], n_states, dtype=dt)
            per_state.index_add_(1, state_t, logf)
            ell_s = torch.logsumexp(per_state + logwq.unsqueeze(1), dim=0)
            return -(state_w * ell_s).sum()

        def snapshot():
            return [p.detach().clone() for p in params]

        def restore(state):
            with torch.no_grad():
                for p, s in zip(params, state):
                    p.copy_(s)

        best = math.inf
        best_state = snapshot()
        opt = torch.optim.Adam(params, lr=self.adam_lr)
        for _ in range(self.adam_iter):
            opt.zero_grad()
            loss = loss_fn()
            if not torch.isfinite(loss):
                restore(best_state)
                break
            loss_val = loss.detach().item()  # AM-07: one detached scalar
            if loss_val < best:
                best = loss_val
                best_state = snapshot()
            loss.backward()
            opt.step()

        lbfgs = torch.optim.LBFGS(
            params,
            max_iter=self.lbfgs_iter,
            line_search_fn="strong_wolfe",
            tolerance_grad=1e-10,
            tolerance_change=1e-12,
        )

        def closure():
            lbfgs.zero_grad()
            loss = loss_fn()
            if torch.isfinite(loss):
                loss.backward()
            return loss

        lbfgs_failed = False
        try:
            lbfgs.step(closure)
        except Exception:  # noqa: BLE001 — any LBFGS blow-up reverts to Adam best.
            restore(best_state)
            lbfgs_failed = True
        with torch.no_grad():
            final = float(loss_fn())
        if (not math.isfinite(final)) or final > best:
            restore(best_state)
            final = best
        if not math.isfinite(final) or not all(
            bool(torch.isfinite(p).all()) for p in params
        ):
            raise BetaFitError(f"{spec} spec ended non-finite (nll={final})")

        # AM-02: convergence is checked explicitly, not assumed. A failed
        # LBFGS polish, a large terminal gradient, or a random-effect scale
        # pinned at its lower guardrail (variance collapsed / unidentified,
        # AM-03) all count as non-convergence -> BetaFitError -> the
        # paper's intercept-only fallback fires in fit().
        for p in params:
            if p.grad is not None:
                p.grad = None
        loss = loss_fn()
        loss.backward()
        grad_max = max(
            float(p.grad.abs().max()) if p.grad is not None else 0.0 for p in params
        )
        self.converged_ = {
            "lbfgs_failed": lbfgs_failed,
            "grad_max": grad_max,
            "nll": final,
        }
        if spec == "slope":
            # Only the slope spec raises on soft non-convergence: it has the
            # paper's intercept-only fallback behind it. The fallback specs
            # record diagnostics but never crash a fold on a loose gradient.
            if lbfgs_failed and grad_max > 1e-2:
                raise BetaFitError(
                    f"slope spec did not converge (LBFGS failed, "
                    f"max|grad|={grad_max:.3g})"
                )
            if grad_max > 1e-1:
                raise BetaFitError(
                    f"slope spec did not converge (max|grad|={grad_max:.3g})"
                )
            lo = _LOG_SD_RANGE[0] + 1e-6
            if float(l22.detach()) <= lo:
                raise BetaFitError(
                    "slope random-effect scale pinned at the lower guardrail "
                    "(unidentified slope, AM-03)"
                )

        with torch.no_grad():
            self.beta_ = beta.numpy().copy()
            self.intercept_ = float(intercept)
            self.phi_ = float(torch.exp(log_phi.clamp(*_LOG_PHI_RANGE)))
            if spec == "slope":
                low = np.array(
                    [
                        [float(torch.exp(l11.clamp(*_LOG_SD_RANGE))), 0.0],
                        [float(l21), float(torch.exp(l22.clamp(*_LOG_SD_RANGE)))],
                    ]
                )
            elif spec == "intercept":
                su = float(torch.exp(log_su.clamp(*_LOG_SD_RANGE)))
                low = np.array([[su, 0.0], [0.0, 0.0]])
            else:
                low = np.zeros((2, 2))
        self.L_ = low
        self.Sigma_ = low @ low.T
        self.sigma_u_ = float(np.sqrt(self.Sigma_[0, 0]))
        self.sigma_v_ = float(np.sqrt(self.Sigma_[1, 1]))
        self.final_nll_ = final

    # -------------------------------------------------------------- predict

    def transfer_predict(self, X, n_draws: int = 5000, seed: int = 0) -> np.ndarray:
        """Marginalized transfer prediction — the paper's dispersion-
        compression mechanism, reproduced rather than shortcut.

        Paper (NOTES 2.3): eta0 = x'beta_hat uses the FIXED EFFECTS ONLY,
        5,000 draws of the country effect are averaged over — the stated
        mechanism behind dispersion compression, and it makes the
        prediction level-free (the anchor supplies the level). The
        recorded paper formula draws u ~ N(0, sigma_u_hat^2); DESIGN.md A
        specifies drawing (u, v) jointly from N(0, Sigma_hat) and adding
        v * ntl, which this module follows (after the intercept-only
        fallback the slope column of chol(Sigma_hat) is zero, so the two
        coincide). The paper averages the ordered-beta mixture means;
        with the cutpoint machinery inactive (US reduction, module
        docstring) the mixture mean is the Beta mean F(eta), so each
        draw contributes sigmoid(eta0 + u + v * ntl). Do NOT replace
        this with sigmoid(eta0): the average-of-sigmoids IS the
        compression mechanism under study.

        For re='none' there is no random effect to marginalize and this
        returns predict(X) (zero-variance marginalization is the
        identity).

        ntl is read from X[:, ntl_idx] as stored at fit time. Seeded,
        deterministic; draws are chunked so memory stays modest.
        """
        self._check_fitted()
        n_draws = int(n_draws)
        if n_draws < 1:
            raise ValueError(f"n_draws must be >= 1, got {n_draws} (AM-06)")
        X = np.ascontiguousarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != self.n_features_:
            raise ValueError(f"X must be (C, {self.n_features_}), got {X.shape}")
        eta0 = self.intercept_ + X @ self.beta_
        interior = (1e-6, 1.0 - 1e-6)  # promised strictly interior (AM-06)
        if self.spec_used == "none":
            return np.clip(expit(eta0), *interior)
        rng = np.random.default_rng(seed)
        uv = rng.standard_normal((n_draws, 2)) @ self.L_.T
        # After the intercept-only fallback the slope column of L_ is zero;
        # a missing ntl_idx then contributes nothing (guarded here, AM-06).
        ntl = np.zeros(X.shape[0]) if self.ntl_idx_ is None else X[:, self.ntl_idx_]
        acc = np.zeros(X.shape[0])
        for start in range(0, n_draws, 512):
            blk = uv[start : start + 512]
            acc += expit(
                eta0[None, :] + blk[:, :1] + blk[:, 1:] * ntl[None, :]
            ).sum(axis=0)
        return np.clip(acc / n_draws, *interior)

    def predict(self, X) -> np.ndarray:
        """Beta-mean prediction sigmoid(intercept + X beta), re='none' only
        (the in-state plain fixed-effects estimator, DESIGN.md A4). The
        random-effects specs must use transfer_predict — a conditional
        sigmoid(eta0) would shortcut the paper's marginalization."""
        self._check_fitted()
        if self.spec_used != "none":
            raise RuntimeError(
                "predict() is the re='none' interface; use transfer_predict()"
            )
        X = np.ascontiguousarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != self.n_features_:
            raise ValueError(f"X must be (C, {self.n_features_}), got {X.shape}")
        # Strictly interior like transfer_predict (AM-06): a separated
        # in-state fit (many features, few counties) can push |eta| past
        # float saturation, and downstream anchoring requires (0, 1).
        return np.clip(expit(self.intercept_ + X @ self.beta_), 1e-6, 1 - 1e-6)

    def _check_fitted(self):
        if not hasattr(self, "spec_used"):
            raise RuntimeError("fit() must be called first")


# ---------------------------------------------------------------------- RF


def fit_rf(
    X,
    y,
    sample_weight,
    max_features,
    n_estimators: int = 1000,
    seed: int = 0,
) -> RandomForestRegressor:
    """Fit the paper's alternative estimator: a random forest.

    Mirrors NOTES 2.3 — random forest (ranger), B = 1,000 trees — with
    sklearn's RandomForestRegressor substituted for ranger (documented
    substitution), n_jobs=-1, seeded. `max_features` is the mtry value
    (number of candidate features per split; the paper's tuning grid is
    {4, 6, 10}); `sample_weight` carries the paper's per-county 1/n_s
    country weighting (NOTES 2.3).
    """
    rf = RandomForestRegressor(
        n_estimators=int(n_estimators),
        max_features=max_features,
        random_state=int(seed),
        n_jobs=-1,
    )
    sw = None if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    rf.fit(np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64), sw)
    return rf


def tune_mtry_inner_loco(
    X,
    y,
    state_ids,
    grid=(4, 6, 10),
    n_inner: int = 10,
    n_estimators: int = 500,
    seed: int = 0,
) -> int:
    """Tune RF max_features (mtry) by inner LOCO over training states.

    Paper (NOTES 2.3): mtry tuned by LOCO within each outer fold over
    {4, 6, 10} (4 won in 20 of 26 cases). Procedure here: sample
    `n_inner` distinct training states as inner folds; for each grid
    value fit a forest on the remaining states (per-county sample_weight
    1/n_s recomputed on that inner training pool — the paper's country
    weighting) and score plain MSE on the held-inner state; return the
    grid value minimizing the mean per-state MSE (ties resolve to the
    earliest grid entry).

    Two documented deviations from the paper, both compute choices:
    1. Inner folds are a seeded subsample of `n_inner` training states,
       not every training state.
    2. 500 trees during tuning; the final forest uses the paper's
       B = 1,000 (fit_rf default).

    Grid values exceeding the feature count are dropped (defensive; the
    production matrix has ~20 features so the full grid applies).
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    state_ids = np.asarray(state_ids)
    valid = [int(m) for m in grid if int(m) <= X.shape[1]]
    if not valid:
        raise ValueError(f"no grid value in {tuple(grid)} fits {X.shape[1]} features")
    states = np.unique(state_ids)
    if len(states) < 2:
        raise ValueError("inner LOCO needs at least 2 training states")
    rng = np.random.default_rng(seed)
    k = min(int(n_inner), len(states))
    held = np.sort(rng.choice(states, size=k, replace=False))

    mean_mse = {}
    for m in valid:
        fold_mses = []
        for s in held:
            tr = state_ids != s
            _, counts = np.unique(state_ids[tr], return_counts=True)
            n_by_state = dict(zip(np.unique(state_ids[tr]), counts))
            w_tr = np.array([1.0 / n_by_state[sid] for sid in state_ids[tr]])
            rf = fit_rf(
                X[tr],
                y[tr],
                sample_weight=w_tr,
                max_features=m,
                n_estimators=n_estimators,
                seed=seed,
            )
            err = rf.predict(X[~tr]) - y[~tr]
            fold_mses.append(float(np.mean(err**2)))
        mean_mse[m] = float(np.mean(fold_mses))
    return min(valid, key=lambda m: mean_mse[m])


# --------------------------------------------------------- in-state reference


def in_state_reference(
    X_raw,
    y,
    ntl_col: str,
    pop,
    n_splits: int = 5,
    seed: int = 0,
    *,
    mtry_grid=(4, 6, 10),
    n_estimators: int = 1000,
    tune_estimators: int = 500,
) -> dict:
    """Out-of-fold within-state predictions for both estimators — the
    paper's in-country reference (NOTES 2.3: same estimator refit within
    each country by 5-fold CV, standardized on the inner training fold;
    explicitly "a same-information-set comparator, not an upper bound").

    US adaptation (DESIGN.md A4): within a single state the state random
    effects are a constant absorbed by the intercept, so the beta arm is
    the plain fixed-effects beta regression (BetaMultilevel(re='none')).
    Per split, features are median-imputed and standardized on the inner
    training fold only with povmap.features.FoldScaler (paper Section
    2.2 discipline applied at the inner level), then plain beta and RF
    are fit on the training folds and predict the held-out fold. Within
    one state the paper's 1/n_s weight is a constant, so fits are
    unweighted.

    RF mtry is tuned NESTED (verification finding H-02 fix): within each
    outer split, mtry is chosen over `mtry_grid` by 5-fold CV on that
    split's TRAINING counties only, with scalers fit inside the nested
    folds — a held-out county's label never influences its own reported
    prediction. Tuning uses `tune_estimators` trees; the final per-split
    forests use the paper's B = 1,000 (`n_estimators`). (The paper gives
    no within-country tuning recipe; NOTES 2.3 records only the grid.)

    Fallback: if the beta fit fails on a tiny inner fold, that fold's
    beta predictions are the training-fold mean of y, and the event is
    recorded in the returned dict under 'notes'.

    Parameters
    ----------
    X_raw : pandas DataFrame of ONE state's UNstandardized features;
        columns must include `ntl_col` (validated; the single-state
        reduction has no random slope for it to carry, so it is
        otherwise carried for interface parity).
    y : (n,) SAIPE rates for that state's counties, in (0, 1).
    pop : (n,) county populations; accepted for signature parity with
        the fold runner and unused by the within-state fits.
    n_splits, seed : KFold(n_splits, shuffle=True, random_state=seed).

    Returns
    -------
    {'beta': (n,) ndarray, 'rf': (n,) ndarray, 'rf_max_features': int,
     'notes': list[str]} — predictions aligned with the input rows.
    """
    if not isinstance(X_raw, pd.DataFrame):
        raise TypeError("X_raw must be a pandas DataFrame of raw features")
    if ntl_col not in X_raw.columns:
        raise ValueError(f"X_raw must contain the {ntl_col!r} column")
    X_raw = X_raw.reset_index(drop=True)
    y = np.asarray(y, dtype=np.float64)
    pop = np.asarray(pop, dtype=np.float64)  # signature parity; unused
    n = len(X_raw)
    if y.shape != (n,):
        raise ValueError("y must align with X_raw rows")
    if n < n_splits:
        raise ValueError(f"need at least n_splits={n_splits} counties, got {n}")
    cols = list(X_raw.columns)
    valid = [int(m) for m in mtry_grid if int(m) <= len(cols)]
    if not valid:
        raise ValueError(f"no grid value in {tuple(mtry_grid)} fits {len(cols)} cols")

    def _tune_mtry_nested(X_tr_raw, y_tr):
        """H-02: mtry via 5-fold CV on this split's training counties only,
        scaler fit inside each nested fold."""
        kf_in = KFold(n_splits=min(5, len(X_tr_raw)), shuffle=True, random_state=seed)
        mean_mse = {}
        for m in valid:
            errs = []
            for tri, tei in kf_in.split(X_tr_raw):
                sc = FoldScaler(cols).fit(X_tr_raw.iloc[tri])
                rf = fit_rf(
                    sc.transform(X_tr_raw.iloc[tri]),
                    y_tr[tri],
                    sample_weight=None,
                    max_features=m,
                    n_estimators=tune_estimators,
                    seed=seed,
                )
                pred = rf.predict(sc.transform(X_tr_raw.iloc[tei]))
                errs.append(float(np.mean((pred - y_tr[tei]) ** 2)))
            mean_mse[m] = float(np.mean(errs))
        return min(valid, key=lambda m: mean_mse[m])

    # --- out-of-fold predictions, standardized per inner training fold ---
    pred_beta = np.full(n, np.nan)
    pred_rf = np.full(n, np.nan)
    notes: list[str] = []
    mtry_used: list[int] = []
    kf = KFold(n_splits=int(n_splits), shuffle=True, random_state=seed)
    for i, (tr, te) in enumerate(kf.split(X_raw)):
        scaler = FoldScaler(cols).fit(X_raw.iloc[tr])
        Xtr = scaler.transform(X_raw.iloc[tr])
        Xte = scaler.transform(X_raw.iloc[te])
        try:
            bm = BetaMultilevel(re="none", seed=seed).fit(Xtr, y[tr])
            pb = bm.predict(Xte)
            if not np.all(np.isfinite(pb)):
                raise BetaFitError("non-finite beta predictions")
            pred_beta[te] = pb
        except BetaFitError as err:  # AM-04: numerical failure only ->
            pred_beta[te] = float(np.mean(y[tr]))  # fold-mean fallback;
            notes.append(  # programming errors propagate.
                f"beta fit failed on split {i} ({err}); fold-mean used"
            )
        best_m = _tune_mtry_nested(X_raw.iloc[tr].reset_index(drop=True), y[tr])
        mtry_used.append(best_m)
        rf = fit_rf(
            Xtr,
            y[tr],
            sample_weight=None,
            max_features=best_m,
            n_estimators=n_estimators,
            seed=seed,
        )
        pred_rf[te] = rf.predict(Xte)
    return {
        "beta": pred_beta,
        "rf": pred_rf,
        "rf_max_features": mtry_used,
        "notes": notes,
    }
