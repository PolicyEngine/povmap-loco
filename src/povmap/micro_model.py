"""Microlevel allocation: transfer P(household composition | area features).

This estimator is the repo's idea under test (DESIGN.md section B), NOT a
mechanism of the benchmark paper: the paper transfers P(area poverty rate |
remote-sensing features) with an ordered-beta / random-forest area model
(NOTES/paper_notes.md, Section 2.3). Here the transferred object is a
spatial-allocation rule that reweights the national household pool into
counties; the held-out state's income distribution comes from the microdata,
and satellites only decide who-lives-where.

Pool contract. Household h carries national weight d_h, poverty-universe
person count u_h, poor-person count p_h, and a composition vector z_h of
demographics only — the caller guarantees z contains no income or
poverty-status variables (the hard no-income rule of DESIGN.md B; this
module documents the contract and asserts nothing).

Estimator. County log-tilt t_c = W x_c + b (linear by default; `hidden`
switches to a one-hidden-layer tanh MLP, the "optional MLP variant" of
DESIGN.md B). Household log-weight in county c:

    log w_ch = log d_h + s_ch,   s_ch = z_h . t_c clamped to [-30, 30],

with the per-county row max subtracted before exponentiating — implied
rates r_c = sum_h w_ch p_h / sum_h w_ch u_h are invariant to the
within-county scale of w, so the normalization is purely numerical.
Training minimizes the state-equal weighted MSE

    sum_c 1/(S * n_s(c)) * (r_c - y_c)^2  +  lam * ||W||^2,

whose per-county weight 1/n_s mirrors the paper's Section 2.3 rule of
weighting each area 1/n_c so every country (here: state) contributes equal
total weight; the extra 1/S factor only rescales the objective so weights
sum to 1. The paper's 1/n_c weighting is by area count, not population, so
population enters the base loss nowhere (`pop` is accepted for interface
parity with the area model and for weighted variants).

Leakage discipline. X (county features) and any standardized z columns
arrive already standardized by the caller with training-fold statistics
(paper Section 2.2 frozen means/SDs/medians, implemented in
povmap.features.FoldScaler). This module never sees held-out-state labels.

Anchoring — why the shared rate-level code path is the honest micro
equivalent. County RATES from this model are anchored by the caller with
povmap.anchor.anchor_logit_shift, the same code path as the area model
(paper Section 2.4: one monotone logit shift solved so the
population-weighted mean equals the external headcount). That is not a
shortcut: write county c's poor-person mass P_c = sum_h w_ch p_h and
non-poor mass N_c = sum_h w_ch (u_h - p_h). Uniformly scaling poor-person
mass by alpha maps the odds P_c/N_c to alpha * P_c/N_c in EVERY county,
i.e. shifts every county's log-odds by log(alpha) — the identical monotone
logit shift, so rankings are invariant and the level is absorbed, exactly
as in the paper. The operation must live on rates/masses rather than on
household weights because households can be mixed-status (0 < p_h < u_h):
scaling a mixed household's weight scales its poor AND non-poor mass
together, which is not a pure odds scaling and would shift different
counties' log-odds by different amounts. `anchored_person_masses` applies
the same exp(delta) odds factor to poor-person mass so micro statistics
stay consistent with the anchored rates. Two delta conventions exist and
differ only at second order: anchor_logit_shift solves the paper's
criterion (FIXED population-weighted mean of anchored rates = target),
while solving the realized mass identity
exp(delta) * sum P_c / (exp(delta) * sum P_c + sum N_c) = target weights
counties by their post-anchor universe mass. Both apply the same monotone
map; only the solved delta differs microscopically. After anchoring, a
county's universe mass is no longer exactly the pop_new used by
allocate(); a caller needing both margins can rescale county c's masses by
pop_c / universe_c, which scales P and N together and so preserves every
rate and ranking.

Hyperparameter protocol. lam is tuned ONCE with tune_lambda() on a
preliminary inner-LOCO experiment — a handful of training states held out —
and then FROZEN for all outer folds. Documented deviation: the paper tunes
its random-forest mtry by LOCO within EACH outer fold (Section 2.3); the
single frozen tuning is chosen for compute. The inner experiment must be
run on training states only (CLAUDE.md leakage rule).

All fitting is float32, full-batch Adam, on MPS when available else CPU;
inference runs on CPU for determinism. Inputs are arrays/DataFrames-free;
file I/O belongs to the fold runner. Memory: training materializes (C, N)
intermediates (C training counties x N pool households) — use
`hh_subsample` when that is too large; allocate() at inference is one
state's counties (<= 254) x N ~ 60k, dense float32, which is fine.
"""

from __future__ import annotations

import numpy as np
import torch

__all__ = [
    "MicroAllocator",
    "anchored_person_masses",
    "state_equal_mse",
    "tune_lambda",
]

_TILT_CLAMP = 30.0


def _resolve_device(device) -> torch.device:
    """MPS when available else CPU; an explicit `device` wins."""
    if device is not None:
        return torch.device(device)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _state_equal_weights(state_idx) -> np.ndarray:
    """Per-county loss weight 1/(S * n_s).

    Mirrors the paper's Section 2.3 weighting — each area in country c
    weighted 1/n_c so every country contributes total weight 1 — with
    states playing countries; the constant 1/S factor makes the weights
    sum to 1 (a monotone rescaling of the objective).
    """
    _, inverse, counts = np.unique(
        np.asarray(state_idx), return_inverse=True, return_counts=True
    )
    return (1.0 / (len(counts) * counts))[inverse]


def state_equal_mse(pred, actual, state_idx) -> float:
    """Mean over states of the within-state mean squared error.

    The data term of the training loss and the tune_lambda criterion
    (state-equal, mirroring the paper's 1/n_c country weighting).
    """
    w = _state_equal_weights(state_idx)
    e = np.asarray(pred, float) - np.asarray(actual, float)
    return float(w @ (e * e))


def anchored_person_masses(weights, p_cnt, u_cnt, delta):
    """Anchored per-county poor and universe person masses.

    Applies the micro form of the paper's Section 2.4 logit-shift anchor:
    scale every county's poor-person mass by the odds factor exp(delta),
    leave non-poor mass untouched. Because P_c/N_c -> exp(delta) * P_c/N_c
    uniformly, each county's rate maps to expit(logit(rate) + delta) — the
    identical monotone shift anchor_logit_shift applies to rates, so this
    keeps micro statistics consistent with rate-level anchoring (see the
    module docstring for why the shift cannot be implemented by
    reweighting mixed-status households directly).

    Parameters
    ----------
    weights : (C, N) allocation weights (rows = counties), e.g. from
        MicroAllocator.allocate().
    p_cnt, u_cnt : (N,) poor and poverty-universe person counts.
    delta : the logit shift. It MUST come from the fixed-population
        rate-level solve — the shared anchor code path
        (povmap.anchor.anchor_logit_shift on county rates with county
        populations), recovered as logit(anchored_rate) - logit(rate)
        (constant across counties). Solving delta on pooled post-shift
        masses is NOT equivalent and misses the target (verification
        finding VMICRO-002; demonstrated error up to 0.14 in county
        rates).

    Returns
    -------
    (poor_mass, universe_mass) : two (C,) float64 arrays, with each
    county's universe mass held FIXED at its pre-anchor value (the
    populations are physical; the anchor moves the poor share, not the
    head count). poor_mass / universe_mass equals the logit-shifted rate
    exactly.
    """
    w = np.asarray(weights, dtype=np.float64)
    p = np.asarray(p_cnt, dtype=np.float64)
    u = np.asarray(u_cnt, dtype=np.float64)
    poor = w @ p
    nonpoor = w @ (u - p)
    universe = poor + nonpoor
    poor_shifted = float(np.exp(delta)) * poor
    anchored_rate = poor_shifted / (poor_shifted + nonpoor)
    return anchored_rate * universe, universe


class MicroAllocator:
    """Exponential-tilting allocation model, tilts predicted from features.

    Raking / exponential tilting of the national pool where the tilt
    coefficients are predicted from satellite features instead of matched
    to observed margins (DESIGN.md B — the repo's estimator, not the
    paper's). See the module docstring for the full contract.

    Parameters
    ----------
    n_features : F, width of the standardized county feature vector.
    n_z : K, width of the household composition vector.
    hidden : None for the linear tilt map t_c = W x_c + b (default; W and
        b are zero-initialized, so training starts from the untilted
        national pool). An int switches to a one-hidden-layer tanh MLP
        (DESIGN.md B "optional MLP variant"; torch default init, seeded).
    seed : seeds torch parameter initialization (only material for the
        MLP variant).
    """

    def __init__(self, n_features: int, n_z: int, hidden: int | None = None, seed: int = 0):
        self.n_features = int(n_features)
        self.n_z = int(n_z)
        self.hidden = None if hidden is None else int(hidden)
        self.seed = int(seed)
        torch.manual_seed(self.seed)
        if self.hidden is None:
            net = torch.nn.Linear(self.n_features, self.n_z)
            torch.nn.init.zeros_(net.weight)
            torch.nn.init.zeros_(net.bias)
        else:
            net = torch.nn.Sequential(
                torch.nn.Linear(self.n_features, self.hidden),
                torch.nn.Tanh(),
                torch.nn.Linear(self.hidden, self.n_z),
            )
        self.net_ = net.to(torch.float32)
        self._pool: dict[str, torch.Tensor] | None = None

    # ------------------------------------------------------------------ fit

    def fit(
        self,
        Z,
        d,
        u_cnt,
        p_cnt,
        X,
        y,
        pop,
        state_idx,
        *,
        lam: float = 1e-3,
        lr: float = 0.05,
        max_iter: int = 600,
        tol: float = 1e-8,
        patience: int = 30,
        device=None,
        hh_subsample: int | None = None,
        seed: int = 0,
    ):
        """Fit the tilt map on training-state counties.

        Z : (N, K) household composition (demographics only — caller
            guarantees no income variables; documented, not asserted).
        d : (N,) national household weights, all > 0.
        u_cnt, p_cnt : (N,) poverty-universe / poor person counts.
        X : (C, F) standardized county features, training states only.
        y : (C,) SAIPE county rates (training labels).
        pop : (C,) county populations. Accepted for interface parity with
            the area model; the base loss does not use it (the paper's
            Section 2.3 weighting is 1/n_c by area count, not population).
        state_idx : (C,) integer state codes; defines the 1/n_s weights.
        lam : ridge penalty on every weight matrix of the tilt map (all
            parameters with ndim >= 2, never biases — for the linear
            default exactly lam * ||W||^2). Tune once with tune_lambda()
            and freeze (module docstring, hyperparameter protocol).
        lr, max_iter : Adam step size / full-batch iteration cap.
        tol, patience : early stop when the objective has not improved by
            more than `tol` for `patience` consecutive iterations.
        device : explicit torch device; None = MPS when available else
            CPU. float32 throughout.
        hh_subsample : optionally fit on this many households, drawn
            uniformly without replacement with `seed` (speed/memory lever
            — training materializes (C, n_households) intermediates).
            predict_rates()/allocate() ALWAYS use the full pool.
        seed : seeds only the hh_subsample draw.

        Stores loss_history_ (objective per iteration), n_iter_, and the
        full pool; returns self.
        """
        Z = np.ascontiguousarray(Z, dtype=np.float32)
        d = np.asarray(d, dtype=np.float64)
        u = np.asarray(u_cnt, dtype=np.float64)
        p = np.asarray(p_cnt, dtype=np.float64)
        X = np.ascontiguousarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float64)
        state_idx = np.asarray(state_idx)
        if Z.ndim != 2 or Z.shape[1] != self.n_z:
            raise ValueError(f"Z must be (N, {self.n_z}), got {Z.shape}")
        if X.ndim != 2 or X.shape[1] != self.n_features:
            raise ValueError(f"X must be (C, {self.n_features}), got {X.shape}")
        n_hh, n_c = Z.shape[0], X.shape[0]
        if not (d.shape == u.shape == p.shape == (n_hh,)):
            raise ValueError("d, u_cnt, p_cnt must all be (N,) matching Z")
        if not (len(y) == len(state_idx) == n_c):
            raise ValueError("y and state_idx must be (C,) matching X")
        if np.any(d <= 0):
            raise ValueError("household weights d must be strictly positive")

        # Full pool, kept for prediction/allocation regardless of subsampling.
        self._pool = {
            "Z": torch.from_numpy(Z.copy()),
            "logd": torch.from_numpy(np.log(d).astype(np.float32)),
            "u": torch.from_numpy(u.astype(np.float32)),
            "p": torch.from_numpy(p.astype(np.float32)),
        }

        if hh_subsample is not None and int(hh_subsample) < n_hh:
            rng = np.random.default_rng(seed)
            keep = np.sort(rng.choice(n_hh, size=int(hh_subsample), replace=False))
        else:
            keep = np.arange(n_hh)

        dev = _resolve_device(device)
        Zt = torch.from_numpy(Z[keep].copy()).to(dev)
        logd = torch.from_numpy(np.log(d[keep]).astype(np.float32)).to(dev)
        ut = torch.from_numpy(u[keep].astype(np.float32)).to(dev)
        pt = torch.from_numpy(p[keep].astype(np.float32)).to(dev)
        Xt = torch.from_numpy(X).to(dev)
        yt = torch.from_numpy(y.astype(np.float32)).to(dev)
        wt = torch.from_numpy(_state_equal_weights(state_idx).astype(np.float32)).to(dev)

        self.net_ = self.net_.to(dev)
        params = list(self.net_.parameters())
        weight_mats = [q for q in params if q.ndim >= 2]
        opt = torch.optim.Adam(params, lr=lr)

        history: list[float] = []
        best = np.inf
        stall = 0
        for _ in range(int(max_iter)):
            opt.zero_grad()
            tilt = self.net_(Xt)  # (C, K)
            # VMICRO-001: no elementwise clamp — the row-max subtraction
            # below is the overflow guard; clamping reorders households.
            s = tilt @ Zt.T  # (C, n_keep)
            logw = logd.unsqueeze(0) + s
            logw = logw - logw.max(dim=1, keepdim=True).values
            w = torch.exp(logw)
            rate = (w @ pt) / (w @ ut).clamp_min(1e-12)
            data = wt @ ((rate - yt) ** 2)
            penalty = sum(m.pow(2).sum() for m in weight_mats)
            loss = data + lam * penalty
            loss.backward()
            opt.step()
            cur = float(loss.detach().cpu())
            history.append(cur)
            if best - cur > tol:
                best = cur
                stall = 0
            else:
                stall += 1
                if stall >= patience:
                    break

        self.net_ = self.net_.to("cpu")
        self.loss_history_ = history
        self.n_iter_ = len(history)
        return self

    # -------------------------------------------------------------- predict

    def _pool_weights(self, X_new) -> torch.Tensor:
        """(C_new, N) unnormalized weights over the FULL pool, on CPU."""
        if self._pool is None:
            raise RuntimeError("fit() must be called before prediction")
        X_new = np.ascontiguousarray(X_new, dtype=np.float32)
        if X_new.ndim != 2 or X_new.shape[1] != self.n_features:
            raise ValueError(f"X_new must be (C_new, {self.n_features}), got {X_new.shape}")
        with torch.no_grad():
            tilt = self.net_(torch.from_numpy(X_new))
            s = tilt @ self._pool["Z"].T  # VMICRO-001: no elementwise clamp
            logw = self._pool["logd"].unsqueeze(0) + s
            logw = logw - logw.max(dim=1, keepdim=True).values
            return torch.exp(logw)

    def predict_rates(self, X_new) -> np.ndarray:
        """Implied county rates over the FULL pool, (C_new,) float64.

        r_c = sum_h w_ch p_h / sum_h w_ch u_h with w over the entire
        stored national pool (even when fit() used hh_subsample). X_new
        must be standardized with the SAME frozen training-fold scaler
        (paper Section 2.2 discipline; the fold runner's job). Rates are
        strictly interior whenever the pool holds both poor and non-poor
        person mass, since every household keeps positive weight.
        """
        w = self._pool_weights(X_new)
        with torch.no_grad():
            poor = w @ self._pool["p"]
            universe = (w @ self._pool["u"]).clamp_min(1e-12)
        return (poor.double() / universe.double()).numpy()

    def allocate(self, X_new, pop_new) -> np.ndarray:
        """(C_new, N) household weights, rows on the person-universe scale.

        Each row is scaled so sum_h w_ch u_h = pop_new_c. Documented
        choice: pop_new (WorldPop county totals in production, DESIGN.md
        B "normalize county person totals to WorldPop county population")
        is interpreted on the poverty-universe person scale, which makes
        rate x population = poor persons hold exactly and keeps
        anchored_person_masses() consistent with anchored rates; the
        pool contract carries no other person count to normalize on.
        Dense float32: C_new is one state's counties (<= 254), N ~ 60k.
        """
        w = self._pool_weights(X_new)
        pop_new = np.asarray(pop_new, dtype=np.float64)
        if pop_new.shape != (w.shape[0],):
            raise ValueError("pop_new must be (C_new,) matching X_new")
        if np.any(pop_new <= 0):
            raise ValueError("pop_new must be strictly positive")
        with torch.no_grad():
            universe = (w @ self._pool["u"]).double().clamp_min(1e-300)
            scale = (torch.from_numpy(pop_new) / universe).to(torch.float32)
            return (w * scale.unsqueeze(1)).numpy()

    # Method alias so micro statistics can be computed straight off the class.
    anchored_person_masses = staticmethod(anchored_person_masses)


def tune_lambda(
    Z,
    d,
    u_cnt,
    p_cnt,
    X,
    y,
    pop,
    state_idx,
    grid,
    n_inner: int = 5,
    seed: int = 0,
    hidden: int | None = None,
    **fit_kwargs,
):
    """Inner-LOCO ridge tuning over sampled training states (H-01 form).

    Protocol (aligned with the paper's per-fold mtry tuning, Section 2.3,
    and fixed per verification finding H-01): sample `n_inner` distinct
    states from the TRAINING pool; for each lambda, run one fit per
    sampled state — training on all remaining training states, scoring
    state-equal MSE on that single held-out state — and average the
    per-state scores. The fold runner calls this per outer fold. The
    caller must pass training states only, never the outer held-out
    state (CLAUDE.md leakage rule).

    grid : iterable of candidate lambdas.
    fit_kwargs : forwarded to MicroAllocator.fit (lr, max_iter, device,
        hh_subsample, ...).

    Returns (best_lambda, scores) with scores a {lambda: mean_mse} dict;
    ties resolve to the first grid entry among the minima.
    """
    X = np.asarray(X)
    y = np.asarray(y)
    pop = np.asarray(pop)
    state_idx = np.asarray(state_idx)
    Z = np.asarray(Z)
    states = np.unique(state_idx)
    if not 1 <= int(n_inner) < len(states):
        raise ValueError(
            f"n_inner must be in [1, {len(states) - 1}], got {n_inner}"
        )
    rng = np.random.default_rng(seed)
    held = rng.choice(states, size=int(n_inner), replace=False)
    scores: dict[float, float] = {}
    for lam in grid:
        per_state = []
        for s in held:  # one inner-LOCO fold per sampled state (H-01)
            val = state_idx == s
            tr = ~val
            model = MicroAllocator(X.shape[1], Z.shape[1], hidden=hidden, seed=seed)
            model.fit(
                Z,
                d,
                u_cnt,
                p_cnt,
                X[tr],
                y[tr],
                pop[tr],
                state_idx[tr],
                lam=float(lam),
                seed=seed,
                **fit_kwargs,
            )
            pred = model.predict_rates(X[val])
            per_state.append(state_equal_mse(pred, y[val], state_idx[val]))
        scores[float(lam)] = float(np.mean(per_state))
    best = min(scores, key=scores.get)
    return best, scores
