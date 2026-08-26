"""Verification tests for the paper-mirroring area-level estimators."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.integrate import dblquad
from scipy.special import betaln, expit
from scipy.stats import spearmanr

from povmap.area_model import (
    BetaFitError,
    BetaMultilevel,
    fit_rf,
    in_state_reference,
    tune_mtry_inner_loco,
)


@pytest.fixture(scope="module")
def synthetic_panel() -> SimpleNamespace:
    """A reasonably identified 40-state random-intercept/slope panel."""
    rng = np.random.default_rng(20260825)
    n_states = 40
    counties_per_state = 30
    n_features = 6
    state_ids = np.repeat(np.arange(n_states), counties_per_state)
    X = rng.normal(size=(len(state_ids), n_features))

    beta = np.array([0.75, -0.60, 0.50, -0.40, 0.30, 0.18])
    intercept = -0.8
    sigma_u = 0.40
    sigma_v = 0.20
    phi = 35.0
    u = rng.normal(0.0, sigma_u, n_states)
    v = rng.normal(0.0, sigma_v, n_states)
    eta0 = intercept + X @ beta
    conditional_mean = expit(
        eta0 + u[state_ids] + v[state_ids] * X[:, 0]
    )
    y = rng.beta(conditional_mean * phi, (1.0 - conditional_mean) * phi)

    return SimpleNamespace(
        X=X,
        y=y,
        state_ids=state_ids,
        beta=beta,
        intercept=intercept,
        sigma_u=sigma_u,
        sigma_v=sigma_v,
        phi=phi,
        conditional_mean=conditional_mean,
        counties_per_state=counties_per_state,
    )


@pytest.fixture(scope="module")
def unweighted_synthetic_fit(synthetic_panel) -> BetaMultilevel:
    # This diagnostic isolates the likelihood/optimizer from the production
    # 1/n_s weighting issue documented by the strict xfail below.
    return BetaMultilevel(
        seed=91,
        n_quad=5,
        adam_iter=100,
        lbfgs_iter=30,
    ).fit(
        synthetic_panel.X,
        synthetic_panel.y,
        state_ids=synthetic_panel.state_ids,
        ntl_idx=0,
    )


@pytest.fixture(scope="module")
def production_weighted_synthetic_fit(synthetic_panel) -> BetaMultilevel:
    weights = np.full(
        len(synthetic_panel.y), 1.0 / synthetic_panel.counties_per_state
    )
    return BetaMultilevel(
        seed=91,
        n_quad=5,
        adam_iter=100,
        lbfgs_iter=30,
    ).fit(
        synthetic_panel.X,
        synthetic_panel.y,
        state_ids=synthetic_panel.state_ids,
        ntl_idx=0,
        weights=weights,
    )


def test_marginal_nll_matches_independent_dblquad():
    """The weighted two-dimensional GH likelihood agrees with integration."""
    X = np.array([[-0.8], [-0.2], [0.5], [-0.5], [0.3], [0.9]])
    y = np.array([0.18, 0.26, 0.43, 0.22, 0.39, 0.54])
    state_ids = np.repeat([0, 1], 3)
    weights = np.full(len(y), 1.0 / 3.0)

    # Zero optimizer iterations leave the deterministic initialization in
    # place, making this solely a quadrature construction check.
    model = BetaMultilevel(
        seed=0,
        n_quad=17,
        adam_iter=0,
        lbfgs_iter=0,
    ).fit(X, y, state_ids=state_ids, ntl_idx=0, weights=weights)

    state_integrals = []
    for state in np.unique(state_ids):
        idx = np.flatnonzero(state_ids == state)

        def integrand(z_v, z_u, idx=idx):
            # Integrate over independent standard normals, then apply the
            # fitted Cholesky transform exactly once.
            uv = np.array([z_u, z_v]) @ model.L_.T
            eta = (
                model.intercept_
                + X[idx] @ model.beta_
                + uv[0]
                + uv[1] * X[idx, 0]
            )
            mu = np.clip(expit(np.clip(eta, -30.0, 30.0)), 1e-10, 1 - 1e-10)
            a = mu * model.phi_
            b = (1.0 - mu) * model.phi_
            log_density = (
                -betaln(a, b)
                + (a - 1.0) * np.log(y[idx])
                + (b - 1.0) * np.log1p(-y[idx])
            )
            # AM-01 form: counties enter the integrand UNWEIGHTED; the
            # state weighting is applied outside the integral below.
            joint = np.exp(log_density.sum())
            standard_normal_2d = np.exp(-0.5 * (z_u**2 + z_v**2)) / (
                2.0 * np.pi
            )
            return float(joint * standard_normal_2d)

        integral, _ = dblquad(
            integrand,
            -8.0,
            8.0,
            lambda _z_u: -8.0,
            lambda _z_u: 8.0,
            epsabs=1e-10,
            epsrel=1e-10,
        )
        state_integrals.append(integral)

    # Each state's marginal log-likelihood is weighted by its mean
    # per-county weight (1/3 here) — the AM-01 outside weighting.
    state_mean_w = np.array([weights[state_ids == s].mean() for s in [0, 1]])
    brute_force_nll = -(state_mean_w * np.log(state_integrals)).sum()
    assert model.final_nll_ == pytest.approx(brute_force_nll, abs=1e-4)


def test_unweighted_synthetic_recovery(
    synthetic_panel, unweighted_synthetic_fit
):
    """Diagnostic: the fitted model can recover a well-identified panel."""
    coefficient_correlation = np.corrcoef(
        unweighted_synthetic_fit.beta_, synthetic_panel.beta
    )[0, 1]
    sigma_u_relative_error = (
        abs(unweighted_synthetic_fit.sigma_u_ - synthetic_panel.sigma_u)
        / synthetic_panel.sigma_u
    )

    assert coefficient_correlation > 0.95
    assert sigma_u_relative_error < 0.50
    assert unweighted_synthetic_fit.sigma_v_ > 0.0
    assert unweighted_synthetic_fit.phi_ > 0.0


def test_production_weighted_synthetic_recovery(
    synthetic_panel, production_weighted_synthetic_fit
):
    """Required recovery check using the paper's production weights."""
    coefficient_correlation = np.corrcoef(
        production_weighted_synthetic_fit.beta_, synthetic_panel.beta
    )[0, 1]
    sigma_u_relative_error = (
        abs(
            production_weighted_synthetic_fit.sigma_u_
            - synthetic_panel.sigma_u
        )
        / synthetic_panel.sigma_u
    )

    assert coefficient_correlation > 0.95
    assert sigma_u_relative_error < 0.50


def test_transfer_predict_uses_seeded_joint_sigma_draws(
    synthetic_panel, unweighted_synthetic_fit
):
    X = synthetic_panel.X[:137]
    n_draws = 1025
    seed = 31415

    actual = unweighted_synthetic_fit.transfer_predict(
        X, n_draws=n_draws, seed=seed
    )
    repeated = unweighted_synthetic_fit.transfer_predict(
        X, n_draws=n_draws, seed=seed
    )
    rng = np.random.default_rng(seed)
    uv = rng.standard_normal((n_draws, 2)) @ unweighted_synthetic_fit.L_.T
    eta0 = (
        unweighted_synthetic_fit.intercept_
        + X @ unweighted_synthetic_fit.beta_
    )
    expected = expit(
        eta0[None, :] + uv[:, :1] + uv[:, 1:] * X[:, [0]].T
    ).mean(axis=0)
    intercept_only = expit(eta0[None, :] + uv[:, :1]).mean(axis=0)

    np.testing.assert_allclose(
        unweighted_synthetic_fit.L_ @ unweighted_synthetic_fit.L_.T,
        unweighted_synthetic_fit.Sigma_,
    )
    np.testing.assert_allclose(actual, repeated, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    assert np.max(np.abs(expected - intercept_only)) > 1e-4
    assert np.all((actual > 0.0) & (actual < 1.0))


def test_transfer_marginalization_compresses_dispersion(
    synthetic_panel, unweighted_synthetic_fit
):
    transferred = unweighted_synthetic_fit.transfer_predict(
        synthetic_panel.X,
        n_draws=5000,
        seed=2026,
    )

    assert np.std(transferred) < np.std(synthetic_panel.conditional_mean)


def test_random_slope_failure_falls_back_to_intercept(monkeypatch):
    rng = np.random.default_rng(99)
    state_ids = np.repeat(np.arange(4), 6)
    X = rng.normal(size=(len(state_ids), 2))
    y = expit(
        -0.5
        + X @ np.array([0.6, -0.3])
        + np.repeat([-0.2, 0.1, 0.3, -0.1], 6)
    )
    weights = np.full(len(y), 1.0 / 6.0)
    model = BetaMultilevel(
        seed=3,
        n_quad=3,
        adam_iter=30,
        lbfgs_iter=10,
    )
    original_fit_spec = model._fit_spec
    calls = []

    def force_slope_failure(spec, *args):
        calls.append(spec)
        if spec == "slope":
            raise BetaFitError("forced random-slope failure")
        return original_fit_spec(spec, *args)

    monkeypatch.setattr(model, "_fit_spec", force_slope_failure)
    model.fit(X, y, state_ids=state_ids, ntl_idx=0, weights=weights)
    prediction = model.transfer_predict(X, n_draws=200, seed=11)

    assert calls == ["slope", "intercept"]
    assert model.spec_used == "intercept_only"
    assert model.sigma_v_ == 0.0
    assert np.all(np.isfinite(prediction))


def test_random_slope_optimizer_failure_triggers_fallback(monkeypatch):
    rng = np.random.default_rng(991)
    state_ids = np.repeat(np.arange(4), 6)
    X = rng.normal(size=(len(state_ids), 2))
    y = expit(
        -0.4
        + X @ np.array([0.5, -0.25])
        + np.repeat([-0.25, 0.05, 0.3, -0.1], 6)
    )
    weights = np.full(len(y), 1.0 / 6.0)
    original_step = torch.optim.LBFGS.step
    step_calls = 0

    def fail_first_lbfgs_step(optimizer, closure):
        nonlocal step_calls
        step_calls += 1
        if step_calls == 1:
            raise RuntimeError("forced slope optimizer failure")
        return original_step(optimizer, closure)

    monkeypatch.setattr(torch.optim.LBFGS, "step", fail_first_lbfgs_step)
    model = BetaMultilevel(
        seed=8,
        n_quad=3,
        adam_iter=20,
        lbfgs_iter=5,
    ).fit(X, y, state_ids=state_ids, ntl_idx=0, weights=weights)

    assert model.spec_used == "intercept_only"
    assert step_calls == 2


def test_tune_mtry_inner_loco_returns_grid_member():
    rng = np.random.default_rng(123)
    state_ids = np.repeat(np.arange(6), 8)
    X = rng.normal(size=(len(state_ids), 6))
    y = expit(-0.7 + 0.8 * X[:, 0] - 0.3 * X[:, 1])
    grid = (2, 4, 6)

    selected = tune_mtry_inner_loco(
        X,
        y,
        state_ids,
        grid=grid,
        n_inner=3,
        n_estimators=8,
        seed=77,
    )

    assert selected in grid


def test_fit_rf_responds_to_sample_weights():
    # With no possible split, the root-leaf prediction must expose the
    # observation weights directly (averaged over deterministic bootstraps).
    X = np.zeros((20, 1))
    y = np.r_[np.zeros(10), np.ones(10)]
    uniform = np.ones(20)
    emphasize_ones = np.r_[np.ones(10), np.full(10, 100.0)]

    uniform_prediction = fit_rf(
        X,
        y,
        sample_weight=uniform,
        max_features=1,
        n_estimators=100,
        seed=17,
    ).predict([[0.0]])[0]
    weighted_prediction = fit_rf(
        X,
        y,
        sample_weight=emphasize_ones,
        max_features=1,
        n_estimators=100,
        seed=17,
    ).predict([[0.0]])[0]

    assert weighted_prediction > uniform_prediction + 0.30


def test_in_state_reference_is_finite_and_input_aligned():
    rng = np.random.default_rng(810)
    n = 25
    X_raw = pd.DataFrame(
        {
            "ntl_mean": np.linspace(-2.0, 2.0, n),
            "rain_mean": rng.normal(size=n),
            "elev_mean": rng.normal(size=n),
        },
        index=np.arange(100, 100 + n),
    )
    X_raw.loc[103, "rain_mean"] = np.nan
    y = np.clip(
        expit(
            -0.8
            + 0.7 * X_raw["ntl_mean"].to_numpy()
            + 0.2 * np.nan_to_num(X_raw["rain_mean"].to_numpy())
        )
        + rng.normal(0.0, 0.015, n),
        0.01,
        0.99,
    )
    grid = (1, 2, 3)

    result = in_state_reference(
        X_raw,
        y,
        ntl_col="ntl_mean",
        pop=np.linspace(1_000.0, 5_000.0, n),
        n_splits=5,
        seed=17,
        mtry_grid=grid,
        n_estimators=12,
        tune_estimators=8,
    )

    for method in ("beta", "rf"):
        assert result[method].shape == (n,)
        assert np.all(np.isfinite(result[method]))
        # The signal is monotone in input row order; a fold-order rather than
        # input-order return would destroy this strong rank relationship.
        assert spearmanr(result[method], X_raw["ntl_mean"]).statistic > 0.80
    # H-02 nested tuning returns one mtry per outer split.
    assert len(result["rf_max_features"]) == 5
    assert all(m in grid for m in result["rf_max_features"])
    assert isinstance(result["notes"], list)


def test_predict_stays_strictly_interior_under_separation():
    """AM-06 completion: a separated fixed-effects fit must still emit
    strictly interior predictions (the anchor's hard contract)."""
    rng = np.random.default_rng(7)
    X = rng.normal(size=(18, 6))
    y = np.clip(expit(3.0 * X[:, 0]), 0.02, 0.98)
    bm = BetaMultilevel(re="none", seed=0).fit(X, y)
    extreme = np.zeros((2, 6))
    extreme[0, 0] = 1e6
    extreme[1, 0] = -1e6
    p = bm.predict(extreme)
    assert np.all((p > 0.0) & (p < 1.0))
