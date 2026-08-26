"""Independent adversarial checks for the micro-allocation mechanics.

The NumPy calculations in this file are direct translations of the equations
in DESIGN.md, rather than adaptations of ``povmap.micro_model`` internals.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from povmap.anchor import anchor_logit_shift
from povmap.micro_model import (
    MicroAllocator,
    anchored_person_masses,
    state_equal_mse,
    tune_lambda,
)


def _reference_rates(Z, d, u, p, X, W, b, *, stabilize=True):
    """DESIGN.md exponential-tilt rate, evaluated independently in NumPy."""
    tilt = np.asarray(X, dtype=np.float64) @ np.asarray(W, dtype=np.float64).T
    tilt = tilt + np.asarray(b, dtype=np.float64)
    score = tilt @ np.asarray(Z, dtype=np.float64).T
    log_weight = np.log(np.asarray(d, dtype=np.float64))[None, :] + score
    if stabilize:
        log_weight = log_weight - log_weight.max(axis=1, keepdims=True)
    weight = np.exp(log_weight)
    poor = weight @ np.asarray(p, dtype=np.float64)
    universe = weight @ np.asarray(u, dtype=np.float64)
    return poor / universe


def _stored_linear_model(Z, d, u, p, n_features):
    """Initialize the public object and store a pool without optimizing it."""
    model = MicroAllocator(n_features, Z.shape[1], seed=91)
    model.fit(
        Z,
        d,
        u,
        p,
        np.zeros((1, n_features)),
        np.array([0.2]),
        np.array([100.0]),
        np.array([0]),
        max_iter=0,
        device="cpu",
    )
    return model


def test_predict_rates_matches_independent_numpy_on_240_seeded_cases():
    """Fixed public parameters reproduce the defining allocation equation."""
    rng = np.random.default_rng(20260825)
    for _ in range(240):
        n_hh = int(rng.integers(4, 24))
        n_county = int(rng.integers(1, 8))
        n_z = int(rng.integers(1, 6))
        n_features = int(rng.integers(1, 6))
        Z = rng.normal(0, 0.7, (n_hh, n_z))
        d = rng.lognormal(0, 0.5, n_hh)
        u = rng.integers(1, 7, n_hh).astype(float)
        p = np.array([rng.integers(0, int(v) + 1) for v in u], dtype=float)
        # Guarantee both statuses so all reference rates are meaningful.
        p[0] = 0.0
        p[1] = u[1]
        X = rng.normal(0, 0.6, (n_county, n_features))
        W = rng.normal(0, 0.25, (n_z, n_features))
        b = rng.normal(0, 0.2, n_z)

        model = _stored_linear_model(Z, d, u, p, n_features)
        with torch.no_grad():
            model.net_.weight.copy_(torch.tensor(W, dtype=torch.float32))
            model.net_.bias.copy_(torch.tensor(b, dtype=torch.float32))

        expected = _reference_rates(Z, d, u, p, X, W, b)
        actual = model.predict_rates(X)
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)


def test_row_max_stabilization_is_rate_invariant_on_240_seeded_cases():
    """Subtracting one constant per county cancels from numerator/denominator."""
    rng = np.random.default_rng(443)
    for _ in range(240):
        n_hh, n_county, n_z, n_features = 12, 5, 3, 4
        Z = rng.normal(0, 0.35, (n_hh, n_z))
        d = rng.lognormal(0, 0.3, n_hh)
        u = rng.integers(1, 6, n_hh).astype(float)
        p = rng.uniform(0, 1, n_hh) * u
        X = rng.normal(0, 0.35, (n_county, n_features))
        W = rng.normal(0, 0.3, (n_z, n_features))
        b = rng.normal(0, 0.2, n_z)
        stable = _reference_rates(Z, d, u, p, X, W, b, stabilize=True)
        direct = _reference_rates(Z, d, u, p, X, W, b, stabilize=False)
        np.testing.assert_allclose(stable, direct, rtol=2e-14, atol=2e-14)


def test_extreme_fixed_tilts_still_follow_unclipped_design_equation():
    """A row-max shift is sufficient; elementwise clipping is not invariant."""
    Z = np.array([[2.0], [1.0], [0.0]])
    d = np.ones(3)
    u = np.ones(3)
    p = np.array([1.0, 0.0, 0.0])
    X = np.array([[1.0]])
    W = np.array([[40.0]])
    b = np.array([0.0])
    model = _stored_linear_model(Z, d, u, p, n_features=1)
    with torch.no_grad():
        model.net_.weight.copy_(torch.tensor(W, dtype=torch.float32))
        model.net_.bias.copy_(torch.tensor(b, dtype=torch.float32))

    # DESIGN.md gives scores [80, 40, 0], so the poor first household carries
    # virtually all mass and the rate is 1.  The repository clamps these to
    # [30, 30, 0], tying the first two households and returning 0.5.
    expected = _reference_rates(Z, d, u, p, X, W, b)
    actual = model.predict_rates(X)
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "VMICRO-002: src/povmap/micro_model.py:59-64,151-154 advertise a "
        "pooled-mass alpha solve that is not the fixed-population paper anchor"
    ),
)
def test_pooled_mass_alpha_for_state_target_matches_fixed_population_anchor():
    """The documented alternate alpha convention can miss the paper target."""
    # Both counties use the same pool, including a mixed-status household.
    # The rows have universe [100, 900] and unanchored rates [.01, .90].
    u = np.array([2.0, 1.0, 1.0])
    p = np.array([1.0, 1.0, 0.0])
    weights = np.array([[0.5, 0.5, 98.5], [0.5, 809.5, 89.5]])
    poor0 = weights @ p
    universe0 = weights @ u
    nonpoor0 = universe0 - poor0
    rates0 = poor0 / universe0
    target = 0.30
    np.testing.assert_allclose(universe0, [100.0, 900.0], rtol=0, atol=0)
    np.testing.assert_allclose(rates0, [0.01, 0.90], rtol=0, atol=1e-16)

    # This is the alternate pooled-person-mass solve explicitly given in the
    # module docstring: alpha*sum(P)/(alpha*sum(P)+sum(N)) = target.
    alpha = target * nonpoor0.sum() / ((1.0 - target) * poor0.sum())
    delta = math.log(alpha)
    poor1, universe1 = anchored_person_masses(weights, p, u, delta)
    mass_solved_rates = poor1 / universe1
    assert poor1.sum() / universe1.sum() == pytest.approx(target, abs=1e-15)

    paper_rates = anchor_logit_shift(rates0, universe0, target)
    assert np.average(paper_rates, weights=universe0) == pytest.approx(
        target, abs=1e-12
    )
    assert np.average(mass_solved_rates, weights=universe0) == pytest.approx(
        0.4261397449, abs=1e-10
    )
    assert np.max(np.abs(mass_solved_rates - paper_rates)) > 0.14
    np.testing.assert_allclose(mass_solved_rates, paper_rates, rtol=1e-12, atol=1e-12)


def test_anchor_and_micro_mass_shift_are_identical_below_clip_boundary():
    """ANCHOR-001 fixed: with no clipping, the rate-level anchor and the
    odds-scaled person masses agree exactly even at 1e-6 rates."""
    u = np.array([2.0, 1.0, 1.0])
    p = np.array([1.0, 1.0, 0.0])
    epsilon = 1e-12
    weights = np.array(
        [
            [1e-4 - epsilon, epsilon, 100.0 - 2e-4 + epsilon],
            [10.0, 10.0, 70.0],
        ]
    )
    poor0 = weights @ p
    universe0 = weights @ u
    rates0 = poor0 / universe0
    np.testing.assert_allclose(rates0, [1e-6, 0.2], rtol=0, atol=2e-17)
    target = 0.10
    paper_rates = anchor_logit_shift(rates0, universe0, target)

    # The anchor applies one common delta to every county, including the
    # 1e-6-rate one; the odds-scaled person masses reproduce it exactly.
    deltas = np.log(paper_rates / (1.0 - paper_rates)) - np.log(
        rates0 / (1.0 - rates0)
    )
    assert np.ptp(deltas) < 1e-9
    poor1, universe1 = anchored_person_masses(weights, p, u, float(deltas[1]))
    micro_rates = poor1 / universe1
    assert np.average(micro_rates, weights=universe0) == pytest.approx(
        target, abs=1e-10
    )
    np.testing.assert_allclose(micro_rates, paper_rates, rtol=1e-9, atol=1e-12)


def test_state_equal_loss_matches_two_state_toy_and_240_random_panels():
    """Each state contributes 1/S, independent of its county count."""
    pred = np.array([0.2, 0.1, 0.1, 0.1])
    actual = np.array([0.0, 0.1, 0.1, 0.3])
    state = np.array([10, 20, 20, 20])
    reference = 0.5 * (0.2**2) + 0.5 * np.mean([0.0, 0.0, 0.2**2])
    assert state_equal_mse(pred, actual, state) == pytest.approx(reference, abs=1e-15)

    rng = np.random.default_rng(712)
    for _ in range(240):
        counts = rng.integers(1, 9, size=int(rng.integers(2, 8)))
        labels = np.repeat(np.arange(counts.size) * 7 + 3, counts)
        permutation = rng.permutation(labels.size)
        labels = labels[permutation]
        pred = rng.uniform(0, 1, labels.size)
        actual = rng.uniform(0, 1, labels.size)
        reference = np.mean(
            [
                np.mean((pred[labels == s] - actual[labels == s]) ** 2)
                for s in np.unique(labels)
            ]
        )
        assert state_equal_mse(pred, actual, labels) == pytest.approx(
            reference, rel=2e-15, abs=2e-15
        )


def test_training_objective_ridge_penalizes_weight_matrix_not_bias():
    """One zero-learning-rate iteration exposes the exact documented loss."""
    rng = np.random.default_rng(843)
    n_hh, n_county, n_z, n_features = 17, 5, 3, 2
    Z = rng.normal(0, 0.3, (n_hh, n_z))
    d = rng.lognormal(0, 0.2, n_hh)
    u = rng.integers(1, 5, n_hh).astype(float)
    p = rng.uniform(0.05, 0.8, n_hh) * u
    X = rng.normal(0, 0.4, (n_county, n_features))
    y = rng.uniform(0.1, 0.7, n_county)
    states = np.array([4, 4, 9, 9, 9])
    W = np.array([[0.4, -0.2], [0.1, 0.3], [-0.5, 0.25]])
    b = np.array([1.5, -0.8, 0.6])  # large enough to expose bias penalization
    lam = 0.37

    model = MicroAllocator(n_features, n_z)
    with torch.no_grad():
        model.net_.weight.copy_(torch.tensor(W, dtype=torch.float32))
        model.net_.bias.copy_(torch.tensor(b, dtype=torch.float32))
    model.fit(
        Z,
        d,
        u,
        p,
        X,
        y,
        np.full(n_county, 10_000.0),
        states,
        lam=lam,
        lr=0.0,
        max_iter=1,
        patience=2,
        device="cpu",
    )
    rates = _reference_rates(Z, d, u, p, X, W, b)
    expected = state_equal_mse(rates, y, states) + lam * np.square(W).sum()
    including_bias = expected + lam * np.square(b).sum()
    assert model.loss_history_[0] == pytest.approx(expected, rel=2e-6, abs=2e-7)
    assert abs(model.loss_history_[0] - including_bias) > 0.5


def test_mlp_ridge_penalizes_both_weight_matrices_and_neither_bias():
    rng = np.random.default_rng(1834)
    n_hh, n_county, n_z, n_features, hidden = 11, 4, 2, 3, 2
    Z = rng.normal(0, 0.25, (n_hh, n_z))
    d = rng.lognormal(0, 0.2, n_hh)
    u = rng.integers(1, 5, n_hh).astype(float)
    p = rng.uniform(0.1, 0.9, n_hh) * u
    X = rng.normal(0, 0.3, (n_county, n_features))
    y = rng.uniform(0.1, 0.6, n_county)
    states = np.array([2, 2, 7, 7])
    W1 = np.array([[0.2, -0.3, 0.4], [-0.1, 0.5, 0.25]])
    b1 = np.array([0.8, -0.6])
    W2 = np.array([[0.3, -0.2], [-0.4, 0.15]])
    b2 = np.array([0.7, -0.5])
    lam = 0.41

    model = MicroAllocator(n_features, n_z, hidden=hidden, seed=4)
    with torch.no_grad():
        model.net_[0].weight.copy_(torch.tensor(W1, dtype=torch.float32))
        model.net_[0].bias.copy_(torch.tensor(b1, dtype=torch.float32))
        model.net_[2].weight.copy_(torch.tensor(W2, dtype=torch.float32))
        model.net_[2].bias.copy_(torch.tensor(b2, dtype=torch.float32))
    model.fit(
        Z,
        d,
        u,
        p,
        X,
        y,
        np.ones(n_county),
        states,
        lam=lam,
        lr=0.0,
        max_iter=1,
        device="cpu",
    )

    hidden_value = np.tanh(X @ W1.T + b1)
    tilt = hidden_value @ W2.T + b2
    score = tilt @ Z.T
    log_weight = np.log(d)[None, :] + score
    log_weight -= log_weight.max(axis=1, keepdims=True)
    weight = np.exp(log_weight)
    rates = (weight @ p) / (weight @ u)
    ridge = np.square(W1).sum() + np.square(W2).sum()
    expected = state_equal_mse(rates, y, states) + lam * ridge
    including_bias = expected + lam * (np.square(b1).sum() + np.square(b2).sum())
    assert model.loss_history_[0] == pytest.approx(expected, rel=3e-6, abs=3e-7)
    assert abs(model.loss_history_[0] - including_bias) > 0.2


def test_fit_objective_is_normalized_state_mean_plus_lambda_ridge():
    """VMICRO-003 resolution: DESIGN.md now specifies the NORMALIZED data
    term (state-equal-weighted mean, weights summing to one) with lambda
    parameterized against it — this test pins that decided objective."""
    rng = np.random.default_rng(843)
    n_hh, n_county, n_z, n_features = 17, 5, 3, 2
    Z = rng.normal(0, 0.3, (n_hh, n_z))
    d = rng.lognormal(0, 0.2, n_hh)
    u = rng.integers(1, 5, n_hh).astype(float)
    p = rng.uniform(0.05, 0.8, n_hh) * u
    X = rng.normal(0, 0.4, (n_county, n_features))
    y = rng.uniform(0.1, 0.7, n_county)
    states = np.array([4, 4, 9, 9, 9])
    W = np.array([[0.4, -0.2], [0.1, 0.3], [-0.5, 0.25]])
    b = np.array([1.5, -0.8, 0.6])
    lam = 0.37

    model = MicroAllocator(n_features, n_z)
    with torch.no_grad():
        model.net_.weight.copy_(torch.tensor(W, dtype=torch.float32))
        model.net_.bias.copy_(torch.tensor(b, dtype=torch.float32))
    model.fit(
        Z,
        d,
        u,
        p,
        X,
        y,
        np.full(n_county, 10_000.0),
        states,
        lam=lam,
        lr=0.0,
        max_iter=1,
        patience=2,
        device="cpu",
    )

    rates = _reference_rates(Z, d, u, p, X, W, b)
    state_loss_sum = sum(
        np.mean((rates[states == state] - y[states == state]) ** 2)
        for state in np.unique(states)
    )
    # DESIGN.md (post-VMICRO-003): data term = state-equal-weighted MEAN
    # (weights sum to one), i.e. the mean over states of within-state MSE.
    n_states = len(np.unique(states))
    design_objective = state_loss_sum / n_states + lam * np.square(W).sum()
    implemented_objective = model.loss_history_[0]
    assert implemented_objective == pytest.approx(design_objective, rel=2e-6, abs=2e-7)


def test_allocate_matches_independent_full_pool_numpy_on_220_seeded_cases():
    """Subsampled fitting never truncates the independently evaluated pool."""
    rng = np.random.default_rng(1259)
    for _ in range(220):
        n_hh = int(rng.integers(5, 22))
        n_county = int(rng.integers(1, 6))
        n_z = int(rng.integers(1, 5))
        n_features = int(rng.integers(1, 5))
        Z = rng.normal(0, 0.4, (n_hh, n_z))
        d = rng.lognormal(0, 0.4, n_hh)
        u = rng.integers(1, 7, n_hh).astype(float)
        p = rng.uniform(0, 1, n_hh) * u
        X_new = rng.normal(0, 0.4, (n_county, n_features))
        W = rng.normal(0, 0.25, (n_z, n_features))
        b = rng.normal(0, 0.15, n_z)
        pop_new = np.exp(rng.uniform(0, math.log(1e7), n_county))

        model = MicroAllocator(n_features, n_z, seed=19)
        model.fit(
            Z,
            d,
            u,
            p,
            np.zeros((2, n_features)),
            np.array([0.2, 0.3]),
            np.ones(2),
            np.array([0, 1]),
            hh_subsample=max(1, n_hh // 3),
            seed=19,
            max_iter=0,
            device="cpu",
        )
        with torch.no_grad():
            model.net_.weight.copy_(torch.tensor(W, dtype=torch.float32))
            model.net_.bias.copy_(torch.tensor(b, dtype=torch.float32))

        # Independent DESIGN equation over all n_hh households, followed by
        # the required universe-person row scaling.
        tilt = X_new @ W.T + b
        log_weight = np.log(d)[None, :] + tilt @ Z.T
        log_weight -= log_weight.max(axis=1, keepdims=True)
        raw_weight = np.exp(log_weight)
        reference = raw_weight * (pop_new / (raw_weight @ u))[:, None]

        observed = model.allocate(X_new, pop_new).astype(np.float64)
        assert observed.shape == (n_county, n_hh)
        assert np.all(observed >= 0)
        np.testing.assert_allclose(observed, reference, rtol=3e-6, atol=5e-7)
        np.testing.assert_allclose(observed @ u, pop_new, rtol=3e-6, atol=2e-6)
        np.testing.assert_allclose(
            (observed @ p) / (observed @ u),
            (reference @ p) / (reference @ u),
            rtol=1e-6,
            atol=1e-7,
        )


def test_allocate_uses_full_pool_and_scales_each_row_to_universe_population():
    rng = np.random.default_rng(992)
    n_hh, n_z, n_features = 41, 4, 3
    Z = rng.normal(0, 0.5, (n_hh, n_z))
    d = rng.lognormal(0, 0.3, n_hh)
    u = rng.integers(1, 7, n_hh).astype(float)
    p = rng.uniform(0, 1, n_hh) * u
    X_train = rng.normal(size=(6, n_features))
    y = rng.uniform(0.1, 0.6, 6)
    model = MicroAllocator(n_features, n_z, seed=51)
    model.fit(
        Z,
        d,
        u,
        p,
        X_train,
        y,
        np.full(6, 1_000.0),
        np.array([0, 0, 1, 1, 1, 1]),
        hh_subsample=9,
        seed=51,
        max_iter=3,
        device="cpu",
    )
    X_new = rng.normal(size=(4, n_features))
    pop_new = np.array([1.0, 123.5, 1.0e5, 8.7e7])
    allocation = model.allocate(X_new, pop_new)
    assert allocation.shape == (4, n_hh), "inference must restore all 41 households"
    assert allocation.dtype == np.float32
    assert np.all(np.isfinite(allocation))
    assert np.all(allocation >= 0)
    universe = allocation.astype(np.float64) @ u
    np.testing.assert_allclose(universe, pop_new, rtol=2e-7, atol=2e-6)
    allocated_rates = (allocation.astype(np.float64) @ p) / universe
    np.testing.assert_allclose(
        allocated_rates, model.predict_rates(X_new), rtol=1e-6, atol=1e-7
    )


def test_same_seed_is_deterministic_with_mlp_and_household_subsample():
    rng = np.random.default_rng(1776)
    n_hh, n_county, n_z, n_features = 50, 10, 3, 4
    Z = rng.normal(size=(n_hh, n_z))
    d = rng.lognormal(0, 0.4, n_hh)
    u = rng.integers(1, 6, n_hh).astype(float)
    p = rng.uniform(0, 1, n_hh) * u
    X = rng.normal(size=(n_county, n_features))
    y = rng.uniform(0.05, 0.7, n_county)
    state = np.repeat([2, 8], 5)

    def fit_once():
        out = MicroAllocator(n_features, n_z, hidden=5, seed=77)
        out.fit(
            Z,
            d,
            u,
            p,
            X,
            y,
            np.full(n_county, 2_000.0),
            state,
            lam=0.02,
            lr=0.01,
            max_iter=25,
            patience=50,
            hh_subsample=23,
            seed=77,
            device="cpu",
        )
        return out

    first = fit_once()
    second = fit_once()
    np.testing.assert_array_equal(first.loss_history_, second.loss_history_)
    np.testing.assert_array_equal(first.predict_rates(X), second.predict_rates(X))
    for left, right in zip(
        first.net_.parameters(), second.net_.parameters(), strict=True
    ):
        torch.testing.assert_close(left, right, rtol=0, atol=0)


def test_tune_lambda_runs_actual_inner_loco_folds(monkeypatch):
    """VMICRO-004 fixed: one fit per (lambda, held state), like mtry."""
    fit_state_sets = []

    def fake_fit(self, Z, d, u, p, X, y, pop, state_idx, **kwargs):
        fit_state_sets.append(tuple(np.unique(state_idx)))
        return self

    def fake_predict_rates(self, X):
        return np.full(len(X), 0.25)

    monkeypatch.setattr(MicroAllocator, "fit", fake_fit)
    monkeypatch.setattr(MicroAllocator, "predict_rates", fake_predict_rates)

    states = np.repeat([10, 20, 30, 40], 2)
    X = np.arange(16, dtype=float).reshape(8, 2)
    y = np.linspace(0.1, 0.4, 8)
    grid = [0.01, 0.1]
    tune_lambda(
        np.ones((3, 1)),
        np.ones(3),
        np.ones(3),
        np.array([0.0, 0.0, 1.0]),
        X,
        y,
        np.ones(8),
        states,
        grid=grid,
        n_inner=2,
        seed=5,
    )

    # Two-fold inner LOCO: each lambda fits twice, each fit retaining three
    # of the four outer-training states (exactly one held out at a time).
    assert len(fit_state_sets) == len(grid) * 2
    assert all(len(training_states) == 3 for training_states in fit_state_sets)
