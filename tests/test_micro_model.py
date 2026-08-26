"""Synthetic, seeded tests for povmap.micro_model — no real data required.

Generative design: households get a demographic composition z and a
per-person poverty probability driven by z; counties get a TRUE tilt map
that is linear in their features (so the truth lies in the model class);
county rates come from the implied exponential-tilting mixture. States 0-6
train, states 7-9 are held out — the fit never sees held-out labels.
"""

import numpy as np
import pytest
from scipy.special import expit, logit
from scipy.stats import spearmanr

from povmap.anchor import anchor_logit_shift
from povmap.micro_model import (
    MicroAllocator,
    anchored_person_masses,
    state_equal_mse,
    tune_lambda,
)

N_HH, N_COUNTY, N_STATE, K, F = 2000, 150, 10, 6, 8
N_TRAIN_STATES = 7
FIT_KW = dict(  # noqa: C408
    lam=1e-5, lr=0.05, max_iter=600, tol=1e-10, patience=50, device="cpu", seed=0
)


def make_synth(seed=7):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(N_HH, K))
    d = rng.lognormal(0.0, 0.4, N_HH)
    u = rng.integers(1, 6, N_HH).astype(float)  # 1-5 universe persons
    gamma = np.array([0.9, -0.6, 0.5, -0.3, 0.2, 0.1])
    p = rng.binomial(u.astype(int), expit(-1.9 + Z @ gamma)).astype(float)
    X = rng.normal(size=(N_COUNTY, F))
    W_true = rng.normal(0.0, 0.18, (K, F))
    b_true = rng.normal(0.0, 0.05, K)
    tilt = X @ W_true.T + b_true  # (C, K)
    logw = np.log(d)[None, :] + tilt @ Z.T
    logw -= logw.max(axis=1, keepdims=True)
    w = np.exp(logw)
    r_true = (w @ p) / (w @ u)
    y = np.clip(r_true + rng.normal(0.0, 0.004, N_COUNTY), 1e-3, 1 - 1e-3)
    state_idx = np.repeat(np.arange(N_STATE), N_COUNTY // N_STATE)
    train = state_idx < N_TRAIN_STATES
    return dict(  # noqa: C408
        Z=Z,
        d=d,
        u=u,
        p=p,
        X=X,
        r_true=r_true,
        y=y,
        state_idx=state_idx,
        pop=rng.uniform(5e3, 2e5, N_COUNTY),
        train=train,
        ho=~train,
    )


@pytest.fixture(scope="module")
def synth():
    return make_synth()


@pytest.fixture(scope="module")
def fitted(synth):
    s, tr = synth, synth["train"]
    model = MicroAllocator(F, K, seed=0)
    model.fit(
        s["Z"], s["d"], s["u"], s["p"],
        s["X"][tr], s["y"][tr], s["pop"][tr], s["state_idx"][tr],
        **FIT_KW,
    )
    return model


def _rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def test_recovers_holdout_rates(synth, fitted):
    """Held-out states: corr > 0.7 with truth, RMSE well under no-model."""
    s = synth
    pred = fitted.predict_rates(s["X"][s["ho"]])
    truth = s["r_true"][s["ho"]]
    assert np.corrcoef(pred, truth)[0, 1] > 0.7
    national = float((s["d"] @ s["p"]) / (s["d"] @ s["u"]))
    baseline = _rmse(np.full_like(truth, national), truth)
    assert _rmse(pred, truth) < 0.6 * baseline


def test_scale_invariance_in_d(synth, fitted):
    """Multiplying all household weights by 10 changes nothing material."""
    s, tr, ho = synth, synth["train"], synth["ho"]
    base = fitted.predict_rates(s["X"][ho])
    # Mechanics, sharp: same tilt map over a 10x-weighted pool -> same rates.
    m2 = MicroAllocator(F, K, seed=0)
    m2.fit(
        s["Z"], s["d"] * 10.0, s["u"], s["p"],
        s["X"][tr], s["y"][tr], s["pop"][tr], s["state_idx"][tr],
        max_iter=0, device="cpu",
    )
    m2.net_.load_state_dict(fitted.net_.state_dict())
    np.testing.assert_allclose(m2.predict_rates(s["X"][ho]), base, atol=1e-5)
    # End to end: a full refit on the scaled pool lands in the same place.
    m3 = MicroAllocator(F, K, seed=0)
    m3.fit(
        s["Z"], s["d"] * 10.0, s["u"], s["p"],
        s["X"][tr], s["y"][tr], s["pop"][tr], s["state_idx"][tr],
        **FIT_KW,
    )
    np.testing.assert_allclose(m3.predict_rates(s["X"][ho]), base, atol=1e-3)


def test_allocate_universe_scale(synth, fitted):
    """Rows of allocate() sum to pop_new on the person-universe scale."""
    s, ho = synth, synth["ho"]
    alloc = fitted.allocate(s["X"][ho], s["pop"][ho])
    assert alloc.shape == (int(ho.sum()), N_HH)
    assert alloc.dtype == np.float32
    assert np.all(alloc >= 0)
    universe = alloc.astype(np.float64) @ s["u"]
    np.testing.assert_allclose(universe, s["pop"][ho], rtol=1e-4)
    # Row scaling leaves implied rates untouched.
    r_alloc = (alloc.astype(np.float64) @ s["p"]) / universe
    np.testing.assert_allclose(
        r_alloc, fitted.predict_rates(s["X"][ho]), atol=1e-5
    )


def test_anchored_person_masses(synth, fitted):
    """Mass anchor hits a target state rate via a pure logit shift."""
    s, ho = synth, synth["ho"]
    alloc = fitted.allocate(s["X"][ho], s["pop"][ho]).astype(np.float64)
    poor0 = alloc @ s["p"]
    univ0 = alloc @ s["u"]
    r0 = poor0 / univ0
    target = 0.8 * float(poor0.sum() / univ0.sum())

    # VMICRO-002 contract: delta comes from the fixed-population rate-level
    # solve (the shared anchor code path), never a pooled-mass identity.
    r_shared = anchor_logit_shift(r0, univ0, target)
    deltas = logit(r_shared) - logit(r0)
    assert np.ptp(deltas) < 1e-9  # one common logit shift
    delta = float(deltas.mean())
    assert delta < 0  # target below current level -> downward shift

    poor1, univ1 = anchored_person_masses(alloc, s["p"], s["u"], delta)
    # Populations are physical: each county's universe mass is unchanged.
    np.testing.assert_allclose(univ1, univ0, rtol=1e-12)
    # Rates equal the shared logit-shifted rates exactly, so the
    # fixed-population state mean hits the target.
    r1 = poor1 / univ1
    np.testing.assert_allclose(r1, expit(logit(r0) + delta), atol=1e-12)
    np.testing.assert_allclose(r1, r_shared, atol=1e-9)
    assert float((univ1 / univ1.sum()) @ r1) == pytest.approx(target, abs=1e-9)
    assert spearmanr(r0, r1).statistic == pytest.approx(1.0)
    # Method alias on the class matches the module-level function.
    pm, um = MicroAllocator.anchored_person_masses(alloc, s["p"], s["u"], delta)
    np.testing.assert_allclose(pm, poor1, rtol=0)
    np.testing.assert_allclose(um, univ1, rtol=0)


def test_rates_interior_and_loss_decreases(synth, fitted):
    s = synth
    for mask in (s["train"], s["ho"]):
        r = fitted.predict_rates(s["X"][mask])
        assert np.all(r > 0.0) and np.all(r < 1.0)
    h = fitted.loss_history_
    assert fitted.n_iter_ == len(h) <= FIT_KW["max_iter"]
    assert len(h) >= 10
    assert h[-1] < 0.5 * h[0]


def test_tune_lambda_prefers_small_penalty(synth):
    s, tr = synth, synth["train"]
    best, scores = tune_lambda(
        s["Z"], s["d"], s["u"], s["p"],
        s["X"][tr], s["y"][tr], s["pop"][tr], s["state_idx"][tr],
        grid=[1e-5, 10.0], n_inner=2, seed=0,
        lr=0.05, max_iter=150, tol=1e-10, patience=200, device="cpu",
    )
    assert best == pytest.approx(1e-5)
    assert set(scores) == {1e-5, 10.0}
    assert all(np.isfinite(v) for v in scores.values())
    # A crushing penalty forces the untilted pool -> worse inner score.
    assert scores[1e-5] < scores[10.0]


def test_state_equal_mse_weights_states_equally(synth):
    # Two states, 1 and 3 counties: each state contributes half the loss.
    pred = np.array([0.2, 0.1, 0.1, 0.1])
    actual = np.array([0.0, 0.1, 0.1, 0.3])
    state_idx = np.array([0, 1, 1, 1])
    expected = 0.5 * 0.2**2 + 0.5 * (0.2**2 / 3)
    assert state_equal_mse(pred, actual, state_idx) == pytest.approx(expected)


def test_mlp_variant_and_subsample(synth):
    """MLP tilt map fits; subsampled fit still predicts over the full pool."""
    s, tr, ho = synth, synth["train"], synth["ho"]
    model = MicroAllocator(F, K, hidden=16, seed=3)
    model.fit(
        s["Z"], s["d"], s["u"], s["p"],
        s["X"][tr], s["y"][tr], s["pop"][tr], s["state_idx"][tr],
        lam=1e-5, lr=0.03, max_iter=80, device="cpu",
        hh_subsample=800, seed=3,
    )
    r = model.predict_rates(s["X"][ho])
    assert r.shape == (int(ho.sum()),)
    assert np.all((r > 0.0) & (r < 1.0))
    alloc = model.allocate(s["X"][ho], s["pop"][ho])
    assert alloc.shape == (int(ho.sum()), N_HH)  # full pool, not 800


def test_validation_errors(synth):
    s, tr = synth, synth["train"]
    model = MicroAllocator(F, K)
    with pytest.raises(RuntimeError):
        model.predict_rates(np.zeros((3, F)))
    with pytest.raises(ValueError):  # wrong composition width
        model.fit(
            s["Z"][:, :3], s["d"], s["u"], s["p"],
            s["X"][tr], s["y"][tr], s["pop"][tr], s["state_idx"][tr],
            max_iter=1, device="cpu",
        )
    with pytest.raises(ValueError):  # nonpositive household weight
        bad_d = s["d"].copy()
        bad_d[0] = 0.0
        model.fit(
            s["Z"], bad_d, s["u"], s["p"],
            s["X"][tr], s["y"][tr], s["pop"][tr], s["state_idx"][tr],
            max_iter=1, device="cpu",
        )
