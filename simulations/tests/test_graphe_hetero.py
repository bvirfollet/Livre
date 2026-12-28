"""Garde-fous (§6) du test de composant « graphe hétéro-associatif »."""
import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import exp_graphe_hetero as g  # noqa: E402

SEED = 9940


@pytest.mark.parametrize("family", g.FAMILIES)
def test_duals_biorthogonal(family):
    w = g.world(SEED, family)
    assert np.abs(w["Xd"].conj().T @ w["X"] - np.eye(g.S)).max() < 1e-10


def test_states_overlap_structure():
    X = g.world(SEED, "voisins")["X"]
    ov = np.abs(X.conj().T @ X) ** 2
    assert np.allclose(np.diag(ov), 1)
    assert np.allclose(ov[0, 1:4], 0.5) and np.allclose(ov[48, 49], 0.5)
    assert ov[0, 4:].max() < 0.1


def test_graph_is_stochastic_without_self_loop():
    P = g.world(SEED, "separes")["P"]
    assert np.allclose(P.sum(0), 1) and np.allclose(np.diag(P), 0)
    assert ((P > 0).sum(0) <= 4).all()


@pytest.mark.parametrize("family", g.FAMILIES)
def test_hard_reader_clean_cue_restores_probabilities(family):
    w = g.world(SEED, family)
    idx, q = g.cues(w["X"], SEED, family, 0.0)
    out = g.read(w, g.alpha_hard(g.overlaps(w["X"], q)))
    assert np.abs(out - w["P"][:, idx]).max() < 1e-6


def test_two_states_by_hand():
    """s0 -> s1, s1 -> s0 ; alpha = (0,8 ; 0,2) : lecture (0,2 ; 0,8), états non orthogonaux."""
    X = np.array([[1, 0.6], [0, 0.8]], complex)
    Xd = g.duals(X)
    P = np.array([[0.0, 1.0], [1.0, 0.0]])
    w = dict(X=X, Xd=Xd, P=P, W=(X @ np.sqrt(P)) @ Xd.conj().T)
    assert np.allclose(g.read(w, np.array([[0.8], [0.2]]))[:, 0], [0.2, 0.8])


def test_shared_effect_adds_amplitudes():
    """Deux causes, un même effet à 0,5 : lecture souple en somme d'amplitudes, table en somme de probabilités."""
    X = np.eye(5, dtype=complex)
    P = np.zeros((5, 5))
    P[2, 0] = P[3, 0] = P[2, 1] = P[4, 1] = 0.5
    w = dict(X=X, Xd=X, P=P, W=(X @ np.sqrt(P)) @ X)
    alpha = np.array([[0.5], [0.5], [0], [0], [0]])
    assert np.allclose(g.read(w, alpha)[2:, 0], [2 / 3, 1 / 6, 1 / 6])
    assert np.allclose(g.table(w, alpha)[2:, 0], [0.5, 0.25, 0.25])


@pytest.mark.parametrize("x", [0.3, 5.0, 40.0])
def test_log_1f1_matches_series(x):
    term, total = 1.0, 1.0
    for k in range(400):
        term *= (7 + k) * x / ((1 + k) * (k + 1))
        total += term
    assert g.log_1f1(7, x) == pytest.approx(np.log(total), rel=1e-12)


def test_posterior_is_calibrated_monte_carlo():
    """En petite dimension, la probabilité annoncée coïncide avec la fréquence observée."""
    n, sigma = 4, 1.0
    rng = np.random.default_rng(SEED)
    X = g.states(rng, "voisins", 2, n)
    idx, q = g.cues(X, SEED, "voisins", sigma, m=200_000)
    p0 = g.posterior(g.overlaps(X, q), sigma, n)[0]
    for lo, hi in ((0.1, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 0.9)):
        sel = (p0 >= lo) & (p0 < hi)
        assert sel.sum() > 1000
        assert (idx[sel] == 0).mean() == pytest.approx(p0[sel].mean(), abs=0.015)


def test_soft_reader_at_large_beta_is_hard_reader():
    w = g.world(SEED, "separes")
    _, q = g.cues(w["X"], SEED, "separes", 1.0)
    z2 = g.overlaps(w["X"], q)
    assert g.tv(g.read(w, g.alpha_soft(z2, 1e5)), g.read(w, g.alpha_hard(z2))) < 1e-6


def test_multi_step_and_backward_identities():
    w = g.world(SEED, "separes")
    assert g.multi_step(w)["trois_pas_liste_tv"] < 1e-6
    assert g.backward(w)["remontee_tv_duale"] < 1e-6
