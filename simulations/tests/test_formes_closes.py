"""Faits démontrés à la main, relevés par la revue des protocoles (docs/Revue_protocoles_2026-12-29.md)."""
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import expm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import exp_graphe_hetero as g


def test_graphe_lecture_souple_en_forme_close():
    """P_S(t) ∝ (Σ_s sqrt(p_ts · α_s))²."""
    w = g.world(1, "voisins")
    _, q = g.cues(w["X"], 1, "voisins", 6.0, m=50)
    alpha = g.alpha_soft(g.overlaps(w["X"], q), 30.0)
    clos = (np.sqrt(w["P"]) @ np.sqrt(alpha)) ** 2
    np.testing.assert_allclose(g.read(w, alpha), clos / clos.sum(0), atol=1e-10)


def test_voie_a_decouplage_en_chaines():
    """La SVD de U ramène le système à p chaînes à trois sites de couplage s_k."""
    rng = np.random.default_rng(1)
    m, p, k, t = 16, 8, 0.7, 5.3
    u = np.exp(2j * np.pi * rng.random((m, p))) / np.sqrt(m)
    h = np.zeros((2 * p + m, 2 * p + m), complex)
    h[p:p + m, :p] = u
    h[p + m:, p:p + m] = u.conj().T
    h = h + h.conj().T
    d = np.zeros(2 * p + m)
    d[p + m:] = 1
    complet = expm(-1j * (h - 0.5j * k * np.diag(d)) * t)[p + m:, :p]
    _, s, wh = np.linalg.svd(u, full_matrices=False)
    chaines = [expm(-1j * np.array([[0, x, 0], [x, 0, x], [0, x, -0.5j * k]]) * t)[2, 0] for x in s]
    np.testing.assert_allclose(complet, wh.conj().T @ np.diag(chaines) @ wh, atol=1e-10)
