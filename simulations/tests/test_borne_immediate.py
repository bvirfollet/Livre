"""Cause de l'échec de l'étude H0 (docs/Diagnostic_echec_H0.md) : la décision immédiate est une borne.

X_p = probabilité (opérateur) du saut p, horizon infini : M† X + X M = -|p><p|, M = -G/2 - i H / K.
Identité, pour tout H hermitien : <p|X_p|p> = tr(G X_p^2). Avec Cauchy-Schwarz : <p|X_p|p> <= sa valeur à H = 0.
"""
import sys
from pathlib import Path
import numpy as np
import pytest
from scipy.linalg import solve_continuous_lyapunov

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import exp_etude_h0 as h
import exp_kana_optimal as x

SEED = 9700                                                             # graine déjà utilisée


def channel(M, k):
    return solve_continuous_lyapunov(M.conj().T, -np.outer(k, k.conj()))


@pytest.fixture(scope="module")
def base():
    S, _ = h.base_system(SEED)
    k = S["EL"].conj().T @ S["XI"]                                      # motifs, base de Löwdin
    G = k @ k.conj().T
    f0 = [np.real(k[:, p].conj() @ channel(-G / 2, k[:, p]) @ k[:, p]) for p in range(8)]
    return S, k, G, np.array(f0)


@pytest.mark.parametrize("scale", [0.01, 0.3, 1.0, 10.0, 1000.0])
def test_identite_et_borne_sur_les_motifs(base, scale):
    _, k, G, f0 = base
    rng = np.random.default_rng(int(scale * 100))
    for _ in range(50):
        M = -G / 2 - 1j * scale * h.hermitian_direction(rng)
        for p in range(8):
            X = channel(M, k[:, p])
            f = np.real(k[:, p].conj() @ X @ k[:, p])
            assert f == pytest.approx(np.real(np.trace(G @ X @ X)), abs=1e-8)
            assert f <= f0[p] + 1e-9


def test_borne_en_dimension_complete_et_horizon_fini(base):
    """Même borne avec le H0 de la plaque (144 modes, fuite hors des motifs) et l'horizon T = 10 tau."""
    S, _, _, f0 = base
    T = x.T_OVER_TAU * S["tau"]
    for c in x.C_GRID[::4]:
        P, _, _ = x.decide(S["H0"], S["XI"], S["XI"], c / S["tau"], T)
        assert np.all(np.diag(P) <= f0 + 1e-9)
