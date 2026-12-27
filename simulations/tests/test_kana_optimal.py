"""Tests du protocole K_ana optimal v2, §7 (graine 9910). Aucun taux de réussite sur les indices n'est affiché."""
import sys
from pathlib import Path
import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import exp_kana_optimal as x

SEED = 9910


@pytest.fixture(scope="module")
def S():
    return x.system(SEED)


@pytest.fixture(scope="module")
def psi0(S):
    return np.concatenate([x.cues(S["XI"], SEED, c, 1) for c in (6, 7, 0)], axis=1)


def stepwise(H0, E, psi0, K, T, n):
    """Intégration pas à pas (exponentielle du pas, Simpson), sans diagonalisation."""
    dt = T / n
    U = torch.linalg.matrix_exp(torch.from_numpy(-1j * dt * x.heff(H0, E, K))).numpy()
    psi = psi0.astype(complex)
    amp2 = np.empty((n + 1, E.shape[1], psi0.shape[1]))
    norm2 = np.empty((n + 1, psi0.shape[1]))
    for i in range(n + 1):
        amp2[i] = np.abs(E.conj().T @ psi) ** 2
        norm2[i] = np.sum(np.abs(psi) ** 2, 0)
        psi = U @ psi
    w = np.ones(n + 1)
    w[1:-1:2], w[2:-1:2] = 4, 2
    return K * dt / 3 * np.tensordot(w, amp2, 1), amp2, norm2


# --- unitaires -------------------------------------------------------------

def test_k_zero_conserve_la_norme_et_ne_decide_pas(S, psi0):
    P, N, _ = x.decide(S["H0"], S["XI"], psi0, 0.0, 10 * S["tau"])
    assert np.allclose(P, 0) and np.allclose(N, 1, atol=1e-10)


@pytest.mark.parametrize("c", [0.01, 1.0, 100.0])
def test_fermeture(S, psi0, c):
    P, N, _ = x.decide(S["H0"], S["XI"], psi0, c / S["tau"], 10 * S["tau"])
    assert np.abs(P.sum(0) + N - 1).max() < 1e-8
    assert P.min() > -1e-10


@pytest.mark.parametrize("K", [0.3, 7.0])          # sous et sur-amorti (seuil K = 4g)
def test_deux_niveaux_contre_solution_analytique(K):
    g, T = 0.8, 5.0
    H = np.array([[0, g], [g, 0]], complex)
    P, N, _ = x.decide(H, np.array([[0], [1]], complex), np.array([[1], [0]], complex), K, T)
    W = np.sqrt(complex(g ** 2 - K ** 2 / 16))
    env = np.exp(-K * T / 4)
    c0 = env * (np.cos(W * T) + K / (4 * W) * np.sin(W * T))
    c1 = env * (-1j * g / W) * np.sin(W * T)
    N_th = abs(c0) ** 2 + abs(c1) ** 2
    assert N[0] == pytest.approx(N_th, abs=1e-10)
    assert P[0, 0] == pytest.approx(1 - N_th, abs=1e-10)


def test_marche_classique_fermeture_et_k_zero(S, psi0):
    T = 10 * S["tau"]
    P, N = x.classical_walk(S["H0"], S["XI"], psi0, 0.0, T, S["tau"])
    assert np.allclose(P, 0) and np.allclose(N, 1, atol=1e-8)
    P, N = x.classical_walk(S["H0"], S["XI"], psi0, 1 / S["tau"], T, S["tau"])
    assert np.abs(P.sum(0) + N - 1).max() < 1e-8 and P.min() > -1e-10


def test_taux_d_absorption_total_egal_a_k_par_site(S):
    A = np.abs(S["XI"].conj().T @ S["EL"]) ** 2
    assert np.allclose(A.sum(0), 1)


def test_indices_reproductibles_normes_dans_le_sous_espace(S):
    a, b = x.cues(S["XI"], SEED, 6, 5), x.cues(S["XI"], SEED, 6, 5)
    assert np.array_equal(a, b) and np.allclose(np.linalg.norm(a, axis=0), 1)
    assert np.abs(a - S["EL"] @ (S["EL"].conj().T @ a)).max() < 1e-12


@pytest.mark.parametrize("overlap", [0.0, 0.3, 0.74, 1.0])
def test_helstrom_deux_etats_purs(overlap):
    a = np.array([[1], [0]], complex)
    b = np.array([[np.sqrt(overlap)], [np.sqrt(1 - overlap)]], complex)
    assert x.helstrom(a, b) == pytest.approx((1 + np.sqrt(1 - overlap)) / 2, abs=1e-12)


# --- intégration (graine 9910) ---------------------------------------------

def test_invariance_d_echelle(S, psi0):
    K, T = 1 / S["tau"], 10 * S["tau"]
    P, N, _ = x.decide(S["H0"], S["XI"], psi0, K, T)
    Ps, Ns, _ = x.decide(3 * S["H0"], S["XI"], psi0, 3 * K, T / 3)
    assert np.allclose(P, Ps, atol=1e-9) and np.allclose(N, Ns, atol=1e-9)


def test_grand_k_sur_indice_exact(S):
    """Limite de deux motifs isolés : 1 - |<A|A'>|^2 / 2, quantique et classique."""
    XI, K, T = S["XI"], 1e5 / S["tau"], 10 * S["tau"]
    limit = 1 - abs(XI[:, 0].conj() @ XI[:, 6]) ** 2 / 2
    P, _, _ = x.decide(S["H0"], XI, XI[:, [6]], K, T)
    Pc, _ = x.classical_walk(S["H0"], XI, XI[:, [6]], K, T, S["tau"])
    assert P[6, 0] == pytest.approx(limit, abs=1e-3)
    assert Pc[6, 0] == pytest.approx(limit, abs=1e-3)


def test_decision_immediate_proche_de_la_limite(S):
    psi, targets = x.battery(S["XI"], SEED)
    T = 10 * S["tau"]
    a, b = (x.outcomes(*x.decide(S["H0"], S["XI"], psi, c / S["tau"], T)[:2], targets)["juste"] for c in (100, 1e5))
    assert abs(a - b) < 0.01


def test_helstrom_borne_quantique_et_classique(S):
    psi, targets = x.battery(S["XI"], SEED)
    bounds = [x.helstrom(psi[:, targets == a], psi[:, targets == b]) for a, b in x.PAIRS]
    T = 10 * S["tau"]
    for c in x.C_GRID:
        P, _, _ = x.decide(S["H0"], S["XI"], psi, c / S["tau"], T)
        Pc, _ = x.classical_walk(S["H0"], S["XI"], psi, c / S["tau"], T, S["tau"])
        for M in (P, Pc):
            assert all(v <= h + 1e-8 for v, h in zip(x.pair_success(M, targets), bounds)), float(c)


@pytest.mark.parametrize("c", [0.1, 1.0, 10.0])
def test_diagonalisation_contre_pas_a_pas(S, psi0, c):
    K, T = c / S["tau"], 10 * S["tau"]
    P, N, cond = x.decide(S["H0"], S["XI"], psi0, K, T)
    Ps, _, norm2 = stepwise(S["H0"], S["XI"], psi0, K, T, 4000)
    print(f"c={c} conditionnement={cond:.3g} écart={np.abs(P - Ps).max():.2e}")
    assert np.abs(P - Ps).max() < 1e-6 and np.abs(N - norm2[-1]).max() < 1e-8


def test_contre_epreuve_par_trajectoires(S, psi0):
    """2000 sauts tirés sur la propagation pas à pas : premier passage de la norme sous un tirage uniforme."""
    K, T, M = 1 / S["tau"], 10 * S["tau"], 2000
    P, N, _ = x.decide(S["H0"], S["XI"], psi0, K, T)
    _, amp2, norm2 = stepwise(S["H0"], S["XI"], psi0, K, T, 4000)
    rng = np.random.default_rng(SEED)
    for s in range(psi0.shape[1]):
        counts = np.zeros(9)
        for r in rng.random(M):
            i = int(np.searchsorted(-norm2[:, s], -r))
            if i > 4000:
                counts[8] += 1
                continue
            p = amp2[i, :, s]
            counts[rng.choice(8, p=p / p.sum())] += 1
        expected = np.append(P[:, s], N[s])
        assert np.abs(counts / M - expected).max() < 0.045      # ~4 écarts-types binomiaux


def test_descente_reconnait_un_motif_de_base_exact(S):
    assert x.descent(S, S["XI"][:, [2]])[0] == 2


def test_verdict_compte_les_graines():
    import run_kana_v2 as r

    def row(star, imm):
        q = [dict(juste=imm, juste_A=imm)] * len(x.C_GRID)
        q[12] = dict(juste=star, juste_A=star)
        return dict(quantique=q, classique=q)

    v = r.verdict([row(0.75, 0.65)] * 22 + [row(0.66, 0.65)] * 8, 12, r.IMMEDIATE)
    assert v["C1"] == dict(graines=22, atteint=True) and v["C3"]["graines"] == 22
    assert v["C4"]["graines"] == 30 and v["veto"]["graines"] == 30
