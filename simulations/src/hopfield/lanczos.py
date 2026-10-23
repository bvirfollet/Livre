"""Propagation de Krylov/Lanczos (2026-10-05) — remplace `eigh` pour la
diagonalisation de `W_total` (coût cubique O((T·d)³), mur de scalabilité
déjà documenté dans ce projet).

Module neutre, sans dépendance au reste du projet au-delà de `torch` —
extrait de `scripts/spike_krylov_collapse_propagation.py` (spike validé :
fidélité ~3e-5 à m=80 sur T=64, gain de coût ~11-12x) pour être importable
à la fois par le spike lui-même et par `scripts/train_cross_attention_interface.py`
sans import circulaire.

PORTÉE: `lanczos_basis` suppose W hermitien complexe -- construit une base
  orthonormée du sous-espace de Krylov (réorthogonalisation complète à
  chaque pas, coût O(m²n), affordable pour m petit) et la matrice
  tridiagonale réduite associée.
"""
import torch


def lanczos_basis(W, v0, m):
    """Construit la base de Krylov orthonormée (m vecteurs) et la matrice
    tridiagonale réduite T (m,m) telle que W restreinte à ce sous-espace
    soit approximée par T -- réorthogonalisation complète à chaque pas
    (coût O(m^2 n), affordable pour m petit).

    PORTÉE: W hermitien complexe (n, n), v0 normalisé.
    """
    n = v0.shape[0]
    Q = torch.zeros(n, m, dtype=torch.complex64)
    alphas, betas = [], []
    q = v0 / v0.norm()
    Q[:, 0] = q
    q_prev = torch.zeros_like(v0)
    beta_prev = 0.0
    m_eff = m
    for j in range(m):
        w = W @ Q[:, j]
        a = (Q[:, j].conj() @ w).real.item()
        alphas.append(a)
        w = w - a * Q[:, j] - (beta_prev * q_prev if j > 0 else 0)
        # reorthogonalisation complete contre toute la base deja construite
        for k in range(j + 1):
            w = w - (Q[:, k].conj() @ w) * Q[:, k]
        b = w.norm().item()
        if j < m - 1:
            if b < 1e-10:
                m_eff = j + 1
                break
            q_prev = Q[:, j]
            beta_prev = b
            Q[:, j + 1] = w / b
            betas.append(b)
    T = torch.diag(torch.tensor(alphas[:m_eff], dtype=torch.float32))
    for i, b in enumerate(betas[:m_eff - 1]):
        T[i, i + 1] = b
        T[i + 1, i] = b
    return Q[:, :m_eff], T.to(torch.complex64)
