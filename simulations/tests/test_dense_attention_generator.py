"""Test unitaire — générateur d'attention dense à couplage inter-tokens
réel (2026-09-30, cf. src/hopfield/equivalence.py,
build_dense_attention_generator).

Vérifie : hermiticité, et surtout — la propriété qui motive cette
construction — que le vecteur propre dominant de `W_att+W_ffn` n'est
plus confiné à un seul token, contrairement à `build_layer_operators`
(bloc-diagonal pur, cause racine documentée de l'extinction à 93% du
2026-09-30, cf. docs/DevPlan.md).
"""

import torch

from src.hopfield.equivalence import build_dense_attention_generator
from tests.conftest import ATOL, RTOL


def test_hermitian():
    torch.manual_seed(0)
    T, d = 5, 8
    q_real, q_imag = torch.randn(T, d), torch.randn(T, d)
    k_real, k_imag = torch.randn(T, d), torch.randn(T, d)

    w_att = build_dense_attention_generator(q_real, q_imag, k_real, k_imag, beta=1.0)

    assert w_att.shape == (T * d, T * d)
    assert torch.allclose(w_att, w_att.conj().T, atol=ATOL, rtol=RTOL)


def test_has_genuine_cross_token_terms():
    """Contrairement à `build_layer_operators`, les blocs hors-diagonale
    (t,s), t≠s, ne doivent PAS être tous nuls."""
    torch.manual_seed(0)
    T, d = 5, 8
    q_real, q_imag = torch.randn(T, d), torch.randn(T, d)
    k_real, k_imag = torch.randn(T, d), torch.randn(T, d)

    w_att = build_dense_attention_generator(q_real, q_imag, k_real, k_imag, beta=1.0)

    off_diag_block = w_att[0:d, d:2 * d]  # bloc (token 0, token 1)
    assert off_diag_block.abs().max().item() > 1e-6


def test_dominant_eigenvector_not_localized_to_single_token():
    """La propriété motivant toute la construction : le vecteur propre
    dominant de W_att+W_ffn (I_T⊗M_ffn) doit répartir son poids sur
    PLUSIEURS tokens, pas un seul (contrairement au cas bloc-diagonal
    pur, où c'est mathématiquement impossible qu'il en soit autrement)."""
    torch.manual_seed(0)
    T, d = 6, 8
    q_real, q_imag = torch.randn(T, d), torch.randn(T, d)
    k_real, k_imag = torch.randn(T, d), torch.randn(T, d)
    w_att = build_dense_attention_generator(q_real, q_imag, k_real, k_imag, beta=1.0)

    # W_ffn = I_T ⊗ M_ffn, un bloc hermitien partagé quelconque.
    m_ffn_real = torch.randn(d, d)
    m_ffn = m_ffn_real + m_ffn_real.T  # hermitien réel (symétrique) pour le test
    w_ffn = torch.kron(torch.eye(T, dtype=torch.complex64), m_ffn.to(torch.complex64))

    w_total = w_att + w_ffn
    eigvals, eigvecs = torch.linalg.eigh(w_total)
    dominant = eigvecs[:, -1].reshape(T, d)
    per_token_norms = dominant.norm(dim=-1)

    n_tokens_with_signal = (per_token_norms > 0.05).sum().item()
    assert n_tokens_with_signal > 1, (
        f"vecteur propre dominant toujours localisé sur {n_tokens_with_signal} token(s) "
        f"seulement — la construction n'a pas résolu l'extinction"
    )
