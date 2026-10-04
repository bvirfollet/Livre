"""Test unitaire — cross-attention hermitienne (2026-09-27, pont
encodeur/décodeur, cf. src/hermitian/cross_attention.py)."""

import torch

from src.hermitian.attention import HermitianSelfAttention
from src.hermitian.cross_attention import HermitianCrossAttention
from tests.conftest import ATOL, RTOL


def test_cross_attention_output_shape():
    module = HermitianCrossAttention(d_model=8, num_heads=2)
    x_real = torch.randn(2, 3, 8)   # requêtes décodeur, T_dec=3
    x_imag = torch.randn(2, 3, 8)
    mem_real = torch.randn(2, 5, 8)  # mémoire encodeur, T_enc=5
    mem_imag = torch.randn(2, 5, 8)

    out_real, out_imag = module(x_real, x_imag, mem_real, mem_imag)

    assert out_real.shape == (2, 3, 8)
    assert out_imag.shape == (2, 3, 8)
    assert not torch.isnan(out_real).any()
    assert not torch.isnan(out_imag).any()


def test_cross_attention_degenerates_to_self_attention_when_query_equals_memory():
    """Quand la mémoire ET les requêtes sont la même séquence, et que les
    projections q/k/v sont identiques à celles d'une `HermitianSelfAttention`
    (poids copiés), la cross-attention doit reproduire exactement la
    self-attention — même formule, seule la source des K/V change."""
    torch.manual_seed(0)
    self_attn = HermitianSelfAttention(d_model=8, num_heads=2)
    cross_attn = HermitianCrossAttention(d_model=8, num_heads=2)
    cross_attn.q_proj.load_state_dict(self_attn.q_proj.state_dict())
    cross_attn.k_proj.load_state_dict(self_attn.k_proj.state_dict())
    cross_attn.v_proj.load_state_dict(self_attn.v_proj.state_dict())
    cross_attn.out_proj.load_state_dict(self_attn.out_proj.state_dict())

    x_real = torch.randn(1, 4, 8)
    x_imag = torch.randn(1, 4, 8)

    self_out_real, self_out_imag, _ = self_attn(x_real, x_imag)
    cross_out_real, cross_out_imag = cross_attn(x_real, x_imag, x_real, x_imag)

    assert torch.allclose(self_out_real, cross_out_real, atol=ATOL, rtol=RTOL)
    assert torch.allclose(self_out_imag, cross_out_imag, atol=ATOL, rtol=RTOL)
