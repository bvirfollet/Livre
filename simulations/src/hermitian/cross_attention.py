"""Cross-attention hermitienne — pont encodeur/décodeur (2026-09-27).

Généralisation directe de `HermitianSelfAttention` (même formule,
`S=Re(QK^dagger)/√d`, softmax sur `Re(S)` brut) : les requêtes viennent
d'une source (le décodeur), les clés/valeurs d'une autre (la mémoire
d'encodeur, ex. l'état post-effondrement de BERT-H). Pas un nouveau
formalisme — cf. `docs/design_bert_h_conversationnel_comparatif_2026-09-27.md`,
section « L'interface encodeur/décodeur ne peut pas être une projection
réelle naïve » : réutilisation directe de la construction déjà validée
en Phase 1/2, pas une invention pour l'occasion.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .complex_linear import ComplexLinear


class HermitianCrossAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model doit être divisible par num_heads")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.q_proj = ComplexLinear(d_model, d_model)
        self.k_proj = ComplexLinear(d_model, d_model)
        self.v_proj = ComplexLinear(d_model, d_model)
        self.out_proj = ComplexLinear(d_model, d_model)
        # Régularisation (2026-09-28) : ajoutée après constat de
        # surapprentissage net lors de l'entraînement de l'interface
        # BERT-H (perte d'entraînement en baisse continue, accuracy de
        # validation en régime apparié qui retombe à 0 — cf.
        # docs/DevPlan.md). Désactivée par défaut (`0.0`), n'affecte pas
        # les tests existants ni `HermitianSelfAttention`.
        self.dropout = nn.Dropout(dropout)

    def _split_heads(self, r: torch.Tensor, i: torch.Tensor):
        B, T, _ = r.shape
        r = r.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        i = i.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        return r, i

    def _merge_heads(self, r: torch.Tensor, i: torch.Tensor):
        B, H, T, hd = r.shape
        r = r.transpose(1, 2).contiguous().view(B, T, H * hd)
        i = i.transpose(1, 2).contiguous().view(B, T, H * hd)
        return r, i

    def forward(self, x_real, x_imag, mem_real, mem_imag):
        """`x_*` : requêtes (décodeur, longueur T_dec). `mem_*` : mémoire
        d'encodeur (longueur T_enc, typiquement l'état post-effondrement
        de BERT-H)."""
        q_r, q_i = self._split_heads(*self.q_proj(x_real, x_imag))
        k_r, k_i = self._split_heads(*self.k_proj(mem_real, mem_imag))
        v_r, v_i = self._split_heads(*self.v_proj(mem_real, mem_imag))

        scale = self.head_dim**0.5
        s_real = (
            torch.matmul(q_r, k_r.transpose(-2, -1))
            + torch.matmul(q_i, k_i.transpose(-2, -1))
        ) / scale

        attn_weights = F.softmax(s_real, dim=-1)
        attn_weights = self.dropout(attn_weights)

        out_real = torch.matmul(attn_weights, v_r)
        out_imag = torch.matmul(attn_weights, v_i)

        out_real, out_imag = self._merge_heads(out_real, out_imag)
        out_real, out_imag = self.out_proj(out_real, out_imag)
        return out_real, out_imag
