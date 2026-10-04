"""Dispersion propre de H_scores=beta*QK† (2026-10-04) — le générateur
linéaire qui construit réellement W_total/mem pour l'interface est-il,
lui aussi, intrinsèquement proche du rang 1/sans contraste, indépendamment
du softmax (qui n'intervient pas ici) ?

Origine : suite du diagnostic d'attention (logits softmax uniformes à
TOUTES les positions, pas seulement [MASK]) -- mais `build_dense_attention_generator`
(qui construit W_att pour mem/eigvecs de l'interface) est un générateur
LINÉAIRE, sans softmax (cf. son propre INVALIDE_SI). Le collapse du
softmax ne s'applique donc pas directement à ce pathway. Question posée
par Gémini : les projections Q/K produisent-elles, de façon linéaire,
un champ de couplage H_scores=0.5*(S+S†) (S=beta*QK†) déjà contrasté, ou
déjà quasi-uniforme/rang 1 avant même la construction de W_total ?

Méthode (même squelette/cache que les diagnostics précédents de cette
session) : pour chaque exemple, reconstruit q_r/q_i/k_r/k_i via
`layer0.attention.q_proj/k_proj` (PAS split par tête -- même convention
que `_precompute_one_example`, D_MODEL entier), calcule H_scores (T,T)
hermitien, mesure (1) écart-type des coefficients hors diagonale, (2)
spectre de valeurs propres (eigh, hermitien) -- fraction de variance sur
la plus grande valeur propre en magnitude.

PORTÉE: diagnostic passif, encodeur gelé, aucun gradient. ATTN_BETA
  identique à celui utilisé dans `build_cached_examples`.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from transformers import BertTokenizer

from run_order_effect_validation import D_MODEL, D_FF, MAX_POSITION, NORM_EPS, NUM_HEADS, NUM_LAYERS, TYPE_VOCAB_SIZE, VOCAB_SIZE
from src.hermitian.embeddings import HermitianEmbeddings
from src.hermitian.layer import HermitianBertModel
from src.hermitian.norm import HermitianLayerNorm
from train_cross_attention_interface import ATTN_BETA, HERMITIAN_MLM_CHECKPOINT, N_VAL, SEARCH_OFFSET, build_cached_examples


def compute_h_scores(q_real, q_imag, k_real, k_imag, beta):
    """Réplique `build_dense_attention_generator` jusqu'à `h_scores`
    (T,T), SANS le produit de Kronecker final (T·d,T·d) -- c'est
    `h_scores` lui-même qu'on veut inspecter ici, pas l'opérateur complet."""
    q = torch.complex(q_real, q_imag)
    k = torch.complex(k_real, k_imag)
    s_scores = beta * (q @ k.conj().transpose(-2, -1))
    return 0.5 * (s_scores + s_scores.conj().transpose(-2, -1))


def main():
    checkpoint = torch.load(HERMITIAN_MLM_CHECKPOINT, map_location="cpu")
    tokenizer = BertTokenizer.from_pretrained("prajjwal1/bert-tiny")
    embeddings = HermitianEmbeddings(
        vocab_size=VOCAB_SIZE, d_model=D_MODEL, max_position_embeddings=MAX_POSITION,
        type_vocab_size=TYPE_VOCAB_SIZE, norm_cls=HermitianLayerNorm, norm_eps=NORM_EPS,
    )
    model = HermitianBertModel(D_MODEL, NUM_HEADS, NUM_LAYERS, D_FF, norm_cls=HermitianLayerNorm, norm_eps=NORM_EPS)
    embeddings.load_state_dict(checkpoint["embeddings"])
    model.load_state_dict(checkpoint["model"])
    for module in (embeddings, model):
        module.eval()
        for p in module.parameters():
            p.requires_grad_(False)
    layer0 = model.layers[0]

    mask_generator = torch.Generator().manual_seed(1337)
    print(f"Construction du jeu de validation commun (WikiText-2, offset={SEARCH_OFFSET}, N={N_VAL})...")
    val_cached, _ = build_cached_examples(embeddings, layer0, tokenizer, N_VAL, SEARCH_OFFSET, mask_generator)

    off_diag_stds, top1_fracs, n_for_90 = [], [], []

    with torch.no_grad():
        for ex in val_cached:
            T = ex["T"]
            if T < 3:
                continue
            x_flat = ex["z0"].reshape(T, D_MODEL)
            x_real0, x_imag0 = x_flat.real.unsqueeze(0), x_flat.imag.unsqueeze(0)
            q_r, q_i = layer0.attention.q_proj(x_real0, x_imag0)
            k_r, k_i = layer0.attention.k_proj(x_real0, x_imag0)
            h_scores = compute_h_scores(q_r[0], q_i[0], k_r[0], k_i[0], beta=ATTN_BETA)

            off_diag_mask = ~torch.eye(T, dtype=torch.bool)
            off_diag_vals = h_scores[off_diag_mask]
            off_diag_stds.append(off_diag_vals.real.std().item())

            eigvals = torch.linalg.eigvalsh(h_scores)
            mag = eigvals.abs()
            mag_sorted, _ = torch.sort(mag, descending=True)
            frac = mag_sorted ** 2 / (mag_sorted ** 2).sum()
            cumulative = torch.cumsum(frac, dim=0)
            top1_fracs.append(frac[0].item())
            n_for_90.append((cumulative < 0.9).sum().item() + 1)

    s_t = torch.tensor(off_diag_stds)
    f_t = torch.tensor(top1_fracs)
    n_t = torch.tensor(n_for_90, dtype=torch.float32)

    print(f"\n=== Écart-type des coefficients hors diagonale de H_scores (n={len(s_t)}) ===")
    print(f"  moyenne={s_t.mean():.6f}  médiane={s_t.median():.6f}  std={s_t.std():.6f}  min={s_t.min():.6f}  max={s_t.max():.6f}")

    print(f"\n=== Fraction de |valeur propre|^2 sur la plus grande (rang-1-ité de H_scores) ===")
    print(f"  moyenne={f_t.mean():.4f}  médiane={f_t.median():.4f}  std={f_t.std():.4f}  min={f_t.min():.4f}  max={f_t.max():.4f}")
    print(f"  Nombre moyen de valeurs propres pour 90% de l'énergie : {n_t.mean():.2f}  (T moyen des exemples : {sum(ex['T'] for ex in val_cached if ex['T']>=3)/len(s_t):.1f})")


if __name__ == "__main__":
    main()
