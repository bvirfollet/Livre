"""Audit de l'attention à la position masquée (2026-10-04) — pourquoi
l'auto-attention de l'encodeur gelé effondre-t-elle x_real1 à 97,6% de
variance sur 1 composante, alors que l'entrée brute (x_real0, embedding
[MASK] + position) en a 60,5% ? (cf. `diagnose_zout_nature.py`, même
session). Hypothèse testée (Gémini, cohérente avec le rank collapse de
Dong, Cordonnier & Loukas 2021, déjà cité dans docs/DevPlan.md) : la
requête à la position [MASK] est peu discriminante, produisant une
distribution d'attention quasi plate/invariable d'une phrase à l'autre
-- la sortie serait alors une moyenne générique du contexte, pas une
lecture spécifique à la phrase.

Méthode :
1. Entropie normalisée de alpha_[MASK] = softmax(Re(S)/sqrt(d_k))[mask_pos, :]
   (moyennée sur les têtes), H/ln(T) in [0,1] -- 1 = distribution
   parfaitement plate (attention non discriminante), 0 = concentrée sur
   un seul token.
2. Similarité cosinus de alpha_[MASK] à la distribution UNIFORME (1/T)
   -- mesure directe de "platitude".
3. Similarité cosinus entre alpha_[MASK] de DEUX phrases distinctes --
   comparée uniquement entre phrases de MÊME longueur T (comparaison
   élément à élément valide, pas de ré-échantillonnage).

PORTÉE: diagnostic passif, encodeur gelé (`layer0`), aucun gradient.
INVALIDE_SI: comparé à un T different sans ré-échantillonnage -- les
  distributions de longueurs différentes ne sont jamais comparées
  élément à élément ici, uniquement par groupes de T identique.
"""
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn.functional as F
from transformers import BertTokenizer

from run_order_effect_validation import D_MODEL, D_FF, MAX_POSITION, NORM_EPS, NUM_HEADS, NUM_LAYERS, TYPE_VOCAB_SIZE, VOCAB_SIZE
from src.hermitian.embeddings import HermitianEmbeddings
from src.hermitian.layer import HermitianBertModel
from src.hermitian.norm import HermitianLayerNorm
from train_cross_attention_interface import HERMITIAN_MLM_CHECKPOINT, N_VAL, SEARCH_OFFSET, build_cached_examples


def extract_self_attn_weights(attention, x_real, x_imag):
    """Réplique `HermitianSelfAttention.forward` jusqu'à `attn_weights`
    (avant la contraction avec V) -- même construction que le module
    réel, pas une approximation."""
    q_r, q_i = attention._split_heads(*attention.q_proj(x_real, x_imag))
    k_r, k_i = attention._split_heads(*attention.k_proj(x_real, x_imag))
    scale = attention.head_dim ** 0.5
    s_real = (torch.matmul(q_r, k_r.transpose(-2, -1)) + torch.matmul(q_i, k_i.transpose(-2, -1))) / scale
    return F.softmax(s_real, dim=-1)  # (B, H, T, T)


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

    entropies_norm, cos_to_uniform = [], []
    alpha_by_T = defaultdict(list)

    with torch.no_grad():
        for ex in val_cached:
            T = ex["T"]
            mask_pos = ex["mask_pos"]
            x_flat = ex["z0"].reshape(T, D_MODEL)
            x_real0, x_imag0 = x_flat.real.unsqueeze(0), x_flat.imag.unsqueeze(0)
            attn_weights = extract_self_attn_weights(layer0.attention, x_real0, x_imag0)  # (1, H, T, T)
            alpha_mask = attn_weights[0, :, mask_pos, :].mean(dim=0)  # moyenne sur les têtes -> (T,)

            eps = 1e-12
            entropy = -(alpha_mask * (alpha_mask + eps).log()).sum().item()
            entropy_norm = entropy / torch.log(torch.tensor(float(T))).item() if T > 1 else float("nan")
            entropies_norm.append(entropy_norm)

            uniform = torch.full((T,), 1.0 / T)
            cos_u = (alpha_mask / alpha_mask.norm().clamp(min=1e-8)) @ (uniform / uniform.norm().clamp(min=1e-8))
            cos_to_uniform.append(cos_u.item())

            alpha_by_T[T].append(alpha_mask)

    ent_t = torch.tensor(entropies_norm)
    cos_u_t = torch.tensor(cos_to_uniform)
    print(f"\n=== Entropie normalisée de alpha_[MASK] (1=plate, 0=concentrée), n={len(ent_t)} ===")
    print(f"  moyenne={ent_t.mean():.4f}  médiane={ent_t.median():.4f}  std={ent_t.std():.4f}  min={ent_t.min():.4f}  max={ent_t.max():.4f}")

    print(f"\n=== Similarité cosinus à la distribution UNIFORME (1/T) ===")
    print(f"  moyenne={cos_u_t.mean():.4f}  médiane={cos_u_t.median():.4f}  std={cos_u_t.std():.4f}")

    print(f"\n=== Similarité cosinus entre phrases DISTINCTES de même longueur T ===")
    all_cross_sims = []
    for T, alphas in sorted(alpha_by_T.items()):
        if len(alphas) < 2:
            continue
        A = torch.stack(alphas)
        A_norm = A / A.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        sim_mat = A_norm @ A_norm.T
        n = sim_mat.shape[0]
        iu = torch.triu_indices(n, n, offset=1)
        sims = sim_mat[iu[0], iu[1]]
        all_cross_sims.append(sims)
        print(f"  T={T:>3} (n={n:>2} phrases, {sims.shape[0]:>3} paires) : "
              f"similarité moyenne={sims.mean():.4f}  médiane={sims.median():.4f}  std={sims.std():.4f}")

    if all_cross_sims:
        all_sims = torch.cat(all_cross_sims)
        print(f"\n  GLOBAL (toutes longueurs confondues, n={all_sims.shape[0]} paires) : "
              f"moyenne={all_sims.mean():.4f}  médiane={all_sims.median():.4f}  std={all_sims.std():.4f}")
    else:
        print("  (aucun groupe de longueur T avec >= 2 phrases)")


if __name__ == "__main__":
    main()
