"""La non-discrimination de l'attention est-elle spécifique à [MASK], ou
générale à toute position de cette couche ? (2026-10-04)

Origine : question de Bertrand/Gémini -- comment débloquer le contraste
des logits d'attention à la position masquée sans casser les poids
pré-entraînés ? Avant de proposer un correctif (ex. recalibrage de
température/échelle, purement à l'inférence), il faut savoir si le
problème est LOCALISÉ à [MASK] (alors un correctif ciblé a du sens) ou
s'il s'agit d'une propriété générale de cette couche d'attention (le
rank collapse de Dong, Cordonnier & Loukas 2021, déjà cité dans ce
projet) -- auquel cas aucun recalibrage local ne suffirait.

Méthode : même mesure d'entropie normalisée de alpha_i (softmax(Re(S)/
sqrt(d_k))[i, :]) que `diagnose_mask_attention_collapse.py`, mais
calculée pour TOUTES les positions de la phrase (pas seulement [MASK]),
comparée à la position masquée elle-même.

PORTÉE: diagnostic passif, encodeur gelé, aucun gradient.
"""
import os
import sys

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
    q_r, q_i = attention._split_heads(*attention.q_proj(x_real, x_imag))
    k_r, k_i = attention._split_heads(*attention.k_proj(x_real, x_imag))
    scale = attention.head_dim ** 0.5
    s_real = (torch.matmul(q_r, k_r.transpose(-2, -1)) + torch.matmul(q_i, k_i.transpose(-2, -1))) / scale
    return F.softmax(s_real, dim=-1)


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

    ent_mask, ent_others = [], []

    with torch.no_grad():
        for ex in val_cached:
            T = ex["T"]
            mask_pos = ex["mask_pos"]
            if T < 3:
                continue
            x_flat = ex["z0"].reshape(T, D_MODEL)
            x_real0, x_imag0 = x_flat.real.unsqueeze(0), x_flat.imag.unsqueeze(0)
            attn_weights = extract_self_attn_weights(layer0.attention, x_real0, x_imag0)
            alpha_all = attn_weights[0].mean(dim=0)  # moyenne sur les têtes -> (T, T)

            eps = 1e-12
            log_t = torch.log(torch.tensor(float(T)))
            for i in range(T):
                row = alpha_all[i]
                entropy = -(row * (row + eps).log()).sum() / log_t
                if i == mask_pos:
                    ent_mask.append(entropy.item())
                else:
                    ent_others.append(entropy.item())

    m, o = torch.tensor(ent_mask), torch.tensor(ent_others)
    print(f"\n=== Entropie normalisée de l'attention émise, par position ===")
    print(f"  Position [MASK]         (n={len(m)}) : moyenne={m.mean():.4f}  médiane={m.median():.4f}  std={m.std():.4f}")
    print(f"  Autres positions réelles (n={len(o)}) : moyenne={o.mean():.4f}  médiane={o.median():.4f}  std={o.std():.4f}")
    diff = m.mean() - o.mean()
    pooled_se = (m.var() / len(m) + o.var() / len(o)) ** 0.5
    z = diff / pooled_se
    print(f"  Écart ([MASK] - autres) = {diff:+.4f}  ->  z = {z:.2f}")


if __name__ == "__main__":
    main()
