"""Vérification rapide (2026-09-30) — corrèle l'amplitude brute du
vecteur au token masqué (‖z_mask‖ AVANT renormalisation par token) avec
la réussite/échec de la prédiction, sur le checkpoint v9 (meilleur
résultat obtenu, décodage bicanal α/β appris).

Hypothèse à trancher (Bertrand + Gémini, 2026-09-30) : le plafond
d'accuracy vient-il d'un mur d'extinction géométrique (tokens masqués
tombant sur un nœud d'amplitude quasi nulle du mode fondamental), pas
d'un problème de décodage/apprentissage ?
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from transformers import BertTokenizer

from run_order_effect_validation import D_MODEL, D_FF, MAX_POSITION, NORM_EPS, NUM_HEADS, NUM_LAYERS, TYPE_VOCAB_SIZE, VOCAB_SIZE
from train_cross_attention_interface import (
    HERMITIAN_MLM_CHECKPOINT, N_VAL, bichannel_hermitian_logits,
    build_cached_examples, dominant_mode_projection,
)
from src.hermitian.cross_attention import HermitianCrossAttention
from src.hermitian.embeddings import HermitianEmbeddings
from src.hermitian.layer import HermitianBertModel
from src.hermitian.norm import HermitianLayerNorm

VAL_OFFSET = 14150  # déjà connu (identique à v8/v9, déterministe)


def main() -> None:
    mlm_checkpoint = torch.load(HERMITIAN_MLM_CHECKPOINT, map_location="cpu")
    tokenizer = BertTokenizer.from_pretrained("prajjwal1/bert-tiny")
    embeddings = HermitianEmbeddings(
        vocab_size=VOCAB_SIZE, d_model=D_MODEL, max_position_embeddings=MAX_POSITION,
        type_vocab_size=TYPE_VOCAB_SIZE, norm_cls=HermitianLayerNorm, norm_eps=NORM_EPS,
    )
    model = HermitianBertModel(D_MODEL, NUM_HEADS, NUM_LAYERS, D_FF, norm_cls=HermitianLayerNorm, norm_eps=NORM_EPS)
    embeddings.load_state_dict(mlm_checkpoint["embeddings"])
    model.load_state_dict(mlm_checkpoint["model"])
    embeddings.eval(); model.eval()
    layer0 = model.layers[0]
    word_emb_real = embeddings.word_embeddings_real.weight
    word_emb_imag = embeddings.word_embeddings_imag.weight

    ck = torch.load("docs/results/trained_cross_attention_2026-09-28_best.pt", map_location="cpu")
    cross_attn = HermitianCrossAttention(D_MODEL, NUM_HEADS)
    interface_norm = HermitianLayerNorm(D_MODEL, eps=NORM_EPS)
    cross_attn.load_state_dict(ck["cross_attn"])
    interface_norm.load_state_dict(ck["interface_norm"])
    alpha = torch.tensor(ck["alpha"])
    beta = torch.tensor(ck["beta"])
    cross_attn.eval(); interface_norm.eval()
    print(f"Checkpoint v9 chargé (alpha={alpha.item():.3f}, beta={beta.item():.3f})")

    mask_generator = torch.Generator().manual_seed(4747)
    val_cached, _ = build_cached_examples(embeddings, layer0, tokenizer, N_VAL, VAL_OFFSET, mask_generator)

    records = []
    with torch.no_grad():
        for ex in val_cached:
            z_final = dominant_mode_projection(ex["eigvecs"], ex["z0"])
            mem_raw = z_final.reshape(ex["T"], D_MODEL)
            mask_pos = ex["mask_pos"]
            raw_norm = mem_raw[mask_pos].norm().item()

            # Rang de la position masquée par rapport aux AUTRES tokens de
            # la même phrase (question de Bertrand, 2026-09-30) : le token
            # [MASK] a-t-il un embedding structurellement défavorisé (donc
            # une position systématiquement basse dans son propre
            # classement), ou l'extinction touche-t-elle des positions au
            # hasard, indépendamment du fait d'être masquées ?
            all_norms = mem_raw.norm(dim=-1)
            percentile_rank = (all_norms < all_norms[mask_pos]).float().mean().item()

            mem = mem_raw / mem_raw.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            mem_real, mem_imag = mem.real.unsqueeze(0), mem.imag.unsqueeze(0)
            query_real = mem_real[:, mask_pos:mask_pos + 1, :]
            query_imag = mem_imag[:, mask_pos:mask_pos + 1, :]

            out_real, out_imag = cross_attn(query_real, query_imag, mem_real, mem_imag)
            norm_real, norm_imag = interface_norm(out_real[:, 0, :], out_imag[:, 0, :])
            logits = bichannel_hermitian_logits(norm_real, norm_imag, word_emb_real, word_emb_imag, alpha, beta)
            correct = int(logits.argmax(dim=-1).item() == ex["label_id"])
            records.append((raw_norm, correct, percentile_rank, ex["T"]))

    ranks = torch.tensor([r[2] for r in records])
    print(f"\nRang percentile de la position masquée dans sa propre phrase "
          f"(0=la plus faible, 1=la plus forte) : moyenne={ranks.mean():.4f}  "
          f"médiane={ranks.median():.4f}  (référence si aucun biais : 0,5)")
    print(f"Fraction des phrases où [MASK] est la position la PLUS FAIBLE (rang=0) : "
          f"{(ranks == 0.0).float().mean():.4f}")

    norms = torch.tensor([r[0] for r in records])
    corrects = torch.tensor([r[1] for r in records], dtype=torch.float32)
    n = len(records)

    print(f"\n{n} exemples de validation")
    print(f"Norme brute au token masqué : min={norms.min():.4f} max={norms.max():.4f} "
          f"moyenne={norms.mean():.4f} médiane={norms.median():.4f}")

    # Corrélation directe
    if norms.std() > 0 and corrects.std() > 0:
        corr = torch.corrcoef(torch.stack([norms, corrects]))[0, 1].item()
    else:
        corr = float("nan")
    print(f"Corrélation (Pearson) norme brute / réussite : {corr:.4f}")

    # Accuracy par quartile de norme
    sorted_idx = norms.argsort()
    quartile_size = n // 4
    print(f"\n{'quartile (norme)':>20}  {'plage norme':>20}  {'accuracy':>10}")
    for q in range(4):
        start, end = q * quartile_size, (q + 1) * quartile_size if q < 3 else n
        idx = sorted_idx[start:end]
        acc = corrects[idx].mean().item()
        lo, hi = norms[idx].min().item(), norms[idx].max().item()
        print(f"{q+1:>20}  [{lo:.4f}, {hi:.4f}]  {acc:>10.4f}")

    # Seuil explicite "quasi nul"
    threshold = 0.05
    near_zero = norms < threshold
    if near_zero.any():
        acc_near_zero = corrects[near_zero].mean().item()
        acc_rest = corrects[~near_zero].mean().item() if (~near_zero).any() else float("nan")
        print(f"\nSeuil norme<{threshold} : {near_zero.sum().item()}/{n} exemples, "
              f"accuracy={acc_near_zero:.4f}  (reste : accuracy={acc_rest:.4f})")
    else:
        print(f"\nAucun exemple sous le seuil {threshold}")


if __name__ == "__main__":
    main()
