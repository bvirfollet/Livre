"""Ablation — phase seule vs amplitude seule vs mixte (2026-09-28/29,
demande Gémini). Sur une cross-attention déjà entraînée (checkpoint
donné en argument), évalue trois décodages distincts sur les MÊMES
sorties, sans réentraîner :

  1. Phase pure   : logits_k = cos(Δθ_k)
  2. Amplitude pure : logits_k = |<w_k|z>| / (‖w_k‖‖z‖ + eps)
  3. Mixte (non pondéré) : logits_k = amplitude_norm + cos(Δθ_k)

Objectif : savoir si la structure sémantique est portée par la phase
relative (comme l'attend la théorie) ou par l'amplitude seule, avant de
figer une formule ou de laisser l'optimiseur moyenner alpha/beta.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from transformers import BertTokenizer

from run_order_effect_validation import D_MODEL, D_FF, MAX_POSITION, NORM_EPS, NUM_HEADS, NUM_LAYERS, TYPE_VOCAB_SIZE, VOCAB_SIZE
from train_cross_attention_interface import (
    HERMITIAN_MLM_CHECKPOINT, N_TRAIN, N_VAL, SEARCH_OFFSET, MASK_SEED,
    build_cached_examples, dominant_mode_projection,
)
from src.hermitian.cross_attention import HermitianCrossAttention
from src.hermitian.embeddings import HermitianEmbeddings
from src.hermitian.layer import HermitianBertModel
from src.hermitian.norm import HermitianLayerNorm

EPS = 1e-8


def decode_variants(out_real, out_imag, word_emb_real, word_emb_imag):
    proj_re = out_real @ word_emb_real.T + out_imag @ word_emb_imag.T
    proj_im = out_real @ word_emb_imag.T - out_imag @ word_emb_real.T
    amplitude = torch.sqrt(proj_re**2 + proj_im**2 + EPS)
    cos_phase = proj_re / amplitude

    norm_w = torch.sqrt((word_emb_real**2 + word_emb_imag**2).sum(dim=-1))
    norm_z = torch.sqrt((out_real**2 + out_imag**2).sum(dim=-1, keepdim=True))
    amplitude_norm = amplitude / (norm_w.unsqueeze(0) * norm_z + EPS)

    return {
        "phase_pure": cos_phase,
        "amplitude_pure": amplitude_norm,
        "mixte_non_pondere": amplitude_norm + cos_phase,
    }


def topk_correct(logits, label_id, k):
    top_ids = logits.topk(k, dim=-1).indices[0].tolist()
    return int(label_id in top_ids)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str,
                         default="docs/results/trained_cross_attention_2026-09-28_v8_best.pt")
    args = parser.parse_args()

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

    ck = torch.load(args.checkpoint, map_location="cpu")
    cross_attn = HermitianCrossAttention(D_MODEL, NUM_HEADS)
    interface_norm = HermitianLayerNorm(D_MODEL, eps=NORM_EPS)
    cross_attn.load_state_dict(ck["cross_attn"])
    interface_norm.load_state_dict(ck["interface_norm"])
    cross_attn.eval(); interface_norm.eval()
    print(f"Checkpoint chargé : {args.checkpoint}")

    mask_generator = torch.Generator().manual_seed(MASK_SEED)
    train_cached, next_offset = build_cached_examples(embeddings, layer0, tokenizer, N_TRAIN, SEARCH_OFFSET, mask_generator)
    val_cached, _ = build_cached_examples(embeddings, layer0, tokenizer, N_VAL, next_offset, mask_generator)

    correct1 = {k: 0 for k in ["phase_pure", "amplitude_pure", "mixte_non_pondere"]}
    correct5 = {k: 0 for k in correct1}
    n = len(val_cached)

    with torch.no_grad():
        for ex in val_cached:
            z_final = dominant_mode_projection(ex["eigvecs"], ex["z0"])
            mem = z_final.reshape(ex["T"], D_MODEL)
            mem = mem / mem.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            mem_real, mem_imag = mem.real.unsqueeze(0), mem.imag.unsqueeze(0)
            mask_pos = ex["mask_pos"]
            query_real = mem_real[:, mask_pos:mask_pos + 1, :]
            query_imag = mem_imag[:, mask_pos:mask_pos + 1, :]

            out_real, out_imag = cross_attn(query_real, query_imag, mem_real, mem_imag)
            norm_real, norm_imag = interface_norm(out_real[:, 0, :], out_imag[:, 0, :])

            variants = decode_variants(norm_real, norm_imag, word_emb_real, word_emb_imag)
            for name, logits in variants.items():
                correct1[name] += int(logits.argmax(dim=-1).item() == ex["label_id"])
                correct5[name] += topk_correct(logits, ex["label_id"], 5)

    print(f"\n{n} exemples de validation (mode déterministe, même régime que l'entraînement)\n")
    print(f"{'variante':>20}  {'top-1':>8}  {'top-5':>8}")
    for name in correct1:
        print(f"{name:>20}  {correct1[name]/n:>8.4f}  {correct5[name]/n:>8.4f}")


if __name__ == "__main__":
    main()
