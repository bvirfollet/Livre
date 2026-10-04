"""Nature de z_out — statique (lexique) ou dynamique (Attention/FFN) ?
(2026-10-04, question posée par Gémini)

Question : l'état de sortie `z_out` (post-cross-attention+interface_norm)
ressemble-t-il, dans sa structure spectrale (décroissance des valeurs
singulières d'un lot de vecteurs), à la table d'embeddings statique
`W_emb` (un dictionnaire d'attracteurs ponctuels) ou aux activations
internes dynamiques du FFN de l'encodeur gelé (un champ continu structuré
par la phrase) ? Si `z_out` est plus proche de `h_FFN`, le forcer à
retrouver `W_emb` par simple produit scalaire (Born) serait un
désaccord d'impédance -- le vrai problème ne serait pas la perte ou le
régularisateur, mais le DÉCODEUR lui-même (comparer un champ continu à un
dictionnaire discret).

Méthode : décomposition en valeurs singulières (même protocole que les
diagnostics de diversité Fubini-Study/SVD déjà utilisés dans ce fil) sur
trois lots de 150 vecteurs complexes de dimension D_MODEL, tous dérivés
du MÊME jeu de validation (comparaison appariée, pas trois échantillons
indépendants) :
  1. `z_out` du checkpoint v22c (post-cross-attention).
  2. `W_emb` -- les embeddings RÉELS (table statique, gelée) des 150 mots
     cibles réels de ce jeu de validation (même distribution de mots que
     (1), pour une comparaison à mots égaux).
  3. `h_FFN` -- la sortie du FFN de l'encodeur gelé (`layer0.ffn`, après
     attention+attention_norm, AVANT output_norm) à la position du token
     masqué, pour les mêmes 150 phrases -- reconstruite à partir de `z0`
     en cache (qui EST les embeddings bruts aplatis de la phrase, cf.
     `_precompute_one_example`), aucun recalcul de tokenisation requis.

PORTÉE: diagnostic passif, aucun gradient. `z0` en cache est unitairement
  normalisé sur l'ensemble T*D_MODEL -- la magnitude par token en est
  réduite (~1/sqrt(T)), mais `HermitianLayerNorm` (utilisée par ce
  squelette) renormalise la sortie indépendamment de l'échelle d'entrée,
  donc `h_FFN` reste comparable en échelle à `z_out`/`W_emb`.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from transformers import BertTokenizer

from run_order_effect_validation import D_MODEL, D_FF, MAX_POSITION, NORM_EPS, NUM_HEADS, NUM_LAYERS, TYPE_VOCAB_SIZE, VOCAB_SIZE
from src.hermitian.cross_attention import HermitianCrossAttention
from src.hermitian.embeddings import HermitianEmbeddings
from src.hermitian.layer import HermitianBertModel
from src.hermitian.norm import HermitianLayerNorm
from train_cross_attention_interface import (
    DROPOUT, HERMITIAN_MLM_CHECKPOINT, N_VAL, SEARCH_OFFSET, K_MODES,
    build_cached_examples, superposed_mode_projection,
)

CKPT_PATH = "docs/results/trained_cross_attention_v22c_harmonic_vicreg_best.pt"


def spectral_report(Z, label):
    U, S, Vh = torch.linalg.svd(Z, full_matrices=False)
    variance = S ** 2
    variance_frac = variance / variance.sum()
    cumulative = torch.cumsum(variance_frac, dim=0)
    n90 = (cumulative < 0.9).sum().item() + 1
    n50 = (cumulative < 0.5).sum().item() + 1
    print(f"\n=== {label} ===")
    for i in range(min(5, len(variance_frac))):
        print(f"  composante {i+1} : {variance_frac[i]:.4f}  (cumulé: {cumulative[i]:.4f})")
    print(f"  Composantes pour 90% de variance : {n90} / {Z.shape[1]}")
    print(f"  Composantes pour 50% de variance : {n50} / {Z.shape[1]}")
    return variance_frac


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
    mask_token_id = tokenizer.mask_token_id
    for module in (embeddings, model):
        module.eval()
        for p in module.parameters():
            p.requires_grad_(False)
    layer0 = model.layers[0]
    word_emb_real = embeddings.word_embeddings_real.weight
    word_emb_imag = embeddings.word_embeddings_imag.weight

    mask_generator = torch.Generator().manual_seed(1337)
    print(f"Construction du jeu de validation commun (WikiText-2, offset={SEARCH_OFFSET}, N={N_VAL})...")
    val_cached, _ = build_cached_examples(embeddings, layer0, tokenizer, N_VAL, SEARCH_OFFSET, mask_generator)

    ckpt = torch.load(CKPT_PATH, map_location="cpu")
    cross_attn = HermitianCrossAttention(D_MODEL, NUM_HEADS, dropout=DROPOUT)
    cross_attn.load_state_dict(ckpt["cross_attn"])
    cross_attn.eval()
    interface_norm = HermitianLayerNorm(D_MODEL, eps=NORM_EPS)
    interface_norm.load_state_dict(ckpt["interface_norm"])
    interface_norm.eval()

    z_outs, w_embs, h_ffns, pre_ffns, pre_attns = [], [], [], [], []
    with torch.no_grad():
        for ex in val_cached:
            # --- (1) z_out du checkpoint v22c ---
            z_final = superposed_mode_projection(ex["eigvecs"], ex["z0"], K_MODES)
            mem = z_final.detach().reshape(ex["T"], D_MODEL)
            raw_token_norm = mem.norm(dim=-1, keepdim=True)
            has_signal = raw_token_norm > 1e-4
            mem = torch.where(has_signal, mem / raw_token_norm.clamp(min=1e-8), torch.zeros_like(mem))
            mem_real, mem_imag = mem.real.unsqueeze(0), mem.imag.unsqueeze(0)
            query_real = ex["pos_query"].real.reshape(1, 1, D_MODEL)
            query_imag = ex["pos_query"].imag.reshape(1, 1, D_MODEL)
            out_real, out_imag = cross_attn(query_real, query_imag, mem_real, mem_imag)
            norm_real, norm_imag = interface_norm(out_real[:, 0, :], out_imag[:, 0, :])
            z_outs.append(torch.complex(norm_real[0], norm_imag[0]))

            # --- (2) W_emb : embedding réel du mot cible ---
            label = ex["label_id"]
            w_embs.append(torch.complex(word_emb_real[label], word_emb_imag[label]))

            # --- (3) h_FFN : sortie FFN de l'encodeur gelé, à la position masquée ---
            x_flat = ex["z0"].reshape(ex["T"], D_MODEL)
            x_real0, x_imag0 = x_flat.real.unsqueeze(0), x_flat.imag.unsqueeze(0)
            attn_real, attn_imag, _ = layer0.attention(x_real0, x_imag0)
            x_real1, x_imag1 = layer0.attention_norm(x_real0 + attn_real, x_imag0 + attn_imag)
            ffn_real, ffn_imag = layer0.ffn(x_real1, x_imag1)
            mask_pos = ex["mask_pos"]
            h_ffns.append(torch.complex(ffn_real[0, mask_pos], ffn_imag[0, mask_pos]))
            pre_ffns.append(torch.complex(x_real1[0, mask_pos], x_imag1[0, mask_pos]))
            pre_attns.append(torch.complex(x_real0[0, mask_pos], x_imag0[0, mask_pos]))

    Z_zout = torch.stack(z_outs)
    Z_wemb = torch.stack(w_embs)
    Z_hffn = torch.stack(h_ffns)
    Z_preattn = torch.stack(pre_attns)
    Z_preffn = torch.stack(pre_ffns)

    frac_preattn = spectral_report(Z_preattn, "x_real0 (AVANT attention, = embedding [MASK] brut)")
    frac_preffn = spectral_report(Z_preffn, "x_real1 (APRES attention+norm, AVANT FFN)")
    frac_zout = spectral_report(Z_zout, "z_out (v22c, post cross-attention)")
    frac_wemb = spectral_report(Z_wemb, "W_emb (embeddings statiques des cibles réelles)")
    frac_hffn = spectral_report(Z_hffn, "h_FFN (encodeur gelé, position masquée)")

    # Distance L1 entre profils de décroissance spectrale (comparaison directe)
    n = min(len(frac_zout), len(frac_wemb), len(frac_hffn))
    dist_zout_wemb = (frac_zout[:n] - frac_wemb[:n]).abs().sum().item()
    dist_zout_hffn = (frac_zout[:n] - frac_hffn[:n]).abs().sum().item()
    print(f"\n=== Comparaison des profils de décroissance spectrale ===")
    print(f"  Distance L1(z_out, W_emb)  = {dist_zout_wemb:.4f}")
    print(f"  Distance L1(z_out, h_FFN)  = {dist_zout_hffn:.4f}")
    print(f"  z_out est plus proche de : {'W_emb (statique)' if dist_zout_wemb < dist_zout_hffn else 'h_FFN (dynamique)'}")


if __name__ == "__main__":
    main()
