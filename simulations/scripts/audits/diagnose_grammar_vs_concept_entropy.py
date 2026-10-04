"""Entropie de la distribution de Born, grammaire vs concept (2026-10-04).

Origine : objection soulevée en relisant la lecture de Gémini sur le
diagnostic grammaire/concept (`diagnose_grammar_vs_concept.py`) -- un
écart d'ACCURACY (3,33% grammaire vs 15,83% concept, cf. résultat v22c)
ne prouve PAS un écart de DISPERSION. Le modèle pourrait se tromper plus
souvent sur la grammaire tout en restant tout aussi dispersé (échec
diffus), ou au contraire produire un collapse serré mais sur le mauvais
candidat. Seule une mesure directe de l'entropie de `amp_sq` (le
recouvrement de Born complet sur le vocabulaire) tranche entre ces deux
lectures -- indépendante de la question de savoir si le candidat choisi
est correct.

Méthode : pour chaque exemple de validation, calcule l'entropie de Shannon
de la distribution de probabilité normalisée `p_k = amp_sq_k / sum(amp_sq)`
sur l'ensemble du vocabulaire (30522 tokens, [MASK] exclu), normalisée par
ln(30522) pour rester dans [0,1] (1=uniforme/pleinement dispersé,
0=concentré sur un seul token). Comparée entre les deux catégories
(mêmes listes de mots-fonction que `diagnose_grammar_vs_concept.py`).

PORTÉE: v22c uniquement (checkpoint de référence), même jeu de
  validation (150 exemples, seed=1337) que les diagnostics précédents de
  cette session -- comparaison directement appariée.
INVALIDE_SI: n=30 pour la catégorie grammaire reste un petit échantillon
  -- rapporter l'écart-type et ne pas sur-interpréter un écart inférieur
  à ~1 écart-type de la moyenne comme un effet réel.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import math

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
from diagnose_grammar_vs_concept import FUNCTION_WORDS, classify

CKPT_PATH = "docs/results/trained_cross_attention_v22c_harmonic_vicreg_best.pt"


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

    log_vocab = math.log(VOCAB_SIZE - 1)  # [MASK] exclu
    entropies = {"grammaire": [], "concept": []}

    with torch.no_grad():
        for ex in val_cached:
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
            proj_re = norm_real @ word_emb_real.T + norm_imag @ word_emb_imag.T
            proj_im = norm_real @ word_emb_imag.T - norm_imag @ word_emb_real.T
            amp_sq = (proj_re ** 2 + proj_im ** 2)[0]
            amp_sq[mask_token_id] = 0.0

            p = amp_sq / amp_sq.sum().clamp(min=1e-12)
            entropy = -(p * (p + 1e-20).log()).sum().item()
            entropy_norm = entropy / log_vocab

            label = ex["label_id"]
            word = tokenizer.convert_ids_to_tokens([label])[0]
            cat = classify(word)
            entropies[cat].append(entropy_norm)

    for cat in ("grammaire", "concept"):
        t = torch.tensor(entropies[cat])
        print(f"\n=== {cat} (n={len(t)}) ===")
        print(f"  Entropie normalisée (1=uniforme, 0=concentrée) : "
              f"moyenne={t.mean():.4f}  médiane={t.median():.4f}  std={t.std():.4f}  "
              f"min={t.min():.4f}  max={t.max():.4f}")

    g, c = torch.tensor(entropies["grammaire"]), torch.tensor(entropies["concept"])
    diff = g.mean() - c.mean()
    pooled_se = (g.var() / len(g) + c.var() / len(c)) ** 0.5
    z = diff / pooled_se if pooled_se > 0 else float("nan")
    print(f"\n=== Comparaison ===")
    print(f"  Écart de moyenne (grammaire - concept) = {diff:+.4f}")
    print(f"  Erreur-type poolée = {pooled_se:.4f}  ->  z = {z:.2f}")
    print(f"  (|z| >= ~2 : écart distinguable du bruit d'échantillonnage à ce N ; sinon, pas de conclusion)")


if __name__ == "__main__":
    main()
