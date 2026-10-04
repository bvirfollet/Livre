"""Top-K sémantique (2026-10-04) — métrique proposée par Gémini pour
trancher si la branche harmonique+VICReg porte réellement plus de signal
que cross-entropy, une fois affranchie du biais de surface du tokenizer
(cf. diagnostic de cohérence sémantique, même session, écart de
cohérence intra-top10 ~10x en faveur de la branche harmonique).

Protocole pré-enregistré AVANT calcul (falsifiabilité, cf. CLAUDE.md) :
- k=20 : un token prédit `t` est compté "sémantiquement correct" pour un
  exemple de cible `y` si cos(t,y) >= seuil_y, où seuil_y est la
  similarité cosinus du 20e plus proche voisin de `y` lui-même dans
  l'espace d'embedding RÉEL (seuil propre à chaque mot, pas un seuil
  global arbitraire -- un mot très isolé dans l'espace a un seuil plus
  bas qu'un mot très dense).
- Règle de décodage IDENTIQUE pour tous les checkpoints : argmax du
  recouvrement de Born brut (`amp_sq`, non calibré) -- pas les logits
  bicanal (alpha/beta gelés et invalides pour v22b/c/23, cf. DevPlan
  2026-10-03) -- pour une comparaison strictement symétrique.
- k fixé à 20 avant tout calcul, jamais ajusté après avoir vu un résultat.

PORTÉE: diagnostic passif, canal réel uniquement (cf. vérification de
  falsifiabilité du 2026-10-04 sur la phase -- pas de signal de polarité
  distinct à exploiter sur le canal imaginaire dans cette construction).
INVALIDE_SI: comparé à un checkpoint entraîné sur un squelette différent
  de v20b (v19 et antérieurs) -- restreint à v21/v22b/v22c/v23/v24.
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

K_NEIGHBORS = 20  # pré-enregistré, ne pas modifier après avoir vu un résultat

CHECKPOINTS = {
    "v21 (cross-entropy, sans VICReg)": "docs/results/trained_cross_attention_v21_independent_phase_best.pt",
    "v22b (harmonique + VICReg, lambda_var=1.0)": "docs/results/archive_v22b/trained_cross_attention_v22b_harmonic_vicreg_best.pt",
    "v22c (harmonique + VICReg, lambda_var=0.3)": "docs/results/trained_cross_attention_v22c_harmonic_vicreg_best.pt",
    "v23 (harmonique + VICReg + sommeil)": "docs/results/trained_cross_attention_v23_sleep_best.pt",
    "v24 (cross-entropy + VICReg)": "docs/results/trained_cross_attention_v24_crossentropy_vicreg_best.pt",
    "v25 (harmonique + VICReg + sommeil corrigé)": "docs/results/trained_cross_attention_v25_sleep_corrige_best.pt",
}


def evaluate_checkpoint(path, val_cached, word_emb_real, word_emb_imag, mask_token_id, emb_real_norm, thresholds):
    ckpt = torch.load(path, map_location="cpu")
    cross_attn = HermitianCrossAttention(D_MODEL, NUM_HEADS, dropout=DROPOUT)
    cross_attn.load_state_dict(ckpt["cross_attn"])
    cross_attn.eval()
    interface_norm = HermitianLayerNorm(D_MODEL, eps=NORM_EPS)
    interface_norm.load_state_dict(ckpt["interface_norm"])
    interface_norm.eval()

    literal_top1, semantic_top1, sims_to_target = 0, 0, []
    n = 0
    for ex in val_cached:
        z_final = superposed_mode_projection(ex["eigvecs"], ex["z0"], K_MODES)
        mem = z_final.detach().reshape(ex["T"], D_MODEL)
        raw_token_norm = mem.norm(dim=-1, keepdim=True)
        has_signal = raw_token_norm > 1e-4
        mem = torch.where(has_signal, mem / raw_token_norm.clamp(min=1e-8), torch.zeros_like(mem))
        mem_real, mem_imag = mem.real.unsqueeze(0), mem.imag.unsqueeze(0)
        query_real = ex["pos_query"].real.reshape(1, 1, D_MODEL)
        query_imag = ex["pos_query"].imag.reshape(1, 1, D_MODEL)

        with torch.no_grad():
            out_real, out_imag = cross_attn(query_real, query_imag, mem_real, mem_imag)
            norm_real, norm_imag = interface_norm(out_real[:, 0, :], out_imag[:, 0, :])
            proj_re = norm_real @ word_emb_real.T + norm_imag @ word_emb_imag.T
            proj_im = norm_real @ word_emb_imag.T - norm_imag @ word_emb_real.T
            amp_sq = proj_re ** 2 + proj_im ** 2
            amp_sq[0, mask_token_id] = -1.0

        label = ex["label_id"]
        pred = amp_sq[0].argmax().item()
        literal_top1 += int(pred == label)

        sim_pred_target = (emb_real_norm[pred] @ emb_real_norm[label]).item()
        sims_to_target.append(sim_pred_target)
        semantic_top1 += int(sim_pred_target >= thresholds[label])
        n += 1

    sims_t = torch.tensor(sims_to_target)
    print(f"\n=== {path} ===")
    print(f"  Top-1 littéral           : {literal_top1/n:.4f}")
    print(f"  Top-1 sémantique (k={K_NEIGHBORS}) : {semantic_top1/n:.4f}")
    print(f"  cos(prédit, cible) moyen={sims_t.mean():.4f}  médiane={sims_t.median():.4f}")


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

    print(f"Précalcul des seuils de voisinage (k={K_NEIGHBORS}) pour chaque cible du jeu de validation...")
    emb_real_norm = word_emb_real.detach() / word_emb_real.detach().norm(dim=-1, keepdim=True).clamp(min=1e-8)
    unique_labels = sorted(set(ex["label_id"] for ex in val_cached))
    thresholds = {}
    for label in unique_labels:
        sims = emb_real_norm @ emb_real_norm[label]
        sorted_sims, _ = torch.sort(sims, descending=True)
        # exclut le mot lui-meme (cos=1.0 en position 0)
        thresholds[label] = sorted_sims[K_NEIGHBORS].item()

    for cp_label, path in CHECKPOINTS.items():
        if not os.path.exists(path):
            print(f"(absent, ignoré : {path})")
            continue
        evaluate_checkpoint(path, val_cached, word_emb_real, word_emb_imag, mask_token_id, emb_real_norm, thresholds)


if __name__ == "__main__":
    main()
