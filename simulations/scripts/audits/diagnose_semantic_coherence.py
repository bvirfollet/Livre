"""Diagnostic de cohérence sémantique des modes superposés (2026-10-04).

Origine : proposition de Bertrand (analogie fentes de Young) — un rang de
Born/Top-K faible ne signifie pas forcément un échec sémantique. Si les
tokens de plus fort recouvrement de Born pour un exemple donné sont des
synonymes/mots de la même famille que la cible réelle (même si la cible
exacte n'est pas en tête), le réseau "résonne" peut-être correctement
dans un voisinage sémantique cohérent — une métrique Top-K stricte
masquerait ce succès partiel.

Méthode : pour chaque checkpoint, pour chaque exemple de validation --
1) extraire le top-K des tokens de plus fort recouvrement de Born
   (|<w_k|z>|^2, k=10 par défaut) ;
2) mesurer la cohérence intra-groupe (similarité cosinus moyenne entre
   paires du top-K, dans l'espace RÉEL des embeddings -- le canal
   "faits", le plus directement comparable à une proximité sémantique
   classique) ;
3) mesurer la proximité de la cible réelle à ce groupe (similarité
   cosinus moyenne cible-vers-top-K) ;
4) comparer aux deux mêmes métriques sur un groupe de K tokens tirés au
   hasard (témoin) -- si le top-K du réseau n'est pas plus cohérent ni
   plus proche de la cible qu'un tirage aléatoire, l'hypothèse "franges
   sémantiquement cohérentes" ne tient pas pour ce checkpoint.

PORTÉE: diagnostic passif, aucun gradient, aucune modification de
  checkpoint. Restreint aux checkpoints entraînés sur le squelette v20b
  actuel (v21, v22b, v22c, v23, v24) -- v19 et antérieurs sont sur
  l'ancien squelette (theta_max=pi/10, multiplicatif), non comparables
  sans recharger un second backbone (cf. docs/DevPlan.md, 2026-10-03).
INVALIDE_SI: la similarité cosinus est calculée sur le canal IMAGINAIRE
  (interprétation/phase) au lieu du canal réel (faits) -- le canal
  imaginaire n'a pas la même interprétation sémantique directe et n'a
  jamais été validé comme proxy de similarité lexicale.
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

TOP_K = 10
N_RANDOM_TRIALS = 5  # plusieurs tirages aléatoires par exemple, moyennés -- réduit le bruit du témoin

CHECKPOINTS = {
    "v21 (cross-entropy, sans VICReg)": "docs/results/trained_cross_attention_v21_independent_phase_best.pt",
    "v22b (harmonique + VICReg, lambda_var=1.0)": "docs/results/archive_v22b/trained_cross_attention_v22b_harmonic_vicreg_best.pt",
    "v22c (harmonique + VICReg, lambda_var=0.3)": "docs/results/trained_cross_attention_v22c_harmonic_vicreg_best.pt",
    "v23 (harmonique + VICReg + sommeil)": "docs/results/trained_cross_attention_v23_sleep_best.pt",
    "v24 (cross-entropy + VICReg)": "docs/results/trained_cross_attention_v24_crossentropy_vicreg_best.pt",
}


def cosine_sim_matrix(emb_real, indices):
    """Similarité cosinus par paires entre les lignes de `emb_real[indices]`."""
    vecs = emb_real[indices]
    vecs = vecs / vecs.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    return vecs @ vecs.T


def evaluate_checkpoint(path, val_cached, embeddings, layer0, word_emb_real, word_emb_imag, mask_token_id, rng):
    ckpt = torch.load(path, map_location="cpu")
    cross_attn = HermitianCrossAttention(D_MODEL, NUM_HEADS, dropout=DROPOUT)
    cross_attn.load_state_dict(ckpt["cross_attn"])
    cross_attn.eval()
    interface_norm = HermitianLayerNorm(D_MODEL, eps=NORM_EPS)
    interface_norm.load_state_dict(ckpt["interface_norm"])
    interface_norm.eval()

    emb_real_norm = word_emb_real / word_emb_real.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    vocab_size = word_emb_real.shape[0]

    intra_topk, target_to_topk = [], []
    intra_random, target_to_random = [], []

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
        top_k_idx = torch.topk(amp_sq[0], TOP_K).indices

        # Cohérence intra-groupe du top-K réel (hors diagonale)
        sim_mat = cosine_sim_matrix(emb_real_norm, top_k_idx)
        n = sim_mat.shape[0]
        off_diag = sim_mat[~torch.eye(n, dtype=torch.bool)]
        intra_topk.append(off_diag.mean().item())

        # Proximité cible -> top-K
        target_vec = emb_real_norm[label]
        topk_vecs = emb_real_norm[top_k_idx]
        target_to_topk.append((topk_vecs @ target_vec).mean().item())

        # Témoin : N_RANDOM_TRIALS tirages de K indices aléatoires (hors label/mask)
        trial_intra, trial_target = [], []
        for _ in range(N_RANDOM_TRIALS):
            rand_idx = torch.randint(0, vocab_size, (TOP_K,), generator=rng)
            sim_mat_r = cosine_sim_matrix(emb_real_norm, rand_idx)
            off_diag_r = sim_mat_r[~torch.eye(TOP_K, dtype=torch.bool)]
            trial_intra.append(off_diag_r.mean().item())
            trial_target.append((emb_real_norm[rand_idx] @ target_vec).mean().item())
        intra_random.append(sum(trial_intra) / len(trial_intra))
        target_to_random.append(sum(trial_target) / len(trial_target))

    def stats(xs):
        t = torch.tensor(xs)
        return t.mean().item(), t.median().item()

    intra_m, intra_med = stats(intra_topk)
    tgt_m, tgt_med = stats(target_to_topk)
    intra_r_m, intra_r_med = stats(intra_random)
    tgt_r_m, tgt_r_med = stats(target_to_random)

    print(f"\n=== {path} ===")
    print(f"  Cohérence intra-top{TOP_K} (cosinus moyen entre paires) : "
          f"modèle={intra_m:.4f} (méd={intra_med:.4f})  témoin aléatoire={intra_r_m:.4f} (méd={intra_r_med:.4f})  "
          f"écart={intra_m - intra_r_m:+.4f}")
    print(f"  Proximité cible->top{TOP_K} (cosinus moyen)              : "
          f"modèle={tgt_m:.4f} (méd={tgt_med:.4f})  témoin aléatoire={tgt_r_m:.4f} (méd={tgt_r_med:.4f})  "
          f"écart={tgt_m - tgt_r_m:+.4f}")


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

    rng = torch.Generator().manual_seed(2468)
    for label, path in CHECKPOINTS.items():
        if not os.path.exists(path):
            print(f"(absent, ignoré : {path})")
            continue
        evaluate_checkpoint(path, val_cached, embeddings, layer0, word_emb_real, word_emb_imag, mask_token_id, rng)


if __name__ == "__main__":
    main()
