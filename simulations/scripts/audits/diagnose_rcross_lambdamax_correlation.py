"""Corrélation R_cross(t) / lambda_max(t) le long de la trajectoire
unitaire (2026-10-05) — le critère qui déclenche le saut de collapse
(cohérence de phase inter-tokens) est-il corrélé avec la concentration
réelle sur un mode propre dominant de `W_total` ?

Origine : explication de la distance de Fisher-Rao quasi-maximale du
saut (~97% de pi, cf. diagnose_bures_jump_grammar_concept.py) -- deux
hypothèses non tranchées : (1) un phénomène de type "eurêka" (le saut
porte une vraie signification), (2) un défaut structurel -- le critère
de déclenchement (`R_cross`, cohérence de phase) et la base de mesure de
la distance (concentration sur les modes propres de `W_total`) sont deux
quantités indépendantes, non corrélées, produisant mécaniquement un
grand saut "surprenant" à chaque déclenchement, indépendamment de tout
phénomène cognitif.

Méthode : évolution UNITAIRE PURE (sans jamais déclencher le saut
stochastique -- on veut juste observer la relation entre les deux
quantités le long de la trajectoire déterministe), même grille de pas
adaptatif que `run_adaptive_collapse`. À chaque pas, enregistre
`R_cross(t)` et `lambda_max(t)=max_k|<v_k|z(t)>|^2`. Corrélation de
Pearson calculée sur l'ensemble des paires (exemple, pas) regroupées.

PORTÉE: 150 exemples de validation, jusqu'à DT_TOTAL par exemple (mêmes
  constantes K0/ALPHA/DELTA/DT_MAX que le reste du projet) -- aucun
  entraînement, aucune modification de checkpoint.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from transformers import BertTokenizer

from run_order_effect_validation import D_MODEL, MAX_POSITION, NORM_EPS, TYPE_VOCAB_SIZE, VOCAB_SIZE, NUM_HEADS, NUM_LAYERS, D_FF
from src.hermitian.embeddings import HermitianEmbeddings
from src.hermitian.layer import HermitianBertModel
from src.hermitian.norm import HermitianLayerNorm
from train_cross_attention_interface import (
    ALPHA, DELTA, DT_MAX, DT_TOTAL, GAMMA_EXPLOIT, K0, HERMITIAN_MLM_CHECKPOINT,
    N_VAL, SEARCH_OFFSET, build_cached_examples, r_cross_token,
)


def trace_r_and_lambda_max(eigvals, eigvecs, z0, T, gamma):
    def apply_phase(z, dt):
        c = eigvecs.conj().T @ z
        c = c * torch.exp(-1j * eigvals * dt)
        return eigvecs @ c

    z = z0.clone()
    t_elapsed = 0.0
    rs, lambda_maxs = [], []
    while t_elapsed < DT_TOTAL:
        r = r_cross_token(z, T, D_MODEL)
        rate = K0 * (r ** gamma)
        dt_adapt = min(DT_MAX, ALPHA / (rate + DELTA))
        z = apply_phase(z, dt_adapt)
        t_elapsed += dt_adapt

        proj = eigvecs.conj().T @ z
        probs = (proj.abs() ** 2)
        probs = probs / probs.sum()
        rs.append(r)
        lambda_maxs.append(probs.max().item())
    return rs, lambda_maxs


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

    all_r, all_lmax = [], []
    for ex in val_cached:
        rs, lmaxs = trace_r_and_lambda_max(ex["eigvals"], ex["eigvecs"], ex["z0"], ex["T"], GAMMA_EXPLOIT)
        all_r.extend(rs)
        all_lmax.extend(lmaxs)

    r_t = torch.tensor(all_r)
    lmax_t = torch.tensor(all_lmax)
    print(f"\nn_points (exemple x pas) = {len(all_r)}")
    print(f"R_cross(t)   : moyenne={r_t.mean():.4f}  std={r_t.std():.4f}  min={r_t.min():.4f}  max={r_t.max():.4f}")
    print(f"lambda_max(t): moyenne={lmax_t.mean():.6f}  std={lmax_t.std():.6f}  min={lmax_t.min():.6f}  max={lmax_t.max():.6f}")

    corr = torch.corrcoef(torch.stack([r_t, lmax_t]))[0, 1].item()
    print(f"\nCorrélation de Pearson R_cross(t) / lambda_max(t) : {corr:.4f}")
    if abs(corr) < 0.2:
        print("  -> Corrélation faible : le critère de déclenchement (R_cross) et la concentration")
        print("     sur un mode propre dominant sont largement INDÉPENDANTS -- soutient l'explication")
        print("     structurelle (saut quasi systématiquement 'surprenant', pas un phénomène de type 'eurêka').")
    else:
        print("  -> Corrélation notable : R_cross et la concentration modale sont liés,")
        print("     l'explication structurelle simple ne suffit pas, à investiguer davantage.")


if __name__ == "__main__":
    main()
