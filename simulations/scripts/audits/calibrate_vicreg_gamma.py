"""Calibration empirique de VICREG_GAMMA (2026-10-03).

Contexte (cf. `docs/DevPlan.md`) : v22 (perte harmonique + VICReg,
γ=1,0 copié du papier VICReg original) n'a pas cassé l'effondrement de
`z_out` (93,3% de variance sur 1 composante), malgré un ratio de
gradient `‖grad L_reg‖/‖grad L_Born‖=1,65` (le régulateur pousse PLUS
fort que la perte principale — pas un problème de sous-dosage en
magnitude). Gémini a proposé `γ=1/√d≈0,088` par un argument reposant
sur `HermitianLayerNorm` ; Claude a dérivé `γ≈1` par un argument de
conservation d'énergie sur les lignes de `Z`. LES DEUX SONT INFIRMÉS
PAR CE SCRIPT.

Méthode : mesure directe de `σ_j` (écart-type par dimension, à travers
un lot) sur un `cross_attn`/`interface_norm` NON ENTRAÎNÉS (poids
aléatoires — donc une référence de dispersion "saine", pas encore
effondrée), appliqués à 64 exemples RÉELS différents (WikiText-2,
squelette v20b).

Résultat (2026-10-03) : σ_j moyen = 0,6039 (plage 0,42-0,996). Ni
0,088 (Gémini) ni 1,0 (Claude) — les deux dérivations théoriques
étaient fausses, dans des directions opposées (trop permissif /
trop exigeant). `VICREG_GAMMA` recalibré à `0.9*0.6039≈0.54` dans
`scripts/train_cross_attention_interface.py` (v22b).

PORTÉE: diagnostic passif, aucun entraînement, aucune modification
  d'un checkpoint existant.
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
from train_cross_attention_interface import DROPOUT, HERMITIAN_MLM_CHECKPOINT, SEARCH_OFFSET, K_MODES, build_cached_examples, superposed_mode_projection

N_CALIB_EXAMPLES = 64


def main():
    checkpoint = torch.load(HERMITIAN_MLM_CHECKPOINT, map_location="cpu")
    tokenizer = BertTokenizer.from_pretrained("prajjwal1/bert-tiny")
    embeddings = HermitianEmbeddings(vocab_size=VOCAB_SIZE, d_model=D_MODEL, max_position_embeddings=MAX_POSITION,
                                      type_vocab_size=TYPE_VOCAB_SIZE, norm_cls=HermitianLayerNorm, norm_eps=NORM_EPS)
    model = HermitianBertModel(D_MODEL, NUM_HEADS, NUM_LAYERS, D_FF, norm_cls=HermitianLayerNorm, norm_eps=NORM_EPS)
    embeddings.load_state_dict(checkpoint["embeddings"])
    model.load_state_dict(checkpoint["model"])
    for m in (embeddings, model):
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
    layer0 = model.layers[0]

    mask_generator = torch.Generator().manual_seed(1337)
    cached, _ = build_cached_examples(embeddings, layer0, tokenizer, N_CALIB_EXAMPLES, SEARCH_OFFSET, mask_generator)

    torch.manual_seed(999)  # poids ALÉATOIRES, jamais entraînés
    cross_attn = HermitianCrossAttention(D_MODEL, NUM_HEADS, dropout=0.0)
    interface_norm = HermitianLayerNorm(D_MODEL, eps=NORM_EPS)
    cross_attn.eval()
    interface_norm.eval()

    z_outs = []
    with torch.no_grad():
        for ex in cached:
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

    Z = torch.stack(z_outs)
    mu = Z.mean(dim=0, keepdim=True)
    centered = Z - mu
    sigma_j = torch.sqrt((centered.abs() ** 2).mean(dim=0) + 1e-8)

    print(f"Lot de {Z.shape[0]} exemples différents, cross_attn NON ENTRAÎNÉ (référence de dispersion naturelle)")
    print(f"σ_j (écart-type par dimension, à travers le lot) : moyenne={sigma_j.mean():.4f}  "
          f"min={sigma_j.min():.4f}  max={sigma_j.max():.4f}  std={sigma_j.std():.4f}")
    print(f"\nPropositions en jeu : Gémini γ=1/√128={1 / 128 ** 0.5:.4f} ; Claude γ~1 (conservation d'énergie)")
    print(f"Mesure directe : σ_j moyen = {sigma_j.mean():.4f}  → γ recommandé ≈ {0.9 * sigma_j.mean().item():.4f}")

    row_norms_sq = (Z.abs() ** 2).sum(dim=-1)
    print(f"\nContrainte LayerNorm : norme² moyenne par ligne = {row_norms_sq.mean():.2f}  (attendu ~ D_MODEL={D_MODEL})")
    print(f"Somme des σ_j² sur toutes les dimensions = {(sigma_j ** 2).sum():.2f}  "
          f"(écart avec norme² moyenne par ligne = le budget d'énergie n'est pas réparti uniformément même sans entraînement)")


if __name__ == "__main__":
    main()
