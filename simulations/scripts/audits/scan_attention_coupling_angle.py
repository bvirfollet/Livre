"""Test 1 (2026-10-03, discussion Bertrand) — mécanisme physique sous-jacent.

Correction méthodologique avant implémentation : comparer Re(S)/|S| en
fonction de Δθ=arg(S) serait une TAUTOLOGIE (Re(S)=|S|·cos(Δθ) est vrai
par définition de l'argument d'un nombre complexe, pas une découverte
empirique). La vraie question testable est : sur des PHRASES RÉELLES,
quelle est la distribution naturelle de Δθ_ts=arg(S_ts) entre paires de
tokens (t,s) — est-elle uniforme sur [-180°,180°], ou se concentre-t-elle
à certains angles ? Combinée à la relation DÉJÀ CONNUE Re(S)=|S|·cos(Δθ)
(boost à 0°, suppression à 180°, neutre à 90° — déjà câblée dans le
softmax de l'attention, cf. `HermitianSelfAttention`, `S=Re(QK†)/√d`),
cette distribution dit quelle fraction de l'attention réelle est
boostée/supprimée/neutre par construction.

S_ts = β·(q_t·conj(k_s)) — même formule que `build_dense_attention_generator`
(`src/hopfield/equivalence.py`), ici recalculée directement sur des
phrases de WikiText-2, squelette v20b (direction de phase indépendante,
cf. `docs/DevPlan.md`).

Résultat (2026-10-03, 150 phrases, bins de 30°) : décroissance monotone
depuis la conjonction — 78,1% de l'énergie `|S|` dans [-30°,+30°],
12,7% dans [±30°,±60°] (zone sextile), puis <4% au-delà. Pas de second
pic isolé à l'opposition ou au carré. Cf. `docs/DevPlan.md` pour le
tableau complet et la discussion.

PORTÉE: diagnostic passif, aucun gradient, aucune modification du
  squelette ou d'un checkpoint.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from transformers import BertTokenizer
from run_order_effect_validation import D_MODEL, D_FF, MAX_POSITION, NORM_EPS, NUM_HEADS, NUM_LAYERS, TYPE_VOCAB_SIZE, VOCAB_SIZE
from src.hermitian.embeddings import HermitianEmbeddings
from src.hermitian.layer import HermitianBertModel
from src.hermitian.norm import HermitianLayerNorm
from train_cross_attention_interface import HERMITIAN_MLM_CHECKPOINT, SEARCH_OFFSET, N_VAL
from train_mlm_wikitext import load_wikitext_lines

N_BINS = 12  # 30 degres par bin
BETA = 1.0 / (D_MODEL // NUM_HEADS) ** 0.5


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

    sentences = load_wikitext_lines(N_VAL, offset=SEARCH_OFFSET)

    bin_energy = torch.zeros(N_BINS)
    bin_re_s = torch.zeros(N_BINS)
    bin_count = torch.zeros(N_BINS)
    n_pairs_total = 0

    with torch.no_grad():
        for sentence in sentences:
            enc = tokenizer(sentence, return_tensors="pt", truncation=True, max_length=20)
            T = enc["input_ids"].shape[1]
            if T < 2 or T > 20:
                continue
            x_real, x_imag = embeddings(enc["input_ids"])
            q_r, q_i = layer0.attention.q_proj(x_real, x_imag)
            k_r, k_i = layer0.attention.k_proj(x_real, x_imag)
            q = torch.complex(q_r[0], q_i[0])  # (T, D_MODEL)
            k = torch.complex(k_r[0], k_i[0])

            S = BETA * (q @ k.conj().T)  # (T, T), S_ts
            mask = ~torch.eye(T, dtype=torch.bool)
            S_offdiag = S[mask]  # exclut t==s
            magnitude = S_offdiag.abs()
            delta_theta = torch.angle(S_offdiag)
            re_s = S_offdiag.real

            bin_idx = ((delta_theta + torch.pi) / (2 * torch.pi) * N_BINS).long().clamp(0, N_BINS - 1)
            bin_energy.index_add_(0, bin_idx, magnitude)
            bin_re_s.index_add_(0, bin_idx, re_s)
            bin_count.index_add_(0, bin_idx, torch.ones_like(bin_idx, dtype=torch.float32))
            n_pairs_total += S_offdiag.numel()

    bin_energy_frac = bin_energy / bin_energy.sum()
    bin_re_s_mean = bin_re_s / bin_count.clamp(min=1)

    print(f"\n{len(sentences)} phrases, {n_pairs_total} paires de tokens (t!=s) analysées")
    print("=== Distribution de Δθ=arg(S_ts), pondérée par |S_ts| ===")
    bin_width = 360 // N_BINS
    for i in range(N_BINS):
        deg_lo, deg_hi = -180 + i * bin_width, -180 + (i + 1) * bin_width
        bar = "#" * int(bin_energy_frac[i].item() * 200)
        print(f"  [{deg_lo:+4d} à {deg_hi:+4d} deg] frac={bin_energy_frac[i].item():.4f}  "
              f"Re(S) moyen={bin_re_s_mean[i].item():+.4f}  {bar}")


if __name__ == "__main__":
    main()
