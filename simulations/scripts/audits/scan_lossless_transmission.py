"""Test 2 (2026-10-03, discussion Bertrand) — effet "quantique" espéré :
transmission sans perte (conduction balistique) à certains angles.

Contexte (cf. `docs/DevPlan.md` pour le détail complet) : le test 1
(`scan_attention_coupling_angle.py`) mesure une MAGNITUDE statique de
couplage en fonction de Δθ — ce script mesure autre chose, l'EFFET
DYNAMIQUE d'un token sur un autre, inspiré de la distinction posée par
Bertrand entre "fréquence de co-occurrence" (test 1) et "transfert
d'énergie fonctionnel" (trigone/sextile, cf.
`contributions/gémini/Demonstration_turbulance`, lignes ~5635-5726 :
trigone = conduction balistique sans résistance, sextile = canal
d'échange à activation minimale).

Méthode : pour chaque token t d'une phrase, on perturbe légèrement son
amplitude d'entrée (×(1+ε), ε=0.05), on repasse la couche complète
(attention+FFN+normes, `layer0.forward`), et on mesure combien ce
changement se répercute sur la sortie de chaque autre token s —
coefficient de transfert T(t→s) = ‖Δout_s‖/‖Δin_t‖, binné par Δθ_ts
(même mesure qu'au test 1, phase du score d'attention Q·K†).

Résultat (2026-10-03, 150 phrases) : le profil BRUT de T(t→s) suit
presque exactement la forme du test 1 (maximum à la conjonction,
décroissance monotone vers l'opposition) — pas de bosse isolée à
60-120°, ne confirme pas l'hypothèse sous cette mesure directe.
Calcul dérivé exploratoire (transfert normalisé par la force de
couplage |S| du bin, "efficacité par unité de couplage") : inverse le
tableau — la conjonction devient la zone la MOINS efficace
relativement, le reste du cercle étant assez uniformément plus
efficace, SANS pic isolé distinctif à 60-120° par rapport à 90° ou
150-180°. Ne confirme donc pas spécifiquement "sextile/trigone = canal
privilégié" sous cette opérationnalisation — cf. `docs/DevPlan.md` pour
la discussion complète et les pistes de reprise (seuil pré-enregistré
sur la fenêtre 60-120° spécifiquement, pas un calcul après coup).

PORTÉE: diagnostic passif, perturbation finie (pas de gradient exact
  via autograd), sur le squelette v20b (direction de phase indépendante).
INVALIDE_SI: le calcul d'« efficacité par unité de couplage » (ratio
  transfert/énergie par bin) est exploratoire et non pré-enregistré —
  à ne pas citer comme confirmation, seulement comme piste.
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
EPS = 0.05  # perturbation relative de l'amplitude d'entree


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

    bin_transfer_sum = torch.zeros(N_BINS)
    bin_transfer_count = torch.zeros(N_BINS)
    bin_energy_sum = torch.zeros(N_BINS)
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
            q = torch.complex(q_r[0], q_i[0])
            k = torch.complex(k_r[0], k_i[0])
            S = BETA * (q @ k.conj().T)
            delta_theta_matrix = torch.angle(S)  # (T, T)

            out_real0, out_imag0 = layer0(x_real, x_imag)
            out_real0, out_imag0 = out_real0[0], out_imag0[0]

            for t in range(T):
                x_real_p, x_imag_p = x_real.clone(), x_imag.clone()
                in_before = torch.complex(x_real[0, t], x_imag[0, t]).norm()
                x_real_p[0, t] *= (1.0 + EPS)
                x_imag_p[0, t] *= (1.0 + EPS)
                in_after = torch.complex(x_real_p[0, t], x_imag_p[0, t]).norm()
                delta_in_norm = (in_after - in_before).abs().clamp(min=1e-8)

                out_real_p, out_imag_p = layer0(x_real_p, x_imag_p)
                out_real_p, out_imag_p = out_real_p[0], out_imag_p[0]

                delta_out = torch.complex(out_real_p - out_real0, out_imag_p - out_imag0)
                delta_out_norm = delta_out.norm(dim=-1)

                for s in range(T):
                    if s == t:
                        continue
                    transfer = (delta_out_norm[s] / delta_in_norm).item()
                    dtheta = delta_theta_matrix[t, s].item()
                    bin_idx = int((dtheta + torch.pi) / (2 * torch.pi) * N_BINS)
                    bin_idx = min(max(bin_idx, 0), N_BINS - 1)
                    bin_transfer_sum[bin_idx] += transfer
                    bin_transfer_count[bin_idx] += 1
                    bin_energy_sum[bin_idx] += S[t, s].abs().item()
                    n_pairs_total += 1

    bin_transfer_mean = bin_transfer_sum / bin_transfer_count.clamp(min=1)
    bin_energy_frac = bin_energy_sum / bin_energy_sum.sum()

    print(f"\n{len(sentences)} phrases, {n_pairs_total} paires (t,s) perturbées analysées")
    print("=== Coefficient de transfert T(t→s)=‖Δout_s‖/‖Δin_t‖ par bin de Δθ (30 deg) ===")
    bin_width = 360 // N_BINS
    for i in range(N_BINS):
        deg_lo, deg_hi = -180 + i * bin_width, -180 + (i + 1) * bin_width
        bar = "#" * int(bin_transfer_mean[i].item() * 500)
        print(f"  [{deg_lo:+4d} à {deg_hi:+4d} deg] transfert moyen={bin_transfer_mean[i].item():.5f}  "
              f"(n={int(bin_transfer_count[i].item())}, frac énergie test1={bin_energy_frac[i].item():.4f})  {bar}")

    print(f"\nTransfert moyen global (toutes paires) : {(bin_transfer_sum.sum() / bin_transfer_count.sum()).item():.5f}")


if __name__ == "__main__":
    main()
