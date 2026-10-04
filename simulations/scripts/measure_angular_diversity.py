"""Vérification du biais d'échantillonnage (2026-09-30) — distribution
des écarts angulaires entre représentations de tokens, sur les mêmes
phrases de diagnostic que `spike_torus_embeddings.py`.

Question (Bertrand) : si la distribution est équi-répartie, la base de
test est propre et la dégénérescence mesurée (93,27% de tokens éteints)
est une propriété réelle de l'architecture. Si elle est concentrée
(faible diversité angulaire), c'est un biais d'échantillonnage — les
phrases testées ne seraient pas représentatives.

Écart angulaire entre deux vecteurs complexes u,v (angle de Fubini-Study,
indépendant d'une phase globale) : θ=arccos(|<u|v>|/(‖u‖‖v‖)).
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from transformers import BertModel, BertTokenizer

from run_order_effect_validation import D_MODEL
from spike_torus_embeddings import N_BOOTSTRAP_SENTENCES, N_DIAGNOSTIC_SENTENCES, T_MAX_DIAGNOSTIC, build_backbone
from train_full_model_sst2 import bootstrap_distillation
from train_mlm_wikitext import load_wikitext_lines


def fubini_study_angle(u, v):
    cos_theta = (u.conj() @ v).abs() / (u.norm() * v.norm() + 1e-12)
    cos_theta = cos_theta.clamp(max=1.0)
    return torch.arccos(cos_theta).item()


def main() -> None:
    tokenizer = BertTokenizer.from_pretrained("prajjwal1/bert-tiny")
    teacher = BertModel.from_pretrained("prajjwal1/bert-tiny", attn_implementation="eager")
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    torch.manual_seed(1337)
    bootstrap_sentences = load_wikitext_lines(N_BOOTSTRAP_SENTENCES, offset=0)
    diagnostic_sentences = []
    scan_offset = 2000
    while len(diagnostic_sentences) < N_DIAGNOSTIC_SENTENCES:
        candidates = load_wikitext_lines(200, offset=scan_offset)
        if not candidates:
            break
        scan_offset += len(candidates)
        for line in candidates:
            if len(tokenizer(line, truncation=True, max_length=64)["input_ids"]) <= T_MAX_DIAGNOSTIC:
                diagnostic_sentences.append(line)
            if len(diagnostic_sentences) >= N_DIAGNOSTIC_SENTENCES:
                break

    embeddings, model = build_backbone(tokenizer, teacher, use_torus=False)
    bootstrap_distillation(embeddings, model, teacher, tokenizer, bootstrap_sentences)

    all_angles = []
    per_sentence_mean = []
    for sentence in diagnostic_sentences:
        enc = tokenizer(sentence, return_tensors="pt", truncation=True, max_length=64)
        T = enc["input_ids"].shape[1]
        with torch.no_grad():
            x_real, x_imag = embeddings(enc["input_ids"])
        z = torch.complex(x_real[0], x_imag[0])  # [T, D_MODEL]

        angles = []
        for i in range(T):
            for j in range(i + 1, T):
                angles.append(fubini_study_angle(z[i], z[j]))
        all_angles.extend(angles)
        if angles:
            per_sentence_mean.append(sum(angles) / len(angles))

    angles_t = torch.tensor(all_angles)
    n = len(angles_t)
    max_angle = torch.pi / 2  # angle max possible (orthogonalité), en radians
    print(f"\n{n} paires de tokens analysées sur {len(diagnostic_sentences)} phrases "
          f"(angle max possible = π/2 = {max_angle:.4f} rad, orthogonalité complète)\n")
    print(f"Écart angulaire : min={angles_t.min():.4f} max={angles_t.max():.4f} "
          f"moyenne={angles_t.mean():.4f} médiane={angles_t.median():.4f} écart-type={angles_t.std():.4f}")
    print(f"Moyenne en fraction de l'angle max (0=alignés, 1=orthogonaux) : "
          f"{(angles_t.mean()/max_angle).item():.4f}")

    # Histogramme en 5 tranches, pour juger de l'équi-répartition
    n_bins = 5
    bin_edges = torch.linspace(0, max_angle, n_bins + 1)
    print(f"\n{'tranche (rad)':>20}  {'fraction des paires':>20}")
    for b in range(n_bins):
        lo, hi = bin_edges[b].item(), bin_edges[b + 1].item()
        frac = ((angles_t >= lo) & (angles_t < hi)).float().mean().item()
        print(f"[{lo:.3f}, {hi:.3f})".rjust(20) + f"  {frac:>20.4f}")

    print(f"\nMoyenne par phrase (n={len(per_sentence_mean)}) : "
          f"min={min(per_sentence_mean):.4f} max={max(per_sentence_mean):.4f}")


if __name__ == "__main__":
    main()
