"""Spike — protocole confirmatoire du signal de collapse, Axes 1 et 2
(2026-09-27, cf. contribution Gémini `Regulation_K_ana`).

Portée délibérément restreinte (accord Bertrand, 2026-09-27) : seuls les
Axes 1 (invariance en T) et 2 (convergence sous pas adaptatif) sont
testés ici — l'Axe 3 (test du silence sur texte incohérent) reste en
pause (dépend du chantier de détection d'incohérence, lui-même en
attente d'un entraînement dédié), et l'asservissement dynamique complet
Ξ(t)/κ_i local restent reportés après l'entraînement de l'interface
(cf. `docs/DevPlan.md`, feuille de route Phase 3, points 2 et 5),
conformément au séquencement déjà acté — pas de sur-ingénierie sur un
squelette dont les poids vont encore bouger.

Réutilise le squelette MLM déjà entraîné (`trained_mlm_bichannel_2026-09-27.pt`)
et le mécanisme de collapse validé dans
`spike_encoder_decoder_handoff.py` (K0=1,0 ; γ=4,0 ; base propre de
W_total pour la projection de Born).
"""

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from transformers import BertTokenizer

from run_order_effect_validation import D_MODEL, D_FF, MAX_POSITION, NORM_EPS, NUM_HEADS, NUM_LAYERS, TYPE_VOCAB_SIZE, VOCAB_SIZE, build_layer_operators
from src.hermitian.embeddings import HermitianEmbeddings
from src.hermitian.layer import HermitianBertModel
from src.hermitian.norm import HermitianLayerNorm

HERMITIAN_MLM_CHECKPOINT = "docs/results/trained_mlm_bichannel_2026-09-27.pt"
K0, GAMMA = 1.0, 4.0
DT_TOTAL, N_SUBSTEPS_FIXED = 20.0, 200
M_TRAJECTORIES = 30
SEED = 8181

# Phrases de longueurs croissantes (T mesuré après tokenisation, pas le
# nombre de mots) — choisies pour une géométrie de cohérence comparable
# (affirmations factuelles simples, pas de construction exotique).
SENTENCES = [
    "the cat sleeps.",
    "the small cat sleeps quietly on the mat.",
    "yesterday the small brown cat was sleeping quietly on the old wooden mat.",
    "early yesterday morning the small brown cat was sleeping quietly on the old wooden mat near the fireplace.",
    "very early yesterday morning the small brown striped cat was sleeping quietly and peacefully on the old wooden mat near the warm fireplace.",
]


def r_cross_token(z, num_tokens, d_model):
    def order_parameter(v):
        return v.sum().abs().item() / v.abs().sum().item()
    z_tokens = z.reshape(num_tokens, d_model)
    return torch.tensor([order_parameter(z_tokens[:, k]) for k in range(d_model)]).mean().item()


def build_encoder_state(embeddings, layer0, tokenizer, sentence):
    enc = tokenizer(sentence, return_tensors="pt")
    input_ids = enc["input_ids"]
    T = input_ids.shape[1]
    with torch.no_grad():
        x_real, x_imag = embeddings(input_ids)
    w_att, w_ffn = build_layer_operators(layer0, x_real, x_imag)
    w_total = w_att + w_ffn
    z0 = torch.complex(x_real[0], x_imag[0]).reshape(-1).to(torch.complex64)
    z0 = z0 / z0.norm()
    return w_total, z0, T


def run_trajectory(w_total, z0, T, d_model, generator, r_baseline=None, max_steps=N_SUBSTEPS_FIXED, dt_total=DT_TOTAL):
    """Vol unitaire + collapse endogène, pas fixe. `r_baseline` non-None
    active la normalisation R_norm=(R-R_bruit)/(1-R_bruit) (Axe 1)."""
    eigvecs = torch.linalg.eigh(w_total)[1]
    dt_small = dt_total / max_steps
    u_small = torch.linalg.matrix_exp(-1j * w_total * dt_small)
    z = z0.clone()

    for step in range(max_steps):
        z = u_small @ z
        r = r_cross_token(z, T, d_model)
        if r_baseline is not None:
            r_signal = max(0.0, (r - r_baseline) / (1.0 - r_baseline))
        else:
            r_signal = r
        rate = K0 * (r_signal**GAMMA)
        p_jump = 1.0 - math.exp(-rate * dt_small) if rate > 0 else 0.0
        if p_jump > 0 and torch.rand((), generator=generator).item() < p_jump:
            return step, (step + 1) * dt_small
    return None, None


def axis1_length_invariance(embeddings, layer0, tokenizer):
    print("=== Axe 1 — invariance face à T ===")
    print(f"{'T':>4}  {'R_bruit(t=0)':>13}  {'<step> brut':>12}  {'%timeout brut':>14}  "
          f"{'<step> normalisé':>17}  {'%timeout normalisé':>19}")
    generator = torch.Generator().manual_seed(SEED)
    for sentence in SENTENCES:
        w_total, z0, T = build_encoder_state(embeddings, layer0, tokenizer, sentence)
        r_bruit = r_cross_token(z0, T, D_MODEL)

        steps_raw, steps_norm = [], []
        for _ in range(M_TRAJECTORIES):
            step, _ = run_trajectory(w_total, z0, T, D_MODEL, generator, r_baseline=None)
            if step is not None:
                steps_raw.append(step)
        for _ in range(M_TRAJECTORIES):
            step, _ = run_trajectory(w_total, z0, T, D_MODEL, generator, r_baseline=r_bruit)
            if step is not None:
                steps_norm.append(step)

        mean_raw = sum(steps_raw) / len(steps_raw) if steps_raw else float("nan")
        mean_norm = sum(steps_norm) / len(steps_norm) if steps_norm else float("nan")
        pct_timeout_raw = 100 * (M_TRAJECTORIES - len(steps_raw)) / M_TRAJECTORIES
        pct_timeout_norm = 100 * (M_TRAJECTORIES - len(steps_norm)) / M_TRAJECTORIES
        print(f"{T:>4}  {r_bruit:>13.4f}  {mean_raw:>12.1f}  {pct_timeout_raw:>13.1f}%  "
              f"{mean_norm:>17.1f}  {pct_timeout_norm:>18.1f}%")


def axis2_adaptive_dt(embeddings, layer0, tokenizer):
    print("\n=== Axe 2 — convergence sous pas adaptatif ===")
    # Correctif (2026-09-28) : deux défauts du premier essai —
    # (1) `dt_max` était fixé égal au pas de référence (aucun régime de
    #     grand pas à tester, "gain" affiché = artefact d'affichage) ;
    # (2) `matrix_exp` était recalculé à chaque itération adaptative
    #     (dt variable) — O(n^3) par pas, très coûteux (bottleneck du
    #     run précédent, 41 min). Corrigé : projection unique sur la
    #     base propre de W_total (déjà calculée pour la règle de Born),
    #     puis phase `exp(-iλt)` appliquée élément par élément — valable
    #     pour n'importe quel dt sans nouveau `matrix_exp` (O(n^2)/pas).
    # Correctif (2026-09-28, 2e passage) : la comparaison par graine
    # partagée (une trajectoire fixe vs une trajectoire adaptative)
    # n'est pas valide — les deux schémas consomment le générateur
    # aléatoire à un rythme différent (nombre de pas par unité de temps
    # simulé), donc "même graine" ne donne pas une paire comparable pour
    # un processus de Poisson stochastique. Comparaison correcte :
    # statistiques d'ensemble (M trajectoires indépendantes par schéma),
    # même discipline que l'Axe 1.
    N_FINE = 800  # référence fine : dt=0,025
    dt_fine = DT_TOTAL / N_FINE
    alpha, delta, dt_max = 0.05, 1e-6, 2.0  # dt_max 80x plus grand que dt_fine
    generator = torch.Generator().manual_seed(SEED + 1)

    def apply_phase(z, dt, eigvals, eigvecs):
        c = eigvecs.conj().T @ z
        c = c * torch.exp(-1j * eigvals * dt)
        return eigvecs @ c

    def run_fine(z0, eigvals, eigvecs, T):
        z = z0.clone()
        for step in range(N_FINE):
            z = apply_phase(z, dt_fine, eigvals, eigvecs)
            r = r_cross_token(z, T, D_MODEL)
            rate = K0 * (r**GAMMA)
            p_jump = 1.0 - math.exp(-rate * dt_fine) if rate > 0 else 0.0
            if p_jump > 0 and torch.rand((), generator=generator).item() < p_jump:
                return (step + 1) * dt_fine, step + 1
        return None, N_FINE

    def run_adaptive(z0, eigvals, eigvecs, T):
        z = z0.clone()
        t_elapsed, n_evals = 0.0, 0
        while t_elapsed < DT_TOTAL:
            r = r_cross_token(z, T, D_MODEL)
            rate = K0 * (r**GAMMA)
            dt_adapt = min(dt_max, alpha / (rate + delta))
            z = apply_phase(z, dt_adapt, eigvals, eigvecs)
            n_evals += 1
            t_elapsed += dt_adapt
            r_after = r_cross_token(z, T, D_MODEL)
            rate_after = K0 * (r_after**GAMMA)
            p_jump = 1.0 - math.exp(-rate_after * dt_adapt) if rate_after > 0 else 0.0
            if p_jump > 0 and torch.rand((), generator=generator).item() < p_jump:
                return t_elapsed, n_evals
        return None, n_evals

    for sentence in SENTENCES[:3]:
        w_total, z0, T = build_encoder_state(embeddings, layer0, tokenizer, sentence)
        eigvals, eigvecs = torch.linalg.eigh(w_total)

        fine_times, fine_evals = [], []
        adapt_times, adapt_evals = [], []
        for _ in range(M_TRAJECTORIES):
            t, n = run_fine(z0, eigvals, eigvecs, T)
            fine_evals.append(n)
            if t is not None:
                fine_times.append(t)
        for _ in range(M_TRAJECTORIES):
            t, n = run_adaptive(z0, eigvals, eigvecs, T)
            adapt_evals.append(n)
            if t is not None:
                adapt_times.append(t)

        label = sentence[:35] + (".." if len(sentence) > 35 else "")
        print(f"  \"{label}\" (T={T})")

        pct_timeout_fine = 100 * (M_TRAJECTORIES - len(fine_times)) / M_TRAJECTORIES
        mean_evals_fine = sum(fine_evals) / len(fine_evals)
        if fine_times:
            print(f"    pas fixe fin (dt={dt_fine:.4f})  : {pct_timeout_fine:.0f}% timeout, "
                  f"<t_collapse>={sum(fine_times)/len(fine_times):.3f} (n={len(fine_times)}), "
                  f"<évals/traj>={mean_evals_fine:.0f}")
        else:
            print(f"    pas fixe fin (dt={dt_fine:.4f})  : 100% timeout, <évals/traj>={mean_evals_fine:.0f}")

        pct_timeout_adapt = 100 * (M_TRAJECTORIES - len(adapt_times)) / M_TRAJECTORIES
        mean_evals_adapt = sum(adapt_evals) / len(adapt_evals)
        if adapt_times:
            print(f"    pas adaptatif (dt_max={dt_max}) : {pct_timeout_adapt:.0f}% timeout, "
                  f"<t_collapse>={sum(adapt_times)/len(adapt_times):.3f} (n={len(adapt_times)}), "
                  f"<évals/traj>={mean_evals_adapt:.0f}")
        else:
            print(f"    pas adaptatif (dt_max={dt_max}) : 100% timeout, <évals/traj>={mean_evals_adapt:.0f}")


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--axis", choices=["1", "2", "both"], default="both")
    args = parser.parse_args()

    checkpoint = torch.load(HERMITIAN_MLM_CHECKPOINT, map_location="cpu")
    tokenizer = BertTokenizer.from_pretrained("prajjwal1/bert-tiny")
    embeddings = HermitianEmbeddings(
        vocab_size=VOCAB_SIZE, d_model=D_MODEL, max_position_embeddings=MAX_POSITION,
        type_vocab_size=TYPE_VOCAB_SIZE, norm_cls=HermitianLayerNorm, norm_eps=NORM_EPS,
    )
    model = HermitianBertModel(D_MODEL, NUM_HEADS, NUM_LAYERS, D_FF, norm_cls=HermitianLayerNorm, norm_eps=NORM_EPS)
    embeddings.load_state_dict(checkpoint["embeddings"])
    model.load_state_dict(checkpoint["model"])
    embeddings.eval(); model.eval()
    layer0 = model.layers[0]

    if args.axis in ("1", "both"):
        axis1_length_invariance(embeddings, layer0, tokenizer)
    if args.axis in ("2", "both"):
        axis2_adaptive_dt(embeddings, layer0, tokenizer)


if __name__ == "__main__":
    main()
