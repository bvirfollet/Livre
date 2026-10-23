"""Validation croisée — le Γ auto-organisé (appris sans étiquette) modifie-t-il
l'asymétrie dynamique grammaire/concept déjà mesurée ? (2026-10-05)

Origine : suite directe de `spike_gamma_d_plasticity.py`. Γ s'est différencié
de façon non triviale et croissante (std 0,0020->0,0106 sur 150 expositions),
sans jamais recevoir d'étiquette grammaire/concept. Question : ce Γ appris,
une fois injecté dans la dynamique de collapse, renforce-t-il, affaiblit-il,
ou laisse-t-il inchangée l'asymétrie déjà mesurée (collapse moins fréquent/
plus lent pour la grammaire, cf. diagnose_grammar_concept_dynamics.py,
diagnose_bures_jump_grammar_concept.py) ?

Méthode : réutilise le jeu de validation OFFICIEL (150 exemples, T<=20,
seed=1337, classify_fixed) et la base propre EXACTE déjà en cache (eigh,
PAS Lanczos -- pour ne pas mélanger deux sources d'approximation
différentes dans cette comparaison). Ajoute le terme d'amortissement par
canal (scission de Trotter, identique au spike de plasticité) à
`apply_phase`, avec Γ=0 (référence, déjà mesurée hier) vs Γ=Γ_appris
(chargé depuis le spike précédent).

PORTÉE: comparaison corrélationnelle -- un résultat positif montre une
  résonance comportementale, pas une explication du mécanisme (aucune
  théorie sur CE QUE représentent les canaux différenciés).
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "audits"))

import torch
torch.set_num_threads(8)
from transformers import BertTokenizer

from run_order_effect_validation import D_MODEL, MAX_POSITION, NORM_EPS, TYPE_VOCAB_SIZE, VOCAB_SIZE, NUM_HEADS, NUM_LAYERS, D_FF
from src.hermitian.embeddings import HermitianEmbeddings
from src.hermitian.layer import HermitianBertModel
from src.hermitian.norm import HermitianLayerNorm
from train_cross_attention_interface import (
    ALPHA, DELTA, DT_MAX, DT_TOTAL, GAMMA_EXPLOIT, K0, HERMITIAN_MLM_CHECKPOINT,
    N_VAL, SEARCH_OFFSET, build_cached_examples, r_cross_token,
)
from diagnose_grammar_concept_dynamics import classify_fixed

M_TRIALS = 100


def run_trajectory_gamma(eigvals, eigvecs, z0, T, gamma_vec, generator):
    """Comme run_adaptive_collapse, avec amortissement par canal
    (scission de Trotter : phase unitaire exacte puis decay+renorm)."""
    def apply_phase_damped(z, dt, t_elapsed_total):
        c = eigvecs.conj().T @ z
        c = c * torch.exp(-1j * eigvals * dt)
        z_unitary = eigvecs @ c
        if gamma_vec is not None:
            decay = torch.exp(-gamma_vec * t_elapsed_total).repeat(T)
            z_damped = z_unitary * decay
            return z_damped / z_damped.norm().clamp(min=1e-12)
        return z_unitary

    z = z0.clone()
    t_elapsed = 0.0
    while t_elapsed < DT_TOTAL:
        r = r_cross_token(z, T, D_MODEL)
        rate = K0 * (r ** GAMMA_EXPLOIT)
        dt_adapt = min(DT_MAX, ALPHA / (rate + DELTA))
        z = apply_phase_damped(z, dt_adapt, t_elapsed + dt_adapt)
        t_elapsed += dt_adapt
        r_after = r_cross_token(z, T, D_MODEL)
        rate_after = K0 * (r_after ** GAMMA_EXPLOIT)
        p_jump = 1.0 - math.exp(-rate_after * dt_adapt) if rate_after > 0 else 0.0
        if p_jump > 0 and torch.rand((), generator=generator).item() < p_jump:
            return True, t_elapsed
    return False, t_elapsed


def run_condition(val_cached, gamma_vec, label, dyn_seed):
    dynamics_generator = torch.Generator().manual_seed(dyn_seed)
    stats = {"grammaire": {"collapsed": [], "times": []}, "concept": {"collapsed": [], "times": []}}
    counts = {"grammaire": 0, "concept": 0}
    tokenizer = BertTokenizer.from_pretrained("prajjwal1/bert-tiny")

    for ex in val_cached:
        word = tokenizer.convert_ids_to_tokens([ex["label_id"]])[0]
        cat = classify_fixed(word)
        counts[cat] += 1
        for _ in range(M_TRIALS):
            collapsed, t_elapsed = run_trajectory_gamma(
                ex["eigvals"], ex["eigvecs"], ex["z0"], ex["T"], gamma_vec, dynamics_generator)
            stats[cat]["collapsed"].append(collapsed)
            if collapsed:
                stats[cat]["times"].append(t_elapsed)

    print(f"\n########## {label} ##########")
    rates, times_mean = {}, {}
    for cat in ("grammaire", "concept"):
        collapsed_t = torch.tensor(stats[cat]["collapsed"], dtype=torch.float32)
        rate = collapsed_t.mean().item()
        n_total = collapsed_t.shape[0]
        rates[cat] = (rate, n_total)
        if stats[cat]["times"]:
            times_t = torch.tensor(stats[cat]["times"])
            times_mean[cat] = (times_t.mean().item(), times_t.std().item(), times_t.shape[0])
            print(f"  {cat} (n_exemples={counts[cat]}, n_traj={n_total}) : taux_collapse={rate:.4f}  "
                  f"temps_moyen={times_t.mean():.4f}")

    p1, n1 = rates["grammaire"]
    p2, n2 = rates["concept"]
    p_pool = (p1 * n1 + p2 * n2) / (n1 + n2)
    se = (p_pool * (1 - p_pool) * (1 / n1 + 1 / n2)) ** 0.5
    z_rate = (p1 - p2) / se if se > 0 else float("nan")

    m1, s1, k1 = times_mean["grammaire"]
    m2, s2, k2 = times_mean["concept"]
    se_t = (s1 ** 2 / k1 + s2 ** 2 / k2) ** 0.5
    z_time = (m1 - m2) / se_t if se_t > 0 else float("nan")

    print(f"  Écart taux de collapse (grammaire-concept) = {p1-p2:+.4f}  z={z_rate:.2f}")
    print(f"  Écart temps avant collapse (grammaire-concept) = {m1-m2:+.4f}  z={z_time:.2f}")
    return {"rate_diff": p1 - p2, "rate_z": z_rate, "time_diff": m1 - m2, "time_z": z_time}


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

    gamma_data = torch.load("docs/results/gamma_d_plasticity_spike_2026-10-05.pt", map_location="cpu")
    gamma_learned = gamma_data["gamma_final"]
    print(f"Gamma appris chargé : moyenne={gamma_learned.mean():.4f}  std={gamma_learned.std():.4f}")

    res_baseline = run_condition(val_cached, None, "Γ=0 (référence, sans amortissement)", dyn_seed=9191)
    res_learned = run_condition(val_cached, gamma_learned, "Γ=Γ_appris (auto-organisé, 150 expositions)", dyn_seed=9191)

    print(f"\n\n=== Comparaison directe ===")
    print(f"  Écart taux de collapse  : Γ=0 -> {res_baseline['rate_diff']:+.4f} (z={res_baseline['rate_z']:.2f})  "
          f"vs  Γ_appris -> {res_learned['rate_diff']:+.4f} (z={res_learned['rate_z']:.2f})")
    print(f"  Écart temps de collapse : Γ=0 -> {res_baseline['time_diff']:+.4f} (z={res_baseline['time_z']:.2f})  "
          f"vs  Γ_appris -> {res_learned['time_diff']:+.4f} (z={res_learned['time_z']:.2f})")

    amp_rate = abs(res_learned['rate_diff']) / abs(res_baseline['rate_diff']) if res_baseline['rate_diff'] != 0 else float("nan")
    amp_time = abs(res_learned['time_diff']) / abs(res_baseline['time_diff']) if res_baseline['time_diff'] != 0 else float("nan")
    print(f"\n  Facteur d'amplification de l'asymétrie (taux) : x{amp_rate:.2f}")
    print(f"  Facteur d'amplification de l'asymétrie (temps) : x{amp_time:.2f}")
    print("  (>1 = l'asymétrie grammaire/concept se renforce avec Γ_appris ; <1 = elle s'affaiblit)")


if __name__ == "__main__":
    main()
