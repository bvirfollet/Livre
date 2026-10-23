"""Palier 3 -- γ_select asservi à R(t) (2026-10-13, proposition de
Gémini). Teste si l'auto-organisation interne (R(t), paramètre d'ordre
de Kuramoto déjà validé) restaure l'exploration tout en conservant des
décisions tranchées, sans forçage externe (Palier 1) ni recalibrage
manuel de rampe (Palier 2).

Vérification préalable (leçon de Palier 1 -- vérifier une formule
numériquement avant de la faire tourner) : R(t) dans ce système reste
dans une fourchette étroite et basse (min=0,041, max=0,118, mesuré sur
une trajectoire longue sans collapse) -- motifs phaseurs aléatoires,
aucune cohérence physique intégrée. La formule BRUTE
`γ(t)=1+7·R(t)^α` reste quasiment toujours près de `γ_min=1`
(`γ(R_max)` ne dépasse jamais 1,82 même à α=1) -- l'intervalle [1,8]
visé n'est presque jamais atteint. Corrigé par une normalisation de
R(t) par rapport à sa plage observée dans CE système avant d'élever à
la puissance α -- les deux versions (brute et normalisée) sont testées
pour une comparaison transparente, pas une correction silencieuse.

PORTÉE : réutilise la boucle cyclique déjà construite -- seule
  nouveauté, γ_select devient une fonction de R(z(t)) (déjà validé)
  plutôt que du temps absolu (Palier 1) ou du temps depuis le dernier
  collapse (Palier 2).
"""
import math
import sys

import matplotlib.pyplot as plt
import torch

sys.path.insert(0, ".")
from scripts.experiment_hopfield_hermitian_capacity import N_NODES
from scripts.experiment_b_gamma_select_vs_coherence import order_parameter_r, setup_system

BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
SURFACE = "#fcfcfb"

# plage de R(t) mesuree empiriquement sur ce systeme (trajectoire longue,
# sans collapse, cf. docstring) -- calibration, meme principe que
# l'amorce Delta_E deja validee ailleurs dans ce projet
R_MIN_OBS, R_MAX_OBS = 0.0413, 0.1176


def gamma_select_r_driven(r_t, gamma_min, gamma_max, alpha, normalize):
    if normalize:
        r_eff = (r_t - R_MIN_OBS) / (R_MAX_OBS - R_MIN_OBS)
        r_eff = min(max(r_eff, 0.0), 1.0)
    else:
        r_eff = r_t
    return gamma_min + (gamma_max - gamma_min) * (r_eff ** alpha)


def relax_cyclical_palier3(z0, patterns, eigvals, eigvecs, k0, gamma_time, gamma_min,
                            gamma_max, alpha, normalize, dt_small, t_max, seed,
                            refractory_steps=10):
    gen = torch.Generator().manual_seed(seed)
    n = z0.shape[0]
    z = z0.clone()
    events = []
    r_trace = []
    steps_since_collapse = refractory_steps
    t_elapsed = 0.0
    n_steps = int(t_max / dt_small)
    for step in range(n_steps):
        c = eigvecs.conj().T @ z
        c = c * torch.exp(-1j * eigvals * dt_small)
        z = eigvecs @ c
        t_elapsed += dt_small
        steps_since_collapse += 1
        r_now = order_parameter_r(z)
        r_trace.append((t_elapsed, r_now))

        overlaps_sq = (patterns.conj() @ z).abs() ** 2 / (n ** 2)
        p_max = overlaps_sq.max().item()
        if steps_since_collapse > refractory_steps:
            rate = k0 * (p_max ** gamma_time)
            p_jump = 1.0 - math.exp(-rate * dt_small) if rate > 0 else 0.0
            if p_jump > 0 and torch.rand((), generator=gen).item() < p_jump:
                gsel = gamma_select_r_driven(r_now, gamma_min, gamma_max, alpha, normalize)
                sharp = overlaps_sq.clamp(min=1e-12) ** gsel
                probs = sharp / sharp.sum()
                drawn_idx = torch.multinomial(probs, 1, generator=gen).item()
                events.append((t_elapsed, drawn_idx, p_max, gsel))
                z = patterns[drawn_idx].clone()
                z = z / z.norm() * math.sqrt(n)
                steps_since_collapse = 0
    return events, r_trace


if __name__ == "__main__":
    n_nodes = N_NODES
    patterns, eigvals, eigvecs, z0 = setup_system(n_nodes, 3, seed=0)
    dt_small, t_max = 0.05, 60.0
    n_seeds = 15
    gamma_time, k0 = 8.0, 50.0
    gamma_min, gamma_max = 1.0, 8.0
    alphas = [1.0, 2.0, 4.0]

    for normalize, label in [(False, "BRUTE (gamma=1+7*R^alpha)"),
                              (True, "NORMALISEE (R recalee sur [R_min_obs, R_max_obs])")]:
        print(f"=== Palier 3 -- version {label} ===\n")
        for alpha in alphas:
            n_events_list, r_mean_list, diversity_list, gsel_mean_list = [], [], [], []
            for seed in range(n_seeds):
                events, r_trace = relax_cyclical_palier3(
                    z0, patterns, eigvals, eigvecs, k0, gamma_time, gamma_min, gamma_max,
                    alpha, normalize, dt_small, t_max, seed=seed + round(alpha * 1000))
                n_events_list.append(len(events))
                r_mean_list.append(sum(r for _, r in r_trace) / len(r_trace))
                if events:
                    counts = [0, 0, 0]
                    for _, idx, _, _ in events:
                        counts[idx] += 1
                    probs_visit = [c / len(events) for c in counts if c > 0]
                    entropy = -sum(p * math.log(p) for p in probs_visit)
                    diversity_list.append(entropy)
                    gsel_mean_list.append(sum(g for _, _, _, g in events) / len(events))
            n_events_mean = sum(n_events_list) / len(n_events_list)
            r_mean = sum(r_mean_list) / len(r_mean_list)
            div_mean = sum(diversity_list) / len(diversity_list) if diversity_list else float("nan")
            gsel_mean = sum(gsel_mean_list) / len(gsel_mean_list) if gsel_mean_list else float("nan")
            print(f"  alpha={alpha:4.1f}  <n_evenements>={n_events_mean:6.2f}  "
                  f"<R(t)>_temps={r_mean:.4f}  <entropie>={div_mean:.4f} "
                  f"(max={math.log(3):.4f})  <gamma_select au collapse>={gsel_mean:.3f}")
        print()

    print("=== References ===")
    print("  gamma_select=1 fixe : entropie=0.7087  <R(t)>=0.0741")
    print("  gamma_select=8 fixe : entropie=0.0000  <R(t)>=0.0489")
    print("  Palier 1 (meilleur, omega/omega_nat=2.0) : entropie=0.4878  <R(t)>=0.0690")
