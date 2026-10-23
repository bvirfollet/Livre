"""Palier 1 (oscillation bornée de γ_select) transposé aux FORMES
GÉOMÉTRIQUES (2026-10-13, demande de Bertrand -- jusqu'ici tous les
tests γ_select/R(t) de cette série portaient sur l'Expérience B, 3
motifs phaseurs ALÉATOIRES, qu'on a identifiés comme ayant une plage de
R(t) étroite et basse, possible explication de l'échec relatif de
Palier 3). Teste si une mémoire à vraie structure SPATIALE (les 4
formes creuses déjà validées -- anneau/cadre/losange/triangle) change
la dynamique de R(t) et/ou le comportement de Palier 1.

Protocole en 3 étapes, dans l'ordre :
  A. Mesurer la plage naturelle de R(t) sur ce système (W_hebb construit
     sur les 4 formes, SANS W_seq -- on isole ici le comportement
     cyclique générique, pas la séquence A->B->C->D), trajectoire
     longue sans collapse.
  B. Établir les références γ_select=1/8 fixes sur ce système (baseline,
     avant tout palier).
  C. Mesurer la période naturelle de transit (intervalle moyen entre
     collapses a γ_select=1), puis lancer le balayage Palier 1
     (oscillation bornée) calé sur cette période.

PORTÉE : réutilise `build_w_hebb_sym`/`order_parameter_r`/les 4
  constructeurs de formes creuses (tous déjà validés) -- recombinaison,
  pas de nouvelle primitive physique.
"""
import math
import sys

import matplotlib.pyplot as plt
import torch

sys.path.insert(0, ".")
from scripts.experiment_measure_b_circle_square import (
    build_circle_outline_shape, build_square_outline_shape,
    build_diamond_outline_shape, build_triangle_outline_shape)
from scripts.experiment_measure_b_hebbian_sequence_kana import build_w_hebb_sym
from scripts.experiment_b_gamma_select_vs_coherence import order_parameter_r

BLUE = "#2a78d6"
ORANGE = "#eb6834"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
SURFACE = "#fcfcfb"

GRID_SIDE = 20


def gamma_select_periodic_bounded(t, gamma_min, gamma_max, omega):
    return gamma_min + (gamma_max - gamma_min) * (1 + math.sin(omega * t)) / 2


def relax_cyclical_shapes(z0, xis, w_hebb, eigvals, eigvecs, k0, gamma_time, gamma_select_fn,
                           dt_small, t_max, seed, refractory_steps=10):
    """gamma_select_fn(t) -> valeur de gamma_select a l'instant t (ou
    fonction constante si on veut un gamma_select fixe)."""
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
        r_trace.append((t_elapsed, order_parameter_r(z)))

        overlaps_sq = torch.stack([(xi.conj() @ (z / z.norm())).abs() ** 2 for xi in xis])
        p_max = overlaps_sq.max().item()
        if steps_since_collapse > refractory_steps:
            rate = k0 * (p_max ** gamma_time)
            p_jump = 1.0 - math.exp(-rate * dt_small) if rate > 0 else 0.0
            if p_jump > 0 and torch.rand((), generator=gen).item() < p_jump:
                gsel = gamma_select_fn(t_elapsed)
                sharp = overlaps_sq.clamp(min=1e-12) ** gsel
                probs = sharp / sharp.sum()
                drawn_idx = torch.multinomial(probs, 1, generator=gen).item()
                events.append((t_elapsed, drawn_idx, p_max, gsel))
                z = xis[drawn_idx].clone()
                steps_since_collapse = 0
    return events, r_trace


if __name__ == "__main__":
    gs = GRID_SIDE
    names = ["A", "B", "C", "D"]
    shapes = [
        build_circle_outline_shape(radius=5.0, thickness=2.0, grid_side=gs),
        build_square_outline_shape(half_side=7.0, thickness=2.0, grid_side=gs),
        build_diamond_outline_shape(half_diag=8.0, thickness=2.0, grid_side=gs),
        build_triangle_outline_shape(size=8.0, thickness=2.0, grid_side=gs),
    ]
    xis = [z / z.norm() for z in shapes]
    w_hebb = build_w_hebb_sym(xis)
    eigvals, eigvecs = torch.linalg.eigh(w_hebb)
    n_nodes = xis[0].shape[0]
    z0 = sum(xis) / sum(xis).norm() * math.sqrt(n_nodes)  # melange equilibre des 4 formes

    k0, gamma_time = 50.0, 8.0
    dt_small, t_max = 0.05, 60.0
    n_seeds = 15
    max_entropy = math.log(4)

    print("=== Etape A -- plage naturelle de R(t) sur W_hebb (formes geometriques) ===")
    z = z0.clone()
    r_vals = []
    for step in range(3000):
        c = eigvecs.conj().T @ z
        c = c * torch.exp(-1j * eigvals * dt_small)
        z = eigvecs @ c
        r_vals.append(order_parameter_r(z))
    r_min_obs, r_max_obs = min(r_vals), max(r_vals)
    print(f"R(t) sans collapse, t_max=150 : min={r_min_obs:.4f}  max={r_max_obs:.4f}  "
          f"moyenne={sum(r_vals)/len(r_vals):.4f}")
    print(f"(reference motifs aleatoires, Experience B : min=0.0413 max=0.1176 moyenne=0.0818)\n")

    print("=== Etape B -- references gamma_select fixe (1 et 8) ===")
    for gsel_fixed in [1.0, 8.0]:
        n_events_list, r_mean_list, diversity_list = [], [], []
        for seed in range(n_seeds):
            events, r_trace = relax_cyclical_shapes(
                z0, xis, w_hebb, eigvals, eigvecs, k0, gamma_time,
                lambda t, g=gsel_fixed: g, dt_small, t_max, seed=seed + round(gsel_fixed * 100))
            n_events_list.append(len(events))
            r_mean_list.append(sum(r for _, r in r_trace) / len(r_trace))
            if events:
                counts = [0, 0, 0, 0]
                for _, idx, _, _ in events:
                    counts[idx] += 1
                probs_visit = [c / len(events) for c in counts if c > 0]
                entropy = -sum(p * math.log(p) for p in probs_visit)
                diversity_list.append(entropy)
        n_events_mean = sum(n_events_list) / len(n_events_list)
        r_mean = sum(r_mean_list) / len(r_mean_list)
        div_mean = sum(diversity_list) / len(diversity_list) if diversity_list else float("nan")
        print(f"  gamma_select={gsel_fixed:.1f}  <n_evenements>={n_events_mean:6.2f}  "
              f"<R(t)>_temps={r_mean:.4f}  <entropie>={div_mean:.4f} (max={max_entropy:.4f})")
        if gsel_fixed == 1.0:
            periode_naturelle = t_max / n_events_mean
    print(f"\nPeriode naturelle de transit (a gamma_select=1) : {periode_naturelle:.4f}\n")

    print("=== Etape C -- Palier 1 (oscillation bornee) sur formes geometriques ===")
    omega_naturelle = 2 * math.pi / periode_naturelle
    omega_fracs = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0]
    results = []
    for frac in omega_fracs:
        omega = omega_naturelle * frac
        n_events_list, r_mean_list, diversity_list = [], [], []
        for seed in range(n_seeds):
            fn = lambda t, om=omega: gamma_select_periodic_bounded(t, 1.0, 8.0, om)
            events, r_trace = relax_cyclical_shapes(
                z0, xis, w_hebb, eigvals, eigvecs, k0, gamma_time, fn,
                dt_small, t_max, seed=seed + round(frac * 1000))
            n_events_list.append(len(events))
            r_mean_list.append(sum(r for _, r in r_trace) / len(r_trace))
            if events:
                counts = [0, 0, 0, 0]
                for _, idx, _, _ in events:
                    counts[idx] += 1
                probs_visit = [c / len(events) for c in counts if c > 0]
                entropy = -sum(p * math.log(p) for p in probs_visit)
                diversity_list.append(entropy)
        n_events_mean = sum(n_events_list) / len(n_events_list)
        r_mean = sum(r_mean_list) / len(r_mean_list)
        div_mean = sum(diversity_list) / len(diversity_list) if diversity_list else float("nan")
        results.append({"frac": frac, "n_events": n_events_mean, "r_mean": r_mean,
                         "entropy": div_mean})
        print(f"  omega/omega_nat={frac:5.2f}  <n_evt>={n_events_mean:6.2f}  "
              f"<R>={r_mean:.4f}  <entropie>={div_mean:.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), facecolor=SURFACE)
    xs = [r["frac"] for r in results]
    for ax, key, title in zip(axes, ["entropy", "r_mean"],
                               ["entropie des formes visitées", "<R(t)> moyen"]):
        ax.set_facecolor(SURFACE)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=TEXT_SECONDARY)
        ys = [r[key] for r in results]
        ax.plot(xs, ys, color=BLUE, marker="o", linewidth=2)
        ax.set_xlabel("ω / ω_naturelle", color=TEXT_PRIMARY)
        ax.set_title(title, fontsize=10, color=TEXT_PRIMARY)
    fig.suptitle("Palier 1 sur formes géométriques (anneau/cadre/losange/triangle)",
                 fontsize=12, color=TEXT_PRIMARY)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    out = "docs/results/fig_shapes_palier1_2026-10-13.png"
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print(f"\nSauvegarde : {out}")
