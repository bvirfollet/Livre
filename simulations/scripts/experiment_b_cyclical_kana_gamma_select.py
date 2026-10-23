"""K_ana « intermédiaire » comme régime CYCLIQUE (collapses complets
répétés, pas continus) -- γ_select influence-t-il la dynamique de ce
cycle, même s'il n'a aucun effet sur un collapse isolé (déjà prouvé) ?
(2026-10-12, hypothèse de Bertrand, suite au test nocturne γ_select/R(t)).

Mécanisme proposé : γ_select ne change rien au R(t) PRÉ-collapse (prouvé
-- indépendant de quel motif est tiré). Mais il détermine SUR QUEL motif
pur on redémarre après chaque collapse -- et ce choix peut changer la
dynamique du segment SUIVANT (un motif a sa propre vitesse de dispersion
sous le même W, selon sa position relative aux deux autres). Sur de
nombreux cycles, γ_select pourrait donc influencer des statistiques
agrégées (taux de collapse, R(t) moyen dans le temps, diversité des
motifs visités) sans jamais violer l'indépendance déjà prouvée au niveau
d'un seul collapse.

Protocole : contrairement à l'Expérience B standard (un seul collapse,
fin), ici on NE RÉINJECTE PAS le mélange d'origine après un collapse --
on laisse le système repartir du motif pur tiré, sous le MÊME W (qui
contient toujours les 3 motifs en mémoire hebbienne) -- la dispersion
reprend naturellement (le motif pur n'est pas un état propre exact de W,
les deux autres motifs y ont un recouvrement résiduu non nul), rejoint
le régime cyclique déjà repéré dans ce projet (2026-09-20, « respiration »
cristallisation/relâchement).

PORTÉE : réutilise `generate_random_phasor_patterns`/
  `build_n_pattern_weights`/`order_parameter_r` (déjà validés) --
  boucle de collapse répétée (déjà construite pour la chaîne hebbienne
  d'hier, simplifiée ici -- pas de gating, un seul générateur W fixe
  tout du long).
"""
import math
import sys

import matplotlib.pyplot as plt
import torch

sys.path.insert(0, ".")
from scripts.experiment_hopfield_hermitian_capacity import (
    generate_random_phasor_patterns, build_n_pattern_weights, N_NODES)
from scripts.experiment_b_gamma_select_vs_coherence import order_parameter_r, setup_system

BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
SURFACE = "#fcfcfb"


def relax_cyclical(z0, patterns, eigvals, eigvecs, k0, gamma_time, gamma_select,
                    dt_small, t_max, seed, refractory_steps=10):
    """Boucle de collapse REPETEE sur un seul generateur fixe W -- apres
    chaque collapse, redemarre du motif pur tire (pas de reinjection du
    melange d'origine), periode refractaire courte (deja etablie comme
    necessaire, 2026-10-11) pour eviter la cascade immediate."""
    gen = torch.Generator().manual_seed(seed)
    n = z0.shape[0]
    z = z0.clone()
    events = []  # (t, idx, p_max)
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

        overlaps_sq = (patterns.conj() @ z).abs() ** 2 / (n ** 2)
        p_max = overlaps_sq.max().item()
        if steps_since_collapse > refractory_steps:
            rate = k0 * (p_max ** gamma_time)
            p_jump = 1.0 - math.exp(-rate * dt_small) if rate > 0 else 0.0
            if p_jump > 0 and torch.rand((), generator=gen).item() < p_jump:
                sharp = overlaps_sq.clamp(min=1e-12) ** gamma_select
                probs = sharp / sharp.sum()
                drawn_idx = torch.multinomial(probs, 1, generator=gen).item()
                events.append((t_elapsed, drawn_idx, p_max))
                z = patterns[drawn_idx].clone()
                z = z / z.norm() * math.sqrt(n)
                steps_since_collapse = 0
    return events, r_trace


if __name__ == "__main__":
    n_nodes = N_NODES
    patterns, eigvals, eigvecs, z0 = setup_system(n_nodes, 3, seed=0)
    dt_small, t_max = 0.05, 60.0
    n_seeds = 15
    gamma_time = 8.0

    print("=== K_ana cyclique -- gamma_select en regime repete ===")
    print(f"t_max={t_max}, gamma_time={gamma_time}, {n_seeds} graines\n")

    k0_values = [20.0, 50.0, 100.0]
    gamma_select_values = [1.0, 2.0, 4.0, 8.0, 16.0]

    results = {}
    for k0 in k0_values:
        print(f"--- k0={k0} ---")
        for gsel in gamma_select_values:
            n_events_list, r_mean_list, diversity_list = [], [], []
            for seed in range(n_seeds):
                events, r_trace = relax_cyclical(
                    z0, patterns, eigvals, eigvecs, k0, gamma_time, gsel,
                    dt_small, t_max, seed=seed + round(k0) * 10000 + round(gsel * 100))
                n_events_list.append(len(events))
                r_mean_list.append(sum(r for _, r in r_trace) / len(r_trace))
                if events:
                    counts = [0, 0, 0]
                    for _, idx, _ in events:
                        counts[idx] += 1
                    probs_visit = [c / len(events) for c in counts if c > 0]
                    entropy = -sum(p * math.log(p) for p in probs_visit)
                    diversity_list.append(entropy)
            n_events_mean = sum(n_events_list) / len(n_events_list)
            r_mean = sum(r_mean_list) / len(r_mean_list)
            div_mean = sum(diversity_list) / len(diversity_list) if diversity_list else float("nan")
            results[(k0, gsel)] = (n_events_mean, r_mean, div_mean)
            print(f"  gamma_select={gsel:5.1f}  <n_evenements>={n_events_mean:6.2f}  "
                  f"<R(t)>_temps={r_mean:.4f}  <entropie motifs visites>={div_mean:.4f} "
                  f"(max possible={math.log(3):.4f})")
        print()

    # figures
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), facecolor=SURFACE)
    titles = ["<n_evenements> sur la fenetre", "<R(t)> moyen dans le temps",
              "entropie des motifs visites"]
    for ax, title, idx_result in zip(axes, titles, range(3)):
        ax.set_facecolor(SURFACE)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=TEXT_SECONDARY)
        for k0, color in zip(k0_values, [BLUE, ORANGE, AQUA]):
            ys = [results[(k0, gsel)][idx_result] for gsel in gamma_select_values]
            ax.plot(gamma_select_values, ys, color=color, marker="o", linewidth=2,
                     label=f"k0={k0:.0f}")
        ax.set_xlabel("γ_select", color=TEXT_PRIMARY)
        ax.set_title(title, fontsize=10, color=TEXT_PRIMARY)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle(f"Régime cyclique -- effet de γ_select à k0/γ_time fixés "
                 f"(γ_time={gamma_time}, {n_seeds} graines, t_max={t_max})",
                 fontsize=12, color=TEXT_PRIMARY)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    out = "docs/results/fig_experience_b_cyclique_gamma_select_2026-10-12.png"
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print(f"\nSauvegarde : {out}")
