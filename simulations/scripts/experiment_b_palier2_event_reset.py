"""Palier 2 -- modulation événementielle de γ_select (reset post-collapse
puis remontée progressive), 2026-10-13, proposition de Gémini en réponse
à la fixation totale (entropie=0,0000) trouvée hier en régime cyclique à
γ_select fixe élevé.

Hypothèse : γ(τ)=γ_min+(γ_max-γ_min)·min(τ/τ_ramp,1), τ=temps écoulé
depuis le dernier collapse -- juste après un collapse, γ_select retombe
à γ_min≈1 (interdit la persévération immédiate sur le noeud d'arrivée,
laisse l'onde se disperser librement), puis remonte progressivement
vers γ_max (force une décision nette une fois la nouvelle ambiguïté
développée). Teste si ça restaure l'exploration (entropie>0) tout en
gardant des décisions individuelles nettes (contrairement à γ_select=1
fixe, qui est net nulle part).

PORTÉE : réutilise `relax_cyclical`-like boucle déjà construite hier
  (`experiment_b_cyclical_kana_gamma_select.py`) -- seule différence,
  γ_select devient une fonction de τ au lieu d'une constante.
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
PURPLE = "#8456b8"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
SURFACE = "#fcfcfb"


def gamma_select_event_driven(tau, gamma_min, gamma_max, tau_ramp):
    return gamma_min + (gamma_max - gamma_min) * min(tau / tau_ramp, 1.0)


def relax_cyclical_palier2(z0, patterns, eigvals, eigvecs, k0, gamma_time, gamma_min,
                            gamma_max, tau_ramp, dt_small, t_max, seed, refractory_steps=10):
    gen = torch.Generator().manual_seed(seed)
    n = z0.shape[0]
    z = z0.clone()
    events = []
    r_trace = []
    steps_since_collapse = refractory_steps
    tau = refractory_steps * dt_small
    t_elapsed = 0.0
    n_steps = int(t_max / dt_small)
    for step in range(n_steps):
        c = eigvecs.conj().T @ z
        c = c * torch.exp(-1j * eigvals * dt_small)
        z = eigvecs @ c
        t_elapsed += dt_small
        steps_since_collapse += 1
        tau += dt_small
        r_trace.append((t_elapsed, order_parameter_r(z)))

        overlaps_sq = (patterns.conj() @ z).abs() ** 2 / (n ** 2)
        p_max = overlaps_sq.max().item()
        if steps_since_collapse > refractory_steps:
            rate = k0 * (p_max ** gamma_time)
            p_jump = 1.0 - math.exp(-rate * dt_small) if rate > 0 else 0.0
            if p_jump > 0 and torch.rand((), generator=gen).item() < p_jump:
                gsel = gamma_select_event_driven(tau, gamma_min, gamma_max, tau_ramp)
                sharp = overlaps_sq.clamp(min=1e-12) ** gsel
                probs = sharp / sharp.sum()
                drawn_idx = torch.multinomial(probs, 1, generator=gen).item()
                events.append((t_elapsed, drawn_idx, p_max, gsel))
                z = patterns[drawn_idx].clone()
                z = z / z.norm() * math.sqrt(n)
                steps_since_collapse = 0
                tau = 0.0
    return events, r_trace


if __name__ == "__main__":
    n_nodes = N_NODES
    patterns, eigvals, eigvecs, z0 = setup_system(n_nodes, 3, seed=0)
    dt_small, t_max = 0.05, 60.0
    n_seeds = 15
    gamma_time = 8.0
    gamma_min, gamma_max = 1.0, 8.0

    print("=== Palier 2 -- gamma_select evenementiel (reset post-collapse) ===")
    print(f"gamma_min={gamma_min}, gamma_max={gamma_max}, gamma_time={gamma_time}, "
          f"{n_seeds} graines\n")

    k0_values = [20.0, 50.0, 100.0]
    tau_ramp_values = [0.3, 0.6, 1.0, 2.0, 4.0]

    results = {}
    for k0 in k0_values:
        print(f"--- k0={k0} ---")
        for tau_ramp in tau_ramp_values:
            n_events_list, r_mean_list, diversity_list, gsel_mean_list = [], [], [], []
            for seed in range(n_seeds):
                events, r_trace = relax_cyclical_palier2(
                    z0, patterns, eigvals, eigvecs, k0, gamma_time, gamma_min, gamma_max,
                    tau_ramp, dt_small, t_max,
                    seed=seed + round(k0) * 10000 + round(tau_ramp * 100))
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
            results[(k0, tau_ramp)] = (n_events_mean, r_mean, div_mean, gsel_mean)
            print(f"  tau_ramp={tau_ramp:4.1f}  <n_evenements>={n_events_mean:6.2f}  "
                  f"<R(t)>_temps={r_mean:.4f}  <entropie>={div_mean:.4f} "
                  f"(max={math.log(3):.4f})  <gamma_select au collapse>={gsel_mean:.2f}")
        print()

    print("=== Reference d'hier (gamma_select FIXE, k0=50, gamma_time=8) ===")
    print("  gamma_select=1  (fixe) : entropie=0.7087  <R(t)>=0.0741")
    print("  gamma_select=8  (fixe) : entropie=0.0000  <R(t)>=0.0489")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), facecolor=SURFACE)
    titles = ["<n_evenements> sur la fenetre", "<R(t)> moyen dans le temps",
              "entropie des motifs visites"]
    for ax, title, idx_result in zip(axes, titles, range(3)):
        ax.set_facecolor(SURFACE)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=TEXT_SECONDARY)
        for k0, color in zip(k0_values, [BLUE, ORANGE, AQUA]):
            ys = [results[(k0, tr)][idx_result] for tr in tau_ramp_values]
            ax.plot(tau_ramp_values, ys, color=color, marker="o", linewidth=2, label=f"k0={k0:.0f}")
        if idx_result == 2:
            ax.axhline(0.7087, color=TEXT_SECONDARY, linestyle="--", linewidth=1,
                       label="réf. γ_select=1 fixe")
            ax.axhline(0.0, color=PURPLE, linestyle=":", linewidth=1, label="réf. γ_select=8 fixe")
        ax.set_xlabel("τ_ramp (unités de temps)", color=TEXT_PRIMARY)
        ax.set_title(title, fontsize=10, color=TEXT_PRIMARY)
        ax.legend(frameon=False, fontsize=7)
    fig.suptitle(f"Palier 2 -- γ_select événementiel (γ_min={gamma_min}, γ_max={gamma_max}) "
                 f"vs τ_ramp", fontsize=12, color=TEXT_PRIMARY)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    out = "docs/results/fig_experience_b_palier2_2026-10-13.png"
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print(f"\nSauvegarde : {out}")
