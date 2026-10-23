"""Palier 1 -- modulation périodique externe de γ_select, reformulée pour
chercher une structure de RÉSONANCE/VERROUILLAGE selon ω, pas une
tendance lisse (2026-10-13, précision de Bertrand -- la question
pertinente n'est pas "quelle fréquence produit le bon ressenti"
(invérifiable depuis l'extérieur), mais "est-ce que des fréquences
différentes produisent des régimes internes qualitativement distincts
et distinguables" -- une question structurelle testable, par analogie
avec les battements binauraux où certaines fréquences "accrochent" et
d'autres non).

Formule (Gémini) : γ(t)=γ_base+Δγ·ln(3)/ln(2+A·sin(ωt)), A∈[0,1].

Ce qu'on cherche spécifiquement : le temps entre collapses successifs
(l'horloge interne de la chaîne de décision) se VERROUILLE-t-il sur la
période externe T=2π/ω à certaines fréquences (rapport de nombres
entiers simples, résonance) et reste-t-il incommensurable/dérivant à
d'autres -- signature classique d'un phénomène d'entraînement
(Kuramoto, Arnold tongues), pas juste une corrélation continue.

PORTÉE : réutilise la boucle cyclique déjà construite -- seule
  nouveauté, γ_select devient une fonction périodique du temps absolu
  plutôt que de τ (Palier 2) ou constante.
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
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
SURFACE = "#fcfcfb"


def gamma_select_periodic(t, gamma_min, gamma_max, omega):
    """Oscillation sinusoidale BORNEE proprement entre gamma_min et
    gamma_max (2026-10-13, correctif -- la formule logarithmique
    initiale de Gemini, ln(3)/ln(2+A*sin(wt)), explose numeriquement
    pres du creux du cycle (jusqu'a ~50 pour A=0.9) et ne redescend
    jamais sous ~8 meme au pic, empechant tout retour sous le seuil de
    verrouillage (~2) etabli au Palier 2 -- bug trouve en inspectant un
    premier resultat plat a entropie=0 partout, pas un resultat
    physique authentique)."""
    return gamma_min + (gamma_max - gamma_min) * (1 + math.sin(omega * t)) / 2


def relax_cyclical_palier1(z0, patterns, eigvals, eigvecs, k0, gamma_time, gamma_min_p1,
                            gamma_max_p1, omega, dt_small, t_max, seed, refractory_steps=10):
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

        overlaps_sq = (patterns.conj() @ z).abs() ** 2 / (n ** 2)
        p_max = overlaps_sq.max().item()
        if steps_since_collapse > refractory_steps:
            rate = k0 * (p_max ** gamma_time)
            p_jump = 1.0 - math.exp(-rate * dt_small) if rate > 0 else 0.0
            if p_jump > 0 and torch.rand((), generator=gen).item() < p_jump:
                gsel = gamma_select_periodic(t_elapsed, gamma_min_p1, gamma_max_p1, omega)
                gsel = max(gsel, 0.1)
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
    dt_small, t_max = 0.05, 120.0  # fenetre plus longue -- besoin de plusieurs periodes
    n_seeds = 15
    gamma_time, k0 = 8.0, 50.0
    gamma_min_p1, gamma_max_p1 = 1.0, 8.0  # bornes identiques a Palier 2, pour comparaison directe

    # periode naturelle de transit (mesuree hier/aujourd'hui) ~0.6-0.8 unites de temps
    # -> balayer omega autour de 2*pi/periode_naturelle pour chercher une resonance
    periode_naturelle = 0.7
    omega_naturelle = 2 * math.pi / periode_naturelle
    omega_values = [omega_naturelle * frac for frac in
                     [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0]]

    print("=== Palier 1 -- gamma_select periodique, recherche de verrouillage ===")
    print(f"gamma_min_p1={gamma_min_p1}, gamma_max_p1={gamma_max_p1}, k0={k0}, gamma_time={gamma_time}")
    print(f"periode naturelle de transit (reference) ~ {periode_naturelle}, "
          f"omega_naturelle={omega_naturelle:.3f}\n")

    results = []
    for omega in omega_values:
        n_events_list, r_mean_list, diversity_list = [], [], []
        all_inter_event_times = []
        for seed in range(n_seeds):
            events, r_trace = relax_cyclical_palier1(
                z0, patterns, eigvals, eigvecs, k0, gamma_time, gamma_min_p1, gamma_max_p1,
                omega, dt_small, t_max, seed=seed + round(omega * 1000))
            n_events_list.append(len(events))
            r_mean_list.append(sum(r for _, r in r_trace) / len(r_trace))
            if events:
                counts = [0, 0, 0]
                for _, idx, _, _ in events:
                    counts[idx] += 1
                probs_visit = [c / len(events) for c in counts if c > 0]
                entropy = -sum(p * math.log(p) for p in probs_visit)
                diversity_list.append(entropy)
                times = [t for t, _, _, _ in events]
                inter = [times[i + 1] - times[i] for i in range(len(times) - 1)]
                all_inter_event_times.extend(inter)

        n_events_mean = sum(n_events_list) / len(n_events_list)
        r_mean = sum(r_mean_list) / len(r_mean_list)
        div_mean = sum(diversity_list) / len(diversity_list) if diversity_list else float("nan")
        # variance normalisee de l'intervalle inter-evenement -- faible variance relative
        # = verrouillage net sur une periode regulière ; forte variance = derive/pas de verrouillage
        if all_inter_event_times:
            mean_inter = sum(all_inter_event_times) / len(all_inter_event_times)
            var_inter = sum((x - mean_inter) ** 2 for x in all_inter_event_times) / len(all_inter_event_times)
            cv_inter = (var_inter ** 0.5) / mean_inter if mean_inter > 0 else float("nan")
        else:
            mean_inter, cv_inter = float("nan"), float("nan")

        results.append({"omega": omega, "omega_ratio": omega / omega_naturelle,
                         "n_events": n_events_mean, "r_mean": r_mean, "entropy": div_mean,
                         "mean_inter_event": mean_inter, "cv_inter_event": cv_inter})
        print(f"  omega/omega_nat={omega/omega_naturelle:5.2f}  <n_evt>={n_events_mean:6.1f}  "
              f"<R>={r_mean:.4f}  <entropie>={div_mean:.4f}  "
              f"<intervalle>={mean_inter:.3f}  CV(intervalle)={cv_inter:.3f}")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), facecolor=SURFACE)
    xs = [r["omega_ratio"] for r in results]
    for ax, key, title in zip(axes, ["entropy", "r_mean", "cv_inter_event"],
                               ["entropie des motifs visités", "<R(t)> moyen",
                                "CV(intervalle inter-événement)\n(creux = verrouillage)"]):
        ax.set_facecolor(SURFACE)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=TEXT_SECONDARY)
        ys = [r[key] for r in results]
        ax.plot(xs, ys, color=BLUE, marker="o", linewidth=2)
        ax.set_xlabel("ω / ω_naturelle", color=TEXT_PRIMARY)
        ax.set_title(title, fontsize=10, color=TEXT_PRIMARY)
    fig.suptitle("Palier 1 -- recherche de verrouillage γ_select périodique "
                 "(k0=50, γ_time=8, 15 graines)", fontsize=12, color=TEXT_PRIMARY)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    out = "docs/results/fig_experience_b_palier1_2026-10-13.png"
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print(f"\nSauvegarde : {out}")
