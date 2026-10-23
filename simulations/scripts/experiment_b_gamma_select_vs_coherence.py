"""Test nocturne -- γ_select détruit-il le régime de flow (R(t)) sur
l'Expérience B (diagramme de mélange à 3 motifs) ? (2026-10-11/12,
proposition de Gémini, falsifiable : si R(t) s'effondre prématurément
aux γ_select élevés avant d'atteindre son plateau naturel, l'hypothèse
« inhibition latérale détruit le flow » est confirmée ; si R(t) reste
stable quel que soit γ_select, elle est infirmée.)

Vérification de la prémisse AVANT de lancer le balayage complet (cf.
discipline de ce projet -- vérifier avant d'affirmer) : γ_select, tel
que découvert et défini aujourd'hui (2026-10-11, séquençage hebbien),
n'intervient QUE dans le tirage de Born APRÈS le déclenchement du
collapse (`probs ∝ overlaps^γ_select`) -- il n'a AUCUN rôle dans la
dynamique continue qui précède (celle-ci dépend uniquement de
l'hamiltonien W et du temps écoulé). Donc, par construction, γ_select
ne devrait PAS pouvoir affecter R(t) PENDANT la phase de superposition
-- seul γ_time (le déclencheur, `λ_saut=k0·p_max^γ_time`) contrôle QUAND
la trajectoire R(t) est tronquée. Les deux tests ci-dessous vérifient
cette prédiction plutôt que de la supposer :

  Test A -- balayage de γ_select (γ_time, k0 fixes) : prédiction
    qu'il n'y a AUCUN effet sur R(t) avant collapse.
  Test B -- balayage de γ_time (γ_select fixe) : le candidat réel pour
    un effondrement prématuré de R(t), puisque c'est lui qui contrôle
    le moment de troncature de la trajectoire.

PORTÉE : réutilise `generate_random_phasor_patterns`/
  `build_n_pattern_weights` (déjà validés, Expérience B) -- ajoute
  uniquement le calcul de `R(t)` (paramètre d'ordre de Kuramoto, déjà
  validé ailleurs, 2026-09-22) et un exposant `γ_select` séparé sur le
  tirage de Born (nouveau, mais déjà testé aujourd'hui sur le
  séquençage hebbien).
"""
import math
import sys

import matplotlib.pyplot as plt
import torch

sys.path.insert(0, ".")
from scripts.experiment_hopfield_hermitian_capacity import (
    generate_random_phasor_patterns, build_n_pattern_weights, N_NODES)

BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
PURPLE = "#8456b8"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
SURFACE = "#fcfcfb"


def order_parameter_r(z):
    """R(psi)=|Sum psi_j|/Sum|psi_j| -- parametre d'ordre de Kuramoto,
    deja valide le 2026-09-22 (signal endogene, holistique, calculable
    SANS collapse). Invariant de jauge globale, cout O(N)."""
    num = z.sum().abs().item()
    den = z.abs().sum().item()
    return num / den if den > 0 else 0.0


def relax_mixture_with_gammas(z0, patterns, eigvals, eigvecs, k0, gamma_time, gamma_select,
                               dt_small, t_max, seed):
    """Variante instrumentee de `run_dissipative_selection_precomputed`
    (Expérience B) -- enregistre R(t) a CHAQUE petit pas (pas seulement
    au collapse), et separe gamma_time (declenchement) de gamma_select
    (nettete du tirage une fois declenche, nouveau parametre 2026-10-11)."""
    gen = torch.Generator().manual_seed(seed)
    n = z0.shape[0]
    z = z0.clone()
    r_trace = [(0.0, order_parameter_r(z))]
    t_elapsed = 0.0
    while t_elapsed < t_max:
        c = eigvecs.conj().T @ z
        c = c * torch.exp(-1j * eigvals * dt_small)
        z = eigvecs @ c
        t_elapsed += dt_small
        r_trace.append((t_elapsed, order_parameter_r(z)))

        overlaps_sq = (patterns.conj() @ z).abs() ** 2 / (n ** 2)
        p_max = overlaps_sq.max().item()
        rate = k0 * (p_max ** gamma_time)
        p_jump = 1.0 - math.exp(-rate * dt_small) if rate > 0 else 0.0
        if p_jump > 0 and torch.rand((), generator=gen).item() < p_jump:
            sharp = overlaps_sq.clamp(min=1e-12) ** gamma_select
            probs = sharp / sharp.sum()
            drawn_idx = torch.multinomial(probs, 1, generator=gen).item()
            return drawn_idx, t_elapsed, r_trace
    return None, None, r_trace


def setup_system(n_nodes=N_NODES, n_components=3, seed=0):
    gen_base = torch.Generator().manual_seed(seed)
    patterns = generate_random_phasor_patterns(n_nodes, n_components, gen_base)
    w = build_n_pattern_weights(list(patterns), zero_diagonal=True) / n_nodes
    eigvals, eigvecs = torch.linalg.eigh(w)
    z0 = (patterns[0] + patterns[1] + patterns[2])  # centroid, a=b=c=1/3, ambiguite maximale
    z0 = z0 / z0.norm() * math.sqrt(n_nodes)
    return patterns, eigvals, eigvecs, z0


def run_sweep(param_name, param_values, base_k0, base_gamma_time, base_gamma_select,
              patterns, eigvals, eigvecs, z0, n_seeds, dt_small, t_max):
    results = []
    for val in param_values:
        k0 = val if param_name == "k0" else base_k0
        gamma_time = val if param_name == "gamma_time" else base_gamma_time
        gamma_select = val if param_name == "gamma_select" else base_gamma_select

        r_at_collapse, t_collapse_list, n_timeout = [], [], 0
        all_traces = []
        for seed in range(n_seeds):
            idx, t_collapse, r_trace = relax_mixture_with_gammas(
                z0, patterns, eigvals, eigvecs, k0, gamma_time, gamma_select,
                dt_small, t_max, seed=1000 * round(val * 100) + seed)
            if t_collapse is None:
                n_timeout += 1
            else:
                r_at_collapse.append(r_trace[-1][1])
                t_collapse_list.append(t_collapse)
            if seed < 5:
                all_traces.append(r_trace)

        r_mean = sum(r_at_collapse) / len(r_at_collapse) if r_at_collapse else float("nan")
        t_mean = sum(t_collapse_list) / len(t_collapse_list) if t_collapse_list else float("nan")
        results.append({
            "param_value": val, "r_at_collapse_mean": r_mean, "t_collapse_mean": t_mean,
            "n_timeout": n_timeout, "n_seeds": n_seeds, "example_traces": all_traces,
        })
        print(f"  {param_name}={val:6.2f}  <R au collapse>={r_mean:.4f}  "
              f"<t collapse>={t_mean:.3f}  timeouts={n_timeout}/{n_seeds}")
    return results


if __name__ == "__main__":
    n_nodes = N_NODES
    k0_base, gamma_time_base, gamma_select_base = 500.0, 8.0, 1.0
    dt_small, t_max = 0.05, 20.0
    n_seeds = 20

    patterns, eigvals, eigvecs, z0 = setup_system(n_nodes, 3, seed=0)

    print("=== Reference -- R(t) de l'etat initial (melange a=b=c=1/3) ===")
    print(f"R(z0) = {order_parameter_r(z0):.4f}\n")

    print("=== Test A -- balayage de gamma_select (gamma_time=8, k0=500 fixes) ===")
    print("Prediction (verifiee avant le run, pas supposee) : AUCUN effet sur R(t), "
          "gamma_select n'agit qu'APRES le declenchement.\n")
    gamma_select_values = [1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 16.0, 30.0]
    results_select = run_sweep("gamma_select", gamma_select_values, k0_base, gamma_time_base,
                                gamma_select_base, patterns, eigvals, eigvecs, z0, n_seeds,
                                dt_small, t_max)

    print("\n=== Test B -- balayage de gamma_time (gamma_select=1, k0=500 fixes) ===")
    print("Candidat reel pour un effondrement premature de R(t), puisque gamma_time "
          "controle QUAND le collapse tronque la trajectoire.\n")
    gamma_time_values = [1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 16.0, 30.0]
    results_time = run_sweep("gamma_time", gamma_time_values, k0_base, gamma_time_base,
                              gamma_select_base, patterns, eigvals, eigvecs, z0, n_seeds,
                              dt_small, t_max)

    print("\n=== Test C -- balayage de k0 (gamma_time=8, gamma_select=1 fixes) ===")
    print("Complement naturel -- k0 controle l'urgence absolue, autre voie de "
          "troncature precoce de R(t).\n")
    k0_values = [10.0, 50.0, 100.0, 250.0, 500.0, 1000.0, 2500.0]
    results_k0 = run_sweep("k0", k0_values, k0_base, gamma_time_base, gamma_select_base,
                            patterns, eigvals, eigvecs, z0, n_seeds, dt_small, t_max)

    # figures
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), facecolor=SURFACE)
    for ax, results, label, color in [
        (axes[0], results_select, "γ_select (γ_time=8 fixe)", BLUE),
        (axes[1], results_time, "γ_time (γ_select=1 fixe)", ORANGE),
        (axes[2], results_k0, "k0 (γ_time=8, γ_select=1 fixes)", AQUA),
    ]:
        ax.set_facecolor(SURFACE)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=TEXT_SECONDARY)
        xs = [r["param_value"] for r in results]
        ys = [r["r_at_collapse_mean"] for r in results]
        ax.plot(xs, ys, color=color, marker="o", linewidth=2)
        ax.set_xlabel(label, color=TEXT_PRIMARY)
        ax.set_ylabel("<R(t)> au collapse", color=TEXT_PRIMARY)
        ax.set_ylim(0, 1.05)
        if "k0" in label:
            ax.set_xscale("log")
    fig.suptitle("R(t) au moment du collapse vs γ_select / γ_time / k0 "
                 "(Expérience B, mélange a=b=c=1/3, 20 graines/point)",
                 fontsize=12, color=TEXT_PRIMARY)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    out = "docs/results/fig_experience_b_gamma_select_vs_R_2026-10-12.png"
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print(f"\nSauvegarde : {out}")

    # exemples de trajectoires R(t) completes (5 graines) pour les extremes de chaque balayage
    fig2, axes2 = plt.subplots(1, 3, figsize=(16, 4.8), facecolor=SURFACE)
    for ax, results, label in [
        (axes2[0], results_select, "γ_select"),
        (axes2[1], results_time, "γ_time"),
        (axes2[2], results_k0, "k0"),
    ]:
        ax.set_facecolor(SURFACE)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=TEXT_SECONDARY)
        low, high = results[0], results[-1]
        for trace in low["example_traces"][:3]:
            ts = [t for t, r in trace]
            rs = [r for t, r in trace]
            ax.plot(ts, rs, color=BLUE, alpha=0.5, linewidth=1)
        for trace in high["example_traces"][:3]:
            ts = [t for t, r in trace]
            rs = [r for t, r in trace]
            ax.plot(ts, rs, color=ORANGE, alpha=0.5, linewidth=1)
        ax.set_xlabel(f"t (bleu={label}={low['param_value']}, orange={label}={high['param_value']})",
                      color=TEXT_PRIMARY, fontsize=9)
        ax.set_ylabel("R(t)", color=TEXT_PRIMARY)
        ax.set_ylim(0, 1.05)
    fig2.suptitle("Trajectoires R(t) individuelles -- extrêmes de chaque balayage (3 graines)",
                  fontsize=12, color=TEXT_PRIMARY)
    fig2.tight_layout(rect=[0, 0, 1, 0.88])
    out2 = "docs/results/fig_experience_b_gamma_select_traces_2026-10-12.png"
    fig2.savefig(out2, dpi=150, facecolor=SURFACE)
    print(f"Sauvegarde : {out2}")

    print("\n=== Verdict ===")
    r_select_range = max(r["r_at_collapse_mean"] for r in results_select) - \
                      min(r["r_at_collapse_mean"] for r in results_select)
    r_time_range = max(r["r_at_collapse_mean"] for r in results_time) - \
                    min(r["r_at_collapse_mean"] for r in results_time)
    print(f"Etendue de <R au collapse> sur le balayage gamma_select : {r_select_range:.4f}")
    print(f"Etendue de <R au collapse> sur le balayage gamma_time   : {r_time_range:.4f}")
    print("(une etendue proche de 0 pour gamma_select confirmerait la prediction -- "
          "aucun effet -- et isolerait gamma_time/k0 comme les vrais leviers de "
          "troncature de la coherence)")
