"""Cartographie rotation cohérente / flux dissipatif -- balayage de
λ=μe^{iθ} sur l'équation dz/dt=-z+W_hebb·z+λ·W_seq·z COUPLÉE à K_ana
(avec période réfractaire), 2026-10-11, proposition de Gémini.

Différence avec le balayage précédent (`experiment_measure_b_lambda_scan.py`,
qui testait la dynamique de Schrödinger pure `z(t)=e^{-iM(λ)t}z0`, SANS
collapse) : ici on reste sur l'intégrateur à fuite + K_ana déjà validé
(`experiment_measure_b_hebbian_sequence_kana.py`), celui qui a
effectivement produit la traversée A->B->C->D propre -- le balayage de
λ porte directement sur CE mécanisme, pas sur la dynamique libre.

Garde-fou retenu suite au scan précédent : λ=i n'est PAS un point calme
pour W_seq tel que construit ici (W_seq n'est pas antisymétrique au
sens strict) -- croissance de norme explosive mesurée près de l'axe
imaginaire pur en dynamique de Schrödinger libre. Renormalisation de
sécurité (toutes les 10 pas, largement sous l'échelle de temps des
transitoires ~1-3 unités) ajoutée pour éviter tout débordement
numérique sans tuer la dynamique (contrairement à une renormalisation à
CHAQUE pas, déjà identifiée comme un sur-amortissement de type Zénon).

PORTÉE : réutilise `build_w_hebb_sym`/`build_w_seq`/`normalized_overlap`
  (déjà construits et validés) -- aucune nouvelle primitive physique,
  un balayage de paramètre sur le mécanisme déjà validé.
"""
import cmath
import math
import sys

import matplotlib.pyplot as plt
import torch

sys.path.insert(0, ".")
from scripts.experiment_measure_b_circle_square import (
    build_circle_outline_shape, build_square_outline_shape,
    build_diamond_outline_shape, build_triangle_outline_shape)
from scripts.experiment_measure_b_hebbian_sequence import build_w_seq, normalized_overlap
from scripts.experiment_measure_b_hebbian_sequence_kana import build_w_hebb_sym

BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
PURPLE = "#8456b8"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
SURFACE = "#fcfcfb"

GRID_SIDE = 20


def relax_with_kana_complex(z0, w_hebb, w_seq, lam, k0, gamma, dt_small, n_steps, xis, seed,
                             refractory_steps, safety_renorm_every=10, safety_norm_cap=1e4):
    """Meme mecanisme que `relax_with_kana` (intervention unitaire sur
    mu reel), generalise a lambda COMPLEXE -- + renormalisation de
    securite periodique pour eviter le debordement numerique sur les
    phases proches de l'axe imaginaire (croissance exponentielle rapide
    deja mesuree dans le scan Schrodinger precedent)."""
    gen = torch.Generator().manual_seed(seed)
    z = z0.clone()
    collapse_events = []  # (t, idx_shape, p_max_au_collapse)
    steps_since_collapse = refractory_steps
    for step in range(n_steps):
        z = z + dt_small * (-z + (w_hebb @ z) + lam * (w_seq @ z))
        steps_since_collapse += 1

        if (step + 1) % safety_renorm_every == 0 and z.norm().item() > safety_norm_cap:
            z = z / z.norm()

        overlaps_sq = torch.stack([
            (xi.conj() @ (z / z.norm())).abs() ** 2 for xi in xis])
        p_max = overlaps_sq.max().item()
        if steps_since_collapse > refractory_steps:
            rate = k0 * (p_max ** gamma)
            p_jump = 1.0 - math.exp(-rate * dt_small) if rate > 0 else 0.0
            if p_jump > 0 and torch.rand((), generator=gen).item() < p_jump:
                probs = overlaps_sq / overlaps_sq.sum().clamp(min=1e-12)
                drawn_idx = torch.multinomial(probs, 1, generator=gen).item()
                collapse_events.append((step * dt_small, drawn_idx, p_max))
                z = xis[drawn_idx].clone()
                steps_since_collapse = 0
    return collapse_events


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
    w_seq = build_w_seq(xis)

    mu = 2.0
    k0, gamma, refractory_steps = 50, 8, 50
    dt_small, n_steps = 0.02, 3000

    theta_fracs = [0, 1, 2, 3, 4, 5, 6, 7, 8]  # * pi/16 -> 0 a pi/2, pas pi/16
    seeds = list(range(10))  # multi-graines, demande de Bertrand -- test peu couteux
    results = []
    print(f"mu={mu}, k0={k0}, gamma={gamma}, periode refractaire={refractory_steps} pas, "
          f"{len(seeds)} graines par theta\n")
    print(f"{'theta':>8} {'regime':>12} {'taux ordre ABCD':>17} "
          f"{'<p_max> (moy/ec-type)':>24} {'n_evt (moy/ec-type)':>22}")
    for k in theta_fracs:
        theta = k * math.pi / 16
        lam = mu * cmath.exp(1j * theta)
        label = ("dissipatif pur" if k == 0 else
                 "unitaire pur" if k == 8 else
                 f"mixte ({k}/8)")

        order_oks, p_max_means, n_events_list = [], [], []
        for seed in seeds:
            events = relax_with_kana_complex(shapes[0], w_hebb, w_seq, lam, k0, gamma,
                                              dt_small, n_steps, xis, seed=seed,
                                              refractory_steps=refractory_steps)
            seq = "".join(names[i] for _, i, _ in events[:4])
            order_oks.append(1.0 if seq == "ABCD" else 0.0)
            p_max_means.append((sum(p for _, _, p in events) / len(events))
                                if events else float("nan"))
            n_events_list.append(len(events))

        order_rate = sum(order_oks) / len(order_oks)
        p_max_mean = sum(p_max_means) / len(p_max_means)
        p_max_std = (sum((p - p_max_mean) ** 2 for p in p_max_means) / len(p_max_means)) ** 0.5
        n_events_mean = sum(n_events_list) / len(n_events_list)
        n_events_std = (sum((n - n_events_mean) ** 2 for n in n_events_list) / len(n_events_list)) ** 0.5

        print(f"{math.degrees(theta):>7.1f}° {label:>12} {order_rate:>16.2f} "
              f"{p_max_mean:>14.4f} +/- {p_max_std:<6.4f} "
              f"{n_events_mean:>12.1f} +/- {n_events_std:<6.1f}")
        results.append({"theta_deg": math.degrees(theta), "lam": lam,
                         "order_rate": order_rate, "p_max_mean": p_max_mean,
                         "p_max_std": p_max_std, "n_events_mean": n_events_mean,
                         "n_events_std": n_events_std})

    # figure -- ordre respecte / purete / nombre d'evenements vs theta
    thetas = [r["theta_deg"] for r in results]
    orders = [r["order_rate"] for r in results]
    purities = [r["p_max_mean"] for r in results]
    purities_std = [r["p_max_std"] for r in results]
    n_events = [r["n_events_mean"] for r in results]
    n_events_std = [r["n_events_std"] for r in results]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), facecolor=SURFACE)

    ax = axes[0]
    ax.set_facecolor(SURFACE)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=TEXT_SECONDARY)
    ax.plot(thetas, orders, color=BLUE, marker="o", linewidth=2)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("arg(λ) (deg)", color=TEXT_PRIMARY)
    ax.set_ylabel(f"taux sur {len(seeds)} graines", color=TEXT_PRIMARY)
    ax.set_title("Taux de traversée ABCD propre\n(4 premiers événements)", fontsize=10, color=TEXT_PRIMARY)

    ax2 = axes[1]
    ax2.set_facecolor(SURFACE)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.tick_params(colors=TEXT_SECONDARY)
    ax2.errorbar(thetas, purities, yerr=purities_std, color=ORANGE, marker="o",
                 linewidth=2, capsize=3)
    ax2.set_ylim(0, 1.05)
    ax2.set_xlabel("arg(λ) (deg)", color=TEXT_PRIMARY)
    ax2.set_title(f"Pureté moyenne au collapse\n(<p_max>, moy±ét.-type sur {len(seeds)} graines)",
                  fontsize=10, color=TEXT_PRIMARY)

    ax3 = axes[2]
    ax3.set_facecolor(SURFACE)
    ax3.spines[["top", "right"]].set_visible(False)
    ax3.tick_params(colors=TEXT_SECONDARY)
    ax3.errorbar(thetas, n_events, yerr=n_events_std, color=AQUA, marker="o",
                 linewidth=2, capsize=3)
    ax3.set_xlabel("arg(λ) (deg)", color=TEXT_PRIMARY)
    ax3.set_title(f"Nombre d'événements de collapse\nsur t∈[0,60] (moy±ét.-type, {len(seeds)} graines)",
                  fontsize=10, color=TEXT_PRIMARY)

    fig.suptitle(f"Cartographie rotation cohérente (θ=90°) / flux dissipatif (θ=0°) "
                 f"-- μ={mu}, λ=μe^{{iθ}}, {len(seeds)} graines/point", fontsize=12, color=TEXT_PRIMARY)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    out = "docs/results/fig_measure_b_lambda_kana_scan_2026-10-11.png"
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print(f"\nSauvegarde : {out}")
