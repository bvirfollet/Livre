"""Balayage du taux de recouvrement -- vérifie la PROGRESSIVITÉ du
mécanisme (gating + sélection aiguisée) entre les deux extrêmes déjà
testés (chevauchement total, 2026-10-11 ; disjonction totale,
2026-10-14), 2026-10-14, demande de Bertrand -- pas seulement deux
points, un continuum.

Protocole : mêmes 4 formes (anneau/cadre/losange/triangle), décalées du
centre par un offset commun `r` variant de 0 (toutes centrées, plein
chevauchement) à `r_max=12` (disjonction totale déjà vérifiée) --
positions aux coins d'un carré de côté `2r` autour du centre, grille
assez grande (`40x40`) pour rester valide sur toute la plage de `r`.
Mesure, à chaque `r` : le recouvrement géométrique brut moyen entre
paires adjacentes de la chaîne, et le taux de succès du mécanisme
(sans gating, puis gaté) sur 20 graines.

PORTÉE : réutilise tous les constructeurs de formes/le mécanisme
  d'évaluation déjà validés -- balayage de paramètre, pas de nouvelle
  primitive physique.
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
from scripts.experiment_measure_b_hebbian_sequence import build_w_seq
from scripts.experiment_learn_chiral_transport import relax_eval

BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
SURFACE = "#fcfcfb"

GRID_SIDE = 40


def build_shapes_at_offset(r):
    gs = GRID_SIDE
    return [
        build_circle_outline_shape(radius=4.0, thickness=1.5, grid_side=gs, offset=(-r, -r)),
        build_square_outline_shape(half_side=4.0, thickness=1.5, grid_side=gs, offset=(r, -r)),
        build_diamond_outline_shape(half_diag=5.0, thickness=1.5, grid_side=gs, offset=(r, r)),
        build_triangle_outline_shape(size=5.0, thickness=1.5, grid_side=gs, offset=(-r, r)),
    ]


def relax_gated(z0, w_hebb, w_stage_terms, lam, k0, gamma_time, gamma_select, dt_small,
                 n_steps, xis, seed, refractory_steps):
    gen = torch.Generator().manual_seed(seed)
    z = z0.clone()
    events = []
    steps_since_collapse = refractory_steps
    current_stage = 0
    for step in range(n_steps):
        w_active = w_stage_terms[min(current_stage, 2)]
        z = z + dt_small * (-z + (w_hebb @ z) + lam * (w_active @ z))
        steps_since_collapse += 1
        if (step + 1) % 10 == 0 and z.norm().item() > 1e4:
            z = z / z.norm()
        overlaps_sq = torch.stack([(xi.conj() @ (z / z.norm())).abs() ** 2 for xi in xis])
        p_max = overlaps_sq.max().item()
        if steps_since_collapse > refractory_steps:
            rate = k0 * (p_max ** gamma_time)
            p_jump = 1.0 - math.exp(-rate * dt_small) if rate > 0 else 0.0
            if p_jump > 0 and torch.rand((), generator=gen).item() < p_jump:
                sharp = overlaps_sq.clamp(min=1e-12) ** gamma_select
                probs = sharp / sharp.sum()
                drawn_idx = torch.multinomial(probs, 1, generator=gen).item()
                events.append((step * dt_small, drawn_idx))
                z = xis[drawn_idx].clone()
                current_stage = drawn_idx
                steps_since_collapse = 0
    return events


if __name__ == "__main__":
    names = ["A", "B", "C", "D"]
    lam = 2.0 + 0.0j
    k0, gamma_time, gamma_select = 50.0, 8.0, 8.0
    dt_small_eval, n_steps_eval = 0.02, 3000
    refractory_steps = 50
    n_seeds = 20

    r_values = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0]
    results = []

    print("=== Balayage du recouvrement -- progressivite du mecanisme ===\n")
    for r in r_values:
        shapes = build_shapes_at_offset(r)
        xis = [z / z.norm() for z in shapes]
        # recouvrement geometrique brut moyen sur les paires ADJACENTES de la chaine (A-B,B-C,C-D)
        adj_overlaps = []
        for i in range(3):
            ov = (shapes[i].conj() @ shapes[i + 1]).abs().item()
            n1, n2 = shapes[i].norm().item(), shapes[i + 1].norm().item()
            adj_overlaps.append(ov / (n1 * n2) if n1 * n2 > 0 else 0.0)
        mean_overlap = sum(adj_overlaps) / len(adj_overlaps)

        w_hebb = build_w_hebb_sym(xis)
        w_seq_manual = build_w_seq(xis)
        w_stage_terms = [torch.outer(xis[k + 1], xis[k].conj()) for k in range(3)]

        oks_ungated = []
        for seed in range(n_seeds):
            events = relax_eval(xis[0], w_hebb, w_seq_manual, lam, k0, gamma_time, gamma_select,
                                 dt_small_eval, n_steps_eval, xis, seed=seed,
                                 refractory_steps=refractory_steps)
            seq = "".join(names[i] for _, i in events[:4])
            oks_ungated.append(seq == "ABCD")
        rate_ungated = sum(oks_ungated) / len(oks_ungated)

        oks_gated = []
        for seed in range(n_seeds):
            events = relax_gated(xis[0], w_hebb, w_stage_terms, lam, k0, gamma_time, gamma_select,
                                  dt_small_eval, n_steps_eval, xis, seed=seed,
                                  refractory_steps=refractory_steps)
            seq = "".join(names[i] for _, i in events[:4])
            oks_gated.append(seq == "ABCD")
        rate_gated = sum(oks_gated) / len(oks_gated)

        results.append({"r": r, "mean_overlap": mean_overlap, "rate_ungated": rate_ungated,
                         "rate_gated": rate_gated})
        print(f"  r={r:5.1f}  recouvrement_moyen_adjacent={mean_overlap:.4f}  "
              f"taux_sans_gating={rate_ungated:.2f}  taux_gate={rate_gated:.2f}")

    fig, ax = plt.subplots(figsize=(8, 5), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=TEXT_SECONDARY)
    rs = [r["r"] for r in results]
    ax.plot(rs, [r["rate_ungated"] for r in results], color=BLUE, marker="o", linewidth=2,
            label="sans gating")
    ax.plot(rs, [r["rate_gated"] for r in results], color=ORANGE, marker="o", linewidth=2,
            label="gaté (mécanisme à 100%)")
    ax2 = ax.twinx()
    ax2.plot(rs, [r["mean_overlap"] for r in results], color=AQUA, marker="s", linewidth=1.5,
             linestyle="--", label="recouvrement géométrique moyen")
    ax2.set_ylabel("recouvrement géométrique (cosinus)", color=AQUA)
    ax.set_xlabel("offset r (0=chevauchement total, 12=disjonction totale)", color=TEXT_PRIMARY)
    ax.set_ylabel("taux de succès", color=TEXT_PRIMARY)
    ax.set_ylim(-0.05, 1.05)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, frameon=False, fontsize=8, loc="center left")
    ax.set_title("Progressivité du mécanisme avec le taux de recouvrement",
                 fontsize=11, color=TEXT_PRIMARY)
    fig.tight_layout()
    out = "docs/results/fig_overlap_sweep_2026-10-14.png"
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print(f"\nSauvegarde : {out}")
