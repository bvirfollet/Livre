"""Figure -- morphing cercle->carré sous transport confiné (géodésique de
Fubini-Study), 2026-10-10. Même palette et conventions que les figures
précédentes. Relance le calcul (léger, pas de données archivées
préalables pour ce cas précis) plutôt que de lire un JSON.
"""
import math
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, ".")
from scripts.experiment_measure_b_circle_square import (
    build_circle_shape, build_square_shape,
    build_circle_outline_shape, build_square_outline_shape)
from scripts.experiment_measure_b_free_deformation import build_confined_generator, trace_trajectory

BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
SURFACE = "#fcfcfb"


def plot_morphing_sequence(grid_side=20, radius=None, half_side=None,
                            out=None, hollow=False, thickness=2.0, label_suffix=""):
    if radius is None:
        radius = grid_side * 0.3
    if half_side is None:
        half_side = grid_side * 0.3
    if out is None:
        tag = "creux" if hollow else "plein"
        out = f"docs/results/fig_measure_b_cercle_carre_{tag}_{grid_side}x{grid_side}_2026-10-10.png"
    n_nodes = grid_side * grid_side
    if hollow:
        z_circle = build_circle_outline_shape(radius=radius, thickness=thickness, grid_side=grid_side)
        z_square = build_square_outline_shape(half_side=half_side, thickness=thickness, grid_side=grid_side)
    else:
        z_circle = build_circle_shape(radius=radius, grid_side=grid_side)
        z_square = build_square_shape(half_side=half_side, grid_side=grid_side)
    h_trans, herm_err, e1, e2 = build_confined_generator(z_circle, z_square)

    alpha = (e1.conj() @ z_square).item()
    beta = (e2.conj() @ z_square).item()
    t_opt = math.atan2(abs(beta), abs(alpha))
    t_max = 2 * t_opt

    eigvals, eigvecs = torch.linalg.eigh(h_trans)
    c0 = eigvecs.conj().T @ z_circle

    fracs = [0.0, 0.25, 0.5, 0.75, 1.0]
    fig, axes = plt.subplots(1, 5, figsize=(14, 3.2), facecolor=SURFACE)
    for ax, frac in zip(axes, fracs):
        t = frac * t_max
        c_t = c0 * torch.exp(-1j * eigvals * t)
        z_t = eigvecs @ c_t
        grid = z_t.abs().reshape(grid_side, grid_side).numpy()
        ax.imshow(grid, cmap="Blues", vmin=0, vmax=1.0, origin="upper")
        ax.set_xticks([])
        ax.set_yticks([])
        label = "t=0 (cercle)" if frac == 0 else ("t=t_opt (carré)" if abs(frac - 0.5) < 1e-6 else f"t={t:.2f}")
        ax.set_title(label, fontsize=10, color=TEXT_PRIMARY)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.suptitle(f"Morphing cercle→carré{label_suffix} sous transport confiné H_trans "
                 f"(géodésique de Fubini-Study, t_opt={t_opt:.3f} rad)",
                 fontsize=12, color=TEXT_PRIMARY)
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print(f"Sauvegardé : {out}")

    # profils normalises
    n_points = 80
    trace = trace_trajectory(h_trans, z_circle, z_circle, z_square, t_max, n_points)
    norm_a2 = z_circle.norm().item() ** 2
    norm_b2 = z_square.norm().item() ** 2
    t_vals, m_a_vals, m_b_vals = [], [], []
    for p in trace:
        z_t_norm2 = p["C"] * n_nodes
        m_a_norm = p["m_A"] * n_nodes ** 2 / (norm_a2 * z_t_norm2)
        m_b_norm = p["m_B"] * n_nodes ** 2 / (norm_b2 * z_t_norm2)
        t_vals.append(p["t"])
        m_a_vals.append(m_a_norm)
        m_b_vals.append(m_b_norm)

    fig2, ax = plt.subplots(figsize=(7.5, 4.5), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=TEXT_SECONDARY)
    ax.plot(t_vals, m_a_vals, color=BLUE, linewidth=2, label="m_A normalisé (cercle)")
    ax.plot(t_vals, m_b_vals, color=ORANGE, linewidth=2, label="m_B normalisé (carré)")
    ax.axvline(t_opt, color=TEXT_SECONDARY, linestyle="--", linewidth=1.2,
               label=f"t_opt={t_opt:.3f} (approche optimale calculée)")
    ax.set_xlabel("t (rad)", color=TEXT_PRIMARY)
    ax.set_ylabel("recouvrement normalisé", color=TEXT_PRIMARY)
    ax.set_ylim(-0.03, 1.05)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("Profils de recouvrement normalisés -- morphing cercle→carré",
                 fontsize=11, color=TEXT_PRIMARY)
    fig2.tight_layout()
    tag2 = "creux" if hollow else "plein"
    out2 = f"docs/results/fig_measure_b_cercle_carre_profils_{tag2}_{grid_side}x{grid_side}_2026-10-10.png"
    fig2.savefig(out2, dpi=150, facecolor=SURFACE)
    print(f"Sauvegardé : {out2}")


if __name__ == "__main__":
    plot_morphing_sequence()
