"""Galerie de figures Mesure B -- translation, rotation, agrandissement,
modification de la convexite (trous), deformation progressive a
3/4/5 etapes (2026-10-10, demande Bertrand). Meme palette/conventions
que `plot_measure_b_circle_square.py`. Relance tous les calculs (legers,
pas de donnees archivees pour ces cas precis).

PORTEE : chaque panneau utilise `build_confined_generator`/geodesique de
  Fubini-Study, deja valide (Mesure B, 2026-10-10) -- aucune nouvelle
  primitive physique, seulement de nouvelles formes/enchainements de
  demonstration. Les constructeurs de formes (translation/rotation via
  `offset`/`rotation_deg`, trous via `build_square_with_holes_shape`)
  sont dans `experiment_measure_b_circle_square.py`.
"""
import math
import sys

import matplotlib.pyplot as plt
import torch

sys.path.insert(0, ".")
from scripts.experiment_measure_b_circle_square import (
    build_circle_shape, build_square_shape, build_triangle_shape,
    build_cross_shape, build_star_shape, build_square_with_holes_shape)
from scripts.experiment_measure_b_free_deformation import build_confined_generator

BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
SURFACE = "#fcfcfb"

GRID_SIDE = 24


def _segment(z_start, z_end):
    """Construit H_trans confine pour un segment z_start->z_end, calcule
    t_opt (angle d'approche la plus proche de z_end dans span(e1,e2)),
    retourne tout ce qu'il faut pour rendre des frames le long de ce
    segment."""
    h, herm_err, e1, e2 = build_confined_generator(z_start, z_end)
    alpha = (e1.conj() @ z_end).item()
    beta = (e2.conj() @ z_end).item()
    t_opt = math.atan2(abs(beta), abs(alpha))
    if t_opt < 1e-6:
        t_opt = math.pi / 2
    eigvals, eigvecs = torch.linalg.eigh(h)
    c0 = eigvecs.conj().T @ z_start
    return {"eigvals": eigvals, "eigvecs": eigvecs, "c0": c0, "t_opt": t_opt,
            "herm_err": herm_err}


def _frame_at(seg, t):
    c_t = seg["c0"] * torch.exp(-1j * seg["eigvals"] * t)
    return seg["eigvecs"] @ c_t


def _render_panel(ax, z, grid_side, title):
    grid = z.abs().reshape(grid_side, grid_side).numpy()
    ax.imshow(grid, cmap="Blues", vmin=0, vmax=1.0, origin="upper")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=9, color=TEXT_PRIMARY)
    for spine in ax.spines.values():
        spine.set_visible(False)


def plot_two_shape_demo(name_a, z_a, name_b, z_b, grid_side, title, out, suptitle_extra=""):
    seg = _segment(z_a, z_b)
    t_opt = seg["t_opt"]
    fracs = [0.0, 0.25, 0.5, 0.75, 1.0]
    fig, axes = plt.subplots(1, 5, figsize=(14, 3.2), facecolor=SURFACE)
    for ax, frac in zip(axes, fracs):
        t = frac * t_opt
        z_t = _frame_at(seg, t)
        label = f"t=0 ({name_a})" if frac == 0 else (
            f"t=t_opt ({name_b})" if frac == 1.0 else f"t={t:.2f}")
        _render_panel(ax, z_t, grid_side, label)
    fig.suptitle(f"{title} -- H_trans confine (t_opt={t_opt:.3f} rad){suptitle_extra}",
                 fontsize=12, color=TEXT_PRIMARY)
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print(f"Sauvegarde : {out}  (herm_err={seg['herm_err']:.2e}, t_opt={t_opt:.4f})")


def plot_chain_demo(names, shapes, grid_side, title, out):
    """n formes enchainees -> n-1 segments, 1+2*(n-1) panneaux :
    forme_1(t=0), mi-segment, forme_2(ancre atteinte), mi-segment,
    forme_3(ancre), ... jusqu'a la derniere forme."""
    n_shapes = len(shapes)
    panels = []  # (z, label)
    panels.append((shapes[0], f"{names[0]} (depart)"))
    for i in range(n_shapes - 1):
        seg = _segment(shapes[i], shapes[i + 1])
        t_opt = seg["t_opt"]
        z_mid = _frame_at(seg, t_opt / 2)
        z_end = _frame_at(seg, t_opt)
        panels.append((z_mid, f"mi-trajet {names[i]}→{names[i+1]}"))
        label_end = f"{names[i+1]}" + (" (final)" if i == n_shapes - 2 else " (ancre)")
        panels.append((z_end, label_end))

    n_panels = len(panels)
    fig, axes = plt.subplots(1, n_panels, figsize=(2.8 * n_panels, 3.2), facecolor=SURFACE)
    if n_panels == 1:
        axes = [axes]
    for ax, (z, label) in zip(axes, panels):
        _render_panel(ax, z, grid_side, label)
    fig.suptitle(f"{title} -- deformation progressive en {n_shapes} etapes "
                 f"(transport confine chaine, geodesiques de Fubini-Study successives)",
                 fontsize=12, color=TEXT_PRIMARY)
    fig.tight_layout(rect=[0, 0, 1, 0.86])
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print(f"Sauvegarde : {out}  ({n_shapes} formes, {n_panels} panneaux)")


if __name__ == "__main__":
    gs = GRID_SIDE

    # 1 -- Translation : meme cercle, deux positions, forme/taille identiques
    z_left = build_circle_shape(radius=3.0, grid_side=gs, offset=(-7.0, 0.0))
    z_right = build_circle_shape(radius=3.0, grid_side=gs, offset=(7.0, 0.0))
    plot_two_shape_demo("cercle a gauche", z_left, "cercle a droite", z_right, gs,
                         "Translation pure (meme forme, meme taille, positions differentes)",
                         "docs/results/fig_measure_b_translation_2026-10-10.png")

    # 2 -- Rotation : meme triangle, deux orientations
    z_rot0 = build_triangle_shape(size=6.0, grid_side=gs, rotation_deg=0.0)
    z_rot144 = build_triangle_shape(size=6.0, grid_side=gs, rotation_deg=144.0)
    plot_two_shape_demo("triangle 0 deg", z_rot0, "triangle 144 deg", z_rot144, gs,
                         "Rotation pure (meme forme, meme position, orientations differentes)",
                         "docs/results/fig_measure_b_rotation_2026-10-10.png")

    # 3 -- Agrandissement : meme cercle, deux tailles
    z_small = build_circle_shape(radius=2.0, grid_side=gs)
    z_big = build_circle_shape(radius=8.0, grid_side=gs)
    plot_two_shape_demo("cercle petit (r=2)", z_small, "cercle grand (r=8)", z_big, gs,
                         "Agrandissement (meme forme, meme position, tailles differentes)",
                         "docs/results/fig_measure_b_agrandissement_2026-10-10.png")

    # 4 -- Modification de la convexite : carre sans trou -> carre a 2 trous
    z_full = build_square_with_holes_shape(half_side=7.0, hole_specs=(), grid_side=gs)
    z_holes = build_square_with_holes_shape(
        half_side=7.0, hole_specs=((-3.0, -3.0, 1.8), (3.0, 3.0, 1.8)), grid_side=gs)
    plot_two_shape_demo("carre plein (0 trou)", z_full, "carre a 2 trous", z_holes, gs,
                         "Modification de la convexite/connexite (apparition de 2 trous)",
                         "docs/results/fig_measure_b_trous_convexite_2026-10-10.png")

    # 5 -- Deformation progressive, 3 etapes : cercle -> carre -> triangle
    shapes_3 = [
        build_circle_shape(radius=5.0, grid_side=gs),
        build_square_shape(half_side=5.0, grid_side=gs),
        build_triangle_shape(size=7.0, grid_side=gs),
    ]
    plot_chain_demo(["cercle", "carre", "triangle"], shapes_3, gs,
                     "Cercle -> Carre -> Triangle",
                     "docs/results/fig_measure_b_deformation_3etapes_2026-10-10.png")

    # 6 -- Deformation progressive, 4 etapes : cercle -> carre -> etoile -> croix
    shapes_4 = [
        build_circle_shape(radius=5.0, grid_side=gs),
        build_square_shape(half_side=5.0, grid_side=gs),
        build_star_shape(r_outer=6.0, r_inner=2.5, n_points=5, grid_side=gs),
        build_cross_shape(arm_half_length=6.0, arm_half_width=1.5, grid_side=gs),
    ]
    plot_chain_demo(["cercle", "carre", "etoile", "croix"], shapes_4, gs,
                     "Cercle -> Carre -> Etoile -> Croix",
                     "docs/results/fig_measure_b_deformation_4etapes_2026-10-10.png")

    # 7 -- Deformation progressive, 5 etapes : cercle -> carre(0 trou) ->
    #      carre(2 trous) -> triangle -> etoile (combine forme ET topologie)
    shapes_5 = [
        build_circle_shape(radius=5.0, grid_side=gs),
        build_square_with_holes_shape(half_side=6.0, hole_specs=(), grid_side=gs),
        build_square_with_holes_shape(
            half_side=6.0, hole_specs=((-2.5, -2.5, 1.5), (2.5, 2.5, 1.5)), grid_side=gs),
        build_triangle_shape(size=7.0, grid_side=gs),
        build_star_shape(r_outer=6.0, r_inner=2.5, n_points=5, grid_side=gs),
    ]
    plot_chain_demo(["cercle", "carre(0 trou)", "carre(2 trous)", "triangle", "etoile"], shapes_5,
                     gs, "Cercle -> Carre -> Carre a trous -> Triangle -> Etoile",
                     "docs/results/fig_measure_b_deformation_5etapes_2026-10-10.png")
