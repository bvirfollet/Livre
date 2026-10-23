"""Mesure B -- extension à d'autres types de formes (2026-10-10, demande
Bertrand, reportée depuis la clôture du socle disque/carré+anneau/cadre).

Objectif : vérifier que le transport confiné `H_trans` (géodésique de
Fubini-Study, `build_confined_generator`) généralise au-delà des formes
convexes/centro-symétriques déjà testées (disque, carré, anneau) --
trois nouveaux cas, chacun isolant une propriété géométrique différente
des formes déjà couvertes :
  1. Triangle -> Étoile (centrés) : deux formes à concavités/pointes,
     aucune des deux centro-symétrique au sens strict.
  2. Croix -> Cercle (centrés) : une forme NON CONVEXE (la croix a des
     concavités aux quatre coins internes) contre une forme convexe.
  3. Carré -> Triangle, placés en positions EXCENTRÉES opposées
     (asymétrie de placement, pas seulement de forme) -- teste si le
     mécanisme reste valide hors de tout centrage sur l'origine.

PORTÉE : réutilise intégralement `build_confined_generator`/
  `trace_trajectory` (déjà validés) et les nouveaux constructeurs de
  formes (`build_triangle_shape`/`build_cross_shape`/`build_star_shape`,
  `experiment_measure_b_circle_square.py`) -- aucune nouvelle primitive
  physique.
"""
import math
import sys

import torch

sys.path.insert(0, ".")
from scripts.experiment_hopfield_spatial_rotation import N_NODES
from scripts.experiment_measure_b_circle_square import (
    build_circle_shape, build_square_shape, build_triangle_shape,
    build_cross_shape, build_star_shape)
from scripts.experiment_measure_b_free_deformation import build_confined_generator, trace_trajectory


def render_ascii_sized(z, grid_side, threshold=0.5):
    """Variante de `render_ascii` parametree par `grid_side` -- la
    version d'origine suppose la constante globale GRID_SIDE=10,
    produisant un rendu tronque/errone pour toute autre taille de
    grille (bug trouve en executant ce script a grid_side=20)."""
    probs = z.abs()
    lines = []
    for i in range(grid_side):
        row = ""
        for j in range(grid_side):
            v = probs[i * grid_side + j].item()
            row += "#" if v > threshold else ("." if v > 0.05 else " ")
        lines.append(row)
    return "\n".join(lines)


def run_pair(name_a, z_a, name_b, z_b, grid_side, n_points=60):
    n = grid_side * grid_side
    overlap_brut = (z_a.conj() @ z_b).abs().item()
    norm_a2 = z_a.norm().item() ** 2
    norm_b2 = z_b.norm().item() ** 2

    h, herm_err, e1, e2 = build_confined_generator(z_a, z_b)

    alpha = (e1.conj() @ z_b).item()
    beta = (e2.conj() @ z_b).item()
    t_opt = math.atan2(abs(beta), abs(alpha))
    if t_opt < 1e-6:
        t_opt = math.pi / 2  # recouvrement brut nul -> t_opt indetermine par atan2(0,0), fallback quart de periode
    t_max = 2 * t_opt

    trace = trace_trajectory(h, z_a, z_a, z_b, t_max, n_points)
    m_a_norm_vals, m_b_norm_vals = [], []
    for p in trace:
        z_t_norm2 = p["C"] * n
        m_a_norm_vals.append(p["m_A"] * n ** 2 / (norm_a2 * z_t_norm2))
        m_b_norm_vals.append(p["m_B"] * n ** 2 / (norm_b2 * z_t_norm2))

    idx_cross = min(range(n_points), key=lambda i: abs(m_a_norm_vals[i] - m_b_norm_vals[i]))
    decreasing_a = all(m_a_norm_vals[i] >= m_a_norm_vals[i + 1] - 1e-6 for i in range(idx_cross))
    increasing_b = all(m_b_norm_vals[i] <= m_b_norm_vals[i + 1] + 1e-6 for i in range(idx_cross))

    print(f"=== {name_a} -> {name_b} (grille {grid_side}x{grid_side}) ===")
    print(f"  norme^2({name_a})={norm_a2:.0f}  norme^2({name_b})={norm_b2:.0f}  "
          f"recouvrement brut/N={overlap_brut / n:.4f}")
    print(f"  hermiticite H_trans : {herm_err:.2e}")
    print(f"  t_opt={t_opt:.4f} rad ({math.degrees(t_opt):.1f} deg)  t_max={t_max:.4f}")
    print(f"  croisement m_A=m_B a t={trace[idx_cross]['t']:.3f} "
          f"(valeur={m_a_norm_vals[idx_cross]:.3f})  "
          f"monotone avant croisement : m_A decroit={decreasing_a}  m_B croit={increasing_b}")
    print(f"  m_B_norm au point d'approche optimale : {max(m_b_norm_vals):.4f}")

    eigvals, eigvecs = torch.linalg.eigh(h)
    c0 = eigvecs.conj().T @ z_a
    print(f"  rendu spatial a t_opt (t={t_opt:.3f}) :")
    c_t = c0 * torch.exp(-1j * eigvals * t_opt)
    z_t = eigvecs @ c_t
    for line in render_ascii_sized(z_t, grid_side, threshold=z_t.abs().max().item() * 0.5).split("\n"):
        print(f"    {line}")
    print()
    return {"decreasing_a": decreasing_a, "increasing_b": increasing_b,
            "m_b_norm_max": max(m_b_norm_vals), "t_opt": t_opt,
            "overlap_brut_norm": overlap_brut / n}


if __name__ == "__main__":
    grid_side = 20

    z_triangle = build_triangle_shape(size=6.0, grid_side=grid_side)
    z_star = build_star_shape(r_outer=6.0, r_inner=2.5, n_points=5, grid_side=grid_side)
    run_pair("Triangle", z_triangle, "Etoile", z_star, grid_side)

    z_cross = build_cross_shape(arm_half_length=6.0, arm_half_width=1.5, grid_side=grid_side)
    z_circle = build_circle_shape(radius=5.0, grid_side=grid_side)
    run_pair("Croix", z_cross, "Cercle", z_circle, grid_side)

    z_square_off = build_square_shape(half_side=3.0, grid_side=grid_side)
    # recentrage manuel via offset -- reconstruit directement ici pour eviter
    # de dupliquer la logique de build_square_shape avec un offset
    from scripts.experiment_measure_b_circle_square import build_grid_coordinates_sized
    x_vals, y_vals = build_grid_coordinates_sized(grid_side)
    n = grid_side * grid_side
    z_square_off = torch.zeros(n, dtype=torch.complex128)
    for idx in range(n):
        if abs(x_vals[idx] - (-5.0)) <= 3.0 and abs(y_vals[idx] - (-5.0)) <= 3.0:
            z_square_off[idx] = 1.0
    z_triangle_off = build_triangle_shape(size=4.0, grid_side=grid_side, offset=(5.0, 5.0))
    run_pair("Carre(excentre -5,-5)", z_square_off, "Triangle(excentre +5,+5)",
              z_triangle_off, grid_side)
