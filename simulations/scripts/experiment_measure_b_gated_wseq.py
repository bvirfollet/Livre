"""W_seq GATÉ par l'état courant -- seul le terme de transition SORTANT
du noeud actuellement actif est appliqué (2026-10-11, proposition de
Gémini, vérifiée avant implémentation : cf. diagnostic confirmant que
le terme A->B seul élève le pic de m_B de 0,557 à 0,825 et écarte C/D
de la compétition, contre ~0,55 chacun avec W_seq complet).

Hypothèse testée : le gating (A->B seul actif tant que le système part
de A, puis B->C seul une fois collapsé sur B, etc.) élimine la
dégénérescence à trois qui plafonnait le taux de traversée propre à
20% (Poisson) ou l'effondrait à 0% (détection de crête sur p_max
global, qui tombait dans la zone dégénérée créée par les canaux avals
prématurément actifs).

PORTÉE : réutilise `build_w_hebb_sym`/`normalized_overlap` (déjà
  validés) -- remplace `W_seq` (somme statique des 3 termes) par un
  SEUL terme rank-1, sélectionné dynamiquement selon le dernier noeud
  collapsé -- pas une nouvelle primitive physique, un gating du terme
  déjà construit.
"""
import math
import sys

import torch

sys.path.insert(0, ".")
from scripts.experiment_measure_b_circle_square import (
    build_circle_outline_shape, build_square_outline_shape,
    build_diamond_outline_shape, build_triangle_outline_shape)
from scripts.experiment_measure_b_hebbian_sequence_kana import build_w_hebb_sym
from scripts.experiment_measure_b_hebbian_sequence import normalized_overlap

GRID_SIDE = 20


def relax_gated_poisson(z0, w_hebb, w_stage_terms, lam, k0, gamma, dt_small, n_steps,
                         xis, seed, refractory_steps):
    gen = torch.Generator().manual_seed(seed)
    z = z0.clone()
    collapse_events = []
    steps_since_collapse = refractory_steps
    current_stage = 0
    for step in range(n_steps):
        w_active = w_stage_terms[min(current_stage, len(w_stage_terms) - 1)]
        z = z + dt_small * (-z + (w_hebb @ z) + lam * (w_active @ z))
        steps_since_collapse += 1
        if (step + 1) % 10 == 0 and z.norm().item() > 1e4:
            z = z / z.norm()
        overlaps_sq = torch.stack([(xi.conj() @ (z / z.norm())).abs() ** 2 for xi in xis])
        p_max = overlaps_sq.max().item()
        if steps_since_collapse > refractory_steps:
            rate = k0 * (p_max ** gamma)
            p_jump = 1.0 - math.exp(-rate * dt_small) if rate > 0 else 0.0
            if p_jump > 0 and torch.rand((), generator=gen).item() < p_jump:
                probs = overlaps_sq / overlaps_sq.sum().clamp(min=1e-12)
                drawn_idx = torch.multinomial(probs, 1, generator=gen).item()
                collapse_events.append((step * dt_small, drawn_idx, p_max))
                z = xis[drawn_idx].clone()
                current_stage = drawn_idx
                steps_since_collapse = 0
    return collapse_events


def relax_gated_peak(z0, w_hebb, w_stage_terms, lam, threshold, t_max_window, dt_small,
                      n_steps, xis, seed, refractory_steps):
    gen = torch.Generator().manual_seed(seed)
    z = z0.clone()
    collapse_events = []
    steps_since_collapse = refractory_steps
    steps_since_window_start = 0
    p_max_prev = None
    current_stage = 0
    for step in range(n_steps):
        w_active = w_stage_terms[min(current_stage, len(w_stage_terms) - 1)]
        z = z + dt_small * (-z + (w_hebb @ z) + lam * (w_active @ z))
        steps_since_collapse += 1
        steps_since_window_start += 1
        if (step + 1) % 10 == 0 and z.norm().item() > 1e4:
            z = z / z.norm()
        overlaps_sq = torch.stack([(xi.conj() @ (z / z.norm())).abs() ** 2 for xi in xis])
        p_max = overlaps_sq.max().item()
        if steps_since_collapse > refractory_steps:
            triggered = False
            if p_max_prev is not None and p_max >= threshold and p_max <= p_max_prev:
                triggered = True
            elif steps_since_window_start * dt_small >= t_max_window:
                triggered = True
            if triggered:
                probs = overlaps_sq / overlaps_sq.sum().clamp(min=1e-12)
                drawn_idx = torch.multinomial(probs, 1, generator=gen).item()
                collapse_events.append((step * dt_small, drawn_idx, p_max))
                z = xis[drawn_idx].clone()
                current_stage = drawn_idx
                steps_since_collapse = 0
                steps_since_window_start = 0
                p_max_prev = None
                continue
            p_max_prev = p_max
        else:
            p_max_prev = None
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
    w_stage_terms = [torch.outer(xis[k + 1], xis[k].conj()) for k in range(3)]  # A->B, B->C, C->D

    lam = 2.0 + 0.0j
    gamma, refractory_steps = 8, 50
    dt_small, n_steps = 0.02, 3000
    seeds = list(range(10))

    def rate_for(events_list):
        oks = ["".join(names[i] for _, i, _ in ev[:4]) == "ABCD" for ev in events_list]
        return sum(oks) / len(oks), oks

    print("=== Gating + Poisson (k0=50 fixe) ===")
    events_poisson = [relax_gated_poisson(shapes[0], w_hebb, w_stage_terms, lam, 50, gamma,
                                           dt_small, n_steps, xis, seed=s,
                                           refractory_steps=refractory_steps) for s in seeds]
    rate_p, oks_p = rate_for(events_poisson)
    print(f"taux de succes = {rate_p:.2f}  (detail : {oks_p})")

    print("\n=== Gating + detection de crete (seuil=0.50, T_max=1.5) ===")
    events_peak = [relax_gated_peak(shapes[0], w_hebb, w_stage_terms, lam, 0.50, 1.5,
                                     dt_small, n_steps, xis, seed=s,
                                     refractory_steps=refractory_steps) for s in seeds]
    rate_k, oks_k = rate_for(events_peak)
    print(f"taux de succes = {rate_k:.2f}  (detail : {oks_k})")

    print(f"\n=== Bilan ===")
    print(f"Reference (W_seq complet, Poisson k0=50)      : 0.20")
    print(f"Reference (W_seq complet, crete)                : 0.00")
    print(f"Gating + Poisson k0=50                          : {rate_p:.2f}")
    print(f"Gating + crete                                  : {rate_k:.2f}")
