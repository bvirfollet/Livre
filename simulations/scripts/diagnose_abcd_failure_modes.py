"""Diagnostic -- pourquoi le taux de traversée ABCD propre plafonne à
20% (2/10 graines) en régime dissipatif pur (λ=2) ? (2026-10-11,
demande de Bertrand, suite au résultat de la chaîne doublée).

Plutôt que de tester une nouvelle mitigation à l'aveugle, on inspecte
directement CE QUI SE PASSE dans les 8 graines qui échouent : à quelle
étape la déviation se produit-elle, et quel était l'état de
compétition entre les 4 motifs au moment du collapse fautif (recouvrement
de TOUS les motifs, pas seulement le gagnant) ?

PORTÉE : réutilise `relax_with_kana_complex`/`build_w_hebb_sym`/
  `build_w_seq` (déjà validés) -- instrumentation supplémentaire
  (enregistrement des recouvrements complets a chaque collapse), pas de
  nouvelle dynamique.
"""
import math
import sys

import torch

sys.path.insert(0, ".")
from scripts.experiment_measure_b_circle_square import (
    build_circle_outline_shape, build_square_outline_shape,
    build_diamond_outline_shape, build_triangle_outline_shape)
from scripts.experiment_measure_b_hebbian_sequence import build_w_seq
from scripts.experiment_measure_b_hebbian_sequence_kana import build_w_hebb_sym

GRID_SIDE = 20


def relax_with_full_diagnostics(z0, w_hebb, w_seq, lam, k0, gamma, dt_small, n_steps,
                                 xis, seed, refractory_steps):
    """Variante de `relax_with_kana_complex` qui enregistre, a CHAQUE
    collapse, le recouvrement des 4 motifs (pas seulement le gagnant) --
    necessaire pour diagnostiquer une competition serree."""
    gen = torch.Generator().manual_seed(seed)
    z = z0.clone()
    collapse_events = []  # (t, idx_gagnant, overlaps_sq complet (liste des 4))
    steps_since_collapse = refractory_steps
    for step in range(n_steps):
        z = z + dt_small * (-z + (w_hebb @ z) + lam * (w_seq @ z))
        steps_since_collapse += 1

        if (step + 1) % 10 == 0 and z.norm().item() > 1e4:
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
                collapse_events.append((step * dt_small, drawn_idx, overlaps_sq.tolist()))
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

    lam = 2.0 + 0.0j
    k0, gamma, refractory_steps = 50, 8, 50
    dt_small, n_steps = 0.02, 3000

    target = "ABCD"
    print(f"lambda={lam}, k0={k0}, gamma={gamma}, periode refractaire={refractory_steps} pas\n")

    deviation_step_counts = {1: 0, 2: 0, 3: 0, 4: 0}
    competitor_margins = []  # a l'etape fautive, ecart entre le gagnant et le 2e

    for seed in range(10):
        events = relax_with_full_diagnostics(shapes[0], w_hebb, w_seq, lam, k0, gamma,
                                              dt_small, n_steps, xis, seed=seed,
                                              refractory_steps=refractory_steps)
        seq = "".join(names[i] for _, i, _ in events[:4])
        success = seq == target
        print(f"--- graine {seed} -- sequence={seq}  succes={success} ---")
        for step_idx, (t, idx, overlaps) in enumerate(events[:5]):
            overlaps_str = "  ".join(f"{names[j]}={overlaps[j]:.3f}" for j in range(4))
            expected = target[step_idx] if step_idx < 4 else "?"
            marker = "OK" if step_idx < 4 and names[idx] == expected else ("<-- DEVIATION" if step_idx < 4 else "")
            print(f"    evt{step_idx+1} t={t:6.3f}  gagnant={names[idx]} (attendu {expected})  "
                  f"{overlaps_str}  {marker}")
            if step_idx < 4 and names[idx] != expected and deviation_step_counts.get(step_idx + 1) is not None:
                deviation_step_counts[step_idx + 1] += 1
                sorted_overlaps = sorted(overlaps, reverse=True)
                margin = sorted_overlaps[0] - sorted_overlaps[1]
                competitor_margins.append(margin)
                # ne compter que la PREMIERE deviation de cette graine
                break
        print()

    print("=== Bilan ===")
    print(f"Etape de la premiere deviation (sur les 8 graines en echec) : {deviation_step_counts}")
    if competitor_margins:
        avg_margin = sum(competitor_margins) / len(competitor_margins)
        print(f"Ecart moyen gagnant/2e au moment de la premiere deviation : {avg_margin:.4f}")
        print(f"(a comparer a un ecart 'net' -- une decision avec gamma=8 et un vainqueur "
              f"domine typiquement avec un ecart >> 0.1 ; un ecart petit signale une "
              f"competition serree au moment du collapse)")
        print(f"Ecarts individuels : {[f'{m:.4f}' for m in competitor_margins]}")
