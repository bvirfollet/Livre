"""Déclenchement cinématique sur crête -- remplace le taux de Poisson
(variance de temporisation trop large face à un transitoire bref) par
une détection directe du sommet local de p_max(t) (2026-10-11,
proposition de Gémini, suite au diagnostic du plafond à 20% et à
l'échec de l'amorce ΔE par transition).

Règle de déclenchement : après la période réfractaire, suivre p_max(t).
Dès que (1) p_max(t)>=seuil ET (2) p_max commence à fléchir (dérivée
<=0, detection par difference finie d'un pas a l'autre) -> declencher
le tirage de Born IMMEDIATEMENT (plus de variance temporelle due a un
processus de Poisson). Garde-fou : fenetre dure T_max -- si aucun pic
n'a franchi le seuil dans cette fenetre, declencher quand meme a la fin
(evite un blocage indefini).

PORTÉE : réutilise `build_w_hebb_sym`/`build_w_seq`/`normalized_overlap`
  (déjà validés) -- remplace uniquement le mécanisme de déclenchement
  temporel de `K_ana` (Poisson -> détection de crête), le tirage de
  Born lui-même (quel noeud gagne) reste stochastique et inchangé.
"""
import sys

import torch

sys.path.insert(0, ".")
from scripts.experiment_measure_b_circle_square import (
    build_circle_outline_shape, build_square_outline_shape,
    build_diamond_outline_shape, build_triangle_outline_shape)
from scripts.experiment_measure_b_hebbian_sequence import build_w_seq
from scripts.experiment_measure_b_hebbian_sequence_kana import build_w_hebb_sym

GRID_SIDE = 20


def relax_with_peak_detection(z0, w_hebb, w_seq, lam, threshold, t_max_window, dt_small,
                               n_steps, xis, seed, refractory_steps):
    """Meme derive continue que `relax_with_kana_complex`, mais
    declenchement par crete (p_max>=seuil ET en train de flechir) +
    fenetre dure de secours, au lieu d'un taux de Poisson."""
    gen = torch.Generator().manual_seed(seed)
    z = z0.clone()
    collapse_events = []  # (t, idx_shape, p_max_au_declenchement, mode)
    steps_since_collapse = refractory_steps
    steps_since_window_start = 0
    p_max_prev = None

    for step in range(n_steps):
        z = z + dt_small * (-z + (w_hebb @ z) + lam * (w_seq @ z))
        steps_since_collapse += 1
        steps_since_window_start += 1

        if (step + 1) % 10 == 0 and z.norm().item() > 1e4:
            z = z / z.norm()

        overlaps_sq = torch.stack([
            (xi.conj() @ (z / z.norm())).abs() ** 2 for xi in xis])
        p_max = overlaps_sq.max().item()

        if steps_since_collapse > refractory_steps:
            triggered, mode = False, None
            if p_max_prev is not None and p_max >= threshold and p_max <= p_max_prev:
                triggered, mode = True, "crete"
            elif steps_since_window_start * dt_small >= t_max_window:
                triggered, mode = True, "fenetre_dure"

            if triggered:
                probs = overlaps_sq / overlaps_sq.sum().clamp(min=1e-12)
                drawn_idx = torch.multinomial(probs, 1, generator=gen).item()
                collapse_events.append((step * dt_small, drawn_idx, p_max, mode))
                z = xis[drawn_idx].clone()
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
    w_seq = build_w_seq(xis)
    lam = 2.0 + 0.0j
    refractory_steps = 50
    dt_small, n_steps = 0.02, 3000
    seeds = list(range(10))
    threshold, t_max_window = 0.50, 1.5

    print(f"lambda={lam}, seuil={threshold}, T_max={t_max_window}, "
          f"periode refractaire={refractory_steps} pas, {len(seeds)} graines\n")

    order_oks, modes_used = [], []
    for seed in seeds:
        events = relax_with_peak_detection(shapes[0], w_hebb, w_seq, lam, threshold,
                                            t_max_window, dt_small, n_steps, xis,
                                            seed=seed, refractory_steps=refractory_steps)
        seq = "".join(names[i] for _, i, _, _ in events[:4])
        success = seq == "ABCD"
        order_oks.append(1.0 if success else 0.0)
        modes_str = ",".join(m for _, _, _, m in events[:4])
        print(f"graine {seed} : sequence={seq}  succes={success}  modes={modes_str}")
        for t, idx, p_max, mode in events[:4]:
            print(f"    t={t:6.3f}  {names[idx]}  p_max={p_max:.4f}  ({mode})")
        modes_used.extend(m for _, _, _, m in events[:4])

    rate = sum(order_oks) / len(order_oks)
    n_crete = modes_used.count("crete")
    n_fenetre = modes_used.count("fenetre_dure")
    print(f"\n=== Bilan ===")
    print(f"Taux de succes (detection de crete) = {rate:.2f}  (detail : {order_oks})")
    print(f"Declenchements par crete : {n_crete}  /  par fenetre dure (secours) : {n_fenetre}")
    print(f"(reference -- taux Poisson k0=50 fixe : 0.20 ; amorce DeltaE par transition : 0.20)")
