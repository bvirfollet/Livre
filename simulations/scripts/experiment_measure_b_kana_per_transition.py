"""K_ana par transition, amorcé par ΔE(ξ_k) -- et vérification de la
reconvergence après chaque collapse (2026-10-11, demande de Bertrand,
suite au diagnostic du plafond à 20%).

Deux questions posées :
  1. Un k0 RECALIBRÉ PAR TRANSITION (pas un seul k0 global), amorcé par
     ΔE(ξ_k) (mesure physique locale déjà validée sur le socle Hopfield
     statique, 2026-10-10) plutôt que par un second balayage manuel,
     élève-t-il le taux de traversée propre au-delà de 20% ?
  2. Après un collapse (reset sur un motif pur ξ_k), la dynamique
     continue (intégrateur à fuite W_hebb+λW_seq) redémarre-t-elle en
     produisant le MÊME type de transitoire propre que celui déjà
     caractérisé pour A->B (pic net, bref), ou degrade-t-elle,
     nécessitant une nouvelle phase de convergence distincte ?

PORTÉE : réutilise `delta_E` (déjà validé, Hopfield statique),
  `build_w_hebb_sym`/`build_w_seq`/`relax_with_kana_complex` (déjà
  validés, séquençage hebbien) -- aucune nouvelle primitive physique,
  amorçage par transition + vérification empirique.
"""
import math
import sys

import torch

sys.path.insert(0, ".")
from scripts.experiment_measure_b_circle_square import (
    build_circle_outline_shape, build_square_outline_shape,
    build_diamond_outline_shape, build_triangle_outline_shape)
from scripts.experiment_measure_b_hebbian_sequence import build_w_seq, normalized_overlap
from scripts.experiment_measure_b_hebbian_sequence_kana import build_w_hebb_sym
from scripts.experiment_hopfield_hermitian_capacity import delta_E

GRID_SIDE = 20


def deterministic_trace_peak(z0, w_hebb, w_seq, lam, dt_small, n_steps, target_shape):
    """Trace deterministe (SANS collapse) depuis z0, retourne (t_pic, valeur_pic)
    du recouvrement normalise avec `target_shape` -- verifie si un
    redemarrage depuis un etat pur produit le meme type de transitoire
    propre que celui deja caracterise pour A->B."""
    z = z0.clone()
    best_t, best_val = 0.0, normalized_overlap(target_shape, z)
    for step in range(n_steps):
        z = z + dt_small * (-z + (w_hebb @ z) + lam * (w_seq @ z))
        val = normalized_overlap(target_shape, z)
        if val > best_val:
            best_val, best_t = val, (step + 1) * dt_small
    return best_t, best_val


def relax_with_kana_per_transition(z0, w_hebb, w_seq, lam, k0_by_stage, gamma, dt_small,
                                    n_steps, xis, seed, refractory_steps):
    """Comme `relax_with_kana_complex`, mais k0 depend du DERNIER noeud
    collapse (indice 0..3) -- k0_by_stage[idx] = urgence a utiliser tant
    que le systeme vise la transition partant de xis[idx]."""
    gen = torch.Generator().manual_seed(seed)
    z = z0.clone()
    collapse_events = []
    steps_since_collapse = refractory_steps
    current_stage = 0  # on part de A (indice 0)
    for step in range(n_steps):
        z = z + dt_small * (-z + (w_hebb @ z) + lam * (w_seq @ z))
        steps_since_collapse += 1

        if (step + 1) % 10 == 0 and z.norm().item() > 1e4:
            z = z / z.norm()

        overlaps_sq = torch.stack([
            (xi.conj() @ (z / z.norm())).abs() ** 2 for xi in xis])
        p_max = overlaps_sq.max().item()
        if steps_since_collapse > refractory_steps:
            k0 = k0_by_stage[min(current_stage, len(k0_by_stage) - 1)]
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
    k0_baseline, gamma, refractory_steps = 50, 8, 50
    dt_small, n_steps = 0.02, 3000
    seeds = list(range(10))
    m_full = w_hebb + lam * w_seq

    print("=== Question 2 -- reconvergence apres collapse ? ===")
    print("Trace deterministe (sans K_ana), redemarree a chaque segment depuis un etat pur :\n")
    de_full = []
    for k in range(3):
        t_peak, val_peak = deterministic_trace_peak(
            shapes[k], w_hebb, w_seq, lam, dt_small, 1000, shapes[k + 1])
        de = delta_E(xis[k], m_full)
        de_full.append(de)
        print(f"  {names[k]}->{names[k+1]} (depart {names[k]} pur) : pic de recouvrement "
              f"avec {names[k+1]} a t={t_peak:.3f}, valeur={val_peak:.4f}  "
              f"[DeltaE(xi_{names[k]}, M)={de:.4f}]")
    print("\n  -> si les 3 lignes montrent un pic net (valeur ~0.5-0.65) a un temps "
          "court (t<2), la dynamique NE degrade PAS apres un reset : chaque segment "
          "redemarre proprement, meme forme de transitoire a chaque fois.\n")

    # calibration k0 par etage, par ratio de DeltaE (ancre sur k0_baseline pour A->B)
    beta = k0_baseline / de_full[0]
    k0_by_stage_delta_e = [beta * de for de in de_full] + [k0_baseline]  # D n'a pas de sortie
    print(f"=== Question 1 -- k0 par transition, amorce par DeltaE(xi_k, W_hebb+2*W_seq) ===")
    print(f"beta={beta:.4f} (calibre pour que k0(A)=k0_baseline={k0_baseline})")
    print(f"k0 par etage : A={k0_by_stage_delta_e[0]:.1f}  B={k0_by_stage_delta_e[1]:.1f}  "
          f"C={k0_by_stage_delta_e[2]:.1f}\n")

    def run_scan(k0_by_stage, label):
        order_oks = []
        for seed in seeds:
            events = relax_with_kana_per_transition(
                shapes[0], w_hebb, w_seq, lam, k0_by_stage, gamma, dt_small, n_steps,
                xis, seed=seed, refractory_steps=refractory_steps)
            seq = "".join(names[i] for _, i, _ in events[:4])
            order_oks.append(1.0 if seq == "ABCD" else 0.0)
        rate = sum(order_oks) / len(order_oks)
        print(f"{label:40s} taux de succes = {rate:.2f}  (detail : {order_oks})")
        return rate

    rate_baseline = run_scan([k0_baseline] * 4, "Baseline (k0=50 fixe, toutes etapes)")
    rate_delta_e = run_scan(k0_by_stage_delta_e, "Par transition (amorce DeltaE)")

    print(f"\n=== Bilan ===")
    print(f"Baseline (k0 fixe)      : {rate_baseline:.2f}")
    print(f"Par transition (DeltaE) : {rate_delta_e:.2f}")
