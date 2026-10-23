"""Spike 5 -- deux tokens de bord (S avant A, E après D) pour compenser
l'asymétrie structurelle de la chaîne ouverte (2026-10-14, seconde
hypothèse de Gémini, après l'infirmation du cycle fermé -- Spike 4).

Diagnostic qui motive ce test : dans la chaîne ouverte A→B→C→D (3
transitions), A n'est JAMAIS une cible (`cible_idx`) et D n'est JAMAIS
un départ (`depart_idx`) -- B et C, eux, jouent les deux rôles. Cette
asymétrie structurelle pourrait biaiser le gradient (A n'a jamais de
pression "fuite entrante" à son encontre, D n'a jamais de pression
"alignement sortant" à produire), potentiellement en lien avec le
raccourci B↔D déjà observé sur toute la lignée QK† -- à vérifier, pas
supposé.

Correctif testé : ajouter deux tokens FICTIFS, `S` (prédécesseur de A)
et `E` (successeur de D), formes distinctes (croix et étoile, filled,
pas outline -- juste besoin de deux vecteurs supplémentaires
linéairement distincts des 4 formes réelles), centrées à l'origine
comme A/B/C/D à `r=0`. La perte couvre maintenant 5 transitions
`S→A→B→C→D→E`, donnant à A et D le même rôle structurel (départ ET
cible) que B et C.

Évaluation : seule la chaîne RÉELLE (A→B→C→D) compte pour le succès --
`S`/`E` ne sont pas des cibles légitimes, seulement des béquilles
d'entraînement.

PORTÉE : réutilise `flux_loss_isolated_transitions`/
  `build_h_learned_zero_diag`/`relax_eval` (déjà validés, Spike 3/4) --
  nouveauté : 2 tokens fictifs + 5 transitions au lieu de 4 formes +
  3/4 transitions.
"""
import sys

import torch

sys.path.insert(0, ".")
from scripts.experiment_measure_b_circle_square import build_cross_shape, build_star_shape
from scripts.experiment_learn_chiral_flux_loss_confirmatory import build_shapes_at_offset
from scripts.experiment_measure_b_hebbian_sequence_kana import build_w_hebb_sym
from scripts.experiment_learn_chiral_transport import relax_eval, D_HEAD
from scripts.experiment_learn_chiral_zero_diag import build_h_learned_zero_diag
from scripts.experiment_learn_chiral_flux_loss_v3_cycle import (
    flux_loss_isolated_transitions, train_one)

GRID_SIDE = 20


if __name__ == "__main__":
    names = ["S", "A", "B", "C", "D", "E"]
    lam = 2.0 + 0.0j
    dt_small_train, n_steps_train = 0.05, 24
    lambda_leak = 1.0
    n_epochs = 400
    lr = 0.005
    k0_eval, gamma_time_eval, gamma_select_eval = 50.0, 8.0, 8.0
    refractory_steps_eval = 50
    dt_small_eval, n_steps_eval = 0.02, 3000
    n_eval_seeds = 20

    r_test = 0.0
    shapes_abcd = build_shapes_at_offset(r_test)  # [A,B,C,D]
    shape_s = build_cross_shape(arm_half_length=2.0, arm_half_width=0.7, grid_side=GRID_SIDE)
    shape_e = build_star_shape(r_outer=3.0, r_inner=1.2, n_points=5, grid_side=GRID_SIDE)
    shapes = [shape_s] + shapes_abcd + [shape_e]  # [S,A,B,C,D,E]
    xis = [z / z.norm() for z in shapes]
    w_hebb = build_w_hebb_sym(xis)

    # transitions S->A->B->C->D->E, indices : S=0,A=1,B=2,C=3,D=4,E=5
    transitions = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]

    print(f"=== Spike 5 -- tokens de bord S/E, chaine S->A->B->C->D->E, r={r_test} ===\n")

    for train_seed in range(3):
        h_learned_final, a_final, losses = train_one(
            xis, w_hebb, lam, train_seed, n_epochs, dt_small_train, n_steps_train,
            lambda_leak, lr, transitions)
        with torch.no_grad():
            oks = []
            for eval_seed in range(n_eval_seeds):
                events = relax_eval(xis[1], w_hebb, h_learned_final, lam, k0_eval,
                                     gamma_time_eval, gamma_select_eval, dt_small_eval,
                                     n_steps_eval, xis, seed=eval_seed,
                                     refractory_steps=refractory_steps_eval)
                seq = "".join(names[i] for _, i in events[:4])
                oks.append(seq == "ABCD")
            rate = sum(oks) / len(oks)
        print(f"  train_seed={train_seed}  loss_initiale={losses[0]:.4f}  "
              f"loss_finale={losses[-1]:.4f}  taux_ABCD={rate:.2f}")
        print("    Matrice A (|A[t,s]|), 6x6 (S,A,B,C,D,E) :")
        print("          " + "  ".join(f"{n:>6}" for n in names))
        for t in range(6):
            row = "  ".join(f"{a_final[t,s].abs().item():6.3f}" for s in range(6))
            print(f"      {names[t]:>3} : {row}")

    print("\nReferences deja etablies (r=0,0, chaine ouverte, pas de tokens de bord) :")
    print("  Spike 2 (perte sur z_dot complet)   : taux ABCD 0.00/0.00/0.00")
    print("  Spike 3 (perte isolee H.z)          : taux ABCD 0.00/0.00/0.00")
    print("  Spike 4 (cycle ferme A-B-C-D-A)     : taux ABCD 0.00/0.00/0.00 (A converge vers 0)")
