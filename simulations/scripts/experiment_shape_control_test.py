"""Test de contrôle -- le raccourci B-D/C-D est-il propre aux 4 formes
initiales (cercle/carré/losange/triangle) ou à la paramétrisation QK†
elle-même ? (2026-10-16)

Origine : quatre formulations de perte/dynamique indépendantes testées
le 2026-10-15 (perte isolée sur `H·z`, cycle fermé, tokens de bord,
sharpening cinétique) ont toutes échoué en reproduisant la MÊME
signature qualitative (D fortement couplé à B et C, A sous-connecté)
sur le MÊME jeu de 4 formes (cercle/carré/losange/triangle, `r=0`,
jamais changées depuis Spike 1). Ce test change la seule variable
jamais testée : la géométrie elle-même, à mécanisme/perte identiques
(Spike 2, perte de flux complète + diagonale nulle -- le mécanisme de
référence, pas une des 4 variantes déjà infirmées).

Nouveau jeu : croix, étoile, carré troué, triangle (plein) -- formes
structurellement différentes des 4 précédentes, mêmes paramètres de
taille/grille (`20×20`), toutes centrées à l'origine (recouvrement
spatial total, condition la plus dure, identique à `r=0`). Vérifié
avant tout entraînement : recouvrement max `0,70` (A-B), aucune paire
dégénérée.

PORTÉE : réutilise `flux_loss`/`build_h_learned_zero_diag`/
  `relax_eval`/`build_w_hebb_sym` (déjà validés, Spike 2) -- nouveauté :
  un jeu de formes différent, seule variable isolée.
"""
import sys

import torch

sys.path.insert(0, ".")
from scripts.experiment_measure_b_circle_square import (
    build_cross_shape, build_star_shape, build_triangle_shape, build_square_with_holes_shape)
from scripts.experiment_measure_b_hebbian_sequence_kana import build_w_hebb_sym
from scripts.experiment_learn_chiral_transport import relax_eval, D_HEAD
from scripts.experiment_learn_chiral_flux_loss import flux_loss
from scripts.experiment_learn_chiral_zero_diag import build_h_learned_zero_diag

GRID_SIDE = 20


def train_one(xis, w_hebb, lam, train_seed, n_epochs, dt_small_train, n_steps_train, lr,
              lambda_leak=1.0, max_grad_norm=1.0):
    torch.manual_seed(train_seed)
    shapes_stack = torch.stack(xis)
    n_nodes = xis[0].shape[0]
    gen_init = torch.Generator().manual_seed(train_seed)
    q_proj = (torch.randn(D_HEAD, n_nodes, generator=gen_init, dtype=torch.float64) +
              1j * torch.randn(D_HEAD, n_nodes, generator=gen_init, dtype=torch.float64)
              ).to(torch.complex128) * 0.1
    k_proj = (torch.randn(D_HEAD, n_nodes, generator=gen_init, dtype=torch.float64) +
              1j * torch.randn(D_HEAD, n_nodes, generator=gen_init, dtype=torch.float64)
              ).to(torch.complex128) * 0.1
    q_proj.requires_grad_(True)
    k_proj.requires_grad_(True)
    optimizer = torch.optim.Adam([q_proj, k_proj], lr=lr)

    losses = []
    for epoch in range(n_epochs):
        optimizer.zero_grad()
        h_learned, a = build_h_learned_zero_diag(shapes_stack, q_proj, k_proj)
        loss = flux_loss(xis, w_hebb, h_learned, lam, dt_small_train, n_steps_train, lambda_leak)
        loss.backward()
        q_proj.grad = q_proj.grad.resolve_conj()
        k_proj.grad = k_proj.grad.resolve_conj()
        torch.nn.utils.clip_grad_norm_([q_proj, k_proj], max_norm=max_grad_norm)
        optimizer.step()
        losses.append(loss.item())

    with torch.no_grad():
        h_learned_final, a_final = build_h_learned_zero_diag(shapes_stack, q_proj, k_proj)
    return h_learned_final, a_final, losses


if __name__ == "__main__":
    names = ["A", "B", "C", "D"]
    lam = 2.0 + 0.0j
    dt_small_train, n_steps_train = 0.05, 24
    n_epochs = 400
    lr = 0.005
    k0_eval, gamma_time_eval, gamma_select_eval = 50.0, 8.0, 8.0
    refractory_steps_eval = 50
    dt_small_eval, n_steps_eval = 0.02, 3000
    n_eval_seeds = 20
    n_train_seeds = 3

    shapes = [
        build_cross_shape(arm_half_length=6.0, arm_half_width=1.5, grid_side=GRID_SIDE),
        build_star_shape(r_outer=6.0, r_inner=2.5, n_points=5, grid_side=GRID_SIDE),
        build_square_with_holes_shape(half_side=6.0, hole_specs=[(0, 0, 2.0)], grid_side=GRID_SIDE),
        build_triangle_shape(size=7.0, grid_side=GRID_SIDE),
    ]
    xis = [z / z.norm() for z in shapes]
    w_hebb = build_w_hebb_sym(xis)

    print("=== Test de controle -- nouveau jeu de formes (croix/etoile/carre troue/triangle) ===\n")
    print("Verification des recouvrements (avant entrainement) :")
    for i in range(4):
        for j in range(i + 1, 4):
            ov = (xis[i].conj() @ xis[j]).abs().item()
            print(f"  {names[i]}-{names[j]} : {ov:.4f}")
    print()

    for train_seed in range(n_train_seeds):
        h_learned, a_final, losses = train_one(
            xis, w_hebb, lam, train_seed, n_epochs, dt_small_train, n_steps_train, lr)
        with torch.no_grad():
            oks = []
            for eval_seed in range(n_eval_seeds):
                events = relax_eval(xis[0], w_hebb, h_learned, lam, k0_eval, gamma_time_eval,
                                     gamma_select_eval, dt_small_eval, n_steps_eval, xis,
                                     seed=eval_seed, refractory_steps=refractory_steps_eval)
                seq = "".join(names[i] for _, i in events[:4])
                oks.append(seq == "ABCD")
            rate = sum(oks) / len(oks)
        print(f"train_seed={train_seed}  loss_finale={losses[-1]:.4f}  taux_ABCD={rate:.2f}")
        print("  Matrice A (|A[t,s]|):")
        for t in range(4):
            row = "  ".join(f"{a_final[t,s].abs().item():7.3f}" for s in range(4))
            print(f"    de {names[t]} : {row}")

    print("\nReferences deja etablies (formes cercle/carre/losange/triangle, r=0) :")
    print("  Spike 2 (perte complete)            : taux_ABCD=0.00/0.00/0.00 (D domine via B-D/C-D)")
