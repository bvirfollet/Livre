"""Test de permutation de l'ordre -- le raccourci suit-il la DERNIÈRE
transition de la chaîne, ou les motifs C/D spécifiquement ? (2026-10-16)

Origine : le test de contrôle (formes croix/étoile/carré troué/
triangle, 2026-10-16) a montré que `|A[C,D]|` (la DERNIÈRE paire de la
chaîne A→B→C→D) domine systématiquement sur les 3 graines, avec un
jeu de formes totalement différent du précédent -- déjà écarté comme
propriété géométrique. Reste à trancher : est-ce un artefact
POSITIONNEL (la dernière transition entraînée/sommée dans la perte
reçoit plus de signal, quelle que soit son identité), ou une propriété
spécifique aux motifs C et D eux-mêmes (indépendamment de leur rang
dans la séquence) ?

Protocole : MÊMES 4 formes (croix=A, étoile=B, carré troué=C,
triangle=D), mais chaîne RÉORDONNÉE : C→D→A→B au lieu de A→B→C→D
(transitions `[(C,D),(D,A),(A,B)]` au lieu de `[(A,B),(B,C),(C,D)]`).
Si le terme dominant reste `|A[C,D]|` (maintenant la PREMIÈRE
transition, pas la dernière) -> artefact lié à C/D spécifiquement. Si
le terme dominant devient `|A[A,B]|` (maintenant la DERNIÈRE
transition, celle qui était originellement en première position) ->
artefact positionnel confirmé (c'est TOUJOURS la dernière transition
entraînée qui gagne, indépendamment de son identité).

PORTÉE : réutilise `build_h_learned_zero_diag`/`relax_eval` (déjà
  validés) -- nouveauté : `flux_loss_transitions`, généralisation de
  `flux_loss` (Spike 2) à une liste de transitions arbitraire (au lieu
  de `range(n-1)` fixe).
"""
import sys

import torch

sys.path.insert(0, ".")
from scripts.experiment_measure_b_circle_square import (
    build_cross_shape, build_star_shape, build_triangle_shape, build_square_with_holes_shape)
from scripts.experiment_measure_b_hebbian_sequence_kana import build_w_hebb_sym
from scripts.experiment_learn_chiral_transport import relax_eval, D_HEAD
from scripts.experiment_learn_chiral_zero_diag import build_h_learned_zero_diag

GRID_SIDE = 20


def flux_loss_transitions(xis, w_hebb, h_learned, lam, dt_small, n_steps, lambda_leak,
                           transitions):
    n = len(xis)
    total_loss = 0.0
    for depart_idx, cible_idx in transitions:
        z = xis[depart_idx].clone()
        for _ in range(n_steps):
            z_dot = -z + (w_hebb @ z) + lam * (h_learned @ z)
            align = -(z_dot.conj() @ xis[cible_idx]).real
            leak = 0.0
            for j in range(n):
                if j != depart_idx and j != cible_idx:
                    leak = leak + (z_dot.conj() @ xis[j]).abs() ** 2
            total_loss = total_loss + align + lambda_leak * leak
            z = z + dt_small * z_dot
    return total_loss / (len(transitions) * n_steps)


def train_one(xis, w_hebb, lam, transitions, train_seed, n_epochs, dt_small_train,
              n_steps_train, lr, lambda_leak=1.0, max_grad_norm=1.0):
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
        loss = flux_loss_transitions(xis, w_hebb, h_learned, lam, dt_small_train, n_steps_train,
                                      lambda_leak, transitions)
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
    names = ["A", "B", "C", "D"]  # A=croix, B=etoile, C=carre_troue, D=triangle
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

    # ordre permute : C(2) -> D(3) -> A(0) -> B(1)
    transitions = [(2, 3), (3, 0), (0, 1)]
    start_idx = 2
    target_seq = "CDAB"

    print("=== Test de permutation -- chaine C->D->A->B (memes formes) ===\n")

    for train_seed in range(n_train_seeds):
        h_learned, a_final, losses = train_one(
            xis, w_hebb, lam, transitions, train_seed, n_epochs, dt_small_train, n_steps_train, lr)
        with torch.no_grad():
            oks = []
            for eval_seed in range(n_eval_seeds):
                events = relax_eval(xis[start_idx], w_hebb, h_learned, lam, k0_eval,
                                     gamma_time_eval, gamma_select_eval, dt_small_eval,
                                     n_steps_eval, xis, seed=eval_seed,
                                     refractory_steps=refractory_steps_eval)
                seq = "".join(names[i] for _, i in events[:4])
                oks.append(seq == target_seq)
            rate = sum(oks) / len(oks)
        print(f"train_seed={train_seed}  loss_finale={losses[-1]:.4f}  taux_{target_seq}={rate:.2f}")
        print("  Matrice A (|A[t,s]|):")
        for t in range(4):
            row = "  ".join(f"{a_final[t,s].abs().item():7.3f}" for s in range(4))
            print(f"    de {names[t]} : {row}")

    print("\nReference deja etablie (ordre A->B->C->D, memes formes) :")
    print("  taux_ABCD=0.00/0.00/0.00, terme dominant |A[C,D]| (0.743/1.083/0.870)")
