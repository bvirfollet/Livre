"""Spike 2 -- perte de flux cinétique intégrée, diagonale de A nulle
(2026-10-14, proposition de Gémini après le diagnostic scellé des
Spikes 1/1b : ni le recouvrement géométrique entre formes, ni la
contrainte de diagonale, n'étaient la cause de l'échec -- c'est la
perte à horizon fixe (`1-recouvrement` à `t≈0,6` seul) qui laisse le
gradient converger vers un minimum dégénéré où B/C/D s'enchevêtrent et
A reste sous-connecté).

Nouvelle perte, intégrée sur une fenêtre courte `t∈[0;1,2]`
(`dt_small=0,05`, `n_steps=24`), à chaque pas de la fenêtre et pour
chacune des 3 transitions connues (A->B, B->C, C->D) :
  - terme d'alignement : `-Re<ż(t),ξ_cible>` (minimiser ce terme
    maximise le flux réel orienté vers la cible, pas seulement le
    recouvrement final ponctuel).
  - terme de fuite : `Σ_{j∉{départ,cible}} |<ż(t),ξ_j>|²` (pénalise
    explicitement tout flux vers les nœuds hors transition -- absent
    de la perte Spike 1/1b, qui ne regardait jamais où allait le flux
    PARASITE).
  - diagonale de `A` maintenue à zéro exact (même masque que Spike 1b).

`ż(t)=-z(t)+W_hebb·z(t)+λ·H_learned·z(t)` -- dérivée EXACTE de
l'intégrateur à fuite (pas une différence finie), réutilisée aussi pour
l'étape d'Euler qui avance `z`.

PORTÉE : réutilise `build_disjoint_shapes`/`build_w_hebb_sym`/
  `relax_eval`/`build_h_learned_zero_diag` (tous déjà validés) --
  nouveauté : la fonction de perte elle-même (Spike 2).
"""
import math
import sys

import torch

sys.path.insert(0, ".")
from scripts.experiment_disjoint_shapes_chiral import build_disjoint_shapes
from scripts.experiment_measure_b_hebbian_sequence_kana import build_w_hebb_sym
from scripts.experiment_learn_chiral_transport import relax_eval, D_HEAD
from scripts.experiment_learn_chiral_zero_diag import build_h_learned_zero_diag


def flux_loss(xis, w_hebb, h_learned, lam, dt_small, n_steps, lambda_leak):
    n = len(xis)
    total_loss = 0.0
    for depart_idx in range(n - 1):
        cible_idx = depart_idx + 1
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
    return total_loss / ((n - 1) * n_steps)


if __name__ == "__main__":
    torch.manual_seed(0)
    names = ["A", "B", "C", "D"]
    shapes = build_disjoint_shapes()
    xis = [z / z.norm() for z in shapes]
    shapes_stack = torch.stack(xis)
    n_nodes = xis[0].shape[0]
    w_hebb = build_w_hebb_sym(xis)

    lam = 2.0 + 0.0j
    dt_small_train, n_steps_train = 0.05, 24  # fenetre t in [0, 1.2]
    lambda_leak = 1.0
    n_epochs = 400

    gen_init = torch.Generator().manual_seed(0)
    q_proj = (torch.randn(D_HEAD, n_nodes, generator=gen_init, dtype=torch.float64) +
              1j * torch.randn(D_HEAD, n_nodes, generator=gen_init, dtype=torch.float64)
              ).to(torch.complex128) * 0.1
    k_proj = (torch.randn(D_HEAD, n_nodes, generator=gen_init, dtype=torch.float64) +
              1j * torch.randn(D_HEAD, n_nodes, generator=gen_init, dtype=torch.float64)
              ).to(torch.complex128) * 0.1
    q_proj.requires_grad_(True)
    k_proj.requires_grad_(True)
    optimizer = torch.optim.Adam([q_proj, k_proj], lr=0.05)

    print("=== Spike 2 -- perte de flux cinetique integree, diagonale nulle ===")
    print(f"formes disjointes, d_head={D_HEAD}, lambda={lam}, "
          f"fenetre=[0,{dt_small_train*n_steps_train:.2f}], lambda_leak={lambda_leak}, "
          f"{n_epochs} epochs\n")

    for epoch in range(n_epochs):
        optimizer.zero_grad()
        h_learned, a = build_h_learned_zero_diag(shapes_stack, q_proj, k_proj)
        loss = flux_loss(xis, w_hebb, h_learned, lam, dt_small_train, n_steps_train, lambda_leak)
        loss.backward()
        q_proj.grad = q_proj.grad.resolve_conj()
        k_proj.grad = k_proj.grad.resolve_conj()
        optimizer.step()
        if epoch % 25 == 0 or epoch == n_epochs - 1:
            print(f"  epoch {epoch:4d}  loss={loss.item():.4f}")

    with torch.no_grad():
        h_learned_final, a_final = build_h_learned_zero_diag(shapes_stack, q_proj, k_proj)

    print("\n=== Matrice A apprise (diagonale forcee a 0) ===")
    print("        " + "  ".join(f"vers {n}" for n in names))
    for t in range(4):
        row = "  ".join(f"{a_final[t,s].abs().item():7.3f}" for s in range(4))
        print(f"  de {names[t]} : {row}")
    print(f"\nTrace(A) = {a_final.trace().item():.6f}  (doit etre exactement 0)")

    print("\n=== Evaluation sur le mecanisme complet ===")
    k0_eval, gamma_time_eval, gamma_select_eval = 50.0, 8.0, 8.0
    refractory_steps_eval = 50
    dt_small_eval, n_steps_eval = 0.02, 3000
    n_seeds_eval = 20

    with torch.no_grad():
        oks = []
        for seed in range(n_seeds_eval):
            events = relax_eval(xis[0], w_hebb, h_learned_final, lam, k0_eval, gamma_time_eval,
                                 gamma_select_eval, dt_small_eval, n_steps_eval, xis,
                                 seed=seed, refractory_steps=refractory_steps_eval)
            seq = "".join(names[i] for _, i in events[:4])
            oks.append(seq == "ABCD")
            if seed < 5:
                print(f"  graine {seed} : sequence={seq}  succes={seq=='ABCD'}")
        rate = sum(oks) / len(oks)

    print(f"\nTaux de succes (H_learned, perte de flux, {n_seeds_eval} graines) = {rate:.2f}")
    print("References deja etablies (formes disjointes) :")
    print("  W_seq a la main, sans gating : 0.00")
    print("  W_seq a la main, gate (mecanisme a 100%) : 1.00")
    print("  Spike 1 (diagonale libre, perte horizon fixe) : 0.00")
    print("  Spike 1b (diagonale nulle, perte horizon fixe) : 0.00")

    torch.save({"q_proj": q_proj.detach(), "k_proj": k_proj.detach(),
                "h_learned": h_learned_final, "a": a_final},
               "docs/results/learned_chiral_qk_flux_loss_2026-10-14.pt")
    print("\nSauvegarde : docs/results/learned_chiral_qk_flux_loss_2026-10-14.pt")
