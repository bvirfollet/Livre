"""Perte contrastive + diagonale LIBRE sur la matrice antisymétrique
apprise (2026-10-16, question de Bertrand : la contrainte de diagonale
nulle, imposée depuis Spike 1b par analogie avec `W_hebb`, a-t-elle
elle-même contribué aux échecs répétés d'aujourd'hui ?).

Rappel historique : Spike 1 (diagonale LIBRE) avait produit
`|A[B,B]|≈73` (interprété comme un "vortex local fermé"). Spike 1b
(diagonale forcée à zéro) avait échoué de la même manière, juste
déplacée sur une autre paire (`|A[C,D]|≈17`) -- la preuve que la
diagonale nulle corrigeait quoi que ce soit n'a donc jamais été
solide, seulement présumée par analogie avec `W_hebb`.

Une diagonale non nulle sur une matrice anti-hermitienne est
nécessairement PUREMENT IMAGINAIRE (`iω_k`, automatique) -- un terme
de PRÉCESSION DE PHASE LOCALE par nœud, qui ne nécessite aucun échange
avec les autres. Hypothèse de Bertrand : ce pourrait être exactement
le signal temporel interne manquant aux tentatives de gating
différentiable d'aujourd'hui (qui ne disposaient que du recouvrement
avec l'état, jamais d'une horloge).

Ce test isole UNE SEULE variable : la contrainte de diagonale,
retirée, sur le meilleur résultat du jour (perte contrastive,
`β_loss=20`, qui avait donné une matrice quasi uniforme mais toujours
`taux=0,00` avec diagonale nulle).

PORTÉE : réutilise `build_h_learned` (diagonale libre, Spike 1)/
  `relax_eval` (déjà validés) -- nouveauté : perte contrastive
  appliquée SANS la contrainte de diagonale nulle.
"""
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, ".")
from scripts.experiment_learn_chiral_flux_loss_confirmatory import build_shapes_at_offset
from scripts.experiment_measure_b_hebbian_sequence_kana import build_w_hebb_sym
from scripts.experiment_learn_chiral_transport import relax_eval, D_HEAD, build_h_learned

BETA_LOSS = 20.0


def contrastive_loss_free_diag(xis, w_hebb, h_learned, lam, beta_loss, dt_small, n_steps):
    n = len(xis)
    xis_stack = torch.stack(xis)
    total_loss = 0.0
    for depart_idx in range(n - 1):
        cible_idx = depart_idx + 1
        z = xis[depart_idx].clone()
        for _ in range(n_steps):
            z_dot = -z + (w_hebb @ z) + lam * (h_learned @ z)
            scores = (xis_stack.conj() @ z_dot).real
            log_probs = F.log_softmax(beta_loss * scores, dim=0)
            total_loss = total_loss - log_probs[cible_idx]
            z = z + dt_small * z_dot
    return total_loss / ((n - 1) * n_steps)


def train_one(xis, w_hebb, lam, train_seed, n_epochs, dt_small_train, n_steps_train, lr,
              beta_loss=BETA_LOSS, max_grad_norm=1.0):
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
        h_learned = build_h_learned(shapes_stack, q_proj, k_proj)
        loss = contrastive_loss_free_diag(xis, w_hebb, h_learned, lam, beta_loss,
                                           dt_small_train, n_steps_train)
        loss.backward()
        q_proj.grad = q_proj.grad.resolve_conj()
        k_proj.grad = k_proj.grad.resolve_conj()
        torch.nn.utils.clip_grad_norm_([q_proj, k_proj], max_norm=max_grad_norm)
        optimizer.step()
        losses.append(loss.item())

    with torch.no_grad():
        h_learned_final = build_h_learned(shapes_stack, q_proj, k_proj)
    return h_learned_final, losses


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

    shapes = build_shapes_at_offset(0.0)
    xis = [z / z.norm() for z in shapes]
    w_hebb = build_w_hebb_sym(xis)

    print("=== Perte contrastive, diagonale LIBRE -- cas r=0 ===\n")

    for train_seed in range(n_train_seeds):
        h_learned, losses = train_one(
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
        diag = h_learned.diag()
        print(f"  diagonale de H_learned (4 premiers termes, Im) : "
              f"{[round(x,4) for x in diag[:4].imag.tolist()]}")
        print("  Matrice |H_learned[t,s]| (4x4, restreinte aux motifs) :")
        xis_stack = torch.stack(xis)
        h_proj = xis_stack.conj() @ (h_learned @ xis_stack.T)
        for t in range(4):
            print("   ", [round(h_proj[t, s].abs().item(), 3) for s in range(4)])

    print("\nReference (diagonale nulle, meme perte contrastive, beta=20) :")
    print("  taux=0.00, matrice quasi uniforme (0.09-0.57)")
