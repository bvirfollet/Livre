"""Spike 4 -- même perte isolée que Spike 3 (`H_learned·z(t)`,
diagonale nulle), mais apprentissage d'un CYCLE fermé A→B→C→D→A au lieu
d'une chaîne ouverte A→B→C→D (2026-10-14, hypothèse de Bertrand).

Motivation physique : le fil "orbite de Lie discrète" de cette session
(2026-10-10) a montré qu'un générateur construit sur un groupe CYCLIQUE
fini exact (`L_vrai=i·log(P)`, rotation `C4`) transporte un état
localisé SANS dispersion (spectre équidistant, racines de l'unité) --
alors que la chaîne OUVERTE à 4 sites testée ensuite (2026-10-10,
section "Transport séquentiel") a un spectre `2cos(kπ/5)` non
équidistant, provoquant une dispersion balistique du paquet d'onde
(fuite prématurée vers les nœuds suivants avant que le nœud courant ne
domine). Hypothèse testée ici : apprendre un cycle fermé (A→B→C→D→A,
4 transitions au lieu de 3) devrait favoriser un spectre plus proche
d'un opérateur de décalage circulant (valeurs propres équidistantes sur
le cercle unité) qu'une chaîne ouverte, et donc réduire le défaut déjà
diagnostiqué (raccourci B↔D dominant, A sous-connecté) -- à vérifier,
pas supposé.

PORTÉE : réutilise `build_shapes_at_offset`/`build_h_learned_zero_diag`/
  `relax_eval` (déjà validés) -- nouveauté : la liste de transitions
  couvertes par la perte (cycle fermé au lieu de chaîne ouverte).
"""
import sys

import torch

sys.path.insert(0, ".")
from scripts.experiment_learn_chiral_flux_loss_confirmatory import build_shapes_at_offset
from scripts.experiment_measure_b_hebbian_sequence_kana import build_w_hebb_sym
from scripts.experiment_learn_chiral_transport import relax_eval, D_HEAD
from scripts.experiment_learn_chiral_zero_diag import build_h_learned_zero_diag


def flux_loss_isolated_transitions(xis, w_hebb, h_learned, lam, dt_small, n_steps, lambda_leak,
                                     transitions):
    n = len(xis)
    total_loss = 0.0
    for depart_idx, cible_idx in transitions:
        z = xis[depart_idx].clone()
        for _ in range(n_steps):
            z_dot = -z + (w_hebb @ z) + lam * (h_learned @ z)
            v_chiral = h_learned @ z
            align = -(v_chiral.conj() @ xis[cible_idx]).real
            leak = 0.0
            for j in range(n):
                if j != depart_idx and j != cible_idx:
                    leak = leak + (v_chiral.conj() @ xis[j]).abs() ** 2
            total_loss = total_loss + align + lambda_leak * leak
            z = z + dt_small * z_dot
    return total_loss / (len(transitions) * n_steps)


def train_one(xis, w_hebb, lam, train_seed, n_epochs, dt_small_train, n_steps_train,
              lambda_leak, lr, transitions):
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
        loss = flux_loss_isolated_transitions(xis, w_hebb, h_learned, lam, dt_small_train,
                                                n_steps_train, lambda_leak, transitions)
        loss.backward()
        q_proj.grad = q_proj.grad.resolve_conj()
        k_proj.grad = k_proj.grad.resolve_conj()
        torch.nn.utils.clip_grad_norm_([q_proj, k_proj], max_norm=1.0)
        optimizer.step()
        losses.append(loss.item())

    with torch.no_grad():
        h_learned_final, a_final = build_h_learned_zero_diag(shapes_stack, q_proj, k_proj)
    return h_learned_final, a_final, losses


if __name__ == "__main__":
    names = ["A", "B", "C", "D"]
    lam = 2.0 + 0.0j
    dt_small_train, n_steps_train = 0.05, 24
    lambda_leak = 1.0
    n_epochs = 400
    lr = 0.005
    k0_eval, gamma_time_eval, gamma_select_eval = 50.0, 8.0, 8.0
    refractory_steps_eval = 50
    dt_small_eval, n_steps_eval = 0.02, 3000
    n_eval_seeds = 20

    transitions_cycle = [(0, 1), (1, 2), (2, 3), (3, 0)]  # A->B->C->D->A

    r_test = 0.0
    shapes = build_shapes_at_offset(r_test)
    xis = [z / z.norm() for z in shapes]
    w_hebb = build_w_hebb_sym(xis)

    print(f"=== Spike 4 -- perte isolee sur cycle ferme A->B->C->D->A, r={r_test} ===\n")

    for train_seed in range(3):
        h_learned_final, a_final, losses = train_one(
            xis, w_hebb, lam, train_seed, n_epochs, dt_small_train, n_steps_train,
            lambda_leak, lr, transitions_cycle)
        with torch.no_grad():
            oks_4 = []
            closes_cycle = []
            for eval_seed in range(n_eval_seeds):
                events = relax_eval(xis[0], w_hebb, h_learned_final, lam, k0_eval,
                                     gamma_time_eval, gamma_select_eval, dt_small_eval,
                                     n_steps_eval, xis, seed=eval_seed,
                                     refractory_steps=refractory_steps_eval)
                seq5 = "".join(names[i] for _, i in events[:5])
                oks_4.append(seq5[:4] == "ABCD")
                closes_cycle.append(len(seq5) >= 5 and seq5[4] == "A")
            rate4 = sum(oks_4) / len(oks_4)
            rate_cycle = sum(closes_cycle) / len(closes_cycle)
        print(f"  train_seed={train_seed}  loss_initiale={losses[0]:.4f}  "
              f"loss_finale={losses[-1]:.4f}  "
              f"taux_ABCD={rate4:.2f}  taux_cycle_ferme(ABCDA)={rate_cycle:.2f}")
        print("    Matrice A (|A[t,s]|):")
        for t in range(4):
            row = "  ".join(f"{a_final[t,s].abs().item():7.3f}" for s in range(4))
            print(f"      de {names[t]} : {row}")

    print("\nReferences deja etablies (r=0,0) :")
    print("  Spike 2 (perte sur z_dot complet, chaine ouverte) : taux ABCD 0.00/0.00/0.00")
    print("  Spike 3 (perte isolee H.z, chaine ouverte)        : taux ABCD 0.00/0.00/0.00")
