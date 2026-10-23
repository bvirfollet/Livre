"""Spike 3 -- perte de flux ciblée sur le terme d'injection chirale
SEUL (`H_learned·z(t)`), pas sur `ż(t)` complet (2026-10-14, proposition
de Gémini après le diagnostic du protocole confirmatoire).

Diagnostic qui motive ce correctif : la perte de flux de Spike 2
(`ż=-z+W_hebb·z+λH·z`) échouait net en fort recouvrement (`r≤0,5`,
taux proche de 0, pertes finales divergentes entre graines 1,44-2,34)
-- parce qu'à fort recouvrement, le recouvrement PASSIF
`⟨ξ_départ,ξ_j⟩` (pur effet géométrique de fond, rien à voir avec
`H_learned`) est structurellement non nul. La perte précédente exigeait
l'impossible : annuler `ż` sur ces modes forçait `H_learned` à générer
des interférences destructives artificielles pour compenser la
géométrie spatiale de fond, détruisant le paysage d'optimisation.

Correctif : isoler le flux chiral ACTIF du fond statique -- définir
alignement et fuite sur le seul vecteur `v_chiral(t)=H_learned·z(t)`
(pas sur `ż(t)` complet, qui mélange le fond `W_hebb` passif avec
l'injection apprise) :
  - alignement : `-Re⟨H_learned·z(t),ξ_cible⟩`
  - fuite : `Σ_{j∉{départ,cible}} |⟨H_learned·z(t),ξ_j⟩|²`
  - diagonale de `A` maintenue à zéro exact (inchangé).

Même intégrateur à fuite pour faire évoluer `z(t)` dans le temps
(`ż=-z+W_hebb·z+λH·z`, évolution physique inchangée -- seule la perte
change de cible).

Test ciblé au niveau le plus dur (`r=0,0`, chevauchement maximal),
3 graines d'init -- vérifie si le paysage de perte se débloque.

PORTÉE : réutilise `build_shapes_at_offset`/`build_h_learned_zero_diag`/
  `relax_eval` (déjà validés) -- nouveauté : la cible de la perte.
"""
import sys

import torch

sys.path.insert(0, ".")
from scripts.experiment_learn_chiral_flux_loss_confirmatory import build_shapes_at_offset
from scripts.experiment_measure_b_hebbian_sequence_kana import build_w_hebb_sym
from scripts.experiment_learn_chiral_transport import relax_eval, D_HEAD
from scripts.experiment_learn_chiral_zero_diag import build_h_learned_zero_diag


def flux_loss_isolated(xis, w_hebb, h_learned, lam, dt_small, n_steps, lambda_leak):
    n = len(xis)
    total_loss = 0.0
    for depart_idx in range(n - 1):
        cible_idx = depart_idx + 1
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
    return total_loss / ((n - 1) * n_steps)


def train_one(xis, w_hebb, lam, train_seed, n_epochs, dt_small_train, n_steps_train,
              lambda_leak, lr):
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
        loss = flux_loss_isolated(xis, w_hebb, h_learned, lam, dt_small_train, n_steps_train,
                                    lambda_leak)
        loss.backward()
        q_proj.grad = q_proj.grad.resolve_conj()
        k_proj.grad = k_proj.grad.resolve_conj()
        # sans le terme -z dans la cible, H_learned.z n'est plus borne par
        # l'intermediaire de la fuite -z de l'integrateur -- instabilite
        # numerique constatee a lr=0.05 (loss oscillant jusqu'a 394),
        # corrigee par lr plus bas + clipping de gradient (verifie stable
        # avant de lancer ce run, cf. smoke-test 2026-10-14)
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

    r_test = 0.0
    shapes = build_shapes_at_offset(r_test)
    xis = [z / z.norm() for z in shapes]
    w_hebb = build_w_hebb_sym(xis)

    print(f"=== Spike 3 -- perte ciblee sur H_learned.z(t), test au niveau le plus dur r={r_test} ===\n")

    for train_seed in range(3):
        h_learned_final, a_final, losses = train_one(
            xis, w_hebb, lam, train_seed, n_epochs, dt_small_train, n_steps_train,
            lambda_leak, lr)
        with torch.no_grad():
            oks = []
            for eval_seed in range(n_eval_seeds):
                events = relax_eval(xis[0], w_hebb, h_learned_final, lam, k0_eval,
                                     gamma_time_eval, gamma_select_eval, dt_small_eval,
                                     n_steps_eval, xis, seed=eval_seed,
                                     refractory_steps=refractory_steps_eval)
                seq = "".join(names[i] for _, i in events[:4])
                oks.append(seq == "ABCD")
            rate = sum(oks) / len(oks)
        print(f"  train_seed={train_seed}  loss_initiale={losses[0]:.4f}  "
              f"loss_finale={losses[-1]:.4f}  taux_succes={rate:.2f}")
        print("    Matrice A (|A[t,s]|):")
        for t in range(4):
            row = "  ".join(f"{a_final[t,s].abs().item():7.3f}" for s in range(4))
            print(f"      de {names[t]} : {row}")

    print("\nReferences deja etablies (r=0,0, protocole confirmatoire Spike 2) :")
    print("  Spike 2 (perte sur z_dot complet) : taux 0.00/0.00/0.00 (3 graines)")
