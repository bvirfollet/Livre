"""Test 1 -- sharpening CINÉTIQUE sur le flux chiral (2026-10-15,
proposition de Gémini, après l'échec du sharpening statique).

Diagnostic de l'échec précédent (`experiment_nonlinear_sharpening_drift.py`) :
sharper l'attention sur la POSITION statique (`a_k=Re⟨ξ_k,z⟩`) verrouille
l'état sur son propre attracteur courant (`a_courant` est toujours le
maximum trivial tant qu'on n'a pas bougé) -- l'opposé de ce qu'exige un
transport séquentiel.

Correctif testé : sharper sur la DIRECTION DU FLUX plutôt que sur la
position -- `a_k(t)=Re⟨ξ_k,H_learned·z(t)⟩`, `w_k(t)=softmax(β·a_k(t))`.

**Propriété mathématique EXACTE (vérifiée avant tout entraînement, pas
approximative)** : `H_learned` est anti-hermitien par construction
(`A=S-S†`) -- pour tout état `z`, `Re(z†H_learned z)=0` EXACTEMENT
(`z†Hz` est purement imaginaire pour `H` anti-hermitien : `(z†Hz)*=
z†H†z=-z†Hz`). Donc quand `z≈ξ_courant`, `a_courant(t)≈Re(z†Hz)≈0` --
**l'attracteur courant s'auto-exclut structurellement de la
compétition**, indépendamment de ce que `H_learned` a appris (vérifié
numériquement sur un `H_learned` aléatoire NON entraîné : `Re(z†Hz)`
de l'ordre de `10⁻¹⁸`, bruit machine).

Dynamique complète : `ż(t)=-z(t)+F_hebb_cinetique(z(t))+λ·H_learned·z(t)`
-- `F_hebb_cinetique` remplace le terme de récupération (statique ou
sharpé-statique, les deux déjà infirmés) ; le terme `λH_learned·z`
reste l'injection chirale proprement dite (inchangé).

PORTÉE : réutilise `build_shapes_at_offset`/`build_h_learned_zero_diag`
  (déjà validés) -- nouveauté : `F_hebb` basé sur le flux plutôt que
  sur la position.
"""
import math
import sys

import torch

sys.path.insert(0, ".")
from scripts.experiment_learn_chiral_flux_loss_confirmatory import build_shapes_at_offset
from scripts.experiment_learn_chiral_transport import D_HEAD
from scripts.experiment_learn_chiral_zero_diag import build_h_learned_zero_diag

BETA_VALUES = [0.5, 2.0, 5.0, 10.0, 20.0]


def f_hebb_kinetic(z, xis_stack, h_learned, beta):
    flow = h_learned @ z
    a = (xis_stack.conj() @ flow).real  # (K,) reel, Re<xi_k, H z>
    weights = torch.softmax(beta * a, dim=0)
    return weights.to(torch.complex128) @ xis_stack


def flux_loss_kinetic(xis, xis_stack, h_learned, lam, beta, dt_small, n_steps, lambda_leak):
    n = len(xis)
    total_loss = 0.0
    for depart_idx in range(n - 1):
        cible_idx = depart_idx + 1
        z = xis[depart_idx].clone()
        for _ in range(n_steps):
            f_h = f_hebb_kinetic(z, xis_stack, h_learned, beta)
            z_dot = -z + f_h + lam * (h_learned @ z)
            align = -(z_dot.conj() @ xis[cible_idx]).real
            leak = 0.0
            for j in range(n):
                if j != depart_idx and j != cible_idx:
                    leak = leak + (z_dot.conj() @ xis[j]).abs() ** 2
            total_loss = total_loss + align + lambda_leak * leak
            z = z + dt_small * z_dot
    return total_loss / ((n - 1) * n_steps)


def train_kinetic(xis, xis_stack, lam, beta, train_seed, n_epochs, dt_small_train,
                   n_steps_train, lr, lambda_leak=1.0, max_grad_norm=1.0):
    torch.manual_seed(train_seed)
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
        h_learned, a = build_h_learned_zero_diag(xis_stack, q_proj, k_proj)
        loss = flux_loss_kinetic(xis, xis_stack, h_learned, lam, beta, dt_small_train,
                                  n_steps_train, lambda_leak)
        loss.backward()
        q_proj.grad = q_proj.grad.resolve_conj()
        k_proj.grad = k_proj.grad.resolve_conj()
        torch.nn.utils.clip_grad_norm_([q_proj, k_proj], max_norm=max_grad_norm)
        optimizer.step()
        losses.append(loss.item())

    with torch.no_grad():
        h_learned_final, a_final = build_h_learned_zero_diag(xis_stack, q_proj, k_proj)
    return h_learned_final, a_final, losses


def relax_eval_kinetic(z0, xis_stack, h_learned, lam, beta, k0, gamma_time, gamma_select,
                        dt_small, n_steps, xis, seed, refractory_steps):
    gen = torch.Generator().manual_seed(seed)
    z = z0.clone()
    events = []
    steps_since_collapse = refractory_steps
    for step in range(n_steps):
        f_h = f_hebb_kinetic(z, xis_stack, h_learned, beta)
        z_dot = -z + f_h + lam * (h_learned @ z)
        z = z + dt_small * z_dot
        steps_since_collapse += 1
        if (step + 1) % 10 == 0 and z.norm().item() > 1e4:
            z = z / z.norm()
        overlaps_sq = torch.stack([(xi.conj() @ (z / z.norm())).abs() ** 2 for xi in xis])
        p_max = overlaps_sq.max().item()
        if steps_since_collapse > refractory_steps:
            rate = k0 * (p_max ** gamma_time)
            p_jump = 1.0 - math.exp(-rate * dt_small) if rate > 0 else 0.0
            if p_jump > 0 and torch.rand((), generator=gen).item() < p_jump:
                sharp = overlaps_sq.clamp(min=1e-12) ** gamma_select
                probs = sharp / sharp.sum()
                drawn_idx = torch.multinomial(probs, 1, generator=gen).item()
                events.append((step * dt_small, drawn_idx))
                z = xis[drawn_idx].clone()
                steps_since_collapse = 0
    return events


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
    xis_stack = torch.stack(xis)

    print("=== Test 1 -- sharpening cinetique sur le flux chiral -- cas r=0 ===\n")

    for beta in BETA_VALUES:
        print(f"--- beta={beta} ---")
        for train_seed in range(n_train_seeds):
            h_learned, a_final, losses = train_kinetic(
                xis, xis_stack, lam, beta, train_seed, n_epochs, dt_small_train,
                n_steps_train, lr)
            oks = []
            for eval_seed in range(n_eval_seeds):
                events = relax_eval_kinetic(xis[0], xis_stack, h_learned, lam, beta, k0_eval,
                                             gamma_time_eval, gamma_select_eval, dt_small_eval,
                                             n_steps_eval, xis, seed=eval_seed,
                                             refractory_steps=refractory_steps_eval)
                seq = "".join(names[i] for _, i in events[:4])
                oks.append(seq == "ABCD")
            rate = sum(oks) / len(oks)
            print(f"  train_seed={train_seed}  loss_finale={losses[-1]:.4f}  taux_ABCD={rate:.2f}")
        print()

    print("References deja etablies (r=0) :")
    print("  lineaire pur (W_hebb.z)             : taux_ABCD=0.00")
    print("  sharpening statique (position)      : taux_ABCD=0.00-0.05")
