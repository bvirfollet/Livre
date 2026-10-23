"""Remplacement de `W_hebb·z` (Hopfield classique, linéaire) par le
mécanisme de Ramsauer et al. (2020, Hopfield moderne/dense, capacité
exponentielle) dans la dynamique -- combiné à la perte CONTRASTIVE déjà
validée (2026-10-16, corrige la concentration du raccourci sans
débloquer le taux de succès).

Rappel du diagnostic qui motive ce test :
- `W_hebb·z` (linéaire) hérite de la diaphonie hebbienne classique
  (même mécanisme que le plafond `0,14N`, même si `P=4≪N` ici -- le
  mécanisme est présent, pas encore son seuil de rupture, cf.
  discussion Bertrand 2026-10-16).
- Remplacer `W_hebb·z` par un sharpening softmax STATIQUE SEUL
  (2026-10-15, "sharpening non linéaire de la dérive") a échoué --
  verrouillage sur l'attracteur courant (`a_courant≈1` trivialement).
- La perte CONTRASTIVE seule (2026-10-16) corrige la concentration du
  raccourci (matrice quasi uniforme à `β≥20`) mais ne débloque pas le
  taux de succès -- cohérent avec l'hypothèse que le verrou est la
  dynamique, pas la perte.

Ce test combine les deux corrections validées séparément : dynamique
Ramsauer (`F_hebb(z)=Σ_kξ_k·softmax(β_dyn·Re⟨ξ_k,z⟩)`, capacité
exponentielle) + perte contrastive (`score_k=Re⟨ż,ξ_k⟩`,
`-log_softmax(β_loss·score)_cible`) -- jamais testée en combinaison.

PORTÉE : réutilise `build_shapes_at_offset`/`build_h_learned_zero_diag`
  (déjà validés) -- nouveauté : dynamique Ramsauer + perte contrastive
  simultanées.
"""
import math
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, ".")
from scripts.experiment_learn_chiral_flux_loss_confirmatory import build_shapes_at_offset
from scripts.experiment_learn_chiral_transport import D_HEAD
from scripts.experiment_learn_chiral_zero_diag import build_h_learned_zero_diag

BETA_DYN_VALUES = [2.0, 5.0, 10.0, 20.0]
BETA_LOSS = 20.0


def f_hebb_ramsauer(z, xis_stack, beta_dyn):
    a = (xis_stack.conj() @ z).real
    w = torch.softmax(beta_dyn * a, dim=0)
    return w.to(torch.complex128) @ xis_stack


def contrastive_loss_ramsauer(xis, xis_stack, h_learned, lam, beta_dyn, beta_loss, dt_small,
                               n_steps):
    n = len(xis)
    total_loss = 0.0
    for depart_idx in range(n - 1):
        cible_idx = depart_idx + 1
        z = xis[depart_idx].clone()
        for _ in range(n_steps):
            f_h = f_hebb_ramsauer(z, xis_stack, beta_dyn)
            z_dot = -z + f_h + lam * (h_learned @ z)
            scores = (xis_stack.conj() @ z_dot).real
            log_probs = F.log_softmax(beta_loss * scores, dim=0)
            total_loss = total_loss - log_probs[cible_idx]
            z = z + dt_small * z_dot
    return total_loss / ((n - 1) * n_steps)


def train_one(xis, xis_stack, lam, beta_dyn, beta_loss, train_seed, n_epochs, dt_small_train,
              n_steps_train, lr, max_grad_norm=1.0):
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
        loss = contrastive_loss_ramsauer(xis, xis_stack, h_learned, lam, beta_dyn, beta_loss,
                                          dt_small_train, n_steps_train)
        loss.backward()
        q_proj.grad = q_proj.grad.resolve_conj()
        k_proj.grad = k_proj.grad.resolve_conj()
        torch.nn.utils.clip_grad_norm_([q_proj, k_proj], max_norm=max_grad_norm)
        optimizer.step()
        losses.append(loss.item())

    with torch.no_grad():
        h_learned_final, a_final = build_h_learned_zero_diag(xis_stack, q_proj, k_proj)
    return h_learned_final, a_final, losses


def relax_eval_ramsauer(z0, xis_stack, h_learned, lam, beta_dyn, k0, gamma_time, gamma_select,
                         dt_small, n_steps, xis, seed, refractory_steps):
    gen = torch.Generator().manual_seed(seed)
    z = z0.clone()
    events = []
    steps_since_collapse = refractory_steps
    for step in range(n_steps):
        f_h = f_hebb_ramsauer(z, xis_stack, beta_dyn)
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

    print("=== Dynamique Ramsauer + perte contrastive -- cas r=0 ===\n")

    for beta_dyn in BETA_DYN_VALUES:
        print(f"--- beta_dyn={beta_dyn} (beta_loss={BETA_LOSS} fixe) ---")
        for train_seed in range(n_train_seeds):
            h_learned, a_final, losses = train_one(
                xis, xis_stack, lam, beta_dyn, BETA_LOSS, train_seed, n_epochs,
                dt_small_train, n_steps_train, lr)
            oks = []
            for eval_seed in range(n_eval_seeds):
                events = relax_eval_ramsauer(xis[0], xis_stack, h_learned, lam, beta_dyn,
                                              k0_eval, gamma_time_eval, gamma_select_eval,
                                              dt_small_eval, n_steps_eval, xis, seed=eval_seed,
                                              refractory_steps=refractory_steps_eval)
                seq = "".join(names[i] for _, i in events[:4])
                oks.append(seq == "ABCD")
            rate = sum(oks) / len(oks)
            print(f"  train_seed={train_seed}  loss_finale={losses[-1]:.4f}  taux_ABCD={rate:.2f}")
            print("    Matrice A:", [[round(a_final[t, s].abs().item(), 3) for s in range(4)]
                                       for t in range(4)])
        print()

    print("References deja etablies (r=0) :")
    print("  W_hebb lineaire + align/fuite               : taux=0.00")
    print("  W_hebb lineaire + perte contrastive          : taux=0.00 (raccourci corrige, pas le taux)")
    print("  Ramsauer seul + align/fuite (2026-10-15)     : taux=0.00 (verrouillage sur l'etat courant)")
