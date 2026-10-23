"""Perte d'alignement CONTRASTIVE (type InfoNCE) -- remplace align+fuite
par une compétition softmax explicite entre les 4 motifs (2026-10-16,
proposition de Bertrand : "si on pointe dans la bonne direction mais
qu'on arrive sur une figure à fort recouvrement, on a déjà l'impression
d'être arrivé" -- l'alignement brut `-Re⟨ż,ξ_cible⟩` est satisfait par
un recouvrement PASSIF, pas forcément par un travail actif de
`H_learned`).

Différence avec le sharpening de la dérive testé le 2026-10-15 (Test 1,
échec par verrouillage sur l'état courant) : ici on sharpe la PERTE
elle-même, pas la force d'attraction -- `H_learned` est toujours
entraîné via la même dynamique `ż=-z+W_hebb·z+λH·z` (isolé comme seule
variable testée), mais la perte devient :

  score_k(t) = Re⟨ż(t),ξ_k⟩
  perte(t)   = -log( exp(β·score_cible) / Σ_k exp(β·score_k) )

Force le score de la cible à DOMINER RELATIVEMENT les 3 autres, pas
seulement à être positif -- contrairement à `align+λ_leak·fuite`
(deux termes indépendants, pondérés arbitrairement).

PORTÉE : réutilise `build_shapes_at_offset`/`build_h_learned_zero_diag`/
  `relax_eval`/`build_w_hebb_sym` (déjà validés) -- nouveauté : la
  forme de la perte (contrastive, pas additive).
"""
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, ".")
from scripts.experiment_learn_chiral_flux_loss_confirmatory import build_shapes_at_offset
from scripts.experiment_measure_b_hebbian_sequence_kana import build_w_hebb_sym
from scripts.experiment_learn_chiral_transport import relax_eval, D_HEAD
from scripts.experiment_learn_chiral_zero_diag import build_h_learned_zero_diag

BETA_VALUES = [1.0, 5.0, 20.0, 50.0]


def contrastive_loss(xis, w_hebb, h_learned, lam, beta, dt_small, n_steps):
    n = len(xis)
    xis_stack = torch.stack(xis)
    total_loss = 0.0
    for depart_idx in range(n - 1):
        cible_idx = depart_idx + 1
        z = xis[depart_idx].clone()
        for _ in range(n_steps):
            z_dot = -z + (w_hebb @ z) + lam * (h_learned @ z)
            scores = (xis_stack.conj() @ z_dot).real  # (n,) reel
            log_probs = F.log_softmax(beta * scores, dim=0)
            total_loss = total_loss - log_probs[cible_idx]
            z = z + dt_small * z_dot
    return total_loss / ((n - 1) * n_steps)


def train_one(xis, w_hebb, lam, beta, train_seed, n_epochs, dt_small_train, n_steps_train, lr,
              max_grad_norm=1.0):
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
        loss = contrastive_loss(xis, w_hebb, h_learned, lam, beta, dt_small_train, n_steps_train)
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

    shapes = build_shapes_at_offset(0.0)
    xis = [z / z.norm() for z in shapes]
    w_hebb = build_w_hebb_sym(xis)

    print("=== Perte contrastive (InfoNCE) sur l'alignement -- cas r=0 ===\n")

    for beta in BETA_VALUES:
        print(f"--- beta={beta} ---")
        for train_seed in range(n_train_seeds):
            h_learned, a_final, losses = train_one(
                xis, w_hebb, lam, beta, train_seed, n_epochs, dt_small_train, n_steps_train, lr)
            oks = []
            for eval_seed in range(n_eval_seeds):
                events = relax_eval(xis[0], w_hebb, h_learned, lam, k0_eval, gamma_time_eval,
                                     gamma_select_eval, dt_small_eval, n_steps_eval, xis,
                                     seed=eval_seed, refractory_steps=refractory_steps_eval)
                seq = "".join(names[i] for _, i in events[:4])
                oks.append(seq == "ABCD")
            rate = sum(oks) / len(oks)
            print(f"  train_seed={train_seed}  loss_finale={losses[-1]:.4f}  taux_ABCD={rate:.2f}")
            print("    Matrice A (|A[t,s]|):", [[round(a_final[t, s].abs().item(), 3)
                                                   for s in range(4)] for t in range(4)])
        print()

    print("References deja etablies (r=0) : taux_ABCD=0.00 (align+fuite additifs, toutes variantes)")
