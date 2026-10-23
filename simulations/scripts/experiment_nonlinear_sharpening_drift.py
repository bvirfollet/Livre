"""Test de sharpening non linéaire sur la dérive hebbienne continue
(2026-10-15, proposition de Gémini, relayée par Bertrand).

Origine du diagnostic : le plafond `P_c≈0,14N` observé dans ce projet
(Expérience A', 2026-10-10) est une signature du régime de Hopfield
CLASSIQUE (1982, Amit-Gutfreund-Sompolinsky) -- il disparaît dans le
régime de Hopfield MODERNE/dense de Ramsauer et al. (2020, déjà analysé
le 2026-09-20 dans ce projet), où l'énergie quadratique
`E=-½x^TWx` est remplacée par une énergie de type `lse`/softmax,
donnant une capacité EXPONENTIELLE en `d`, pas linéaire. La dérive
hebbienne de ce projet (`ż=-z+W_hebb·z+λH·z`, `W_hebb·z=Σ_kξ_k(ξ_k†z)`)
est restée dans le régime LINÉAIRE classique -- c'est précisément le
"bug de design de la fonction de mise à jour" que Bertrand soupçonne.

**Précision mathématique, vérifiée avant de lancer le test** : la
paramétrisation proposée (`w_k(t)=softmax(β·Re(a_k(t)))`,
`F_hebb(z)=Σ_kw_k(t)ξ_k`) ne redonne PAS exactement le terme linéaire
`W_hebb·z` à `β→0` -- `softmax(0·a)` est UNIFORME (`w_k=1/4` pour
chaque `k`, quel que soit `z`), pas proportionnelle à `a_k` comme le
terme hebbien original. La continuité "β→0 retrouve le régime
linéaire à 0%" affirmée dans la proposition n'est donc PAS garantie
par construction -- vérifiée empiriquement ci-dessous, pas supposée.
Le vrai régime linéaire (`W_hebb·z`, déjà testé, 0% de succès) est
inclus comme référence séparée, pas comme limite `β→0` de cette
famille.

Protocole (substrat = cas pathologique déjà établi, `r=0`, recouvrement
max `0,80`, formes corrigées non dégénérées, grille `20×20`) :
`ż(t)=-z(t)+F_hebb(z(t);β)+λ·H_learned·z(t)`, `H_learned` RÉENTRAÎNÉ à
chaque `β` (perte de flux Spike 2 + diagonale nulle), balayage
`β∈{0,5 ; 2 ; 5 ; 10 ; 20}` + référence linéaire pure (`W_hebb·z`,
sans aucun sharpening).

PORTÉE : réutilise `build_shapes_at_offset`/`build_h_learned_zero_diag`/
  le mécanisme d'évaluation `K_ana+période réfractaire+γ_select`
  (déjà validés) -- nouveauté : `F_hebb` sharpé remplaçant `W_hebb·z`
  dans la dérive continue (entraînement ET évaluation).
"""
import math
import sys

import torch

sys.path.insert(0, ".")
from scripts.experiment_learn_chiral_flux_loss_confirmatory import build_shapes_at_offset
from scripts.experiment_measure_b_hebbian_sequence_kana import build_w_hebb_sym
from scripts.experiment_learn_chiral_transport import D_HEAD
from scripts.experiment_learn_chiral_zero_diag import build_h_learned_zero_diag

BETA_VALUES = [0.5, 2.0, 5.0, 10.0, 20.0]


def f_hebb_sharpened(z, xis_stack, beta):
    """xis_stack: (K,N) complexe. Retourne F_hebb(z)=Σ_k w_k·ξ_k,
    w_k=softmax(β·Re(a_k)), a_k=ξ_k†z (produit scalaire complexe)."""
    a = xis_stack.conj() @ z  # (K,) complexe
    weights = torch.softmax(beta * a.real, dim=0)  # (K,) reel
    return weights.to(torch.complex128) @ xis_stack  # (N,)


def flux_loss_sharpened(xis, xis_stack, h_learned, lam, beta, dt_small, n_steps, lambda_leak):
    n = len(xis)
    total_loss = 0.0
    for depart_idx in range(n - 1):
        cible_idx = depart_idx + 1
        z = xis[depart_idx].clone()
        for _ in range(n_steps):
            z_dot = -z + f_hebb_sharpened(z, xis_stack, beta) + lam * (h_learned @ z)
            align = -(z_dot.conj() @ xis[cible_idx]).real
            leak = 0.0
            for j in range(n):
                if j != depart_idx and j != cible_idx:
                    leak = leak + (z_dot.conj() @ xis[j]).abs() ** 2
            total_loss = total_loss + align + lambda_leak * leak
            z = z + dt_small * z_dot
    return total_loss / ((n - 1) * n_steps)


def train_sharpened(xis, xis_stack, lam, beta, train_seed, n_epochs, dt_small_train,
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
        loss = flux_loss_sharpened(xis, xis_stack, h_learned, lam, beta, dt_small_train,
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


def relax_eval_sharpened(z0, xis_stack, h_learned, lam, beta, k0, gamma_time, gamma_select,
                          dt_small, n_steps, xis, seed, refractory_steps):
    gen = torch.Generator().manual_seed(seed)
    z = z0.clone()
    events = []
    steps_since_collapse = refractory_steps
    for step in range(n_steps):
        z_dot = -z + f_hebb_sharpened(z, xis_stack, beta) + lam * (h_learned @ z)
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
    w_hebb_linear = build_w_hebb_sym(xis)

    print("=== Sharpening non lineaire de la derive hebbienne -- cas r=0 (echec etabli) ===\n")

    print("--- Verification prealable : w_k(beta->0) vs regime lineaire ---")
    z_test = xis[0].clone()
    for beta_test in [0.01, 0.5, 2.0, 20.0]:
        a = xis_stack.conj() @ z_test
        w = torch.softmax(beta_test * a.real, dim=0)
        print(f"  beta={beta_test:5.2f}  a_k(Re)={[round(x,3) for x in a.real.tolist()]}  "
              f"w_k={[round(x,3) for x in w.tolist()]}")
    print()

    for beta in BETA_VALUES:
        print(f"--- beta={beta} ---")
        for train_seed in range(n_train_seeds):
            h_learned, a_final, losses = train_sharpened(
                xis, xis_stack, lam, beta, train_seed, n_epochs, dt_small_train, n_steps_train, lr)
            oks = []
            for eval_seed in range(n_eval_seeds):
                events = relax_eval_sharpened(xis[0], xis_stack, h_learned, lam, beta, k0_eval,
                                               gamma_time_eval, gamma_select_eval, dt_small_eval,
                                               n_steps_eval, xis, seed=eval_seed,
                                               refractory_steps=refractory_steps_eval)
                seq = "".join(names[i] for _, i in events[:4])
                oks.append(seq == "ABCD")
            rate = sum(oks) / len(oks)
            print(f"  train_seed={train_seed}  loss_finale={losses[-1]:.4f}  taux_ABCD={rate:.2f}")
        print()

    print("Reference deja etablie : regime lineaire pur (W_hebb.z, Spike 2/3), taux_ABCD=0.00")
