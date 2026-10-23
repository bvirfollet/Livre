"""Plan multi-dimensionnel de séparabilité -- Axe 1 : Phase (2026-10-15).

Suite de la session du 2026-10-14 (bug A≡C corrigé, trois hypothèses de
Gémini sur le raccourci B-D/C-D infirmées, protocole confirmatoire
Spike 2 établissant un régime de validité `r≥2,0`/recouvrement `≤0,16`
sur le SEUL axe testé jusqu'ici : recouvrement spatial booléen de
pixels). Reformulation de Bertrand, validée : le système ne fait pas de
mémorisation absolue, il opère un critère de SÉPARABILITÉ -- reste à
caractériser sur d'autres axes que le recouvrement spatial.

Axe 1 (Gémini) : deux motifs au support spatial IDENTIQUE (recouvrement
d'amplitude 100%) peuvent-ils être séparés par la seule PHASE ?

**Correction mathématique de Gémini, essentielle, appliquée avant tout
code** : un simple déphasage GLOBAL uniforme (`ξ_k=ξ_0·e^{iφ_k}`) ne
sépare RIEN -- `W_hebb=Σ_k ξ_kξ_k† = ξ_0ξ_0†` est invariant de jauge
`U(1)`, les 4 motifs produiraient littéralement le même attracteur
(vérifié algébriquement, pas supposé). La phase doit être DISTRIBUÉE
SPATIALEMENT pour séparer -- modes de vortex sur un anneau :
`ξ_k(r,θ)=ξ_0(r,θ)·e^{ikθ}` (moment angulaire discret `k`), qui
garantit `⟨ξ_j,ξ_k⟩=δ_{jk}` exactement sur un support 100% superposé.

**Vérifié numériquement avant tout entraînement** (discipline du
projet) : anneau `radius=5,0`, `thickness=2,0`, grille `20×20`, 48
pixels actifs, `k∈{0,1,2,3}` -- les 6 paires donnent `|⟨ξ_j,ξ_k⟩|=0,0000`
exact. L'orthogonalité prédite par Gémini tient au bit près sur la
discrétisation réelle, pas seulement dans le cas continu idéal.

Entraînement : perte de flux Spike 2 ORIGINALE (`ż` complet, pas la
version isolée de Spike 3 -- ce régime (orthogonalité parfaite) est
analogue au régime "disjoint" déjà validé à 0,95-1,00 pour Spike 2,
pas au régime de fort recouvrement où Spike 3 avait été introduite
pour corriger un problème qui ne se pose pas ici), diagonale de `A`
nulle (même convention que tout le fil QK† de cette session).

PORTÉE : réutilise `flux_loss`/`build_h_learned_zero_diag`/`relax_eval`
  (déjà validés) -- nouveauté : la construction des 4 "formes" comme
  modes de vortex d'un même anneau, pas 4 formes géométriques
  distinctes.
"""
import sys

import torch

sys.path.insert(0, ".")
from scripts.experiment_measure_b_circle_square import (
    build_circle_outline_shape, build_grid_coordinates_sized)
from scripts.experiment_measure_b_hebbian_sequence_kana import build_w_hebb_sym
from scripts.experiment_learn_chiral_transport import relax_eval, D_HEAD
from scripts.experiment_learn_chiral_flux_loss import flux_loss
from scripts.experiment_learn_chiral_zero_diag import build_h_learned_zero_diag

GRID_SIDE = 20


def build_vortex_tokens(k_values, radius=5.0, thickness=2.0, grid_side=GRID_SIDE):
    mask = build_circle_outline_shape(radius=radius, thickness=thickness, grid_side=grid_side)
    x_vals, y_vals = build_grid_coordinates_sized(grid_side)
    theta = torch.atan2(y_vals, x_vals).to(torch.complex128)
    xis = []
    for k in k_values:
        xi = mask * torch.exp(1j * k * theta)
        xis.append(xi / xi.norm())
    return xis


def train_one(xis, w_hebb, lam, train_seed, n_epochs, dt_small_train, n_steps_train, lr,
              lambda_leak=1.0):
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
        optimizer.step()
        losses.append(loss.item())

    with torch.no_grad():
        h_learned_final, a_final = build_h_learned_zero_diag(shapes_stack, q_proj, k_proj)
    return h_learned_final, a_final, losses


if __name__ == "__main__":
    names = ["A", "B", "C", "D"]
    lam = 2.0 + 0.0j
    dt_small_train, n_steps_train = 0.05, 24  # fenetre [0,1.2], meme reglage que Spike 2
    n_epochs = 400
    lr = 0.05
    k0_eval, gamma_time_eval, gamma_select_eval = 50.0, 8.0, 8.0
    refractory_steps_eval = 50
    dt_small_eval, n_steps_eval = 0.02, 3000
    n_eval_seeds = 20

    print("=== Axe 1 -- separabilite par la phase (modes de vortex sur un anneau) ===\n")

    k_values = [0, 1, 2, 3]
    xis = build_vortex_tokens(k_values)

    print("Verification d'orthogonalite (avant tout entrainement) :")
    for i in range(4):
        for j in range(i + 1, 4):
            ov = (xis[i].conj() @ xis[j]).abs().item()
            print(f"  {names[i]}(k={k_values[i]})-{names[j]}(k={k_values[j]}) : |<xi,xi>|={ov:.4f}")

    w_hebb = build_w_hebb_sym(xis)

    for train_seed in range(3):
        h_learned_final, a_final, losses = train_one(
            xis, w_hebb, lam, train_seed, n_epochs, dt_small_train, n_steps_train, lr)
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
        print(f"\n  train_seed={train_seed}  loss_initiale={losses[0]:.4f}  "
              f"loss_finale={losses[-1]:.4f}  taux_ABCD={rate:.2f}")
        print("    Matrice A (|A[t,s]|):")
        for t in range(4):
            row = "  ".join(f"{a_final[t,s].abs().item():7.3f}" for s in range(4))
            print(f"      de {names[t]} : {row}")

    print("\nReferences deja etablies (recouvrement SPATIAL, pas phase) :")
    print("  Spike 2, r>=2.0 (disjonction spatiale, recouvrement<=0.16) : taux 0.95-1.00")
    print("  Spike 2, r<=0.5 (fort recouvrement spatial)                : taux 0.00-0.27")
