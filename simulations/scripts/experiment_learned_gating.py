"""Apprentissage d'un mécanisme de GATING EXPLICITE, différentiable
(2026-10-16) -- suite de l'échec de la grille 2×2 (dynamique classique/
Ramsauer × perte additive/contrastive), toutes nulles. Hypothèse :
l'ingrédient manquant n'est ni une dynamique continue plus subtile, ni
une perte plus sélective -- c'est la capacité à COMMUTER selon l'état
d'avancement, exactement ce que fait le mécanisme construit à la main
(`w_stage_terms`, commutation discrète, 100% de succès, 2026-10-11),
jamais reproduit par aucune des 4 combinaisons continues testées.

Construction : les 3 générateurs de transition sont les générateurs
HEBBIENS DÉJÀ VALIDÉS (`W_k=ξ_{k+1}ξ_k†`, k=0,1,2 pour A→B,B→C,C→D --
PAS une paramétrisation QK†, pour isoler le test du gating lui-même,
sans réintroduire la pathologie déjà diagnostiquée sur `QK†`).

Ce qui est APPRIS -- une porte CONTINUE et DIFFÉRENTIABLE qui détecte
l'étage courant directement depuis l'état `z(t)`, remplaçant le
`current_stage` discret (externe, mis à jour uniquement aux instants
de collapse dans le mécanisme à la main) :

  gate_k(z) = softmax_k(β_gate·Re⟨ξ_départ_k,z⟩ + b_k)
  H_actif(z) = Σ_k gate_k(z)·c_k·W_k

`β_gate` (acuité de la porte), `b_k` (3 biais par étage), `c_k` (3
coefficients complexes par étage) -- ~10 paramètres réels seulement,
un problème d'optimisation minuscule comparé à `QK†` (16×400 complexes).

Dynamique : `ż=-z+W_hebb·z+λ·H_actif(z)·z`... en fait `H_actif(z)` est
déjà une COMBINAISON de matrices donc `H_actif(z)@z`. Perte contrastive
(déjà validée comme corrigeant la concentration, 2026-10-16).

PORTÉE : réutilise `build_shapes_at_offset`/`build_w_hebb_sym`/
  `relax_eval`-like mécanisme (déjà validés) -- nouveauté : porte
  différentiable + coefficients appris, générateurs fixes.
"""
import math
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, ".")
from scripts.experiment_learn_chiral_flux_loss_confirmatory import build_shapes_at_offset
from scripts.experiment_measure_b_hebbian_sequence_kana import build_w_hebb_sym

BETA_LOSS = 20.0


def gate_weights(z, xis_depart_stack, beta_gate, biases):
    a = (xis_depart_stack.conj() @ z).real  # (3,) reel, Re<xi_depart_k, z>
    return torch.softmax(beta_gate * a + biases, dim=0)


def h_active(z, xis_depart_stack, w_stages, beta_gate, biases, c_k):
    g = gate_weights(z, xis_depart_stack, beta_gate, biases)  # (3,) reel
    out = torch.zeros_like(z)
    for k in range(3):
        out = out + g[k] * c_k[k] * (w_stages[k] @ z)
    return out


def contrastive_loss_gated(xis, w_hebb, w_stages, xis_depart_stack, lam, beta_gate, biases, c_k,
                            beta_loss, dt_small, n_steps):
    n = len(xis)
    xis_stack = torch.stack(xis)
    total_loss = 0.0
    for depart_idx in range(n - 1):
        cible_idx = depart_idx + 1
        z = xis[depart_idx].clone()
        for _ in range(n_steps):
            h_term = h_active(z, xis_depart_stack, w_stages, beta_gate, biases, c_k)
            z_dot = -z + (w_hebb @ z) + lam * h_term
            scores = (xis_stack.conj() @ z_dot).real
            log_probs = F.log_softmax(beta_loss * scores, dim=0)
            total_loss = total_loss - log_probs[cible_idx]
            z = z + dt_small * z_dot
    return total_loss / ((n - 1) * n_steps)


def train_gating(xis, w_hebb, w_stages, xis_depart_stack, lam, train_seed, n_epochs,
                  dt_small_train, n_steps_train, lr, beta_loss=BETA_LOSS, max_grad_norm=1.0):
    torch.manual_seed(train_seed)
    gen = torch.Generator().manual_seed(train_seed)
    beta_gate = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    biases = (torch.randn(3, generator=gen, dtype=torch.float64) * 0.1).requires_grad_(True)
    c_k_real = (torch.ones(3, dtype=torch.float64) +
                torch.randn(3, generator=gen, dtype=torch.float64) * 0.05).requires_grad_(True)
    c_k_imag = (torch.randn(3, generator=gen, dtype=torch.float64) * 0.05).requires_grad_(True)

    optimizer = torch.optim.Adam([beta_gate, biases, c_k_real, c_k_imag], lr=lr)

    losses = []
    for epoch in range(n_epochs):
        optimizer.zero_grad()
        c_k = (c_k_real + 1j * c_k_imag).to(torch.complex128)
        loss = contrastive_loss_gated(xis, w_hebb, w_stages, xis_depart_stack, lam, beta_gate,
                                       biases, c_k, beta_loss, dt_small_train, n_steps_train)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([beta_gate, biases, c_k_real, c_k_imag],
                                        max_norm=max_grad_norm)
        optimizer.step()
        losses.append(loss.item())

    with torch.no_grad():
        c_k_final = (c_k_real + 1j * c_k_imag).to(torch.complex128)
    return beta_gate.detach(), biases.detach(), c_k_final, losses


def relax_eval_gated(z0, w_hebb, w_stages, xis_depart_stack, lam, beta_gate, biases, c_k,
                      k0, gamma_time, gamma_select, dt_small, n_steps, xis, seed,
                      refractory_steps):
    gen = torch.Generator().manual_seed(seed)
    z = z0.clone()
    events = []
    steps_since_collapse = refractory_steps
    for step in range(n_steps):
        h_term = h_active(z, xis_depart_stack, w_stages, beta_gate, biases, c_k)
        z_dot = -z + (w_hebb @ z) + lam * h_term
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
    lr = 0.02
    k0_eval, gamma_time_eval, gamma_select_eval = 50.0, 8.0, 8.0
    refractory_steps_eval = 50
    dt_small_eval, n_steps_eval = 0.02, 3000
    n_eval_seeds = 20
    n_train_seeds = 5

    shapes = build_shapes_at_offset(0.0)
    xis = [z / z.norm() for z in shapes]
    w_hebb = build_w_hebb_sym(xis)
    w_stages = [torch.outer(xis[k + 1], xis[k].conj()) for k in range(3)]
    xis_depart_stack = torch.stack(xis[:3])  # A, B, C (departs des 3 etapes)

    print("=== Apprentissage du gating explicite -- cas r=0 ===\n")

    for train_seed in range(n_train_seeds):
        beta_gate, biases, c_k, losses = train_gating(
            xis, w_hebb, w_stages, xis_depart_stack, lam, train_seed, n_epochs,
            dt_small_train, n_steps_train, lr)
        oks = []
        for eval_seed in range(n_eval_seeds):
            events = relax_eval_gated(xis[0], w_hebb, w_stages, xis_depart_stack, lam,
                                       beta_gate, biases, c_k, k0_eval, gamma_time_eval,
                                       gamma_select_eval, dt_small_eval, n_steps_eval, xis,
                                       seed=eval_seed, refractory_steps=refractory_steps_eval)
            seq = "".join(names[i] for _, i in events[:4])
            oks.append(seq == "ABCD")
        rate = sum(oks) / len(oks)
        print(f"train_seed={train_seed}  loss_finale={losses[-1]:.4f}  taux_ABCD={rate:.2f}")
        print(f"  beta_gate={beta_gate.item():.3f}  biases={biases.tolist()}  "
              f"|c_k|={[round(abs(x.item()),3) for x in c_k]}")

    print("\nReferences deja etablies (r=0) :")
    print("  gating manuel (switch discret externe)       : taux=1.00 (2026-10-11)")
    print("  grille 2x2 dynamique x perte (sans gating)    : taux=0.00 (toutes les 4 combinaisons)")
