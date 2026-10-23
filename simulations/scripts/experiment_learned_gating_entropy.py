"""Gating appris + régularisation d'ENTROPIE (2026-10-16, suite directe
de l'échec diagnostiqué -- la porte convergeait vers un mélange flou
quasi constant, jamais une vraie commutation, car rien dans la perte
contrastive ne pénalisait le flou de la porte elle-même).

Ajout : terme de pénalité sur l'entropie de Shannon de `gate_k(z)` à
chaque pas de temps -- `H[gate(z)] = -Σ_k gate_k·ln(gate_k)` --
pousse explicitement vers une décision proche d'un one-hot (entropie
minimale) plutôt que vers un mélange uniforme (entropie maximale,
`ln(3)≈1,0986`).

Perte totale : `perte_contrastive + λ_entropie·⟨H[gate(z(t))]⟩_t`
(moyenne sur les pas de temps de la fenêtre d'entraînement).

PORTÉE : réutilise `gate_weights`/`h_active`/`relax_eval_gated`
  (déjà validés, `experiment_learned_gating.py`) -- nouveauté : terme
  d'entropie ajouté à la perte.
"""
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, ".")
from scripts.experiment_learned_gating import (
    gate_weights, h_active, relax_eval_gated, BETA_LOSS)
from scripts.experiment_learn_chiral_flux_loss_confirmatory import build_shapes_at_offset
from scripts.experiment_measure_b_hebbian_sequence_kana import build_w_hebb_sym

LAMBDA_ENTROPY_VALUES = [0.1, 0.5, 2.0, 5.0]


def contrastive_loss_gated_entropy(xis, w_hebb, w_stages, xis_depart_stack, lam, beta_gate,
                                    biases, c_k, beta_loss, dt_small, n_steps, lambda_entropy):
    n = len(xis)
    xis_stack = torch.stack(xis)
    total_align_loss = 0.0
    total_entropy = 0.0
    for depart_idx in range(n - 1):
        cible_idx = depart_idx + 1
        z = xis[depart_idx].clone()
        for _ in range(n_steps):
            g = gate_weights(z, xis_depart_stack, beta_gate, biases)
            entropy = -(g.clamp(min=1e-12) * g.clamp(min=1e-12).log()).sum()
            total_entropy = total_entropy + entropy

            h_term = h_active(z, xis_depart_stack, w_stages, beta_gate, biases, c_k)
            z_dot = -z + (w_hebb @ z) + lam * h_term
            scores = (xis_stack.conj() @ z_dot).real
            log_probs = F.log_softmax(beta_loss * scores, dim=0)
            total_align_loss = total_align_loss - log_probs[cible_idx]
            z = z + dt_small * z_dot
    n_total_steps = (n - 1) * n_steps
    return total_align_loss / n_total_steps + lambda_entropy * (total_entropy / n_total_steps)


def train_gating_entropy(xis, w_hebb, w_stages, xis_depart_stack, lam, train_seed, n_epochs,
                          dt_small_train, n_steps_train, lr, lambda_entropy,
                          beta_loss=BETA_LOSS, max_grad_norm=1.0):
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
        loss = contrastive_loss_gated_entropy(xis, w_hebb, w_stages, xis_depart_stack, lam,
                                               beta_gate, biases, c_k, beta_loss, dt_small_train,
                                               n_steps_train, lambda_entropy)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([beta_gate, biases, c_k_real, c_k_imag],
                                        max_norm=max_grad_norm)
        optimizer.step()
        losses.append(loss.item())

    with torch.no_grad():
        c_k_final = (c_k_real + 1j * c_k_imag).to(torch.complex128)
    return beta_gate.detach(), biases.detach(), c_k_final, losses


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
    n_train_seeds = 3

    shapes = build_shapes_at_offset(0.0)
    xis = [z / z.norm() for z in shapes]
    w_hebb = build_w_hebb_sym(xis)
    w_stages = [torch.outer(xis[k + 1], xis[k].conj()) for k in range(3)]
    xis_depart_stack = torch.stack(xis[:3])

    print("=== Gating appris + regularisation d'entropie -- cas r=0 ===\n")

    for lambda_entropy in LAMBDA_ENTROPY_VALUES:
        print(f"--- lambda_entropy={lambda_entropy} ---")
        for train_seed in range(n_train_seeds):
            beta_gate, biases, c_k, losses = train_gating_entropy(
                xis, w_hebb, w_stages, xis_depart_stack, lam, train_seed, n_epochs,
                dt_small_train, n_steps_train, lr, lambda_entropy)
            oks = []
            for eval_seed in range(n_eval_seeds):
                events = relax_eval_gated(xis[0], w_hebb, w_stages, xis_depart_stack, lam,
                                           beta_gate, biases, c_k, k0_eval, gamma_time_eval,
                                           gamma_select_eval, dt_small_eval, n_steps_eval, xis,
                                           seed=eval_seed, refractory_steps=refractory_steps_eval)
                seq = "".join(names[i] for _, i in events[:4])
                oks.append(seq == "ABCD")
            rate = sum(oks) / len(oks)
            print(f"  train_seed={train_seed}  loss_finale={losses[-1]:.4f}  taux_ABCD={rate:.2f}  "
                  f"beta_gate={beta_gate.item():.3f}")
        print()

    print("Reference deja etablie (sans entropie) : taux=0.00, porte figee en melange flou")
