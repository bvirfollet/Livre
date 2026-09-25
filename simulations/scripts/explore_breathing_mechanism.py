"""Exploration (pas confirmatoire) — mécanisme de « respiration »
(cristallisation → relâchement → ré-intrication), cf. docs/DevPlan.md.

Suit l'entropie S(t) (sur les 8 motifs d'origine, pas la base de
concepts) et p_max(t) pas à pas sur une fenêtre longue, avec chaque
événement de saut marqué explicitement — pour voir si la respiration
est stationnaire (cycles similaires indéfiniment) ou tend vers une
stabilisation.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import math

import torch

from src.hermitian.norm import HermitianRMSNorm
from src.hermitian.tied_ffn import TiedHermitianFFN
from src.hopfield.full_stack_tied_dynamics import full_stack_state_energy, full_stack_tied_step
from src.superposition.dynamics import evolution_operator
from src.superposition.patterns import build_n_pattern_weights

D_MODEL, D_FF, T_TOKENS, BETA, RELAX_STEPS = 16, 32, 5, 1.0, 60
LANDSCAPE_SEED = 14
N_BASINS = 8
DT_TOTAL = 60.0
N_SUBSTEPS = 600
GAMMA = 12.0
K0 = 10.0
M_TRAJECTORIES = 5
SEED = 8080


def flatten_state(x_real, x_imag):
    return torch.complex(x_real, x_imag).reshape(-1)


def find_n_basins(landscape_seed, n_basins):
    torch.manual_seed(landscape_seed)
    k_real = torch.randn(T_TOKENS, D_MODEL)
    k_imag = torch.randn(T_TOKENS, D_MODEL)
    ffn = TiedHermitianFFN(D_MODEL, D_FF)
    ffn.eval()
    norm_attn = HermitianRMSNorm(D_MODEL)
    norm_attn.eval()
    norm_ffn = HermitianRMSNorm(D_MODEL)
    norm_ffn.eval()

    converged = []
    with torch.no_grad():
        for i in range(60):
            init_seed = 300_000 + landscape_seed * 1000 + i
            torch.manual_seed(init_seed)
            x_real = torch.randn(T_TOKENS, D_MODEL)
            x_imag = torch.randn(T_TOKENS, D_MODEL)
            for _ in range(RELAX_STEPS):
                x_real, x_imag = full_stack_tied_step(
                    x_real, x_imag, k_real, k_imag, BETA, ffn, norm_attn, norm_ffn
                )
            e = full_stack_state_energy(x_real, x_imag, k_real, k_imag, BETA, ffn)
            converged.append((e, flatten_state(x_real, x_imag)))

    converged.sort(key=lambda t: t[0])
    basins = []
    for e, z in converged:
        if basins and (e - basins[-1][0]) < 0.5:
            continue
        basins.append((e, z))
        if len(basins) == n_basins:
            break
    return [z for _, z in basins]


def concept_basis(patterns):
    d = patterns[0].shape[0]
    torch.manual_seed(0)
    mat = torch.stack(patterns, dim=1).to(torch.complex64)
    extra = torch.randn(d, d - len(patterns), dtype=torch.complex64)
    full = torch.cat([mat, extra], dim=1)
    q, _ = torch.linalg.qr(full)
    return q


def participation_weights(patterns, z):
    return torch.tensor([torch.abs(torch.vdot(p / p.norm(), z)).item() ** 2 for p in patterns])


def entropy_from_weights(w):
    p = w / w.sum()
    p_safe = p.clamp(min=1e-12)
    return -(p_safe * p_safe.log()).sum().item()


def run_and_trace(w, patterns, z0, basis, generator):
    dt_small = DT_TOTAL / N_SUBSTEPS
    u_small = evolution_operator(w, dt_small)
    z = z0.clone().to(torch.complex64)
    s_trace, jumps = [], []

    for step in range(N_SUBSTEPS):
        z = u_small @ z
        coeffs = basis.conj().T @ z
        probs_named = coeffs[:N_BASINS].abs() ** 2
        p_max = probs_named.max().item()

        rate = K0 * (p_max**GAMMA)
        p_jump = 1.0 - math.exp(-rate * dt_small) if rate > 0 else 0.0
        if p_jump > 0 and torch.rand((), generator=generator).item() < p_jump:
            prob_rest = max(0.0, 1.0 - probs_named.sum().item())
            probs = torch.cat([probs_named, torch.tensor([prob_rest])]).clamp(min=0.0)
            probs = probs / probs.sum()
            outcome = torch.multinomial(probs, 1, generator=generator).item()
            if outcome < N_BASINS:
                z = basis[:, outcome].clone()
            else:
                z = z - basis[:, :N_BASINS] @ coeffs[:N_BASINS]
                z = z / z.norm()
            jumps.append((step, p_max, outcome))

        weights = participation_weights(patterns, z)
        s_trace.append(entropy_from_weights(weights))

    return s_trace, jumps


def main() -> None:
    patterns = find_n_basins(LANDSCAPE_SEED, N_BASINS)
    w = build_n_pattern_weights(patterns, zero_diagonal=True)
    z0 = patterns[0] / patterns[0].norm()
    basis = concept_basis(patterns)
    generator = torch.Generator().manual_seed(SEED)

    print(f"gamma={GAMMA}, K0={K0}, dt_total={DT_TOTAL}, {N_SUBSTEPS} sous-pas, "
          f"{M_TRAJECTORIES} trajectoires détaillées.\n")

    for traj_idx in range(M_TRAJECTORIES):
        s_trace, jumps = run_and_trace(w, patterns, z0, basis, generator)
        print(f"--- Trajectoire {traj_idx} : {len(jumps)} saut(s) ---")
        for step, p_max, outcome in jumps:
            t = step * DT_TOTAL / N_SUBSTEPS
            print(f"  saut à t={t:.2f} (pas {step}), p_max={p_max:.3f}, "
                  f"issue={'bassin ' + str(outcome) if outcome < N_BASINS else 'rest'}")

        # entropie moyenne par tiers de la fenêtre, pour voir une tendance
        third = N_SUBSTEPS // 3
        seg_means = [
            sum(s_trace[i * third:(i + 1) * third]) / third for i in range(3)
        ]
        print(f"  entropie moyenne : 1er tiers={seg_means[0]:.3f}  "
              f"2e tiers={seg_means[1]:.3f}  3e tiers={seg_means[2]:.3f}")
        print(f"  entropie min/max sur toute la fenêtre : "
              f"{min(s_trace):.3f} / {max(s_trace):.3f}\n")


if __name__ == "__main__":
    main()
