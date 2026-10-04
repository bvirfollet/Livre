"""Spike — transmission synaptique événementielle (2026-09-27).

Question de faisabilité (cf. `docs/design_bert_h_conversationnel_comparatif_2026-09-27.md`,
section Phase 3) : peut-on transmettre un signal discret et fiable à un
lecteur aval (le décodeur) en capturant l'état du réseau exactement au
moment du premier événement de collapse endogène (`λ_saut(t)=K0·p_max(t)^γ`,
déjà construit dans `run_n_basin_endogenous_kana.py`), plutôt que de
laisser le lecteur sonder l'état en continu pendant le vol unitaire
(effet Zénon) ?

Hypothèse : geler l'état au premier saut (au lieu de laisser la
trajectoire continuer, comme le fait le script existant) produit un
signal (a) qui n'arrive ni instantanément ni jamais dans une fenêtre
raisonnable, pour au moins une combinaison (K0,gamma) déjà identifiée
comme sélective dans ce projet (gamma>=12), et (b) qui reste stable —
ne se re-disperse pas — puisqu'il n'est plus jamais évolué après
capture (aucun nouveau calcul requis pour ça, c'est une conséquence
directe de l'arrêt).

Fausse si : le temps du premier saut n'est pas raisonnablement
contrôlable par (K0,gamma) déjà connus, ou si l'état capturé n'a pas de
p_max significativement différent de la dispersion de fond (1/N_basins)
— c'est-à-dire si le signal transmis est indiscernable de bruit.

Réutilise intégralement `run_n_basin_endogenous_kana.py` (même paysage,
mêmes fonctions) — aucun nouveau formalisme de dissipateur.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import math

import torch

from run_n_basin_endogenous_kana import (
    D_MODEL, T_TOKENS, DT_TOTAL, N_SUBSTEPS, LANDSCAPE_SEED, N_BASINS,
    find_n_basins, concept_basis,
)
from src.superposition.dynamics import evolution_operator
from src.superposition.patterns import build_n_pattern_weights

M_TRAJECTORIES = 100
SEED = 5252
# Combinaisons déjà caractérisées comme sélectives dans
# run_n_basin_endogenous_kana.py (2026-09-20) : gamma élevé -> saut plus
# tardif, p_max au saut plus proche du maximum naturel.
CONFIGS = [(1.0, 2.0), (1.0, 12.0), (10.0, 20.0)]
MAX_WAIT_STEPS = N_SUBSTEPS  # fenêtre de patience avant fallback "timeout"


def run_until_first_collapse(w, z0, k0, gamma, basis, n_named, generator):
    """Comme `run_endogenous_trajectory`, mais s'ARRÊTE au premier saut et
    retourne l'état gelé à cet instant — c'est la différence structurelle
    testée par ce spike (le script existant laisse la trajectoire
    continuer après le saut, ce qui la re-disperse)."""
    dt_small = DT_TOTAL / N_SUBSTEPS
    u_small = evolution_operator(w, dt_small)
    z = z0.clone().to(torch.complex64)

    for step in range(MAX_WAIT_STEPS):
        z = u_small @ z
        coeffs = basis.conj().T @ z
        probs_named = coeffs[:n_named].abs() ** 2
        p_max = probs_named.max().item()

        rate = k0 * (p_max**gamma)
        p_jump = 1.0 - math.exp(-rate * dt_small) if rate > 0 else 0.0
        if p_jump > 0 and torch.rand((), generator=generator).item() < p_jump:
            # Collapse : projection de Born, état gelé, on s'arrête ici.
            probs = probs_named / probs_named.sum()
            outcome = torch.multinomial(probs, 1, generator=generator).item()
            z_emitted = basis[:, outcome].clone()
            return z_emitted, step, p_max, "collapse"

    # Timeout : aucun collapse dans la fenêtre — fallback nécessaire.
    return z, MAX_WAIT_STEPS, None, "timeout"


def main() -> None:
    patterns = find_n_basins(LANDSCAPE_SEED, N_BASINS)
    w = build_n_pattern_weights(patterns, zero_diagonal=True)
    basis = concept_basis(patterns)
    generator = torch.Generator().manual_seed(SEED)

    baseline_p_max = 1.0 / N_BASINS
    print(f"Dispersion de fond (aucune info) : p_max=1/{N_BASINS}={baseline_p_max:.3f}\n")
    print(f"{'K0':>6}  {'gamma':>6}  {'% collapse':>11}  {'% timeout':>10}  "
          f"{'<pas au saut>':>14}  {'<p_max au saut>':>16}")

    for k0, gamma in CONFIGS:
        outcomes = []
        for _ in range(M_TRAJECTORIES):
            # État initial superposé (pas déjà localisé) : combinaison
            # égale de deux motifs voisins, pour simuler un "prompt"
            # ambigu que l'encodeur doit trancher — cas plus proche de
            # l'usage réel que z0=un motif pur.
            z0 = (patterns[0] / patterns[0].norm() + patterns[1] / patterns[1].norm())
            z0 = z0 / z0.norm()
            z_emitted, step, p_max, status = run_until_first_collapse(
                w, z0, k0, gamma, basis, N_BASINS, generator
            )
            outcomes.append((step, p_max, status))

        n_collapse = sum(1 for _, _, s in outcomes if s == "collapse")
        n_timeout = M_TRAJECTORIES - n_collapse
        collapse_steps = [s for s, _, st in outcomes if st == "collapse"]
        collapse_pmax = [p for _, p, st in outcomes if st == "collapse"]
        mean_step = sum(collapse_steps) / len(collapse_steps) if collapse_steps else float("nan")
        mean_pmax = sum(collapse_pmax) / len(collapse_pmax) if collapse_pmax else float("nan")

        print(f"{k0:>6.1f}  {gamma:>6.1f}  {100*n_collapse/M_TRAJECTORIES:>10.1f}%  "
              f"{100*n_timeout/M_TRAJECTORIES:>9.1f}%  {mean_step:>14.1f}  {mean_pmax:>16.3f}")


if __name__ == "__main__":
    main()
