"""Mesure B -- anomalie bruit -> succès sous K_ana (Fil 5, 2026-10-10,
question posée par Gémini après la clôture du socle de la Mesure B).

Rappel de l'anomalie (`experiment_measure_b_free_deformation.py`,
`run_robustness_with_kana`) : sur le test de robustesse (z0=z_A bruité,
canal dissipatif k0=k0_beta*Delta_E(z0,h)), le taux de collapse vers la
cible AVAL (B) augmente avec le bruit de phase initial -- contre-intuitif
si on s'attend à ce que plus de bruit dégrade simplement la fiabilité.

Deux mécanismes concurrents, à distinguer :
  (1) RÉSONANCE STOCHASTIQUE RÉELLE -- le bruit abaisse p_max(0) (moins de
      recouvrement net avec A dès le départ), ce qui retarde le seuil de
      déclenchement du saut et laisse le temps à la dérive unitaire
      (H_trans, orientée A->B par construction) de rapprocher l'état de B
      avant que le collapse ne tranche.
  (2) ARTEFACT DE PARAMÉTRAGE DE Delta_E -- le bruit augmente aussi
      Delta_E(z0), donc k0 (le préfacteur), ce qui est un effet de
      CALIBRAGE indépendant de toute déstabilisation dynamique réelle.

PROTOCOLE : reproduire le même balayage de sigma sous deux conditions,
mêmes graines, seule variable isolée = k0 FIXE (moyenne mesurée sur la
plage de sigma testée) contre k0 ADAPTATIF (formule Delta_E d'origine).
Si la tendance "bruit->B" persiste à k0 fixe, le mécanisme (1) domine
(effet dynamique réel, indépendant du calibrage de Delta_E) ; si elle
disparaît/s'inverse, c'est (2) qui dominait (artefact de calibrage).

PORTÉE : réutilise intégralement `build_confined_generator`,
  `generate_random_phasor_patterns`, `delta_E` (tous déjà validés) --
  aucune nouvelle primitive physique, seulement un contrôle isolant une
  variable du mécanisme de collapse déjà existant.
"""
import math
import sys

import torch

sys.path.insert(0, ".")
from scripts.experiment_hopfield_hermitian_capacity import (
    generate_random_phasor_patterns, delta_E)
from scripts.experiment_measure_b_free_deformation import build_confined_generator

N_NODES = 100


def _corrupt(z_a, noise_sigma, seed):
    gen = torch.Generator().manual_seed(seed)
    z0 = z_a.clone()
    theta = torch.angle(z0)
    noise = torch.randn(z0.shape[0], generator=gen) * noise_sigma
    z0 = z0.abs() * torch.exp(1j * (theta + noise))
    return z0, gen


def run_trial(z_a, z_b, noise_sigma, k0_mode, k0_fixed=None, k0_beta=31.6602,
              gamma=8.0, dt_small=0.02, t_max=10.0, seed=0):
    """k0_mode='adaptive' (formule Delta_E(z0,h) d'origine) ou 'fixed'
    (k0_fixed imposé, indépendant du bruit) -- seule variable isolée."""
    h, _, e1, e2 = build_confined_generator(z_a, z_b)
    eigvals, eigvecs = torch.linalg.eigh(h)

    z0, gen = _corrupt(z_a, noise_sigma, seed)
    w_targets = torch.stack([z_a / z_a.norm(), z_b / z_b.norm()])

    p_max_0 = ((w_targets.conj() @ (z0 / z0.norm())).abs() ** 2).max().item()
    delta_e_0 = delta_E(z0, h)

    if k0_mode == "adaptive":
        k0 = max(1e-6, k0_beta * delta_e_0)
    else:
        k0 = k0_fixed

    c = eigvecs.conj().T @ z0
    z = z0.clone()
    t_elapsed = 0.0
    while t_elapsed < t_max:
        cc = eigvecs.conj().T @ z
        cc = cc * torch.exp(-1j * eigvals * dt_small)
        z = eigvecs @ cc
        t_elapsed += dt_small

        overlaps_sq = (w_targets.conj() @ (z / z.norm())).abs() ** 2
        p_max = overlaps_sq.max().item()
        rate = k0 * (p_max ** gamma)
        p_jump = 1.0 - math.exp(-rate * dt_small) if rate > 0 else 0.0
        if p_jump > 0 and torch.rand((), generator=gen).item() < p_jump:
            probs = overlaps_sq / overlaps_sq.sum().clamp(min=1e-12)
            drawn_idx = torch.multinomial(probs, 1, generator=gen).item()
            return {"collapsed": True, "t_collapse": t_elapsed,
                    "target": "A" if drawn_idx == 0 else "B",
                    "k0": k0, "p_max_0": p_max_0, "delta_e_0": delta_e_0}
    return {"collapsed": False, "t_collapse": None, "target": None,
            "k0": k0, "p_max_0": p_max_0, "delta_e_0": delta_e_0}


def sweep(z_a, z_b, sigmas, k0_mode, k0_fixed=None, n_trials=40):
    rows = []
    for sigma in sigmas:
        n_a = n_b = n_timeout = 0
        p_max_0_vals, delta_e_vals, k0_vals, t_collapse_vals = [], [], [], []
        for trial in range(n_trials):
            res = run_trial(z_a, z_b, sigma, k0_mode, k0_fixed=k0_fixed, seed=trial)
            p_max_0_vals.append(res["p_max_0"])
            delta_e_vals.append(res["delta_e_0"])
            k0_vals.append(res["k0"])
            if not res["collapsed"]:
                n_timeout += 1
            elif res["target"] == "B":
                n_b += 1
                t_collapse_vals.append(res["t_collapse"])
            else:
                n_a += 1
                t_collapse_vals.append(res["t_collapse"])
        rows.append({
            "sigma": sigma, "n_a": n_a, "n_b": n_b, "n_timeout": n_timeout,
            "n_trials": n_trials,
            "p_max_0_mean": sum(p_max_0_vals) / len(p_max_0_vals),
            "delta_e_0_mean": sum(delta_e_vals) / len(delta_e_vals),
            "k0_mean": sum(k0_vals) / len(k0_vals),
            "t_collapse_mean": (sum(t_collapse_vals) / len(t_collapse_vals)
                                 if t_collapse_vals else None),
        })
    return rows


if __name__ == "__main__":
    gen0 = torch.Generator().manual_seed(0)
    patterns = generate_random_phasor_patterns(N_NODES, 2, gen0)
    z_a, z_b = patterns[0], patterns[1]

    sigmas = [0.1, 0.3, 0.5, 0.7]
    n_trials = 40

    print("=== Condition ADAPTATIVE (k0 = k0_beta * Delta_E(z0), formule d'origine) ===")
    rows_adaptive = sweep(z_a, z_b, sigmas, "adaptive", n_trials=n_trials)
    for r in rows_adaptive:
        print(f"  sigma={r['sigma']:.1f}  B={r['n_b']}/{r['n_trials']}  "
              f"A={r['n_a']}/{r['n_trials']}  timeout={r['n_timeout']}/{r['n_trials']}  "
              f"p_max(0)={r['p_max_0_mean']:.4f}  Delta_E(0)={r['delta_e_0_mean']:.4f}  "
              f"k0_mean={r['k0_mean']:.2f}  <t_collapse>={r['t_collapse_mean']}")

    k0_ref = sum(r["k0_mean"] for r in rows_adaptive) / len(rows_adaptive)
    print(f"\nk0 de reference pour la condition FIXE (moyenne sur la plage sigma) : {k0_ref:.2f}\n")

    print(f"=== Condition FIXE (k0 = {k0_ref:.2f} pour tout sigma, decouple de Delta_E) ===")
    rows_fixed = sweep(z_a, z_b, sigmas, "fixed", k0_fixed=k0_ref, n_trials=n_trials)
    for r in rows_fixed:
        print(f"  sigma={r['sigma']:.1f}  B={r['n_b']}/{r['n_trials']}  "
              f"A={r['n_a']}/{r['n_trials']}  timeout={r['n_timeout']}/{r['n_trials']}  "
              f"p_max(0)={r['p_max_0_mean']:.4f}  Delta_E(0)={r['delta_e_0_mean']:.4f}  "
              f"<t_collapse>={r['t_collapse_mean']}")

    print("\n=== Lecture ===")
    print("Si la tendance bruit->B persiste a k0 FIXE : mecanisme dynamique reel "
          "(resonance stochastique via p_max(0)), independant du calibrage Delta_E.")
    print("Si elle disparait/s'inverse a k0 FIXE : artefact du couplage Delta_E->k0.")
