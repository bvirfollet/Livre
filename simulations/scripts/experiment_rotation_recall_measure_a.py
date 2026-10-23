"""Axe 1 -- Mesure A (2026-10-10, demande Bertrand, protocole précisé par
Gémini) : intégrale de l'écart entre le rappel du système et l'évolution
RÉELLE (platonique, non bruitée, non figée) de la figure sous `L_vrai`.

Définitions :
  z_vrai(t)    = e^{-iωtL_vrai} z0_pur          (jamais bruité, jamais figé)
  z_systeme(t) = e^{-iωtL_vrai} z0_bruite        pour t < t_collapse
               = e^{-iω(t-t_c)L_vrai} ancre_k    pour t >= t_collapse (ancre tiree par Born)
  D(t) = 1 - |<z_vrai(t)|z_systeme(t)>|^2 / N^2  (meme convention de recouvrement que tout le projet)

  I_pre  = integrale(0, t_collapse) de D(t) dt   -- cout du bruit pendant la derive
  I_post = integrale(t_collapse, t_max) de D(t) dt -- cout du dephasage discret apres le recall

PORTÉE: ne vaut QUE pour le cas rotation pure (générateur continu
  analytique `L_vrai` disponible comme référence) -- cf. discussion avec
  Bertrand/Gémini sur le piège de la Mesure B (déformation arbitraire,
  pas de trajectoire de référence canonique, nécessite un protocole
  distinct non traité ici).
"""
import math
import sys

import torch

sys.path.insert(0, ".")
from scripts.experiment_hopfield_rotation_recall import (
    precompute, corrupt_phase, next_anchor_deg)
from scripts.experiment_hopfield_hermitian_capacity import delta_E


def run_measure_a(start_angle_deg, noise_sigma=0.3, omega=1.0, k0_beta=31.6602,
                   gamma=8.0, dt_small=0.02, t_max=10.0, seed=0, n_anchors=4,
                   precomputed=None):
    if precomputed is None:
        precomputed = precompute(n_anchors=n_anchors)
    base, l_true, eigvals_lz, eigvecs_lz, anchors = precomputed
    anchor_angles_deg = [360.0 * k / n_anchors for k in range(n_anchors)]

    gen = torch.Generator().manual_seed(seed)
    theta0 = math.radians(start_angle_deg)
    c0_clean = eigvecs_lz.conj().T @ (base / base.norm())
    z0_clean = (eigvecs_lz @ (c0_clean * torch.exp(-1j * eigvals_lz * theta0))) * base.norm()
    z0_noisy = corrupt_phase(z0_clean, noise_sigma, gen)

    w_anchors = torch.stack([a / a.norm() for a in anchors])
    k0 = max(1e-6, k0_beta * delta_E(z0_noisy, l_true))

    n_norm = base.norm().item() ** 2  # norme^2 des motifs, normalisation coherente avec le reste du projet

    def overlap_sq_norm(za, zb):
        return (za.conj() @ zb).abs().item() ** 2 / (n_norm ** 2)

    z_true = z0_clean.clone()
    z_sys = z0_noisy.clone()
    collapsed = False
    t_collapse = None
    i_pre, i_post = 0.0, 0.0
    t_elapsed = 0.0
    anchor_idx = None

    while t_elapsed < t_max:
        c_true = eigvecs_lz.conj().T @ z_true
        z_true = eigvecs_lz @ (c_true * torch.exp(-1j * eigvals_lz * omega * dt_small))

        c_sys = eigvecs_lz.conj().T @ z_sys
        z_sys = eigvecs_lz @ (c_sys * torch.exp(-1j * eigvals_lz * omega * dt_small))
        t_elapsed += dt_small

        d_t = 1.0 - overlap_sq_norm(z_true, z_sys)
        if not collapsed:
            i_pre += d_t * dt_small
            overlaps_sq = (w_anchors.conj() @ (z_sys / z_sys.norm())).abs() ** 2
            p_max = overlaps_sq.max().item()
            rate = k0 * (p_max ** gamma)
            p_jump = 1.0 - math.exp(-rate * dt_small) if rate > 0 else 0.0
            if p_jump > 0 and torch.rand((), generator=gen).item() < p_jump:
                probs = overlaps_sq / overlaps_sq.sum().clamp(min=1e-12)
                drawn_idx = torch.multinomial(probs, 1, generator=gen).item()
                z_sys = anchors[drawn_idx].clone()
                collapsed = True
                t_collapse = t_elapsed
                anchor_idx = drawn_idx
        else:
            i_post += d_t * dt_small

    return {"i_pre": i_pre, "i_post": i_post, "collapsed": collapsed,
            "t_collapse": t_collapse, "anchor_idx": anchor_idx,
            "anchor_angle_deg": anchor_angles_deg[anchor_idx] if anchor_idx is not None else None}


if __name__ == "__main__":
    import json
    import time

    SEEDS = [0, 1, 2]
    N_TRIALS_PER_SEED = 10
    t0 = time.time()
    pre = precompute(n_anchors=4)
    results = []
    for angle in range(0, 91, 10):
        i_pre_list, i_post_list, n_timeout = [], [], 0
        for base_seed in SEEDS:
            for trial in range(N_TRIALS_PER_SEED):
                seed = base_seed * 100000 + trial
                res = run_measure_a(float(angle), seed=seed, precomputed=pre)
                i_pre_list.append(res["i_pre"])
                if res["collapsed"]:
                    i_post_list.append(res["i_post"])
                else:
                    n_timeout += 1
        n_total = len(SEEDS) * N_TRIALS_PER_SEED
        mean_i_pre = sum(i_pre_list) / len(i_pre_list)
        mean_i_post = sum(i_post_list) / len(i_post_list) if i_post_list else float("nan")
        print(f"angle={angle:3d}  I_pre={mean_i_pre:.4f}  I_post={mean_i_post:.4f}  "
              f"(n_collapsed={len(i_post_list)}/{n_total})")
        results.append({"angle_depart": angle, "i_pre_moyen": mean_i_pre,
                         "i_post_moyen": mean_i_post, "n_collapsed": len(i_post_list), "n_total": n_total})
    with open("docs/results/rotation_measure_a_2026-10-10.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"Sauvegarde. Temps total : {time.time()-t0:.1f}s")
