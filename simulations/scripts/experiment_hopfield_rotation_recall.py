"""Axe 1 -- mémoire de mouvement, troisième étape, reprise (2026-10-10,
correction Gémini -- "orbite de Lie discrète", cf. `build_lz_true` dans
`experiment_hopfield_spatial_rotation.py`) : verrouiller la cinématique
de rotation (générateur EXACT, extrait par logarithme matriciel de la
rotation géométrique de la grille -- `build_lz`/différences finies
abandonné, dispersion catastrophique diagnostiquée et confirmée) sur la
mémoire associative de Hopfield (canal dissipatif K_ana, validé sur le
socle statique).

Hypothèse testée : un état initial à un angle intermédiaire NON stocké
(bruité), sous la dynamique CONJOINTE dérive unitaire via `L_vrai` (pas
de mélange avec W_hebbien -- la dérive continue doit rester gouvernée
par le générateur de rotation seul) + collapse dissipatif (Born, mesuré
contre les motifs de repère stockés -- désormais construits de façon
COHÉRENTE avec `L_vrai`), urgence amorcée par ΔE(z0), devrait dériver
continûment puis s'effondrer sur le PROCHAIN repère mémorisé rencontré
sur l'orbite (critère validé le 2026-10-10 -- pas le plus proche en
distance absolue, sous dérive à sens unique ω>0).

PORTÉE: `build_anchor_patterns` généralisé à `n_anchors` quelconque,
  toujours construit via `L_vrai` (pas `torch.rot90`) -- pour
  `n_anchors=4`, se réduit EXACTEMENT à la permutation `rot90` (déjà
  prouvé `e^{-i(π/2)L_vrai}=P`), donc aucune régression sur le cas déjà
  validé ; généralise proprement à `n_anchors=8` (45°), angles qui ne
  sont pas des symétries exactes du réseau carré.
"""
import math
import sys

import torch

sys.path.insert(0, ".")
from scripts.experiment_hopfield_spatial_rotation import (
    build_lz_true, build_l_shape, GRID_SIDE, N_NODES)
from scripts.experiment_hopfield_hermitian_capacity import delta_E


def build_anchor_patterns(base, eigvals_lz, eigvecs_lz, n_anchors):
    """n_anchors motifs de repere, espaces de 360/n_anchors deg, TOUS
    construits via L_vrai (pas par permutation independante) -- cf.
    diagnostic 2026-10-10 : coherence memoire/dynamique obligatoire."""
    c0 = eigvecs_lz.conj().T @ (base / base.norm())
    anchors = []
    for k in range(n_anchors):
        theta = 2 * math.pi * k / n_anchors
        c_k = c0 * torch.exp(-1j * eigvals_lz * theta)
        z_k = (eigvecs_lz @ c_k) * base.norm()
        anchors.append(z_k)
    return torch.stack(anchors)


def corrupt_phase(z, sigma, generator):
    """Bruit de phase gaussien par composante active (cf. convention du
    projet, `corrupt_pattern`) -- n'affecte que les pixels non nuls."""
    mask = z.abs() > 1e-9
    theta = torch.angle(z)
    noise = torch.randn(z.shape[0], generator=generator) * sigma
    theta_noisy = torch.where(mask, theta + noise, theta)
    return torch.where(mask, z.abs() * torch.exp(1j * theta_noisy), z)


def compute_omega_sign(z0, w_anchors, eigvals_lz, eigvecs_lz, dt_probe=1e-3):
    """omega=signe(p_max_point(0)) (2026-10-10, demande Gemini) -- sonde
    la derivee instantanee de p_max en comparant un pas infinitesimal vers
    l'avant et vers l'arriere, sans aucune nouvelle machinerie (reutilise
    p_max deja calcule pour le taux de saut de Born). Retourne +1 ou -1."""
    def p_max_after(sign):
        c = eigvecs_lz.conj().T @ z0
        c = c * torch.exp(-1j * eigvals_lz * sign * dt_probe)
        z_probe = eigvecs_lz @ c
        overlaps_sq = (w_anchors.conj() @ (z_probe / z_probe.norm())).abs() ** 2
        return overlaps_sq.max().item()

    p_forward = p_max_after(+1.0)
    p_backward = p_max_after(-1.0)
    return 1.0 if p_forward >= p_backward else -1.0


def run_rotation_recall(start_angle_deg=30.0, noise_sigma=0.3, omega=1.0,
                         k0_beta=31.6602, gamma=8.0, dt_small=0.02, t_max=20.0,
                         seed=0, n_anchors=4, precomputed=None, omega_mode="fixed"):
    """Une trajectoire : derive continue via L_vrai, mesure/collapse de
    Born contre les n_anchors motifs de repere, urgence K_ana amorcee par
    Delta_E(z0). `precomputed` -- tuple (base, l_true, eigvals, eigvecs,
    anchors) pour eviter de reconstruire L_vrai (eig+inv 100x100) a
    chaque essai lors d'un balayage -- calcule une fois par l'appelant.
    `omega_mode="gradient"` (2026-10-10) -- remplace le signe fixe de
    `omega` par `signe(p_max_point(0))` (cf. `compute_omega_sign`),
    pour viser le repere le plus proche plutot que le prochain rencontre
    sous un sens de derive impose."""
    gen = torch.Generator().manual_seed(seed)
    if precomputed is None:
        base = build_l_shape()
        l_true, herm_err, _ = build_lz_true()
        eigvals_lz, eigvecs_lz = torch.linalg.eigh(l_true)
        anchors = build_anchor_patterns(base, eigvals_lz, eigvecs_lz, n_anchors)
    else:
        base, l_true, eigvals_lz, eigvecs_lz, anchors = precomputed

    anchor_angles_deg = [360.0 * k / n_anchors for k in range(n_anchors)]

    theta0 = math.radians(start_angle_deg)
    c0 = eigvecs_lz.conj().T @ (base / base.norm())
    z0 = eigvecs_lz @ (c0 * torch.exp(-1j * eigvals_lz * theta0))
    z0 = z0 * base.norm()
    z0 = corrupt_phase(z0, noise_sigma, gen)

    w_anchors = torch.stack([a / a.norm() for a in anchors])

    if omega_mode == "gradient":
        omega = abs(omega) * compute_omega_sign(z0, w_anchors, eigvals_lz, eigvecs_lz)

    k0 = max(1e-6, k0_beta * delta_E(z0, l_true))

    z = z0.clone()
    t_elapsed = 0.0
    while t_elapsed < t_max:
        c = eigvecs_lz.conj().T @ z
        c = c * torch.exp(-1j * eigvals_lz * omega * dt_small)
        z = eigvecs_lz @ c
        t_elapsed += dt_small

        overlaps_sq = (w_anchors.conj() @ (z / z.norm())).abs() ** 2
        p_max = overlaps_sq.max().item()
        rate = k0 * (p_max ** gamma)
        p_jump = 1.0 - math.exp(-rate * dt_small) if rate > 0 else 0.0
        if p_jump > 0 and torch.rand((), generator=gen).item() < p_jump:
            probs = overlaps_sq / overlaps_sq.sum().clamp(min=1e-12)
            drawn_idx = torch.multinomial(probs, 1, generator=gen).item()
            return {"collapsed": True, "t_collapse": t_elapsed, "anchor_idx": drawn_idx,
                    "anchor_angle_deg": anchor_angles_deg[drawn_idx], "k0": k0}
    return {"collapsed": False, "t_collapse": None, "anchor_idx": None,
            "anchor_angle_deg": None, "k0": k0}


def precompute(n_anchors=4):
    base = build_l_shape()
    l_true, herm_err, _ = build_lz_true()
    eigvals_lz, eigvecs_lz = torch.linalg.eigh(l_true)
    anchors = build_anchor_patterns(base, eigvals_lz, eigvecs_lz, n_anchors)
    return base, l_true, eigvals_lz, eigvecs_lz, anchors


def next_anchor_deg(start_angle_deg, n_anchors, omega=1.0):
    """Repere attendu sous derive a sens unique -- le PROCHAIN repere
    rencontre dans le sens de omega (critere valide le 2026-10-10)."""
    step = 360.0 / n_anchors
    direction = 1 if omega > 0 else -1
    k = math.ceil(start_angle_deg / step) if direction > 0 else math.floor(start_angle_deg / step)
    if direction > 0 and abs(k * step - start_angle_deg) < 1e-9:
        k += 1  # deja pile sur une ancre -> la suivante
    return (k * step) % 360.0
