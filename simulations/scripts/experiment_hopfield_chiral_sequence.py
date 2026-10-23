"""Axe 1 -- mémoire de mouvement, premier spike (2026-10-10, choix
d'architecture validé avec Bertrand : opérateur chiral plutôt que cascade
modulaire).

Hypothèse testée : W = W_hebbien + β·A, où A est un générateur hermitien
construit à partir d'une séquence ORDONNÉE de motifs ξ_1→ξ_2→...→ξ_T,
devrait faire apparaître les recouvrements |⟨ξ_k|z(t)⟩| dans l'ordre
temporel sous évolution UNITAIRE PURE (pas de canal dissipatif ici --
teste uniquement si la chiralité impose un sens de parcours, question
indépendante du canal K_ana déjà caractérisé sur le socle statique).
L'hypothèse est fausse si les pics n'apparaissent pas dans l'ordre, ou
si inverser le signe de β n'inverse pas le sens de parcours.

PORTÉE: réutilise `generate_random_phasor_patterns`
  (`experiment_hopfield_hermitian_capacity.py`, déjà validé) pour les
  motifs de la séquence -- seule nouveauté : la construction du
  générateur chiral A et la mesure multi-cible m_k(t).
"""
import math
import sys

import torch

sys.path.insert(0, ".")
from scripts.experiment_hopfield_hermitian_capacity import generate_random_phasor_patterns

N_NODES = 100
T_SEQ = 5  # nombre de motifs dans la sequence ordonnee
T_MAX = 10.0
N_T_POINTS = 400


def build_chiral_generator(patterns, n_nodes):
    """A = (i/(2(T-1)*n_nodes)) * Sum_t (xi_{t+1} xi_t^dagger - xi_t xi_{t+1}^dagger)
    -- hermitien (chaque terme est anti-hermitien, multiplie par i ->
    hermitien), generalisation complexe du generateur antisymetrique reel
    (cf. L_z=x p_y - y p_x) a une sequence ordonnee de motifs complexes.
    Normalise par `n_nodes` (meme convention que `W_hebbien` dans tout ce
    projet) -- correctif du 2026-10-10 : la version non normalisee avait
    une norme spectrale ~18x celle de W_hebbien (22,7 contre 1,25),
    dominant totalement la dynamique au lieu de rivaliser avec elle."""
    t_seq = patterns.shape[0]
    n = patterns.shape[1]
    a = torch.zeros((n, n), dtype=torch.complex64)
    for t in range(t_seq - 1):
        xi_t = patterns[t]
        xi_t1 = patterns[t + 1]
        term = torch.outer(xi_t1, xi_t.conj()) - torch.outer(xi_t, xi_t1.conj())
        a = a + term
    a = (1j / (2 * (t_seq - 1) * n_nodes)) * a
    return a


def run_chiral_sequence_test(n_nodes=N_NODES, t_seq=T_SEQ, beta=1.0, t_max=T_MAX,
                              n_t_points=N_T_POINTS, seed=0):
    gen = torch.Generator().manual_seed(seed)
    patterns = generate_random_phasor_patterns(n_nodes, t_seq, gen)
    w_hebbien = torch.zeros((n_nodes, n_nodes), dtype=torch.complex64)
    for t in range(t_seq):
        w_hebbien = w_hebbien + torch.outer(patterns[t], patterns[t].conj())
    w_hebbien = w_hebbien / n_nodes
    w_hebbien.fill_diagonal_(0.0)

    a = build_chiral_generator(patterns, n_nodes)
    w_total = w_hebbien + beta * a

    # verification hermiticite
    herm_err = (w_total - w_total.conj().T).abs().max().item()

    eigvals, eigvecs = torch.linalg.eigh(w_total)
    z0 = patterns[0].clone()
    c0 = eigvecs.conj().T @ z0

    t_values = [t_max * i / (n_t_points - 1) for i in range(n_t_points)]
    overlaps = {k: [] for k in range(t_seq)}
    for t in t_values:
        c_t = c0 * torch.exp(-1j * eigvals * t)
        z_t = eigvecs @ c_t
        for k in range(t_seq):
            m_k = (patterns[k].conj() @ z_t).abs().item() / n_nodes
            overlaps[k].append(m_k)

    peak_times = {k: t_values[max(range(len(overlaps[k])), key=lambda i: overlaps[k][i])]
                  for k in range(t_seq)}
    return {"herm_err": herm_err, "t_values": t_values, "overlaps": overlaps, "peak_times": peak_times}


if __name__ == "__main__":
    print("Spike -- operateur chiral, sequence ordonnee de motifs (2026-10-10)\n")
    for beta in [1.0, -1.0]:
        res = run_chiral_sequence_test(beta=beta)
        print(f"beta={beta:+.1f}  erreur hermiticite={res['herm_err']:.2e}")
        print("  temps de pic par motif (ordre attendu croissant si beta>0) :")
        for k, t_peak in res["peak_times"].items():
            print(f"    xi_{k} : t_pic={t_peak:.3f}")
        order = sorted(res["peak_times"], key=lambda k: res["peak_times"][k])
        print(f"  ordre observe des pics : {order}")
        print()
