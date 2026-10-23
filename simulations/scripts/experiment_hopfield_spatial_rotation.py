"""Axe 1 -- mémoire de mouvement, second spike (2026-10-10, correction de
Gémini après l'échec structurel du premier spike chiral).

Diagnostic de l'échec précédent (`experiment_hopfield_chiral_sequence.py`) :
une somme discrète de produits croisés ξ_{t+1}ξ_t†-h.c. n'a pas le spectre
équidistant requis pour un opérateur de décalage, et la diaphonie spatiale
entre motifs aléatoires non orthogonaux (|⟨ξ_i|ξ_j⟩|~1/√N) fait fuiter le
paquet d'ondes hors de la trajectoire voulue.

Nouvelle hypothèse testée : plutôt qu'un opérateur bricolé à partir de
motifs mémorisés, utiliser le générateur de rotation spatiale NATUREL de
la grille 10x10 -- L_z=-i(X D_y - Y D_x), discrétisation standard du
générateur continu de rotation (moment cinétique orbital). Sous
évolution unitaire pure z(t)=e^{-iωtL_z}z0 sur une forme 2D asymétrique,
les recouvrements avec les cibles tournées (générées par le MÊME
opérateur à θ=0,π/4,π/2,...) devraient culminer dans l'ordre exact, et
le signe de ω devrait contrôler le sens horaire/anti-horaire.

PORTÉE: construction indépendante de `experiment_hopfield_chiral_sequence.py`
  -- pas de réutilisation de motifs Hebbiens mémorisés, le "motif" ici
  est directement un champ spatial (image) sur la grille, pas un
  attracteur stocké.
"""
import math
import sys

import torch

GRID_SIDE = 10
N_NODES = GRID_SIDE * GRID_SIDE


def build_grid_coordinates():
    """X, Y : matrices diagonales des coordonnees centrees (grille
    GRID_SIDE x GRID_SIDE, indexation ligne-major idx=i*GRID_SIDE+j)."""
    coords_i = torch.arange(GRID_SIDE, dtype=torch.float64) - (GRID_SIDE - 1) / 2.0
    coords_j = torch.arange(GRID_SIDE, dtype=torch.float64) - (GRID_SIDE - 1) / 2.0
    x_vals = coords_i.repeat_interleave(GRID_SIDE)  # x = ligne i
    y_vals = coords_j.repeat(GRID_SIDE)              # y = colonne j
    return torch.diag(x_vals.to(torch.complex128)), torch.diag(y_vals.to(torch.complex128))


def build_finite_difference_operators():
    """D_x, D_y : difference centree antisymetrique, conditions aux
    limites PERIODIQUES (necessaire pour une antisymetrie exacte, pas
    seulement approximative aux bords)."""
    n = N_NODES
    d_x = torch.zeros((n, n), dtype=torch.complex128)
    d_y = torch.zeros((n, n), dtype=torch.complex128)
    for i in range(GRID_SIDE):
        for j in range(GRID_SIDE):
            idx = i * GRID_SIDE + j
            ip1 = ((i + 1) % GRID_SIDE) * GRID_SIDE + j
            im1 = ((i - 1) % GRID_SIDE) * GRID_SIDE + j
            d_x[idx, ip1] += 0.5
            d_x[idx, im1] += -0.5
            jp1 = i * GRID_SIDE + ((j + 1) % GRID_SIDE)
            jm1 = i * GRID_SIDE + ((j - 1) % GRID_SIDE)
            d_y[idx, jp1] += 0.5
            d_y[idx, jm1] += -0.5
    return d_x, d_y


def build_lz():
    """ABANDONNÉ comme générateur de dynamique (2026-10-10) -- différences
    finies locales, dispersion catastrophique sur une forme aux arêtes
    franches (diagnostic Gémini confirmé : recouvrement avec la rotation
    exacte de 90° tombe à 0,094, à 0,0003 pour 270°). Conservé pour
    référence/comparaison, cf. `build_lz_true` ci-dessous pour le
    générateur retenu."""
    x, y = build_grid_coordinates()
    d_x, d_y = build_finite_difference_operators()
    lz = -1j * (x @ d_y - y @ d_x)
    herm_err = (lz - lz.conj().T).abs().max().item()
    return lz, herm_err


def build_rotation_permutation_matrix():
    """P : permutation EXACTE correspondant à `torch.rot90(grid, k=-1)` --
    rotation géométrique exacte de 90° du réseau carré (aucune
    approximation différentielle)."""
    p = torch.zeros((N_NODES, N_NODES), dtype=torch.complex128)
    for i in range(GRID_SIDE):
        for j in range(GRID_SIDE):
            src_idx = i * GRID_SIDE + j
            dst_i, dst_j = j, GRID_SIDE - 1 - i
            dst_idx = dst_i * GRID_SIDE + dst_j
            p[dst_idx, src_idx] = 1.0
    return p


def build_generator_from_permutation(p, order):
    """Generateur hermitien L=i*log(P) extrait PAR LOGARITHME MATRICIEL
    d'une permutation unitaire P d'ordre fini exact (P^order=I) --
    generalisation de la methode validee pour la rotation (2026-10-10,
    "orbite de Lie discrete projetee") a TOUTE symetrie finie exacte
    (translation sous conditions periodiques incluse). P etant unitaire
    (normal), diagonalisable dans une base orthonormee ; ses `order`
    valeurs propres (racines `order`-iemes de l'unite) donnent par log
    des valeurs propres entieres pour L. Verifie pour la rotation
    (order=4) : hermiticite exacte (~1e-15), e^{-i(2π/order)L}=P exact
    (~7,6e-16)."""
    eigvals_p, eigvecs_p = torch.linalg.eig(p)
    theta_k = torch.angle(eigvals_p)
    m_k = -theta_k * (order / (2.0 * math.pi))
    eigvecs_inv = torch.linalg.inv(eigvecs_p)
    l_true = eigvecs_p @ torch.diag(m_k.to(torch.complex128)) @ eigvecs_inv
    herm_err = (l_true - l_true.conj().T).abs().max().item()
    return l_true, herm_err


def build_lz_true():
    """L_vrai=i·log(P) pour la rotation (ordre 4) -- cf.
    `build_generator_from_permutation`. Vérifié : hermiticité exacte
    (erreur ~1e-15), `e^{-i(π/2)L_vrai}=P` EXACTEMENT (erreur ~7,6e-16),
    et la rotation interpolée aux angles intermédiaires (15°,30°,...,75°)
    suit une trajectoire de centre de masse lisse et monotone --
    contrairement à `build_lz` (différences finies), qui dispersait la
    forme en moins d'un quart de tour.

    PORTÉE: construit UNE SEULE FOIS par appelant (coûteux -- eig +
    inversion de matrice 100x100), pas recalculé par essai."""
    p = build_rotation_permutation_matrix()
    l_true, herm_err = build_generator_from_permutation(p, order=4)
    return l_true, herm_err, p


def build_translation_permutation_matrix():
    """Tx : permutation EXACTE de decalage cyclique d'une ligne (direction
    x), conditions aux limites PERIODIQUES -- groupe cyclique fini
    d'ordre GRID_SIDE (10), analogue a la rotation (ordre 4) mais pour
    la translation (2026-10-10, generalisation demandee par Gemini)."""
    tx = torch.zeros((N_NODES, N_NODES), dtype=torch.complex128)
    for i in range(GRID_SIDE):
        for j in range(GRID_SIDE):
            src_idx = i * GRID_SIDE + j
            dst_i = (i + 1) % GRID_SIDE
            dst_idx = dst_i * GRID_SIDE + j
            tx[dst_idx, src_idx] = 1.0
    return tx


def build_px_true():
    """P_x=i·log(Tx) -- générateur de translation discrète, même méthode
    que `build_lz_true` (logarithme matriciel d'une permutation exacte
    d'ordre fini, ici GRID_SIDE=10 au lieu de 4)."""
    tx = build_translation_permutation_matrix()
    px_true, herm_err = build_generator_from_permutation(tx, order=GRID_SIDE)
    return px_true, herm_err, tx


def build_translation_permutation_matrix_y():
    """Ty : permutation EXACTE de decalage cyclique le long de l'AUTRE
    axe (direction y -- indice de colonne j), meme principe que
    `build_translation_permutation_matrix` (direction x, indice de ligne
    i). Ajoutee 2026-10-10 pour completer la base {Px,Py,Lz} necessaire
    au test de projection/decomposition de Gemini (jusque-la seule la
    translation selon x avait ete construite)."""
    ty = torch.zeros((N_NODES, N_NODES), dtype=torch.complex128)
    for i in range(GRID_SIDE):
        for j in range(GRID_SIDE):
            src_idx = i * GRID_SIDE + j
            dst_j = (j + 1) % GRID_SIDE
            dst_idx = i * GRID_SIDE + dst_j
            ty[dst_idx, src_idx] = 1.0
    return ty


def build_py_true():
    """P_y=i·log(Ty) -- generateur de translation selon l'axe y, meme
    methode que `build_px_true`."""
    ty = build_translation_permutation_matrix_y()
    py_true, herm_err = build_generator_from_permutation(ty, order=GRID_SIDE)
    return py_true, herm_err, ty


def build_l_shape():
    """Forme 2D asymetrique (un "L") -- amplitude 1 sur les pixels actifs,
    0 ailleurs, encodage direct d'image (pas un phaseur unitaire -- ce
    spike teste le transport géométrique, pas la mémoire associative)."""
    z0 = torch.zeros(N_NODES, dtype=torch.complex128)
    # barre verticale (colonne j=2, lignes i=1..6) + barre horizontale (ligne i=6, colonnes j=2..5)
    for i in range(1, 7):
        z0[i * GRID_SIDE + 2] = 1.0
    for j in range(2, 6):
        z0[6 * GRID_SIDE + j] = 1.0
    return z0


def run_rotation_test(omega=1.0, t_max=None, n_t_points=400, n_angles=8):
    lz, herm_err = build_lz()
    z0 = build_l_shape()
    n = z0.norm().item()
    z0n = z0 / n

    eigvals, eigvecs = torch.linalg.eigh(lz)
    c0 = eigvecs.conj().T @ z0n

    # cibles tournees par le MEME operateur, angles 2*pi*k/n_angles
    targets = []
    for k in range(n_angles):
        theta = 2 * math.pi * k / n_angles
        c_target = c0 * torch.exp(-1j * eigvals * theta)
        targets.append(eigvecs @ c_target)

    if t_max is None:
        t_max = 2 * math.pi / abs(omega)  # une periode complete attendue
    t_values = [t_max * i / (n_t_points - 1) for i in range(n_t_points)]
    overlaps = {k: [] for k in range(n_angles)}
    for t in t_values:
        c_t = c0 * torch.exp(-1j * eigvals * omega * t)
        z_t = eigvecs @ c_t
        for k in range(n_angles):
            m_k = (targets[k].conj() @ z_t).abs().item()
            overlaps[k].append(m_k)

    peak_times = {k: t_values[max(range(len(overlaps[k])), key=lambda i: overlaps[k][i])]
                  for k in range(n_angles)}
    return {"herm_err": herm_err, "t_values": t_values, "overlaps": overlaps,
            "peak_times": peak_times, "eigvals": eigvals}


if __name__ == "__main__":
    lz, herm_err = build_lz()
    print(f"Erreur hermiticite de L_z : {herm_err:.2e}")
    eigvals = torch.linalg.eigvalsh(lz)
    print(f"Spectre de L_z (valeurs propres triees) :")
    print("  ", [round(v.item(), 3) for v in eigvals[:15]], "...")
    print()

    for omega in [1.0, -1.0]:
        res = run_rotation_test(omega=omega, n_angles=8)
        print(f"omega={omega:+.1f}")
        for k, t_peak in res["peak_times"].items():
            print(f"  cible k={k} (theta={360*k/8:.0f} deg) : t_pic={t_peak:.3f}  "
                  f"overlap_max={max(res['overlaps'][k]):.3f}")
        order = sorted(res["peak_times"], key=lambda k: res["peak_times"][k])
        print(f"  ordre observe : {order}  (attendu [0,1,2,...,7] si omega>0)")
        print()
