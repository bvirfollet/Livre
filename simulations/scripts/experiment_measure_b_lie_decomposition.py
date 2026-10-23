"""Test de projection -- H_trans (géodésique de Fubini-Study, Mesure B)
se décompose-t-il sur la base de générateurs de Lie déjà validés
{Px,Py,Lz} (2026-10-10, proposition de Gémini, discutée avec Bertrand) ?

Question posée (Gémini) : pour qu'une couche BERT-H apprenne à produire
le transport entre deux tokens/formes comme une combinaison
H_trans=Σc_a·G_a (coefficients réels, G_a=générateurs canoniques de
translation/rotation/dilatation), encore faut-il que cette décomposition
soit mathématiquement possible -- avant tout investissement
architectural (couches empilées, apprentissage des c_a), on teste le
principe lui-même par projection/régression linéaire.

Prédiction falsifiable, posée avant le calcul :
  - Mouvement RIGIDE connu (translation pure, rotation pure) : le
    résidu de projection sur {Px,Py,Lz} doit être FAIBLE -- H_trans doit
    s'aligner sur le générateur correspondant.
  - Changement de FORME non rigide (cercle -> étoile, topologiquement
    distinct) : le résidu doit rester GRAND -- aucune combinaison de
    générateurs de mouvement rigide ne peut produire une déformation
    topologique.
  - Témoin négatif : projection sur 3 générateurs hermitiens ALÉATOIRES
    (même nombre de degrés de liberté que {Px,Py,Lz}) -- doit donner un
    résidu grand dans TOUS les cas, pour écarter l'explication triviale
    "3 degrés de liberté suffisent à expliquer n'importe quoi dans un
    espace de dimension N²".

PORTÉE : réutilise intégralement `build_px_true`/`build_py_true`
  (nouveau, generalisation symétrique de Px)/`build_lz_true`
  (`experiment_hopfield_spatial_rotation.py`, tous déjà validés -- log
  matriciel d'une permutation exacte), `build_confined_generator`
  (`experiment_measure_b_free_deformation.py`) et les constructeurs de
  formes (`experiment_measure_b_circle_square.py`) -- aucune nouvelle
  primitive physique, seulement une régression linéaire sur des
  matrices déjà construites.
"""
import sys

import torch

sys.path.insert(0, ".")
from scripts.experiment_hopfield_spatial_rotation import (
    GRID_SIDE, N_NODES, build_px_true, build_py_true, build_lz_true)
from scripts.experiment_measure_b_circle_square import (
    build_circle_shape, build_triangle_shape, build_star_shape)
from scripts.experiment_measure_b_free_deformation import build_confined_generator


def flatten_real(h):
    """Concatene partie reelle et partie imaginaire aplaties -- transforme
    la regression complexe en regression reelle standard (les
    coefficients c_a sont reels par construction, Sigma c_a G_a reste
    hermitien ssi chaque G_a l'est)."""
    return torch.cat([h.real.flatten(), h.imag.flatten()])


def project_onto_basis(h_target, basis):
    """Moindres carres reels : h_target ~= Sigma c_a basis[a], c_a reels.
    Retourne les coefficients et le residu relatif de Frobenius
    ||h_target - Sigma c_a basis[a]||_F / ||h_target||_F."""
    design = torch.stack([flatten_real(g) for g in basis], dim=1)  # (2*N^2, n_basis)
    target = flatten_real(h_target)
    sol = torch.linalg.lstsq(design, target.unsqueeze(1)).solution.squeeze(1)
    reconstructed = sum(c.item() * g for c, g in zip(sol, basis))
    residual = (h_target - reconstructed).norm().item() / h_target.norm().item()
    return sol, residual


def random_hermitian(n, seed):
    gen = torch.Generator().manual_seed(seed)
    a = torch.randn(n, n, generator=gen, dtype=torch.float64) + \
        1j * torch.randn(n, n, generator=gen, dtype=torch.float64)
    a = a.to(torch.complex128)
    return (a + a.conj().T) / 2


if __name__ == "__main__":
    gs = GRID_SIDE  # 10 -- impose par Px/Py/Lz (log de permutation d'ordre fini exact)

    px, herm_px, _ = build_px_true()
    py, herm_py, _ = build_py_true()
    lz, herm_lz, _ = build_lz_true()
    print(f"Hermiticite Px={herm_px:.2e}  Py={herm_py:.2e}  Lz={herm_lz:.2e}")
    basis_lie = [px, py, lz]

    basis_random = [random_hermitian(N_NODES, seed=s) for s in (1001, 1002, 1003)]

    cases = []

    # Cas 1 -- translation pure (meme cercle, deux positions le long de x)
    z_t0 = build_circle_shape(radius=1.3, grid_side=gs, offset=(-2.5, 0.0))
    z_t1 = build_circle_shape(radius=1.3, grid_side=gs, offset=(2.5, 0.0))
    cases.append(("Translation pure (cercle, axe x)", z_t0, z_t1))

    # Cas 2 -- rotation pure (triangle, 0 -> 90 deg, ancre exacte C4)
    z_r0 = build_triangle_shape(size=3.0, grid_side=gs, rotation_deg=0.0)
    z_r1 = build_triangle_shape(size=3.0, grid_side=gs, rotation_deg=90.0)
    cases.append(("Rotation pure (triangle, 0->90 deg)", z_r0, z_r1))

    # Cas 3 -- changement de forme non rigide (cercle -> etoile)
    z_c = build_circle_shape(radius=3.0, grid_side=gs)
    z_s = build_star_shape(r_outer=4.0, r_inner=1.5, n_points=5, grid_side=gs)
    cases.append(("Non rigide (cercle -> etoile)", z_c, z_s))

    print()
    for name, z_a, z_b in cases:
        h_trans, herm_err, e1, e2 = build_confined_generator(z_a, z_b)
        coeffs_lie, residual_lie = project_onto_basis(h_trans, basis_lie)
        _, residual_random = project_onto_basis(h_trans, basis_random)
        print(f"=== {name} ===")
        print(f"  hermiticite H_trans : {herm_err:.2e}")
        print(f"  projection sur {{Px,Py,Lz}} : c=({coeffs_lie[0]:.4f}, "
              f"{coeffs_lie[1]:.4f}, {coeffs_lie[2]:.4f})  "
              f"residu relatif = {residual_lie:.4f}")
        print(f"  projection sur 3 generateurs ALEATOIRES (temoin) : "
              f"residu relatif = {residual_random:.4f}")
        print()
