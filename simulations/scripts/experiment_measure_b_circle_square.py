"""Mesure B -- démonstration sur formes concrètes 2D (2026-10-10,
priorité 1 convenue avec Gémini/Bertrand) : remplace les motifs phaseurs
aléatoires par deux formes spatiales réelles sur la grille 10x10 (un
cercle et un carré), pour ancrer le transport confiné `H_trans`
(géodésique de Fubini-Study, déjà validé sur `z_A,z_B` abstraits) dans
une déformation visuellement interprétable.

PORTÉE: réutilise `build_confined_generator`/`trace_trajectory`
  (`experiment_measure_b_free_deformation.py`, déjà validés) et
  `build_grid_coordinates`/`GRID_SIDE`/`N_NODES`
  (`experiment_hopfield_spatial_rotation.py`, déjà validés) -- aucune
  nouvelle primitive physique, seulement de nouvelles formes de test.
"""
import math
import sys

import torch

sys.path.insert(0, ".")
from scripts.experiment_hopfield_spatial_rotation import GRID_SIDE, N_NODES, build_grid_coordinates
from scripts.experiment_measure_b_free_deformation import build_confined_generator, trace_trajectory


def build_grid_coordinates_sized(grid_side):
    """Variante parametree de `build_grid_coordinates` (2026-10-10,
    demande Bertrand -- tester a 20x20+ sans toucher a la constante
    globale GRID_SIDE=10 utilisee ailleurs pour la rotation/translation
    deja validees). Coordonnees centrees, memes conventions."""
    coords = torch.arange(grid_side, dtype=torch.float64) - (grid_side - 1) / 2.0
    x_vals = coords.repeat_interleave(grid_side)
    y_vals = coords.repeat(grid_side)
    return x_vals, y_vals


def build_circle_shape(radius=3.0, grid_side=GRID_SIDE, offset=(0.0, 0.0)):
    """Disque plein centre sur la grille -- amplitude 1 si distance au
    centre <= radius, 0 ailleurs. `offset` deplace le centre hors de
    l'origine (2026-10-10, galerie translation/rotation/agrandissement)."""
    x_vals, y_vals = build_grid_coordinates_sized(grid_side)
    ox, oy = offset
    n = grid_side * grid_side
    z = torch.zeros(n, dtype=torch.complex128)
    for idx in range(n):
        r = ((x_vals[idx].item() - ox) ** 2 + (y_vals[idx].item() - oy) ** 2) ** 0.5
        if r <= radius:
            z[idx] = 1.0
    return z


def build_square_shape(half_side=3.0, grid_side=GRID_SIDE, offset=(0.0, 0.0)):
    """Carre plein centre sur la grille -- amplitude 1 si |x-ox|<=half_side
    ET |y-oy|<=half_side, 0 ailleurs."""
    x_vals, y_vals = build_grid_coordinates_sized(grid_side)
    ox, oy = offset
    n = grid_side * grid_side
    z = torch.zeros(n, dtype=torch.complex128)
    for idx in range(n):
        if abs(x_vals[idx].item() - ox) <= half_side and abs(y_vals[idx].item() - oy) <= half_side:
            z[idx] = 1.0
    return z


def build_circle_outline_shape(radius=6.0, thickness=2.0, grid_side=GRID_SIDE,
                                offset=(0.0, 0.0)):
    """Contour de cercle (anneau) -- amplitude 1 si radius-thickness < r
    <= radius, 0 ailleurs (interieur du disque vide, 2026-10-10, demande
    Bertrand -- forme creuse, moins de recouvrement trivial qu'un disque
    plein avec un carre plein). `offset` deplace le centre (2026-10-14,
    demande de placement disjoint)."""
    x_vals, y_vals = build_grid_coordinates_sized(grid_side)
    ox, oy = offset
    n = grid_side * grid_side
    z = torch.zeros(n, dtype=torch.complex128)
    for idx in range(n):
        r = ((x_vals[idx].item() - ox) ** 2 + (y_vals[idx].item() - oy) ** 2) ** 0.5
        if radius - thickness < r <= radius:
            z[idx] = 1.0
    return z


def build_square_outline_shape(half_side=6.0, thickness=2.0, grid_side=GRID_SIDE,
                                offset=(0.0, 0.0)):
    """Contour de carre (cadre) -- amplitude 1 si dans le carre externe
    MAIS PAS dans le carre interne (half_side-thickness), 0 ailleurs."""
    x_vals, y_vals = build_grid_coordinates_sized(grid_side)
    ox, oy = offset
    n = grid_side * grid_side
    inner = half_side - thickness
    z = torch.zeros(n, dtype=torch.complex128)
    for idx in range(n):
        x = x_vals[idx].item() - ox
        y = y_vals[idx].item() - oy
        in_outer = abs(x) <= half_side and abs(y) <= half_side
        in_inner = abs(x) <= inner and abs(y) <= inner
        if in_outer and not in_inner:
            z[idx] = 1.0
    return z


def build_diamond_outline_shape(half_diag=6.0, thickness=2.0, grid_side=GRID_SIDE,
                                 offset=(0.0, 0.0)):
    """Contour de losange (|x|+|y|=half_diag) -- amplitude 1 dans la
    bande half_diag-thickness < |x|+|y| <= half_diag, 0 ailleurs.
    Forme creuse supplementaire (2026-10-10, chaine sequentielle a 4
    formes demandee par Gemini -- substitut a une croix creuse, plus
    simple a definir proprement sans ambiguite de coins)."""
    x_vals, y_vals = build_grid_coordinates_sized(grid_side)
    ox, oy = offset
    n = grid_side * grid_side
    z = torch.zeros(n, dtype=torch.complex128)
    for idx in range(n):
        x = x_vals[idx].item() - ox
        y = y_vals[idx].item() - oy
        d = abs(x) + abs(y)
        if half_diag - thickness < d <= half_diag:
            z[idx] = 1.0
    return z


def build_triangle_outline_shape(size=6.0, thickness=2.0, grid_side=GRID_SIDE,
                                  offset=(0.0, 0.0), rotation_deg=0.0):
    """Contour de triangle -- amplitude 1 dans le triangle plein de
    parametre `size` MAIS PAS dans le triangle plein interieur de
    parametre `size-thickness` (meme sommet/orientation), 0 ailleurs."""
    x_vals, y_vals = build_grid_coordinates_sized(grid_side)
    ox, oy = offset
    inner = size - thickness
    n = grid_side * grid_side
    z = torch.zeros(n, dtype=torch.complex128)
    for idx in range(n):
        x, y = _rotate_to_local_frame(x_vals[idx].item() - ox, y_vals[idx].item() - oy, rotation_deg)
        in_outer = False
        if -size <= y <= size:
            half_width = size * (size - y) / (2 * size)
            in_outer = abs(x) <= half_width
        in_inner = False
        if in_outer and -inner <= y <= inner:
            half_width_in = inner * (inner - y) / (2 * inner)
            in_inner = abs(x) <= half_width_in
        if in_outer and not in_inner:
            z[idx] = 1.0
    return z


def _rotate_to_local_frame(x, y, rotation_deg):
    """Applique la rotation INVERSE a une coordonnee de requete, pour
    tester l'appartenance a une forme definie dans son repere local
    puis affichee tournee de `rotation_deg` dans le repere de la grille
    (2026-10-10, generalisation demandee par Bertrand pour une galerie
    de figures translation/rotation/agrandissement/trous/chaines)."""
    if rotation_deg == 0.0:
        return x, y
    a = -math.radians(rotation_deg)
    ca, sa = math.cos(a), math.sin(a)
    return x * ca - y * sa, x * sa + y * ca


def build_triangle_shape(size=4.0, grid_side=GRID_SIDE, offset=(0.0, 0.0),
                          rotation_deg=0.0):
    """Triangle plein, pointe en haut, base en bas -- amplitude 1 si
    |y-oy|<=size ET |x-ox|<=demi-largeur(y) (largeur nulle a la pointe,
    maximale a la base). `offset` deplace le centre hors de l'origine
    (2026-10-10, test de placement asymmetrique, demande Bertrand).
    `rotation_deg` tourne la forme dans le repere de la grille (teste
    dans son repere local apres rotation inverse de la requete)."""
    x_vals, y_vals = build_grid_coordinates_sized(grid_side)
    ox, oy = offset
    n = grid_side * grid_side
    z = torch.zeros(n, dtype=torch.complex128)
    for idx in range(n):
        x, y = _rotate_to_local_frame(x_vals[idx].item() - ox, y_vals[idx].item() - oy, rotation_deg)
        if -size <= y <= size:
            half_width = size * (size - y) / (2 * size)
            if abs(x) <= half_width:
                z[idx] = 1.0
    return z


def build_cross_shape(arm_half_length=4.0, arm_half_width=1.0, grid_side=GRID_SIDE,
                       offset=(0.0, 0.0), rotation_deg=0.0):
    """Croix pleine (plus) -- union de deux barres rectangulaires
    perpendiculaires centrees. Forme non convexe, sans symetrie de
    rotation continue, contraste avec le disque/carre deja testes."""
    x_vals, y_vals = build_grid_coordinates_sized(grid_side)
    ox, oy = offset
    n = grid_side * grid_side
    z = torch.zeros(n, dtype=torch.complex128)
    for idx in range(n):
        x, y = _rotate_to_local_frame(x_vals[idx].item() - ox, y_vals[idx].item() - oy, rotation_deg)
        vertical_bar = abs(x) <= arm_half_width and abs(y) <= arm_half_length
        horizontal_bar = abs(y) <= arm_half_width and abs(x) <= arm_half_length
        if vertical_bar or horizontal_bar:
            z[idx] = 1.0
    return z


def build_star_shape(r_outer=5.0, r_inner=2.0, n_points=5, grid_side=GRID_SIDE,
                      offset=(0.0, 0.0), rotation_deg=0.0):
    """Etoile pleine a `n_points` branches -- frontiere r(theta) oscillant
    entre r_inner (creux entre deux branches) et r_outer (pointe d'une
    branche) par onde triangulaire sur chaque secteur angulaire
    2*pi/n_points. Forme la plus geometriquement riche de cette serie
    (concavites multiples), teste la generalite du transport confine
    au-dela des formes convexes/centro-symetriques deja validees."""
    x_vals, y_vals = build_grid_coordinates_sized(grid_side)
    ox, oy = offset
    n = grid_side * grid_side
    z = torch.zeros(n, dtype=torch.complex128)
    sector = 2 * math.pi / n_points
    for idx in range(n):
        x, y = _rotate_to_local_frame(x_vals[idx].item() - ox, y_vals[idx].item() - oy, rotation_deg)
        r = (x ** 2 + y ** 2) ** 0.5
        theta = math.atan2(y, x) % sector
        s = theta / sector
        triangle_wave = 1.0 - abs(2 * s - 1.0)
        boundary_r = r_inner + (r_outer - r_inner) * triangle_wave
        if r <= boundary_r:
            z[idx] = 1.0
    return z


def build_square_with_holes_shape(half_side=6.0, hole_specs=(), grid_side=GRID_SIDE,
                                   offset=(0.0, 0.0)):
    """Carre plein troue -- amplitude 1 dans le carre EXCEPTE dans un ou
    plusieurs disques retires (`hole_specs` = liste de (cx,cy,r) relatifs
    au centre du carre). Modifie la CONVEXITE/la connexite de la forme
    (2026-10-10, demande Bertrand -- un carre plein est simplement
    connexe, un carre a N trous a une topologie a N+1 composantes de
    frontiere) -- generalisation directe du cadre/anneau deja valides
    (1 seul trou) a un nombre de trous arbitraire."""
    x_vals, y_vals = build_grid_coordinates_sized(grid_side)
    ox, oy = offset
    n = grid_side * grid_side
    z = torch.zeros(n, dtype=torch.complex128)
    for idx in range(n):
        x = x_vals[idx].item() - ox
        y = y_vals[idx].item() - oy
        if abs(x) <= half_side and abs(y) <= half_side:
            in_hole = any((x - hx) ** 2 + (y - hy) ** 2 <= hr ** 2 for hx, hy, hr in hole_specs)
            if not in_hole:
                z[idx] = 1.0
    return z


def render_ascii(z, threshold=0.5):
    """Rendu texte rapide de |z| sur la grille, pour inspection visuelle
    immediate sans sortir de figure."""
    probs = z.abs()
    lines = []
    for i in range(GRID_SIDE):
        row = ""
        for j in range(GRID_SIDE):
            v = probs[i * GRID_SIDE + j].item()
            row += "#" if v > threshold else ("." if v > 0.05 else " ")
        lines.append(row)
    return "\n".join(lines)


if __name__ == "__main__":
    z_circle = build_circle_shape(radius=3.0)
    z_square = build_square_shape(half_side=3.0)

    print("Cercle (rayon 3) :")
    print(render_ascii(z_circle))
    print(f"  norme^2 = {z_circle.norm().item()**2:.0f}  (nb pixels actifs)")
    print()
    print("Carre (demi-cote 3) :")
    print(render_ascii(z_square))
    print(f"  norme^2 = {z_square.norm().item()**2:.0f}  (nb pixels actifs)")
    print()

    overlap = (z_circle.conj() @ z_square).abs().item()
    print(f"Recouvrement brut |<cercle|carre>| = {overlap:.4f}  "
          f"(normalise /N = {overlap/N_NODES:.4f})")
    print()

    h_trans, herm_err, e1, e2 = build_confined_generator(z_circle, z_square)
    print(f"Hermiticite H_trans : {herm_err:.2e}")

    # t_opt = angle d'approche la plus proche de z_square dans span(e1,e2)
    # (PAS pi/2 en general -- pi/2 n'est l'angle optimal que si z_square
    # est exactement proportionnel a e2, ce qui suppose un recouvrement
    # brut nul avec z_circle ; ici le cercle est presque entierement
    # contenu dans le carre, recouvrement eleve, donc t_opt << pi/2)
    alpha = (e1.conj() @ z_square).item()
    beta = (e2.conj() @ z_square).item()
    t_opt = math.atan2(abs(beta), abs(alpha))
    print(f"t_opt (approche la plus proche de z_square) = {t_opt:.4f} rad "
          f"({math.degrees(t_opt):.1f} deg) -- PAS pi/2={math.pi/2:.4f}")

    t_max = 2 * t_opt  # fenetre centree sur le point d'approche optimale
    n_points = 50
    trace = trace_trajectory(h_trans, z_circle, z_circle, z_square, t_max, n_points)

    # recouvrements NORMALISES (independants de la densite/norme des
    # formes -- cosinus au carre, borne a [0,1], =1 au point de depart/
    # d'approche optimale) plutot que la convention /N^2 calibree pour
    # des motifs pleine densite (norme^2=N)
    norm_a2 = z_circle.norm().item() ** 2
    norm_b2 = z_square.norm().item() ** 2
    print()
    print("Profil NORMALISE m_A(t) [cercle] / m_B(t) [carre] / P_utile(t) :")
    for p in trace[::5]:
        z_t_norm2 = p["C"] * N_NODES  # C(t)=||z(t)||^2/N -> ||z(t)||^2
        m_a_norm = p["m_A"] * N_NODES ** 2 / (norm_a2 * z_t_norm2)
        m_b_norm = p["m_B"] * N_NODES ** 2 / (norm_b2 * z_t_norm2)
        print(f"  t={p['t']:.3f}  m_A_norm={m_a_norm:.4f}  m_B_norm={m_b_norm:.4f}  "
              f"somme={m_a_norm+m_b_norm:.4f}")

    # rendu visuel a quelques instants cles
    print()
    print("Rendu spatial a quelques instants :")
    eigvals, eigvecs = torch.linalg.eigh(h_trans)
    c0 = eigvecs.conj().T @ z_circle
    for frac in [0.0, 0.25, 0.5, 0.75, 1.0]:
        t = frac * t_max
        c_t = c0 * torch.exp(-1j * eigvals * t)
        z_t = eigvecs @ c_t
        print(f"--- t={t:.3f} (frac={frac:.2f}) ---")
        print(render_ascii(z_t, threshold=z_t.abs().max().item() * 0.5))
        print()
