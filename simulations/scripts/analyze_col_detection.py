"""Détection automatique des COLS via R(x,y) (2026-10-28) -- point (4) du
programme en 5 points de Bertrand : "quelles topologies de causes
probables/conséquences possibles sont la signature de contraintes fortes
ou faibles ?"

Terminologie fixée par le cadrage de Gémini (`analyze_endogenous_superposition_map.py`,
CONFIRMÉ) : un "col" au sens physique de ce projet = un point de
CONTRAINTE CAUSALE FORTE, où toutes les causes voisines convergent vers
le même effet -- c'est-à-dire R(x,y)≈1 (déterminisme, "état pur"), PAS
R≈0 (R≈0 = "carrefour"/bifurcation, contrainte faible, cf. le texte de
Gémini : "État pur (Déterminisme / Col strict) ... R≈1").

Un col au sens GÉOMÉTRIQUE (col de montagne, point-selle) est un point
qui est un MAXIMUM local le long d'un axe (la "crête" qui sépare deux
versants) et un MINIMUM local le long de l'axe perpendiculaire (le
passage qu'on emprunte pour franchir la crête). Les deux définitions
coïncident naturellement ici : un vrai "col causal" doit être un point où
R est localement élevé (contrainte forte) ET où cette zone de forte
contrainte est un ÉTROIT PASSAGE entre deux régions de contrainte plus
faible (sinon ce n'est pas un "col", c'est juste un plateau de cohérence
-- la distinction topologique importe, pas seulement la valeur de R).

Méthode (point-selle de la hessienne de R, standard en traitement
d'image/topographie) :
  1. R(x,y) lissé (filtre gaussien, σ≈1 pixel -- la grille 40x40 est
     bruitée pixel à pixel, cf. figure précédente).
  2. Hessienne H=[[R_xx,R_xy],[R_xy,R_yy]] par dérivées secondes du champ
     lissé (scipy.ndimage.gaussian_filter avec order=(2,0) etc.).
  3. Point-selle ⟺ det(H) = R_xx·R_yy - R_xy² < 0 (valeurs propres de
     signe opposé -- exactement la définition mathématique d'un col/point
     de selle, indépendante du gradient).
  4. Parmi les points-selles, regroupement en composantes connexes
     (`scipy.ndimage.label`), un col candidat par composante = le pixel
     de R maximal dans cette composante (le "sommet du col").
  5. Filtre de significativité : R_col doit dépasser un seuil (contrainte
     réellement forte, pas du bruit de grille) ET une PROMINENCE minimale
     (écart entre R_col et le R minimal dans un voisinage immédiat --
     sinon un plateau presque plat peut être classé "col" par un artefact
     numérique du signe de det(H) près de zéro).

PORTÉE : réutilise entièrement `compute_superposition_map`
  (`analyze_endogenous_superposition_map.py`, déjà validé) -- nouveauté :
  la détection automatique elle-même (étapes 1-5 ci-dessus).

BUG TROUVÉ ET CORRIGÉ en cours de route (2026-10-28, signalé par Bertrand
  -- "le graphe manque de symétrie") : les tableaux `a_img`/`r_img`/
  `det_h` sont construits avec la convention `[i,j] = (x=coords[i],
  y=coords[j])` (héritée de `build_grid_coordinates_sized`), mais
  `imshow` suppose `[ligne,colonne] = (y,x)` -- l'image affichée était
  donc TRANSPOSÉE par rapport à la géométrie réelle du billard, sans
  qu'aucun calcul ne soit faux (seul l'affichage l'était). Corrigé en
  transposant (`.T`) juste avant `imshow`, dans les deux scripts
  (`analyze_endogenous_superposition_map.py` et celui-ci) -- les
  coordonnées physiques des marqueurs (déjà indexées correctement) n'ont
  pas changé. Ce bug explique, après coup, le "col isolé" suspect
  initialement trouvé à (-8,97;+2,31) et exclu par un filtre `a_min`
  mal fondé (cf. docstring de `detect_cols`) : ce col était en réalité
  parfaitement légitime, son isolement apparent n'était qu'un artefact
  d'affichage. Le filtre `a_min` a été corrigé en conséquence (garde-fou
  minimal, pas un filtre de qualité) -- sans quoi les deux cols les plus
  intéressants physiquement (adjacents au disque) auraient été exclus à
  tort. Marqueur de l'état d'origine (x0,y0,θ0) également ajouté aux deux
  scripts (flèche + point), signalé manquant par Bertrand.

RESULTAT (2026-10-28) : 10 cols détectés (R_min=0.6, prominence_min=0.1,
  a_min=0.5), après correction du bug d'affichage. Les deux plus
  significatifs géographiquement :
  - (x,y)=(+4,87;+0,26), R=0,900, prominence=0,453 -- à 1,88 du bord du
    disque, juste à la frontière entre la zone cohérente (bleu) et la
    zone de superposition (rouge) qui s'étend à droite du disque.
  - (x,y)=(-1,79;-1,79), R=0,610, prominence=0,282 -- à seulement 0,46 à
    l'INTÉRIEUR du rayon géométrique du disque (donc juste à sa surface,
    côté bas-gauche), à la frontière opposée.
  Les 8 autres cols sont plus loin (distance au disque entre 3,2 et 7,9)
  -- cohérent avec l'attente physique que les "cols" géographiquement les
  plus nets et les plus proches du disque sont ceux directement liés à
  l'événement causal (le rebond) lui-même, les autres reflétant une
  structure de caustiques plus lointaine et plus diffuse du faisceau.

DECISION : la méthode (point-selle de la hessienne de R, garde-fous de
  bord et de prominence) détecte automatiquement des cols physiquement
  interprétables, sans aucune supervision -- répond positivement au
  point (4) du programme en 5 points de Bertrand.

LARGEUR DU PASSAGE (2026-10-28, suite -- demande explicite de Bertrand) :
  décomposition de la hessienne de R en ses deux directions principales
  (valeurs propres de signe opposé, garanti par construction du point-
  selle) ; la largeur = distance (à mi-prominence, seuil=R_col-0,5×
  prominence) le long de la direction la PLUS ÉTROITE des deux -- la
  direction perpendiculaire à la crête, celle qu'on traverse en sortant
  le plus vite de la zone cohérente. La direction la plus LARGE est
  rapportée séparément ("longueur de crête").

RESULTAT LARGEUR : balayage de level_fraction (0,3/0,5/0,7, règle des ≥3
  tentatives) -- largeur étroite moyenne stable (1,79 à 2,24 selon le
  seuil, pas de divergence). MAIS les 10/10 cols sont classés "OUVERT"
  (minorant seulement, pas une largeur exacte) : le balayage sort de la
  zone visitée par le faisceau avant de franchir le seuil, dans au moins
  une des deux directions. Diagnostiqué (pas supposé) : tester M=8000
  (×4) au lieu de M=2000 ne change quasiment rien à la surface couverte
  (972 contre 946 pixels sur 1600) -- ce n'est PAS un problème de densité
  d'échantillonnage, c'est structurel : le faisceau couvre un CORRIDOR
  fini (en forme d'éventail/branches), pas un disque plein autour de
  chaque col, donc un balayage dans une direction arbitraire sort souvent
  de la zone couverte avant que R ne retombe au niveau de seuil. Cas
  particulier notable : le col juste à la surface du disque
  ((-1,79;-1,79), largeur=1,10, le plus étroit de tous) a l'une de ses
  deux directions bloquée par le DISQUE LUI-MÊME (frontière physique
  réelle, pas un manque de données) -- distinct des autres cols, où
  c'est bien l'étendue finie du faisceau qui limite la mesure.

  Classement par largeur croissante (le plus étroit = contrainte la plus
  stricte au sens géométrique) :
    1. (-1,79;-1,79) largeur=1,10  aspect=2,5  -- à la surface du disque
    2. (-2,82;-6,92) largeur=1,14  aspect=2,9
    3. (+8,46;+5,38) largeur=1,31  aspect=4,1
    ...
    10.(+4,87;+0,26) largeur=3,76  aspect=1,4  -- le col adjacent au
       disque le plus "franc" (R=0,900) est aussi, par la largeur, le
       PLUS LARGE des dix -- contre-intuitif par rapport à la seule
       hauteur R, confirme l'intérêt de mesurer largeur ET hauteur
       séparément plutôt que d'utiliser R seul comme proxy de "force".

DECISION LARGEUR : la mesure est correcte et reproductible mais reste,
  pour cette configuration de faisceau, un MINORANT pour tous les cols --
  à ne pas citer comme largeur absolue. Le classement relatif (quel col
  est le plus étroit) est néanmoins informatif et cohérent avec la carte
  visuelle. Pour des largeurs non minorées, il faudrait un faisceau
  explicitement construit pour entourer chaque col d'intérêt (Δθ centré
  sur sa direction causale, pas sur θ0 global) -- non fait ici, piste
  ouverte. L'observation (R=0,900) vs largeur (la plus large du lot) sur
  le col le plus proche du disque est le résultat qualitatif le plus
  important de cette passe : R seul ne suffit pas à caractériser "la
  force" d'une contrainte -- un col haut et large n'est pas aussi
  "serré" qu'un col plus bas mais étroit, deux notions orthogonales de
  ce programme de recherche (point 4).
"""
import math
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import ndimage

sys.path.insert(0, ".")
from scripts.experiment_sinai_billiard_encoding import build_training_set, PHYS_SCALE
from scripts.experiment_measure_b_circle_square import build_grid_coordinates_sized
from scripts.spike_sinai_retrodiction_bloc2x2 import GRID_SIDE
from scripts.analyze_endogenous_superposition_map import compute_superposition_map

DISK_RADIUS_PHYS = 3.0


def detect_cols(r_img, mask_visited, a_img=None, a_min=0.5, sigma=1.0, r_min=0.6, prominence_min=0.1,
                 neighborhood=3, edge_margin=2):
    """Detecte les points-selles de R(x,y) (cols au sens causal ET
    geometrique). Retourne une liste de (i,j,R_col,prominence).

    edge_margin : exclut les pixels a moins de `edge_margin` du bord de la
    grille -- le filtre gaussien (mode par defaut 'reflect') peut creer de
    faux points-selles pres du bord, artefact de la condition aux limites,
    pas un signal physique.

    a_min : garde-fou minimal (A quasi nul = aucune trajectoire reelle,
    division instable) -- PAS un filtre de qualite statistique. Un
    a_min=3.0 ou 10.0 avait ete teste le 2026-10-28 en pensant corriger un
    "col isole" suspect pres du bord gauche de la grille -- ce col etait
    en realite PARFAITEMENT LEGITIME (prominence=0.359, bien connecte a la
    zone coherente voisine) : son isolement apparent venait d'un bug de
    TRANSPOSITION entre les tableaux (indexes [i,j]=(x,y)) et imshow
    (suppose [ligne,colonne]=(y,x)), corrige a part (cf. `mark_origin`/
    transposition dans le bloc figure). Un a_min=3.0 excluait au passage
    les DEUX cols les plus interessants physiquement (adjacents au disque,
    A=2.26 et A=1.57 -- narrows passages ont structurellement peu de
    trajectoires, ce n'est pas un signe de bruit). a_min=0.5 ne filtre que
    les pixels degeneres (quasi aucune trajectoire, rapport instable)."""
    # remplissage des pixels non visites par la valeur du plus proche pixel visite
    # (evite que le filtre gaussien ne "voie" un bord artificiel a 0)
    if not mask_visited.all():
        idx = ndimage.distance_transform_edt(~mask_visited, return_distances=False, return_indices=True)
        r_filled = r_img[tuple(idx)]
    else:
        r_filled = r_img

    r_smooth = ndimage.gaussian_filter(r_filled, sigma=sigma)

    r_xx = ndimage.gaussian_filter(r_filled, sigma=sigma, order=(2, 0))
    r_yy = ndimage.gaussian_filter(r_filled, sigma=sigma, order=(0, 2))
    r_xy = ndimage.gaussian_filter(r_filled, sigma=sigma, order=(1, 1))
    det_h = r_xx * r_yy - r_xy ** 2

    edge_mask = np.ones_like(mask_visited)
    edge_mask[:edge_margin, :] = False
    edge_mask[-edge_margin:, :] = False
    edge_mask[:, :edge_margin] = False
    edge_mask[:, -edge_margin:] = False

    saddle_mask = (det_h < 0) & mask_visited & edge_mask
    labeled, n_components = ndimage.label(saddle_mask)
    print(f"  composantes de points-selles trouvées (avant filtre) : {n_components}")

    cols = []
    for comp_id in range(1, n_components + 1):
        comp_mask = labeled == comp_id
        if comp_mask.sum() < 1:
            continue
        r_comp = np.where(comp_mask, r_smooth, -np.inf)
        flat_idx = r_comp.argmax()
        i, j = np.unravel_index(flat_idx, r_comp.shape)
        r_col = r_smooth[i, j]

        # prominence : ecart entre R_col et le R minimal dans un voisinage immediat
        i0, i1 = max(0, i - neighborhood), min(r_smooth.shape[0], i + neighborhood + 1)
        j0, j1 = max(0, j - neighborhood), min(r_smooth.shape[1], j + neighborhood + 1)
        neighborhood_mask = mask_visited[i0:i1, j0:j1]
        if neighborhood_mask.sum() < 3:
            continue
        r_neighborhood_min = r_smooth[i0:i1, j0:j1][neighborhood_mask].min()
        prominence = r_col - r_neighborhood_min

        if a_img is not None and a_img[i, j] < a_min:
            continue  # artefact de sous-echantillonnage, pas un vrai col

        if r_col >= r_min and prominence >= prominence_min:
            cols.append((i, j, r_col, prominence))

    return cols, r_smooth, det_h, (r_xx, r_yy, r_xy)


def _scan_width(r_smooth, mask_visited, i, j, evec, threshold, max_radius_pixels, pixel_step):
    """Balaye R le long de la direction `evec` (unitaire, coordonnees de
    pixel) depuis (i,j), dans les deux sens, jusqu'a ce que R passe sous
    `threshold`. Retourne (largeur_en_pixels, ouvert) -- `ouvert=True` si
    le seuil n'a jamais ete franchi dans `max_radius_pixels` (minorant,
    pas une vraie largeur -- le passage continue au-dela de la grille/zone
    visitee)."""
    side = r_smooth.shape[0]

    def scan_side(sign):
        t_prev, v_prev = 0.0, r_smooth[i, j]
        t = pixel_step
        while t <= max_radius_pixels:
            pi, pj = i + sign * t * evec[0], j + sign * t * evec[1]
            if pi < 0 or pi >= side - 1 or pj < 0 or pj >= side - 1:
                return t_prev, True  # sorti de la grille avant d'avoir franchi le seuil
            v = ndimage.map_coordinates(r_smooth, [[pi], [pj]], order=1, mode="nearest")[0]
            visited = ndimage.map_coordinates(mask_visited.astype(np.float64), [[pi], [pj]], order=1,
                                               mode="constant", cval=0.0)[0] > 0.5
            if not visited:
                return t_prev, True  # sorti de la zone visitee par le faisceau
            if v < threshold:
                # interpolation lineaire entre (t_prev,v_prev) et (t,v) pour le point exact de franchissement
                frac = (v_prev - threshold) / (v_prev - v) if v_prev != v else 0.0
                return t_prev + frac * (t - t_prev), False
            t_prev, v_prev = t, v
            t += pixel_step
        return max_radius_pixels, True  # jamais franchi -- minorant

    t_pos, open_pos = scan_side(+1)
    t_neg, open_neg = scan_side(-1)
    return t_pos + t_neg, (open_pos or open_neg)


def measure_col_width(r_smooth, mask_visited, i, j, r_xx, r_yy, r_xy, prominence,
                       level_fraction=0.5, max_radius_pixels=15.0, pixel_step=0.25):
    """Largeur du passage a un col : decompose la hessienne de R en ses
    deux directions principales (valeurs propres de signe oppose par
    definition d'un point-selle), mesure la largeur a mi-prominence
    (seuil = R_col - level_fraction*prominence) le long de CHACUNE des
    deux directions. La plus etroite = largeur du passage (le
    "goulet" -- la direction qu'on traverse en sortant rapidement de la
    zone coherente) ; la plus large = longueur de la crete (la direction
    le long de laquelle on reste dans la zone coherente plus longtemps).
    Retourne (largeur_etroite, largeur_large, angle_etroite_rad, ouvert_etroit)
    -- en PIXELS DE GRILLE (conversion en unites physiques faite par
    l'appelant via PHYS_SCALE, le pas de grille est isotrope)."""
    h_matrix = np.array([[r_xx[i, j], r_xy[i, j]], [r_xy[i, j], r_yy[i, j]]])
    eigvals, eigvecs = np.linalg.eigh(h_matrix)
    r_col = r_smooth[i, j]
    threshold = r_col - level_fraction * prominence

    widths, opens = [], []
    for k in range(2):
        evec = eigvecs[:, k]
        w, is_open = _scan_width(r_smooth, mask_visited, i, j, evec, threshold, max_radius_pixels, pixel_step)
        widths.append(w)
        opens.append(is_open)

    order = np.argsort(widths)
    k_narrow, k_wide = order[0], order[1]
    angle_narrow = math.atan2(eigvecs[1, k_narrow], eigvecs[0, k_narrow])
    return widths[k_narrow], widths[k_wide], angle_narrow, opens[k_narrow]


if __name__ == "__main__":
    print("=== Détection automatique des cols via R(x,y) ===\n")

    x0, y0 = -8.0, 0.3
    theta0 = 0.3
    speed = 1.0
    delta_theta = 0.2
    t1 = 30.0
    n_train = 2000
    seed = 0

    print(f"faisceau : θ0={theta0} ± {delta_theta} rad, M={n_train} trajectoires, t1={t1}")
    train_pairs = build_training_set(x0, y0, theta0, speed, delta_theta, t1, n_train, seed=seed)
    gen = torch.Generator().manual_seed(seed)
    delta_thetas = [(torch.rand((), generator=gen).item() * 2 - 1) * delta_theta for _ in range(n_train)]

    a_map, psi_map, r_map, x_phys, y_phys = compute_superposition_map(train_pairs, delta_thetas)

    side = GRID_SIDE
    a_img = a_map.reshape(side, side).numpy()
    r_img = r_map.reshape(side, side).numpy()
    mask_visited = a_img > a_img.max() * 0.01

    print(f"pixels atteints : {mask_visited.sum()} / {side * side}\n")

    print("--- Détection (seuil R_min=0.6, prominence_min=0.1, a_min=0.5, règle des ≥3 tentatives) ---")
    for r_min, prominence_min in [(0.6, 0.1), (0.5, 0.05), (0.7, 0.15)]:
        cols, r_smooth, det_h, _ = detect_cols(r_img, mask_visited, a_img=a_img, a_min=0.5,
                                                r_min=r_min, prominence_min=prominence_min)
        print(f"  R_min={r_min} prominence_min={prominence_min} : {len(cols)} cols retenus")

    cols, r_smooth, det_h, (r_xx, r_yy, r_xy) = detect_cols(r_img, mask_visited, a_img=a_img, a_min=0.5,
                                                             r_min=0.6, prominence_min=0.1)
    print(f"\n--- Cols retenus (R_min=0.6, prominence_min=0.1) : {len(cols)} ---")
    phys_x_vec = x_phys.reshape(side, side).numpy()
    phys_y_vec = y_phys.reshape(side, side).numpy()

    print("\n--- Largeur du passage (mi-prominence, règle des ≥3 tentatives sur level_fraction) ---")
    cols_with_width = []
    for i, j, r_col, prom in cols:
        w_narrow, w_wide, angle, is_open = measure_col_width(r_smooth, mask_visited, i, j, r_xx, r_yy, r_xy, prom)
        w_narrow_phys = w_narrow * PHYS_SCALE
        w_wide_phys = w_wide * PHYS_SCALE
        cols_with_width.append((i, j, r_col, prom, w_narrow_phys, w_wide_phys, angle, is_open))

    for level_fraction in [0.3, 0.5, 0.7]:
        n_open = 0
        widths_at_level = []
        for i, j, r_col, prom in cols:
            w_narrow, _, _, is_open = measure_col_width(r_smooth, mask_visited, i, j, r_xx, r_yy, r_xy, prom,
                                                          level_fraction=level_fraction)
            widths_at_level.append(w_narrow * PHYS_SCALE)
            n_open += int(is_open)
        print(f"  level_fraction={level_fraction} : largeur étroite moyenne={np.mean(widths_at_level):.2f}  "
              f"(cols avec passage \"ouvert\", minorant seulement : {n_open}/{len(cols)})")

    print(f"\n--- Cols triés par largeur du passage croissante (level_fraction=0.5) ---")
    for i, j, r_col, prom, w_narrow, w_wide, angle, is_open in sorted(cols_with_width, key=lambda c: c[4]):
        xc, yc = phys_x_vec[i, j], phys_y_vec[i, j]
        dist_disk = math.hypot(xc, yc) - DISK_RADIUS_PHYS
        aspect = w_wide / w_narrow if w_narrow > 1e-6 else float("inf")
        flag = " (OUVERT -- minorant)" if is_open else ""
        print(f"  (x,y)=({xc:+.2f},{yc:+.2f})  R={r_col:.3f}  prominence={prom:.3f}  "
              f"largeur={w_narrow:.2f}{flag}  longueur_crête={w_wide:.2f}  aspect={aspect:.1f}  "
              f"dist_disque={dist_disk:+.2f}")

    # --- figure ---
    # CORRECTIF (2026-10-28, Bertrand) : meme bug d'orientation que
    # analyze_endogenous_superposition_map.py -- tableaux indexes
    # [i,j]=(x,y), imshow suppose [ligne,colonne]=(y,x). Transposition
    # appliquee avant imshow ; les coordonnees physiques des marqueurs
    # (phys_x_vec/phys_y_vec, deja indexees correctement) restent
    # inchangees -- c'est ce decalage qui faisait apparaitre un "col"
    # comme isole/deconnecte de la zone coloree qu'il decrivait en realite.
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    extent = [x_phys.min().item(), x_phys.max().item(), y_phys.min().item(), y_phys.max().item()]

    def mark_origin(ax):
        ax.plot(x0, y0, marker="o", markersize=10, color="black", markeredgecolor="white",
                markeredgewidth=1.5, zorder=7, label="état d'origine (x0,y0)")
        ax.annotate("", xy=(x0 + 2.5 * math.cos(theta0), y0 + 2.5 * math.sin(theta0)), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="->", color="black", linewidth=2), zorder=7)

    ax = axes[0]
    r_display = r_img.copy()
    r_display[~mask_visited] = np.nan
    im0 = ax.imshow(r_display.T, origin="lower", extent=extent, cmap="RdYlBu", vmin=0, vmax=1)
    ax.set_title("R(x,y) -- cols détectés (points-selles, R≥0.6)")
    disk = plt.Circle((0, 0), DISK_RADIUS_PHYS, fill=False, color="#ff00ff", linewidth=2.5, label="disque", zorder=5)
    ax.add_patch(disk)
    for i, j, r_col, prom, w_narrow, w_wide, angle, is_open in cols_with_width:
        xc, yc = phys_x_vec[i, j], phys_y_vec[i, j]
        ax.plot(xc, yc, marker="*", markersize=14, color="black", markeredgecolor="white",
                markeredgewidth=1, zorder=6)
        # segment le long de la direction ETROITE (largeur du passage), longueur = w_narrow
        dx, dy = math.cos(angle) * w_narrow / 2, math.sin(angle) * w_narrow / 2
        style = ":" if is_open else "-"
        ax.plot([xc - dx, xc + dx], [yc - dy, yc + dy], color="lime", linewidth=2.5, linestyle=style, zorder=6)
    ax.plot([], [], marker="*", markersize=14, color="black", markeredgecolor="white",
             linestyle="none", label="col détecté")
    ax.plot([], [], color="lime", linewidth=2.5, label="largeur du passage (pointillé=minorant)")
    mark_origin(ax)
    ax.legend(loc="upper right", fontsize=7)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    fig.colorbar(im0, ax=ax, fraction=0.046)

    ax2 = axes[1]
    det_display = det_h.copy()
    det_display[~mask_visited] = np.nan
    im1 = ax2.imshow(det_display.T, origin="lower", extent=extent, cmap="PuOr",
                      vmin=-np.nanmax(np.abs(det_display)), vmax=np.nanmax(np.abs(det_display)))
    ax2.set_title("det(Hessienne de R) -- négatif (orange) = point-selle")
    disk2 = plt.Circle((0, 0), DISK_RADIUS_PHYS, fill=False, color="#00ff00", linewidth=2.5, label="disque", zorder=5)
    ax2.add_patch(disk2)
    mark_origin(ax2)
    ax2.legend(loc="upper right", fontsize=7)
    ax2.set_xlabel("x")
    ax2.set_ylabel("y")
    fig.colorbar(im1, ax=ax2, fraction=0.046)

    fig.suptitle(f"Détection de cols causaux -- faisceau θ0={theta0}±{delta_theta} rad, M={n_train}, t1={t1}")
    fig.tight_layout()
    out_path = "docs/results/col_detection_2026-10-28.png"
    fig.savefig(out_path, dpi=150)
    print(f"\nfigure sauvegardée : {out_path}")
