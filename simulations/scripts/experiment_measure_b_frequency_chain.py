"""Déformation progressive cercle->étoile par croissance du CONTENU
FRÉQUENTIEL SPATIAL (mode angulaire m=5), 2026-10-11, proposition de
Bertrand -- en réponse au constat que {Px,Py,Lz,Sr} ne contient aucune
composante harmonique m>0 (Px,Py=dipolaire, Lz=rotation pure, Sr non
construit=monopolaire m=0 seulement) et ne peut donc jamais, par
construction, atteindre une cible dominée par le mode m=5 (etoile a 5
branches).

Principe testé : au lieu de sauter directement cercle->étoile (Mesure B
standard, recouvrement brut nul -> superposition cohérente manifeste,
déjà établi), choisir des POINTS DE PASSAGE INTERMÉDIAIRES motivés par
la physique du mode m=5 lui-même -- r(θ,s)=r0+s·A·cos(mθ) pour
s=0,0.25,0.5,0.75,1.0 -- puis les enchaîner via le mécanisme déjà
validé (transport confiné de Fubini-Study par segments). Chaque
intermédiaire partage un fort recouvrement avec son voisin par
construction (même r0, amplitude de modulation proche) -- teste si ce
choix de points de passage informé par le spectre produit un morphing à
apparence spatiale authentiquement progressif, plutôt que la
superposition cohérente du saut direct.

PORTÉE : réutilise intégralement `build_confined_generator`
  (`experiment_measure_b_free_deformation.py`, déjà validé) -- aucune
  nouvelle primitive physique de transport, seulement une nouvelle
  famille de formes (modulation radiale harmonique) et un choix de
  points de passage.
"""
import math
import sys

import matplotlib.pyplot as plt
import torch

sys.path.insert(0, ".")
from scripts.experiment_measure_b_circle_square import build_grid_coordinates_sized
from scripts.experiment_measure_b_free_deformation import build_confined_generator

BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
SURFACE = "#fcfcfb"

GRID_SIDE = 24


def build_radial_harmonic_shape(r0=5.0, amplitude=0.0, m=5, grid_side=GRID_SIDE,
                                 offset=(0.0, 0.0)):
    """Forme pleine dont le contour est r(theta)=r0+amplitude*cos(m*theta)
    -- cercle pur a amplitude=0, etoile a m branches quand amplitude
    croit vers r0 (lobes qui se detachent). Parametrise la FAMILLE
    continue de deformations motivee par le mode angulaire m, plutot
    qu'une forme figee."""
    x_vals, y_vals = build_grid_coordinates_sized(grid_side)
    ox, oy = offset
    n = grid_side * grid_side
    z = torch.zeros(n, dtype=torch.complex128)
    for idx in range(n):
        x = x_vals[idx].item() - ox
        y = y_vals[idx].item() - oy
        r = (x ** 2 + y ** 2) ** 0.5
        theta = math.atan2(y, x)
        boundary = r0 + amplitude * math.cos(m * theta)
        if r <= boundary:
            z[idx] = 1.0
    return z


def _segment(z_start, z_end):
    h, herm_err, e1, e2 = build_confined_generator(z_start, z_end)
    alpha = (e1.conj() @ z_end).item()
    beta = (e2.conj() @ z_end).item()
    t_opt = math.atan2(abs(beta), abs(alpha))
    if t_opt < 1e-6:
        t_opt = math.pi / 2
    eigvals, eigvecs = torch.linalg.eigh(h)
    c0 = eigvecs.conj().T @ z_start
    return {"eigvals": eigvals, "eigvecs": eigvecs, "c0": c0, "t_opt": t_opt,
            "herm_err": herm_err}


def _frame_at(seg, t):
    c_t = seg["c0"] * torch.exp(-1j * seg["eigvals"] * t)
    return seg["eigvecs"] @ c_t


def _render_panel(ax, z, grid_side, title):
    grid = z.abs().reshape(grid_side, grid_side).numpy()
    ax.imshow(grid, cmap="Blues", vmin=0, vmax=1.0, origin="upper")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=9, color=TEXT_PRIMARY)
    for spine in ax.spines.values():
        spine.set_visible(False)


if __name__ == "__main__":
    gs = GRID_SIDE
    r0, a_max, m = 7.0, 6.5, 5

    fracs = [0.0, 0.25, 0.5, 0.75, 1.0]
    waypoints = [build_radial_harmonic_shape(r0=r0, amplitude=f * a_max, m=m, grid_side=gs)
                 for f in fracs]

    print("Recouvrements bruts entre points de passage consecutifs :")
    for i in range(len(waypoints) - 1):
        ov = (waypoints[i].conj() @ waypoints[i + 1]).abs().item()
        n1, n2 = waypoints[i].norm().item(), waypoints[i + 1].norm().item()
        print(f"  s={fracs[i]:.2f}->s={fracs[i+1]:.2f} : recouvrement/N={ov/(gs*gs):.4f}  "
              f"(normalise cos={ov/(n1*n2):.4f})")
    ov_direct = (waypoints[0].conj() @ waypoints[-1]).abs().item()
    print(f"\nPour comparaison, recouvrement DIRECT cercle->etoile (saut, sans "
          f"points de passage) : brut/N={ov_direct/(gs*gs):.4f}")

    # enchainement par segments (meme principe que plot_chain_demo)
    panels = [(waypoints[0], f"s=0.00 (cercle)")]
    for i in range(len(waypoints) - 1):
        seg = _segment(waypoints[i], waypoints[i + 1])
        z_mid = _frame_at(seg, seg["t_opt"] / 2)
        z_end = _frame_at(seg, seg["t_opt"])
        panels.append((z_mid, f"mi-trajet"))
        label_end = f"s={fracs[i+1]:.2f}" + (" (etoile finale)" if i == len(waypoints) - 2 else "")
        panels.append((z_end, label_end))

    n_panels = len(panels)
    fig, axes = plt.subplots(1, n_panels, figsize=(2.3 * n_panels, 2.8), facecolor=SURFACE)
    for ax, (z, label) in zip(axes, panels):
        _render_panel(ax, z, gs, label)
    fig.suptitle(f"Cercle -> Etoile (m={m}) par chaine de points de passage "
                 f"informes par le mode harmonique angulaire m={m}",
                 fontsize=12, color=TEXT_PRIMARY)
    fig.tight_layout(rect=[0, 0, 1, 0.86])
    out = "docs/results/fig_measure_b_chaine_frequentielle_2026-10-11.png"
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print(f"\nSauvegarde : {out}")

    # comparaison directe (meme protocole que Mesure B standard, saut unique)
    seg_direct = _segment(waypoints[0], waypoints[-1])
    fracs_direct = [0.0, 0.25, 0.5, 0.75, 1.0]
    fig2, axes2 = plt.subplots(1, 5, figsize=(14, 3.0), facecolor=SURFACE)
    for ax, frac in zip(axes2, fracs_direct):
        t = frac * seg_direct["t_opt"]
        z_t = _frame_at(seg_direct, t)
        label = "t=0 (cercle)" if frac == 0 else ("t=t_opt (etoile)" if frac == 1.0 else f"t={t:.2f}")
        _render_panel(ax, z_t, gs, label)
    fig2.suptitle("Pour comparaison -- saut DIRECT cercle->etoile (sans points de passage)",
                  fontsize=12, color=TEXT_PRIMARY)
    fig2.tight_layout(rect=[0, 0, 1, 0.88])
    out2 = "docs/results/fig_measure_b_saut_direct_cercle_etoile_2026-10-11.png"
    fig2.savefig(out2, dpi=150, facecolor=SURFACE)
    print(f"Sauvegarde : {out2}")
