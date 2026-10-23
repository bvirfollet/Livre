"""Figures -- clôture du socle de transport de jauge (amorce par gradient,
généralisation à la translation), 2026-10-10. Même palette et conventions
que `plot_hopfield_phase_diagrams.py`/`plot_rotation_recall_figures.py`.
Lit les résultats déjà archivés dans `docs/results/`, ne relance aucun
calcul.
"""
import json

import matplotlib.pyplot as plt

BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
SURFACE = "#fcfcfb"


def _style_axis(ax):
    ax.set_facecolor(SURFACE)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=TEXT_SECONDARY)


def plot_gradient_omega_comparison(
        path="docs/results/rotation_gradient_omega_comparison_2026-10-10.json",
        out="docs/results/fig_rotation_omega_gradient_vs_fixe_2026-10-10.png"):
    with open(path) as f:
        data = json.load(f)
    angles = [r["angle"] for r in data["fixed"]]
    fixe_90 = [r["taux_90"] for r in data["fixed"]]
    grad_90 = [r["taux_90"] for r in data["gradient"]]

    fig, ax = plt.subplots(figsize=(7.5, 4.8), facecolor=SURFACE)
    _style_axis(ax)
    ax.plot(angles, fixe_90, color=ORANGE, marker="s", linewidth=2, markersize=5,
            label="ω fixe (flux à sens unique) -- capture l'ancre aval")
    ax.plot(angles, grad_90, color=BLUE, marker="o", linewidth=2, markersize=5,
            label="ω=signe(ṗ_max(0)) -- capture l'ancre la plus proche")
    ax.axvline(45, color=TEXT_SECONDARY, linestyle="--", linewidth=1.2,
               label="milieu géométrique (45°)")
    ax.set_xlabel("angle de départ (deg)", color=TEXT_PRIMARY)
    ax.set_ylabel("taux de bascule vers l'ancre 90°", color=TEXT_PRIMARY)
    ax.set_ylim(-0.03, 1.03)
    ax.legend(frameon=False, fontsize=8.5, loc="center right")
    ax.set_title("Rotation -- deux modes de sélection du sens ω\n"
                  "(N=100, σ=0,3, 3 graines×20 essais)",
                  fontsize=11, color=TEXT_PRIMARY)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print(f"Sauvegardé : {out}")


def plot_translation_validation(
        path="docs/results/translation_validation_2026-10-10.json",
        out="docs/results/fig_translation_validation_2026-10-10.png"):
    with open(path) as f:
        data = json.load(f)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), facecolor=SURFACE)

    ax = axes[0]
    _style_axis(ax)
    pas = [r["pas"] for r in data["traj_l_shape"]]
    x_l = [r["x_cdm"] for r in data["traj_l_shape"]]
    ax.plot(pas, x_l, color=ORANGE, marker="o", linewidth=2, markersize=5)
    ax.set_xlabel("pas (sur 10 = 1 cycle)", color=TEXT_PRIMARY, fontsize=9)
    ax.set_ylabel("x du centre de masse", color=TEXT_PRIMARY, fontsize=9)
    ax.set_title("Piège : forme en \"L\"\n(étalée sur 6/10 lignes -- irrégulier)",
                 fontsize=10, color=TEXT_PRIMARY)

    ax = axes[1]
    _style_axis(ax)
    pas_c = [r["pas"] for r in data["traj_compact"]]
    x_c = [r["x_cdm"] for r in data["traj_compact"]]
    ax.plot(pas_c, x_c, color=BLUE, marker="o", linewidth=2, markersize=5)
    ax.set_xlabel("pas (sur 10 = 1 cycle)", color=TEXT_PRIMARY, fontsize=9)
    ax.set_ylabel("x du centre de masse", color=TEXT_PRIMARY, fontsize=9)
    ax.set_title("Forme compacte (1 pixel)\ntransport exact, sans perte",
                 fontsize=10, color=TEXT_PRIMARY)

    ax = axes[2]
    _style_axis(ax)
    fine = data["fine_resolution"]
    pas_f = [r["pas"] for r in fine]
    ipr_f = [r["ipr"] for r in fine]
    ax.plot(pas_f, ipr_f, color=AQUA, linewidth=2)
    ax.set_xlabel("pas (résolution 1/16)", color=TEXT_PRIMARY, fontsize=9)
    ax.set_ylabel("IPR (1,0 = localisé sur 1 pixel)", color=TEXT_PRIMARY, fontsize=9)
    ax.set_title("Résolution fine : dispersion minimale\nentre deux sites, attendue",
                 fontsize=10, color=TEXT_PRIMARY)

    fig.suptitle(f"Translation -- Pₓ=i·log(Tₓ), hermiticité exacte (erreur={data['herm_err']:.1e})",
                 fontsize=12, color=TEXT_PRIMARY)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print(f"Sauvegardé : {out}")


if __name__ == "__main__":
    plot_gradient_omega_comparison()
    plot_translation_validation()
