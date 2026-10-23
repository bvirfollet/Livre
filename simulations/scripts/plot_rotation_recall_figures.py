"""Figures de l'Axe 1 (mémoire de mouvement -- rotation) -- même palette
et conventions que `plot_hopfield_phase_diagrams.py` (socle statique),
2026-10-10. Lit les résultats déjà archivés dans `docs/results/`, ne
relance aucun calcul.
"""
import json

import matplotlib.pyplot as plt
import numpy as np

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


def plot_noise_sweep(path="docs/results/rotation_recall_characterization_2026-10-10.json",
                      out="docs/results/fig_rotation_bruit_2026-10-10.png"):
    with open(path) as f:
        data = json.load(f)["noise_sweep"]
    res = data["results"]
    sigmas = [r["sigma"] for r in res]
    succes = [r["taux_succes"] for r in res]
    timeout = [r["taux_timeout"] for r in res]

    fig, ax = plt.subplots(figsize=(7, 4.5), facecolor=SURFACE)
    _style_axis(ax)
    ax.plot(sigmas, succes, color=BLUE, marker="o", linewidth=2, markersize=5,
            label=f"taux de succès (atteinte de {data['expected']:.0f}°)")
    ax.plot(sigmas, timeout, color=ORANGE, marker="s", linewidth=2, markersize=5,
            label="taux de timeout")
    ax.set_xlabel("σ (bruit de phase)", color=TEXT_PRIMARY)
    ax.set_ylabel("taux", color=TEXT_PRIMARY)
    ax.set_ylim(-0.03, 1.03)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title(f"Rotation -- balayage de bruit (départ {data['start_angle_deg']:.0f}°, N=100, 3 graines×20 essais)",
                 fontsize=11, color=TEXT_PRIMARY)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print(f"Sauvegardé : {out}")


def plot_angular_resolution(path="docs/results/rotation_recall_characterization_2026-10-10.json",
                             out="docs/results/fig_rotation_resolution_angulaire_2026-10-10.png"):
    with open(path) as f:
        data = json.load(f)["angular_sweep"]
    res = data["results"]
    angles = [r["angle_depart"] for r in res]
    taux = [r["taux_vers_aval"] for r in res]

    fig, ax = plt.subplots(figsize=(7, 4.5), facecolor=SURFACE)
    _style_axis(ax)
    ax.plot(angles, taux, color=BLUE, marker="o", linewidth=2, markersize=5,
            label="taux de bascule vers l'ancre aval (90°)")
    ax.axvline(45, color=TEXT_SECONDARY, linestyle="--", linewidth=1.2,
               label="milieu géométrique naïf (45°)")
    # point le plus proche de 0.5
    idx50 = min(range(len(taux)), key=lambda i: abs(taux[i] - 0.5))
    ax.axvline(angles[idx50], color=ORANGE, linestyle=":", linewidth=1.5,
               label=f"transition observée (~{angles[idx50]}°)")
    ax.set_xlabel("angle de départ (deg)", color=TEXT_PRIMARY)
    ax.set_ylabel("taux de bascule vers 90°", color=TEXT_PRIMARY)
    ax.set_ylim(-0.03, 1.03)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title("Rotation -- résolution angulaire : transition asymétrique\n"
                  "(biais de dérive à sens unique ω>0, N=100, 3 graines×20 essais)",
                  fontsize=11, color=TEXT_PRIMARY)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print(f"Sauvegardé : {out}")


def plot_capacity_anchors(path="docs/results/rotation_recall_characterization_2026-10-10.json",
                           out="docs/results/fig_rotation_capacite_ancres_2026-10-10.png"):
    with open(path) as f:
        data = json.load(f)["capacity_sweep"]
    res = data["results"]
    by_n = {4: [], 8: []}
    for r in res:
        by_n[r["n_anchors"]].append(r)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), facecolor=SURFACE)

    ax = axes[0]
    _style_axis(ax)
    width = 0.35
    fracs = [r["start_frac"] for r in by_n[4]]
    x = np.arange(len(fracs))
    ax.bar(x - width / 2, [r["taux_succes"] for r in by_n[4]], width, color=BLUE, label="4 ancres (pas 90°)")
    ax.bar(x + width / 2, [r["taux_succes"] for r in by_n[8]], width, color=ORANGE, label="8 ancres (pas 45°)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{f:.2f}" for f in fracs])
    ax.set_xlabel("position de départ (fraction du pas inter-ancres)", color=TEXT_PRIMARY, fontsize=9)
    ax.set_ylabel("taux de succès", color=TEXT_PRIMARY)
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("Taux de succès selon le nombre d'ancres", fontsize=10, color=TEXT_PRIMARY)

    ax = axes[1]
    _style_axis(ax)
    diaphonie = [0.0000, 0.2640]
    labels = ["4 ancres\n(symétries exactes)", "8 ancres\n(4 interpolées par L_vrai)"]
    bars = ax.bar(labels, diaphonie, color=[BLUE, ORANGE], width=0.5)
    ax.set_ylabel("diaphonie moyenne |⟨ancre_i|ancre_j⟩|", color=TEXT_PRIMARY, fontsize=9)
    ax.set_title("Diaphonie entre motifs stockés\n(cause dominante de la dégradation)",
                  fontsize=10, color=TEXT_PRIMARY)
    for b, v in zip(bars, diaphonie):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=9, color=TEXT_PRIMARY)

    fig.suptitle("Rotation -- capacité vs nombre d'ancres (N=100, σ=0,3, 3 graines×20 essais)",
                  fontsize=12, color=TEXT_PRIMARY)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print(f"Sauvegardé : {out}")


def plot_measure_a(path="docs/results/rotation_measure_a_2026-10-10.json",
                    out="docs/results/fig_rotation_mesure_a_2026-10-10.png"):
    with open(path) as f:
        res = json.load(f)
    angles = [r["angle_depart"] for r in res]
    i_pre = [r["i_pre_moyen"] for r in res]
    i_post = [r["i_post_moyen"] for r in res]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), facecolor=SURFACE, sharex=True)

    ax = axes[0]
    _style_axis(ax)
    ax.plot(angles, i_pre, color=BLUE, marker="o", linewidth=2, markersize=5)
    ax.set_xlabel("angle de départ (deg)", color=TEXT_PRIMARY)
    ax.set_ylabel("I_pre (coût du bruit)", color=TEXT_PRIMARY)
    ax.set_title("Avant collapse -- coût du bruit pendant la dérive", fontsize=10, color=TEXT_PRIMARY)

    ax = axes[1]
    _style_axis(ax)
    ax.plot(angles, i_post, color=ORANGE, marker="o", linewidth=2, markersize=5)
    ax.set_xlabel("angle de départ (deg)", color=TEXT_PRIMARY)
    ax.set_ylabel("I_post (coût du déphasage discret)", color=TEXT_PRIMARY)
    ax.set_title("Après collapse -- coût du figement discret", fontsize=10, color=TEXT_PRIMARY)

    fig.suptitle("Mesure A -- intégrale de l'écart rappel/évolution réelle (N=100, σ=0,3, "
                  "3 graines×10 essais)",
                  fontsize=12, color=TEXT_PRIMARY)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print(f"Sauvegardé : {out}")


if __name__ == "__main__":
    plot_noise_sweep()
    plot_angular_resolution()
    plot_capacity_anchors()
    plot_measure_a()
