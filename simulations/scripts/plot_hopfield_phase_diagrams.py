"""Tracé des deux diagrammes de phase de l'expérience Hopfield hermitien
(2026-10-10, demande de Bertrand) -- lit les résultats déjà archivés dans
`docs/results/`, ne relance aucun calcul.

PORTÉE: visualisation seule -- les données proviennent de
  `experiment_hopfield_hermitian_capacity.py` (Expériences A'/B et la
  confirmation multi-graines du mécanisme homéostatique de K_ana).
"""
import json
import math

import matplotlib.pyplot as plt
import numpy as np

# Palette catégorielle validée (dataviz skill, references/palette.md)
BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
SURFACE = "#fcfcfb"


def plot_mixture_phase_diagram(path="docs/results/mixture_selection_diagram_2026-10-10.json",
                                out="docs/results/fig_phase_diagram_melange_motifs_2026-10-10.png",
                                results_key="results", title=None):
    with open(path) as f:
        data = json.load(f)
    results = data[results_key]
    colors = [BLUE, ORANGE, AQUA]
    labels = ["motif 0 (a)", "motif 1 (b)", "motif 2 (c)"]

    fig, ax = plt.subplots(figsize=(7, 6.5), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)

    # triangle de reference
    tri_x = [0, 1, 0.5, 0]
    tri_y = [0, 0, math.sqrt(3) / 2, 0]
    ax.plot(tri_x, tri_y, color=TEXT_SECONDARY, linewidth=1.2, zorder=1)

    xs, ys, facecolors = [], [], []
    for r in results:
        a, b, c = r["a"], r["b"], r["c"]
        x = b + c * 0.5
        y = c * math.sqrt(3) / 2
        probs = [r["p_select_0"], r["p_select_1"], r["p_select_2"]]
        winner = int(np.argmax(probs))
        confidence = probs[winner]
        # t=0 (ambigu, confidence=1/3) -> blanc ; t=1 (confiance totale) -> couleur pleine
        t = max(0.0, (confidence - 1.0 / 3.0) / (1.0 - 1.0 / 3.0))
        base = np.array([int(colors[winner][i:i+2], 16) for i in (1, 3, 5)]) / 255.0
        white = np.array([1.0, 1.0, 1.0])
        blended = white * (1 - t) + base * t
        xs.append(x)
        ys.append(y)
        facecolors.append(blended)

    ax.scatter(xs, ys, s=420, marker="h", c=facecolors, edgecolors=TEXT_SECONDARY,
               linewidths=0.4, zorder=2)

    # etiquettes des sommets
    offsets = [(-0.07, -0.04), (1.02, -0.04), (0.5, math.sqrt(3) / 2 + 0.04)]
    has = ["right", "left", "center"]
    for (ox, oy), ha, label, color in zip(offsets, has, labels, colors):
        ax.text(ox, oy, label, ha=ha, va="center", fontsize=11, color=color, fontweight="bold")

    # legende de confiance (texte, pas de barre degradee ajoutee pour rester simple)
    # Correction du 2026-10-10 (Bertrand) : la couleur encode UNIQUEMENT la confiance
    # du motif gagnant (max(p0,p1,p2)), pas la distance a l'equiprobabilite stricte --
    # un point a 37/33/30% et un point a 33/33/33% rendent la meme teinte quasi blanche.
    ax.text(0.5, -0.12, "Couleur pleine = un motif domine nettement\n"
                        "pâle/blanc = aucun motif ne domine nettement (pas forcément 1/3 chacun)",
            ha="center", va="center", fontsize=9, color=TEXT_SECONDARY, transform=ax.transData,
            clip_on=False)

    ax.set_xlim(-0.15, 1.15)
    ax.set_ylim(-0.2, math.sqrt(3) / 2 + 0.15)
    ax.set_aspect("equal")
    ax.axis("off")
    if title is None:
        title = ("Diagramme de phase de sélection -- mélange linéaire de 3 motifs appris\n"
                  "(k0=500, γ=8, N=100, 30 essais/point, 2026-10-10)")
    ax.set_title(title, fontsize=12, color=TEXT_PRIMARY, pad=10)

    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print(f"Sauvegardé : {out}")


def plot_gaussian_noise_capacity(
        manual_path="docs/results/dissipative_capacity_sweep_2026-10-10.json",
        homeo_path="docs/results/dissipative_capacity_sweep_homeostatic_multiseed_2026-10-10.json",
        out="docs/results/fig_capacite_bruit_gaussien_2026-10-10.png"):
    with open(manual_path) as f:
        manual = json.load(f)["results"]
    with open(homeo_path) as f:
        homeo_raw = json.load(f)["per_P_raw"]

    n_nodes = 100
    p_manual = [r["P"] for r in manual]
    acc_manual = [r["acc_totale"] for r in manual]
    collapse_manual = [r["taux_collapse"] for r in manual]

    p_homeo = sorted(int(p) for p in homeo_raw.keys())
    acc_homeo_mean, acc_homeo_std = [], []
    collapse_homeo_mean, collapse_homeo_std = [], []
    for p in p_homeo:
        key = str(p)
        at = homeo_raw[key]["acc_totale"]
        tc = homeo_raw[key]["taux_collapse"]
        acc_homeo_mean.append(np.mean(at))
        acc_homeo_std.append(np.std(at))
        collapse_homeo_mean.append(np.mean(tc))
        collapse_homeo_std.append(np.std(tc))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), facecolor=SURFACE)

    ax = axes[0]
    ax.set_facecolor(SURFACE)
    ax.plot([p / n_nodes for p in p_manual], acc_manual, color=BLUE, marker="o",
             linewidth=2, markersize=5, label="k0=500 fixe (manuel)")
    ax.errorbar([p / n_nodes for p in p_homeo], acc_homeo_mean, yerr=acc_homeo_std,
                color=ORANGE, marker="s", linewidth=2, markersize=5, capsize=3,
                label="k0 homéostatique (moy. 5 graines)")
    ax.set_xlabel("P/N (charge)", color=TEXT_PRIMARY)
    ax.set_ylabel("acc_totale (timeout = incorrect)", color=TEXT_PRIMARY)
    ax.set_title("Exactitude du rappel", fontsize=11, color=TEXT_PRIMARY)
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=TEXT_SECONDARY)

    ax = axes[1]
    ax.set_facecolor(SURFACE)
    ax.plot([p / n_nodes for p in p_manual], collapse_manual, color=BLUE, marker="o",
             linewidth=2, markersize=5, label="k0=500 fixe (manuel)")
    ax.errorbar([p / n_nodes for p in p_homeo], collapse_homeo_mean, yerr=collapse_homeo_std,
                color=ORANGE, marker="s", linewidth=2, markersize=5, capsize=3,
                label="k0 homéostatique (moy. 5 graines)")
    ax.set_xlabel("P/N (charge)", color=TEXT_PRIMARY)
    ax.set_ylabel("taux de collapse", color=TEXT_PRIMARY)
    ax.set_title("Fréquence de décision", fontsize=11, color=TEXT_PRIMARY)
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=TEXT_SECONDARY)

    fig.suptitle("Expérience A' -- rappel sous bruit de phase gaussien (σ=0,5) : "
                  "k0 fixe vs k0 homéostatique",
                  fontsize=12, color=TEXT_PRIMARY)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print(f"Sauvegardé : {out}")


def _rolling_rate(flags, window):
    """Fraction de `True` dans `flags` sur une fenêtre glissante de
    `window` essais (centrée, bords tronqués) -- une fenêtre est
    nécessaire car `collapsed`/`correct` sont des événements BINAIRES par
    essai, pas des valeurs continues : un "taux" n'existe que sur un
    échantillon, jamais ponctuellement (remarque de Bertrand, 2026-10-10)."""
    n = len(flags)
    out = []
    half = window // 2
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        seg = flags[lo:hi]
        out.append(sum(seg) / len(seg) if seg else float("nan"))
    return out


def plot_homeostasis_mechanism_smoothed(
        trace_path="docs/results/homeostatic_trace_P150_2026-10-10.json",
        out="docs/results/fig_homeostasie_mecanisme_lisse_2026-10-10.png",
        window=15):
    """Figure 1 -- 3 panneaux empilés, même axe x = indice d'essai (temps
    homéostatique, PAS le temps physique interne t d'une trajectoire
    unitaire -- deux horloges distinctes dans ce système). `k0` est une
    valeur d'état réelle à chaque essai (tracée telle quelle) ;
    taux_collapse et précision sont des statistiques de fenêtre glissante
    (`window` essais), explicitement annoncées comme telles -- pas des
    valeurs instantanées, contrairement à `k0`."""
    with open(trace_path) as f:
        trace = json.load(f)
    trials = [t["trial"] for t in trace]
    k0 = [t["k0"] for t in trace]
    collapsed = [t["collapsed"] for t in trace]
    correct = [t["correct"] for t in trace]

    collapse_rate = _rolling_rate(collapsed, window)
    acc_totale_rate = _rolling_rate(correct, window)
    # precision SUR les essais ayant collapse uniquement (fenetre glissante sur le sous-ensemble filtre)
    acc_sur_collapse_rate = []
    for i in range(len(trials)):
        half = window // 2
        lo, hi = max(0, i - half), min(len(trials), i + half + 1)
        seg_collapsed = [correct[j] for j in range(lo, hi) if collapsed[j]]
        acc_sur_collapse_rate.append(sum(seg_collapsed) / len(seg_collapsed) if seg_collapsed else float("nan"))

    fig, axes = plt.subplots(3, 1, figsize=(10, 8.5), facecolor=SURFACE, sharex=True)

    ax = axes[0]
    ax.set_facecolor(SURFACE)
    ax.plot(trials, k0, color=BLUE, linewidth=2)
    ax.set_ylabel("k0 (état, valeur réelle par essai)", color=TEXT_PRIMARY, fontsize=10)
    ax.set_title("k0 déterminé par le système -- valeur ponctuelle, pas lissée", fontsize=10, color=TEXT_PRIMARY)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=TEXT_SECONDARY)

    ax = axes[1]
    ax.set_facecolor(SURFACE)
    ax.plot(trials, collapse_rate, color=ORANGE, linewidth=2)
    ax.set_ylim(-0.05, 1.05)
    ax.set_ylabel(f"taux de collapse\n(fenêtre glissante, {window} essais)", color=TEXT_PRIMARY, fontsize=10)
    ax.set_title("Taux de collapse -- statistique de fenêtre, PAS une valeur par essai", fontsize=10, color=TEXT_PRIMARY)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=TEXT_SECONDARY)

    ax = axes[2]
    ax.set_facecolor(SURFACE)
    ax.plot(trials, acc_totale_rate, color=AQUA, linewidth=2, label="acc_totale (timeout=incorrect)")
    ax.plot(trials, acc_sur_collapse_rate, color=AQUA, linewidth=2, linestyle="--",
             label="acc_sur_collapses (essais ayant tranché seulement)")
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("indice d'essai (temps homéostatique -- PAS le temps physique interne d'une trajectoire)",
                  color=TEXT_PRIMARY, fontsize=10)
    ax.set_ylabel(f"précision\n(fenêtre glissante, {window} essais)", color=TEXT_PRIMARY, fontsize=10)
    ax.set_title("Précision -- statistique de fenêtre, PAS une valeur par essai", fontsize=10, color=TEXT_PRIMARY)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=TEXT_SECONDARY)

    fig.suptitle("Fonctionnement du mécanisme homéostatique de K_ana (P=150, N=100, γ=8)",
                 fontsize=12, color=TEXT_PRIMARY, y=0.995)
    fig.text(0.5, 0.965,
             "k0 vit sur l'axe « indice d'essai » ponctuellement ; taux de collapse et précision "
             "n'existent que sur une fenêtre d'essais",
             ha="center", fontsize=9.5, color=TEXT_SECONDARY)
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print(f"Sauvegardé : {out}")


def plot_homeostasis_mechanism_raw(
        trace_path="docs/results/homeostatic_trace_P150_2026-10-10.json",
        out="docs/results/fig_homeostasie_mecanisme_brut_2026-10-10.png",
        suptitle="Fonctionnement du mécanisme homéostatique de K_ana -- données brutes (P=150)",
        k0_panel_title="k0 déterminé par le système"):
    """Figure 2 -- k0 en ligne continue (valeur d'état réelle), et en
    dessous les événements bruts SANS lissage : un point par essai,
    collapse/timeout et correct/incorrect, en encodage binaire explicite
    (haut=1/vrai, bas=0/faux) -- montre la donnée telle qu'elle existe
    réellement avant toute statistique de fenêtre."""
    with open(trace_path) as f:
        trace = json.load(f)
    trials = [t["trial"] for t in trace]
    k0 = [t["k0"] for t in trace]
    collapsed = [1 if t["collapsed"] else 0 for t in trace]
    correct = [1 if t["correct"] else 0 for t in trace]

    fig, axes = plt.subplots(2, 1, figsize=(9, 6), facecolor=SURFACE, sharex=True,
                              gridspec_kw={"height_ratios": [1.2, 1]})

    ax = axes[0]
    ax.set_facecolor(SURFACE)
    ax.plot(trials, k0, color=BLUE, linewidth=2)
    ax.set_ylabel("k0 (valeur réelle par essai)", color=TEXT_PRIMARY, fontsize=10)
    ax.set_title(k0_panel_title, fontsize=10, color=TEXT_PRIMARY)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=TEXT_SECONDARY)

    ax = axes[1]
    ax.set_facecolor(SURFACE)
    ax.scatter(trials, collapsed, color=ORANGE, marker="|", s=90, linewidths=2,
               label="collapse (1) / timeout (0)")
    ax.scatter(trials, [v - 0.15 if v == 1 else v + 0.15 for v in correct], color=AQUA, marker="|", s=90,
               linewidths=2, alpha=0.8, label="correct (1) / incorrect (0), décalé verticalement")
    ax.set_ylim(-0.3, 1.3)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["0 / faux", "1 / vrai"])
    ax.set_xlabel("indice d'essai (temps homéostatique)", color=TEXT_PRIMARY, fontsize=10)
    ax.set_title("Événements bruts, sans lissage -- un point = un essai", fontsize=10, color=TEXT_PRIMARY)
    ax.legend(frameon=False, fontsize=8, loc="center right")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=TEXT_SECONDARY)

    fig.suptitle(suptitle, fontsize=11, color=TEXT_PRIMARY)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print(f"Sauvegardé : {out}")


if __name__ == "__main__":
    plot_mixture_phase_diagram()
    plot_mixture_phase_diagram(
        path="docs/results/mixture_selection_diagram_homeostatic_multiseed_2026-10-10.json",
        out="docs/results/fig_phase_diagram_melange_motifs_homeostatique_2026-10-10.png",
        results_key="results_averaged",
        title=("Diagramme de phase de sélection -- K_ana homéostatique\n"
               "(moyenne sur 5 graines, N=100, 100 essais/point, 2026-10-10)"))
    plot_gaussian_noise_capacity()
    plot_homeostasis_mechanism_smoothed()
    plot_homeostasis_mechanism_raw()
