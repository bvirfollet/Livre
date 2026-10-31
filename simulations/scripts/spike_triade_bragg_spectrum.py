#!/usr/bin/env python3
"""
Spike -- triade (2026-10-31) : spectre de puissance 2D de W_A/W_B, test de
la condition de Bragg |q|≈2k₀.

Branche : explore/triade-bragg-spectrum
Proposition de Bertrand, en réaction au résidu infirmé de g(x,y)⊗(1,e^{iKθ})
(`spike_triade_residual_g_tensor_direction.py`, NON sur les deux agents) :
si W_A/W_B concentre son énergie spectrale spatiale sur l'anneau |q|≈2k₀
(la condition de Bragg d'un réseau stationnaire -- l'onde incidente à k₀ et
sa réfléchie à -k₀ interfèrent avec une période spatiale 2π/(2k₀)), alors W
est un HOLOGRAMME DE LA TRANSACTION (il enregistre l'interférence
forward/backward du cycle 69, pas une forme a priori) -- la bonne famille
de formes candidates serait alors un réseau/grating à cette fréquence
spatiale précise, pas une rosace centrée arbitraire comme testé
précédemment.

Note méthodologique avant tout calcul : le JSON déjà archivé
(`docs/results/triade_bicausale_medium_exploratory_2026-10-31.json`) NE
CONTIENT PAS le W réel -- `main()` (spike_triade_bicausale.py, ligne ~707)
exclut explicitement `final_W_abs`/`final_field` au moment d'écrire le
JSON (seule une figure PNG existe, et seulement pour la condition E4, en
magnitude seule, jamais le champ complexe). Il n'y a donc rien
d'exploitable à relire. Les graines étant toutes fixées (déterministe,
`np.random.default_rng` explicite partout, pas d'état global consommé),
on RE-ENTRAÎNE à l'identique (même preset/géométrie/graines que le
balayage déjà fait) pour reproduire bit-à-bit le même W -- ce n'est pas un
nouveau run au sens scientifique, c'est la seule façon de relire ce qui
aurait dû être persistant.

HYPOTHÈSE (avant tout calcul) : pour les conditions de plasticité
orientées transmission/désignation (E1-E4), la fraction d'énergie du
spectre de puissance 2D de W (FFT du champ COMPLEXE, pas de |W| seul --
un hologramme s'enregistre en amplitude ET phase) dans l'anneau
|q-2k₀|<0,15k₀ est substantiellement plus grande que (a) l'attendu pour
un spectre plat/bruité (fraction nulle = nombre de bins dans l'anneau /
nombre total de bins, hors continu) et (b) la même fraction mesurée sous
T0/T1 (témoins).

L'hypothèse est fausse si : le facteur d'enrichissement (fraction
observée / fraction nulle attendue) reste proche de 1 pour TOUTES les
conditions (E comme témoins), ou si E1-E4 ne dépassent pas T0/T1 de façon
notable -- dans les deux cas, rien ne distingue W d'un champ sans
structure de réseau à 2k₀, et l'hypothèse de l'hologramme de la
transaction n'est pas soutenue par ce test.

Portée reconnue à l'avance (comme pour le spike précédent) : UNE SEULE
géométrie (seed 0), UNE SEULE graine de bruit (seed 1) -- exploratoire,
pas confirmatoire au sens de la spec section 7 (10 géométries × 3 graines).

Protocole minimal :
  [1] Ré-entraîner T0/T1/T2/E1-E4 (preset medium, geo_seed=0, noise_seed=1,
      identique au balayage déjà archivé), capturer le W COMPLEXE final
      (réutilise `train_condition`, déjà écrit dans le spike précédent).
  [2] Pour chaque agent (A, B) : extraire le bloc rectangulaire W(x,y)
      complexe, fenêtre de Hann 2D (réduit les fuites spectrales dues aux
      bords non périodiques du domaine), FFT2, spectre de puissance.
  [3] Anneau |q-2k₀|<0,15k₀ (Δq fixé avant calcul -- cf. diagnostic de
      résolution de grille imprimé pour vérifier qu'il couvre plusieurs
      bins) : fraction d'énergie (hors bin continu), comparée à la
      fraction nulle attendue pour un spectre plat (comptage de bins).

RESULTAT (2026-10-31) : PARTIEL -- signal réel, mais spécifique à deux
  conditions seulement, et en tension avec la qualité du vocabulaire déjà
  mesurée (balayage exploratoire précédent).

  k0=25,1327  2k0=50,2655  Δq=3,7699 (anneau [46,50 ; 54,04], 52-56 bins
  2D sur la grille -- cf. réserve de résolution ci-dessous).

  fraction d'énergie dans l'anneau / enrichissement (= fraction / fraction
  attendue pour un spectre plat) :

    condition   A: frac   A: enrich   B: frac   B: enrich
    T0 (η=0)    0,0000    0,00 *      0,0000    0,00 *
    T1 (mélangé)0,0217    0,61        0,0220    0,64
    T2 (disque) 0,0165    0,46        0,0127    0,37
    E1 (R1)     0,0188    0,52        0,0199    0,58
    E2 (R2)     0,0161    0,45        0,0549    1,61
    E3 (R2log)  0,1094    3,05        0,1044    3,05
    E4 (R3)     0,0936    2,61        0,0876    2,56

  * T0 est un témoin DÉGÉNÉRÉ pour ce test précis : rule="none" ⇒ G=None
    à chaque cycle ⇒ W≡0 identiquement sur toute la durée -- son spectre
    est trivialement nul, pas informatif. Le vrai témoin utile ici est
    T1 (W non nul mais spatialement mélangé, structure détruite) :
    enrich≈0,6, cohérent avec un champ SANS corrélation à 2k₀ (même
    légèrement sous le plat, plausible effet de bord/fenêtrage).

  **E3 et E4 montrent un enrichissement net et cohérent sur les DEUX
  agents (≈2,6-3,05×, bien au-dessus du témoin T1≈0,6×)** -- un signal
  réel, pas un artefact d'un seul agent. **E1 et E2 restent proches ou
  sous le niveau du témoin T1** (0,45-0,61×, sauf E2 côté B à 1,61× --
  asymétrique entre agents, moins net).

  **Tension non résolue, à signaler explicitement** : dans le balayage
  exploratoire précédent (même run, même preset/graines,
  `docs/results/triade_bicausale_medium_exploratory_2026-10-31.json`),
  E3 et E4 étaient les DEUX conditions avec la PIRE qualité de
  vocabulaire mesurée (désignation 0,70 pour les deux, sous T0=0,85 !),
  alors qu'E1 (meilleure désignation, 1,00, meilleure cohérence R=0,972)
  ne montre PAS de concentration à 2k₀. Si W était un "hologramme de la
  transaction" au sens où cette structure porterait le vocabulaire, on
  attendrait l'inverse (la condition la plus structurée en 2k₀ devrait
  aussi être la plus efficace). Ce n'est pas le cas ici -- la structure
  en réseau à 2k₀, quand elle existe, n'est PAS celle qui porte la
  qualité de transmission mesurée par ailleurs.

  Réserve méthodologique (pas un ajustement du résultat) : résolution de
  grille en q grossière (Δq_grille=2π/(nx·h)=6,28, à comparer à
  Δq_anneau=3,77 -- l'anneau choisi est plus étroit qu'un pas de grille
  radial) -- les fractions absolues sont donc approximatives, mais la
  comparaison RELATIVE entre conditions (même grille, mêmes bins exacts)
  reste valide.

DECISION : l'hypothèse de l'hologramme de la transaction n'est NI
  confirmée NI infirmée globalement -- elle est PARTIELLEMENT soutenue,
  mais seulement pour R2-log et R3 (E3/E4), et accompagnée d'une tension
  réelle avec la qualité de vocabulaire (ces deux conditions sont
  justement les moins bonnes sur ce plan). Avant de changer de base de
  test (réseau/grating plutôt que rosace, comme proposé), il faudrait
  comprendre POURQUOI E3/E4 montrent cette structure et pas E1/E2 --
  piste non testée ici : la pression de diversité/contraste (sommer sur
  plusieurs motifs de scène, cf. spec section 5/11) pourrait favoriser
  une structure périodique en soi, indépendamment de toute notion
  d'hologramme au sens propre du cycle 69. Pas de conclusion tirée sur
  un seul run (même réserve que les spikes précédents de ce fil) --
  reste à refaire sur le plan de répétition complet (10 géométries ×
  3 graines, T=200 cycles) avant toute citation.
"""
import sys

import numpy as np

sys.path.insert(0, ".")
from dataclasses import replace

from scripts.spike_triade_bicausale import Config, PRESETS
from scripts.spike_triade_residual_g_tensor_direction import train_condition

ANNULUS_REL_WIDTH = 0.15  # Delta_q / k0, fixe avant calcul


def extract_agent_block(geo, W, mask):
    """Bloc rectangulaire (nx_zone, ny) du champ complexe W sur une zone
    contiguë (A ou B) -- mask_A/mask_B sont contigus le long de l'axe x
    par construction (meshgrid indexing='ij', mask ne depend que de x)."""
    W2d = W.reshape(geo.nx, geo.ny)
    mask2d = mask.reshape(geo.nx, geo.ny)
    rows = np.flatnonzero(mask2d.any(axis=1))
    return W2d[rows, :]


def bragg_ring_fraction(block, h, k0, annulus_rel_width=ANNULUS_REL_WIDTH):
    nx, ny = block.shape
    win = np.outer(np.hanning(nx), np.hanning(ny))
    win = win / np.sqrt(np.mean(win ** 2))  # garde l'echelle d'energie comparable
    field = block * win
    F = np.fft.fft2(field)
    power = np.abs(F) ** 2

    qx = 2 * np.pi * np.fft.fftfreq(nx, d=h)
    qy = 2 * np.pi * np.fft.fftfreq(ny, d=h)
    QX, QY = np.meshgrid(qx, qy, indexing="ij")
    Qmag = np.sqrt(QX ** 2 + QY ** 2)

    dc = (Qmag == 0.0)
    delta = annulus_rel_width * k0
    annulus = (np.abs(Qmag - 2 * k0) < delta) & ~dc

    total_energy = float(power[~dc].sum())
    ring_energy = float(power[annulus].sum())
    frac = ring_energy / total_energy if total_energy > 0 else 0.0

    n_total = int((~dc).sum())
    n_ring = int(annulus.sum())
    null_frac = n_ring / n_total if n_total > 0 else 0.0
    enrichment = frac / null_frac if null_frac > 0 else float("inf")
    return {"frac": frac, "null_frac": null_frac, "enrichment": enrichment,
            "n_ring_bins": n_ring, "dq_grid": float(2 * np.pi / (nx * h))}


if __name__ == "__main__":
    print("=== Spike -- spectre de puissance 2D de W, condition de Bragg |q|≈2k0 ===\n")

    cfg = replace(Config(), **PRESETS["medium"])
    k0 = cfg.k0
    print(f"k0={k0:.4f}  2k0={2*k0:.4f}  Delta_q={ANNULUS_REL_WIDTH*k0:.4f} "
          f"(anneau [{2*k0-ANNULUS_REL_WIDTH*k0:.2f}, {2*k0+ANNULUS_REL_WIDTH*k0:.2f}])\n")

    conditions = ["T0", "T1", "T2", "E1", "E2", "E3", "E4"]
    results = {}
    for cond in conditions:
        geo, W = train_condition(cond, cfg, geo_seed=0, noise_seed=1, log=lambda *a, **k: None)
        row = {}
        for agent, mask in (("A", geo.mask_A), ("B", geo.mask_B)):
            block = extract_agent_block(geo, W, mask)
            row[agent] = bragg_ring_fraction(block, geo.h, k0)
        results[cond] = row
        print(f"[{cond}]  A: frac={row['A']['frac']:.4f} null={row['A']['null_frac']:.4f} "
              f"enrich={row['A']['enrichment']:.2f} (n_bins={row['A']['n_ring_bins']}, "
              f"dq_grille={row['A']['dq_grid']:.3f})   "
              f"B: frac={row['B']['frac']:.4f} null={row['B']['null_frac']:.4f} "
              f"enrich={row['B']['enrichment']:.2f} (n_bins={row['B']['n_ring_bins']})")

    print("\n--- comparaison aux témoins ---")
    for agent in ("A", "B"):
        witness = max(results["T0"][agent]["frac"], results["T1"][agent]["frac"])
        print(f"agent {agent} -- fraction témoin max(T0,T1) = {witness:.4f}")
        for cond in ("T2", "E1", "E2", "E3", "E4"):
            f = results[cond][agent]["frac"]
            delta = f - witness
            print(f"  {cond}: frac={f:.4f}  delta_vs_temoin={delta:+.4f}  "
                  f"enrich={results[cond][agent]['enrichment']:.2f}")
