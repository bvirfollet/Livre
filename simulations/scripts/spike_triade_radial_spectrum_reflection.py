#!/usr/bin/env python3
"""
Spike -- triade (2026-10-31) : spectre radial par bandes (q≈0, k0, 2k0),
réflexion vers Z_A, et rafraîchissement du dictionnaire à chaque cycle.

Branche : explore/triade-radial-spectrum-reflection
Correction méthodologique de Gémini sur le spike précédent
(`spike_triade_bragg_spectrum.py`, PARTIEL -- tension E1 vs E3/E4) :
tester un seul anneau à 2k0 était trop étroit pour juger E1 (R1 grave
|φ|φ, le champ lui-même -- échelle attendue |q|≈k0, pas 2k0) et trop
étroit en résolution pour tout le monde (Δq_grille=2π/(nx·h)=2π/L≈6,28,
l'ancien anneau Δq=3,77 était sous un pas de grille radial -- déjà noté
comme réserve dans le spike précédent, confirmé ici avec le chiffre
exact de Gémini).

Trois corrections ciblées, VÉRIFIÉES avant implémentation (pas acceptées
sur parole) :

[1] Bug de dictionnaire périmé -- CONFIRMÉ par lecture directe du code
    (`cycle_gradient`/boucle d'entraînement, `spike_triade_bicausale.py`) :
    `book` n'est reconstruit QUE quand `t % cfg.eval_every==0` (tous les
    10 cycles au préréglage medium) ; `cycle_gradient` utilise ce `book`
    (donc des mots v/u potentiellement périmés de jusqu'à 10 cycles) à
    CHAQUE cycle intermédiaire. R3 (E4) est la seule règle qui agrège en
    plus les mots `u` de TOUTES les autres scènes (`M_off`) -- plus de
    mots périmés simultanément convoqués, donc plus vulnérable. Correctif
    minimal : reconstruire le dictionnaire (`build_codebook`, pas
    `evaluate` complet -- seul le dictionnaire est nécessaire au gradient,
    pas les métriques bruitées) à CHAQUE cycle d'entraînement.

[2] Résolution spectrale -- CONFIRMÉ numériquement : Δq_grille=2π/L≈6,283
    (L=1, zone agent carrée), identique au calcul déjà imprimé par le
    spike précédent (`dq_grille=6.283`). L'ancien anneau (Δq=0,15·k0=3,77)
    était bien plus étroit qu'un pas de grille radial -- aucun bourrage de
    zéros ne peut corriger ça (fait de traitement du signal, pas un choix
    arbitraire). Bandes élargies à Δq=k0/4≈6,28 (>= résolution), autour de
    q=0, k0 et 2k0.

[3] Réflexion vers Z_A -- hypothèse testable de Gémini : un réseau à 2k0
    est un miroir de Bragg (réfléchit k0 vers sa source), donc une
    fraction d'énergie élevée à 2k0 devrait s'accompagner d'une énergie
    réfléchie vers Z_A plus importante, elle-même corrélée à une moins
    bonne désignation. Mesuré via un opérateur de réflexion T_AA = R_A
    H^-1 E_A (même construction que T_BA, mais échantillonné en Z_A --
    les mêmes points que E_A, réutilise `Geometry._sampler`).

HYPOTHÈSE (avant tout calcul) :
  (a) E1 montre une fraction élevée dans la bande q≈k0 (pas forcément à
      2k0) -- sa structure "manquante" dans le spike précédent n'était
      pas une absence de structure, mais une mauvaise bande de mesure.
  (b) Fraction à 2k0 et fraction d'énergie réfléchie vers Z_A sont
      corrélées positivement entre conditions (le réseau à 2k0 EST un
      miroir de Bragg, pas un hologramme du vocabulaire).
  (c) Fraction réfléchie et désignation sont corrélées négativement.
  (d) Rafraîchir le dictionnaire à chaque cycle réduit l'écart de
      désignation d'E4 par rapport à T0 (0,70 contre 0,85 avec le
      dictionnaire périmé).

Fausse si : (a) ne se vérifie pas (E1 plat sur toutes les bandes) ; OU
  (b)/(c) ne montrent aucune tendance cohérente (même qualitative, sur 6
  points -- pas un test statistique, un signal à chercher) ; OU (d)
  n'améliore pas E4 (le bug de dictionnaire périmé ne serait alors pas la
  cause principale de sa sous-performance).

Portée reconnue à l'avance (identique aux spikes précédents de ce fil) :
  une seule géométrie (seed 0), une seule graine de bruit (seed 1) --
  exploratoire, pas confirmatoire. Réserve de bruit signalée par Gémini,
  vérifiée : écart-type binomial à n=40 présentations ≈ sqrt(0,5·0,5/40)
  ≈0,079 -- l'écart désignation 0,70 vs 0,85 (0,15) vaut ≈1,9 écart-type,
  un signal à confirmer, pas encore un fait établi.

RESULTAT (2026-10-31) : PARTIEL, net sur chaque point -- un point
  confirmé, deux non confirmés (et qui contredisent la direction
  attendue), un point rendu inexploitable par un biais de méthode trouvé
  via le témoin T0 lui-même.

  Δq(bandes)=k0/4=6,2832, exactement égal à la résolution de grille
  2π/L=6,2832 (Gémini avait raison sur ce chiffre).

    condition   q≈0    q≈k0   q≈2k0   réfl_A   désignation
    T0          0,000  0,000  0,000   0,5306   0,825
    T1          0,000  0,028  0,043   0,5279   0,775
    T2          0,000  0,180  0,055   0,4048   0,850
    E1          0,000  0,465  0,034   0,6951   0,950
    E2          0,000  0,185  0,050   0,4778   0,675
    E3          0,000  0,172  0,187   0,5319   0,625
    E4          0,000  0,171  0,176   0,5246   0,650

  **(a) CONFIRMÉ, nettement** : E1 montre une fraction à q≈k0 de 0,465 --
  plus de 2× supérieure à n'importe quelle autre condition (0,17-0,19
  pour T2/E2/E3/E4), et quasi nulle à 2k0 (0,034, proche du témoin T1).
  La conclusion du spike précédent ("E1 n'a pas de structure") était
  effectivement prématurée : E1 a une structure forte, mais à la bonne
  échelle (k0, celle de |φ|φ), pas celle qu'on cherchait (2k0). Diagnostic
  de Gémini vérifié, pas supposé.

  **(b) et (c) NON confirmés -- contredisent la direction attendue** :
  corr(frac_2k0, réflexion_A) = -0,089 (quasi nulle, PAS positive --
  l'hypothèse du miroir de Bragg prédisait une corrélation positive) ;
  corr(réflexion_A, désignation) = +0,405 (POSITIVE, pas négative --
  l'hypothèse prédisait que plus de réflexion dégraderait la
  désignation). E1, la MEILLEURE condition sur la désignation (0,950),
  a aussi la réflexion la PLUS ÉLEVÉE de toutes les conditions (0,6951) --
  l'inverse de ce que l'histoire du miroir de Bragg prédirait. Sur ce
  run, le récit causal "réseau à 2k0 → réflexion → désignation dégradée"
  n'est PAS soutenu. Réserve notée : la réflexion est mesurée sur la
  scène 0 (espace libre) seule, pas sur l'ensemble des scènes bruitées
  utilisées pour la désignation -- un décalage de mesure qui pourrait
  masquer un vrai effet, à corriger avant de rejeter l'hypothèse
  définitivement.

  **(d) INCONCLUSIF -- biais de méthode trouvé via le témoin T0** :
  rafraîchir le dictionnaire à chaque cycle change la désignation d'E4
  de 0,650 à 0,750 (Δ=+0,100, dans le sens attendu par Gémini) -- mais
  **T0 (rule="none", dont le gradient ignore `book` entièrement, donc
  mécaniquement insensible à la fraîcheur du dictionnaire) change lui
  aussi, de 0,825 à 0,750 (Δ=-0,075)**, dans le sens OPPOSÉ. Cause
  identifiée : `build_codebook` (appelé chaque cycle en mode frais) et
  `evaluate` (appelé tous les 10 cycles en mode périmé) consomment des
  quantités différentes de tirages du même flux `rng` partagé -- changer
  le mode reséquence TOUS les tirages aléatoires en aval, y compris pour
  T0 qui n'a structurellement rien à gagner du correctif. Le gain de
  0,100 observé pour E4 n'est donc pas distinguable d'un artefact de
  reséquençage de cette magnitude (T0 en montre un quasi aussi grand, en
  sens inverse) -- **le correctif n'est ni confirmé ni infirmé par ce
  test**, la méthode de comparaison (avant/après sur un seul seed, flux
  rng partagé) ne permet pas de trancher.

DECISION : un point solide acquis (E1 a bien une structure, à k0 -- la
  lecture "aucune structure" du spike précédent est corrigée) ; deux
  points de l'hypothèse du miroir de Bragg contredits en direction sur ce
  run (pas de corrélation positive frac_2k0/réflexion, corrélation
  positive et non négative réflexion/désignation) -- la tension E3/E4
  (haute fraction 2k0, mauvaise désignation) reste donc INEXPLIQUÉE, pas
  résolue par cette hypothèse ; le correctif de dictionnaire périmé reste
  une piste PLAUSIBLE mais non testée proprement (biais de rng partagé
  trouvé, à corriger avant de retester -- flux rng séparé pour le mode
  d'entraînement vs l'évaluation, ou plusieurs graines). Rien de tout
  ceci n'est confirmatoire (un seul run, comme tous les spikes de ce
  fil) -- mais le signal (a) est assez net pour être retenu tel quel, et
  le non-signal (b)/(c) assez net pour écarter le récit du miroir de
  Bragg EN L'ÉTAT, sans pour autant trancher la question plus générale
  de ce que porte la structure à 2k0 d'E3/E4.
"""
import sys

import numpy as np

sys.path.insert(0, ".")
from dataclasses import replace

from scripts.spike_triade_bicausale import (
    CONDITIONS, Config, Geometry, PRESETS, Solver, apply_update, build_codebook,
    cycle_gradient, evaluate,
)
from scripts.spike_triade_bragg_spectrum import extract_agent_block

HALF_WIDTH_REL = 0.25  # Delta_q = k0/4, fixe avant calcul (>= resolution de grille 2*pi/L)


def train_with_fresh_dictionary(cond_name, cfg, geo_seed, noise_seed, refresh_every_cycle, log=print):
    """Comme `train_condition` (spike precedent), mais avec une option pour
    reconstruire le dictionnaire (`build_codebook`, pas `evaluate` complet)
    a CHAQUE cycle d'entrainement -- correctif de Gemini pour le mot perime."""
    rule, shuffle, sinai = CONDITIONS[cond_name]
    if sinai is not None:
        cfg = replace(cfg, has_sinai=sinai)
    geo = Geometry(cfg, geo_seed)
    rng = np.random.default_rng(noise_seed)
    freqs = np.linspace(cfg.band[0], cfg.band[1], cfg.n_freq) * cfg.k0
    W = np.zeros(geo.N, dtype=complex)
    book = None
    for t in range(cfg.cycles + 1):
        if refresh_every_cycle:
            book, _, _ = build_codebook(geo, W, freqs, cfg)
        elif t % cfg.eval_every == 0 or book is None:
            metrics, book = evaluate(geo, W, freqs, cfg, rng)
            log(f"  [{cond_name}] t={t:4d}  designation={metrics['acc_designation']:.2f}")
        if t == cfg.cycles:
            break
        G = cycle_gradient(rule, geo, W, freqs, book, cfg, rng)
        W = apply_update(W, G, cfg, geo, rng, shuffle)
    metrics_final, _ = evaluate(geo, W, freqs, cfg, rng)
    return geo, W, metrics_final


def band_fraction(block, h, center, half_width):
    nx, ny = block.shape
    win = np.outer(np.hanning(nx), np.hanning(ny))
    win = win / np.sqrt(np.mean(win ** 2))
    F = np.fft.fft2(block * win)
    power = np.abs(F) ** 2
    qx = 2 * np.pi * np.fft.fftfreq(nx, d=h)
    qy = 2 * np.pi * np.fft.fftfreq(ny, d=h)
    QX, QY = np.meshgrid(qx, qy, indexing="ij")
    Qmag = np.sqrt(QX ** 2 + QY ** 2)
    dc = (Qmag == 0.0)
    band = (np.abs(Qmag - center) < half_width) & ~dc
    total = float(power[~dc].sum())
    return float(power[band].sum()) / total if total > 0 else 0.0


def reflection_fraction(geo, W, freqs, cfg):
    """Fraction d'energie, moyennee sur les frequences de sonde, qui revient
    vers Z_A (meme points que E_A) plutot que de transmettre vers Z_B --
    T_AA = R_A H^-1 E_A, meme construction que T_BA mais echantillonnee en A."""
    ys = np.linspace(0.2 * cfg.L, 0.8 * cfg.L, cfg.P)
    R_A = geo._sampler(0.75 * cfg.L, ys)
    refl_tot, trans_tot = 0.0, 0.0
    for k in freqs:
        sol = Solver(geo, k, W, geo.scene_potential(0))
        T_BA = sol.T()
        T_AA = R_A @ sol._G_EA
        refl_tot += float(np.sum(np.abs(T_AA) ** 2))
        trans_tot += float(np.sum(np.abs(T_BA) ** 2))
    return refl_tot / (refl_tot + trans_tot) if (refl_tot + trans_tot) > 0 else 0.0


if __name__ == "__main__":
    print("=== Spike -- spectre radial par bandes, reflexion Z_A, dictionnaire frais ===\n")

    cfg = replace(Config(), **PRESETS["medium"])
    k0 = cfg.k0
    dq = HALF_WIDTH_REL * k0
    print(f"k0={k0:.4f}  Delta_q(bandes)={dq:.4f}  (>= resolution grille 2*pi/L={2*np.pi/cfg.L:.4f})\n")

    conditions = ["T0", "T1", "T2", "E1", "E2", "E3", "E4"]
    rows = {}
    print("--- [1] spectre radial (dictionnaire pĥerime, comme le spike precedent) + reflexion ---")
    for cond in conditions:
        geo, W, metrics = train_with_fresh_dictionary(cond, cfg, geo_seed=0, noise_seed=1,
                                                        refresh_every_cycle=False, log=lambda *a, **k: None)
        freqs = np.linspace(cfg.band[0], cfg.band[1], cfg.n_freq) * k0
        bands = {}
        for agent, mask in (("A", geo.mask_A), ("B", geo.mask_B)):
            block = extract_agent_block(geo, W, mask)
            bands[agent] = {
                "q0": band_fraction(block, geo.h, 0.0, dq),
                "qk0": band_fraction(block, geo.h, k0, dq),
                "q2k0": band_fraction(block, geo.h, 2 * k0, dq),
            }
        refl = reflection_fraction(geo, W, freqs, cfg)
        rows[cond] = {"bands": bands, "refl": refl, "designation": metrics["acc_designation"]}
        b = bands["A"]
        print(f"[{cond}]  A: q0={b['q0']:.3f} qk0={b['qk0']:.3f} q2k0={b['q2k0']:.3f}   "
              f"refl_A={refl:.4f}  désignation={metrics['acc_designation']:.3f}")

    print("\n--- corrélations qualitatives (6 conditions apprenantes, hors T0 degenere) ---")
    conds_learn = [c for c in conditions if c != "T0"]
    frac2k0 = np.array([rows[c]["bands"]["A"]["q2k0"] for c in conds_learn])
    refl = np.array([rows[c]["refl"] for c in conds_learn])
    desig = np.array([rows[c]["designation"] for c in conds_learn])
    r_frac_refl = float(np.corrcoef(frac2k0, refl)[0, 1])
    r_refl_desig = float(np.corrcoef(refl, desig)[0, 1])
    print(f"corr(frac_2k0, reflexion) = {r_frac_refl:+.3f}  (attendu positif si miroir de Bragg)")
    print(f"corr(reflexion, désignation) = {r_refl_desig:+.3f}  (attendu négatif si miroir de Bragg)")

    print("\n--- [2] E4 avec dictionnaire rafraîchi à chaque cycle (correctif Gémini) ---")
    for cond in ("T0", "E1", "E4"):
        geo, W, metrics = train_with_fresh_dictionary(cond, cfg, geo_seed=0, noise_seed=1,
                                                        refresh_every_cycle=True, log=lambda *a, **k: None)
        old = rows[cond]["designation"]
        print(f"[{cond}]  désignation dictionnaire_frais={metrics['acc_designation']:.3f}  "
              f"(dictionnaire_périmé={old:.3f}  Δ={metrics['acc_designation']-old:+.3f})")
