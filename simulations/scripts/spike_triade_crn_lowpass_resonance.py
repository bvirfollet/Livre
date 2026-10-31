#!/usr/bin/env python3
"""
Spike -- triade (2026-10-31) : nombres aléatoires communs (CRN), métrique
passe-bas corrigée, triple transmission/réflexion/énergie stockée.

Branche : explore/triade-crn-lowpass-resonance
Trois remarques de Bertrand (PAS Gémini cette fois -- attribution corrigée
explicitement par Bertrand lui-même : bandes spectrales, miroir de Bragg
et dictionnaire périmé venaient de sa propre réponse) sur le spike
précédent (`spike_triade_radial_spectrum_reflection.py`, PARTIEL).

[1] La bande q≈0 valait 0,000 pour TOUTES les conditions -- signalé par
    Bertrand comme probablement un artefact. VÉRIFIÉ, confirmé par
    relecture de mon propre code : `band_fraction` exclut explicitement
    le bin continu (`& ~dc`) ET la largeur de bande (Δq=k0/4=6,2832) est
    EXACTEMENT égale au pas de grille radial minimal non nul
    (2π/(n·h)=6,2832 -- les fréquences spatiales du FFT sont des
    multiples entiers de ce pas). Aucun bin non nul ne peut donc tomber
    dans l'intervalle ouvert ]0, 6,2832[ -- la bande était VIDE PAR
    CONSTRUCTION pour toutes les conditions sans exception, ce n'est pas
    une absence de signal physique, c'est un bug de ce spike. L'hypothèse
    de la "lentille" (composante lente q≈0) n'a donc jamais été testée.
    Correctif : abandonner le FFT pour cette composante -- mesurer en
    espace réel le filtrage passe-bas de W (moyenne en boîte de taille
    λ0) et sa fraction de variance par rapport à W brut.

[2] "Réflexion vers Z_A" peut mesurer une RÉSONANCE plutôt qu'une perte.
    E1 a simultanément la réflexion la plus forte ET la meilleure
    désignation -- cohérent avec R1 qui grave |φ|φ (rétroaction positive
    sur le champ lui-même) : la cavité de l'agent devient résonante à ses
    propres mots, l'énergie stockée près de Z_A augmente SANS que ce soit
    un renvoi qui nuit à la transmission. Pour distinguer les deux
    lectures : mesurer simultanément (a) transmission vers B (‖T_BA‖²),
    (b) énergie revenant sur Z_A (déjà mesuré, ‖T_AA‖² échantillonné aux
    points de Z_A), (c) énergie TOTALE stockée dans tout Ω_A (pas
    seulement aux points d'échantillonnage) -- si E1 maximise (a) ET (c)
    simultanément, l'interprétation "résonance" est soutenue (Strate 2,
    rejoint le cadre des oscillateurs couplés).

[3] Correctif de méthode -- nombres aléatoires communs (CRN). Séparer un
    flux `rng_train` (bruit d'entraînement, consommé séquentiellement,
    identique en graine initiale pour toutes les conditions) d'un flux
    `rng_eval` reconstruit À CHAQUE évaluation à partir d'une graine pure
    fonction de (noise_seed, 1, t) -- donc indépendant de tout ce qui a
    précédé. Deux bénéfices : (i) toutes les conditions voient exactement
    les mêmes scènes bruitées à chaque point d'évaluation (comparaisons
    appariées, variance réduite) ; (ii) test de cohérence gratuit -- avec
    W fixe, deux appels à `evaluate` avec la MÊME graine `rng_eval`
    doivent renvoyer des métriques identiques bit à bit.

HYPOTHÈSE (avant tout calcul) :
  (A) le test de cohérence CRN passe (deux évaluations, même graine, même
      W -> métriques identiques) ;
  (B) avec CRN, T0 (insensible structurellement au rafraîchissement du
      dictionnaire) donne une désignation IDENTIQUE entre dictionnaire
      périmé et frais -- contrairement au spike précédent où il
      dérivait de -0,075 (artefact de flux rng partagé, maintenant
      corrigé) ;
  (C) la fraction de variance passe-bas de W (nouvelle métrique,
      remplace la bande q≈0 vide) varie entre conditions et montre un
      pattern interprétable (pas de seuil fixé, exploratoire) ;
  (D) E1 maximise simultanément la transmission ‖T_BA‖² ET l'énergie
      stockée dans Ω_A, parmi toutes les conditions testées.

Fausse si : (A) échoue (bug de reproductibilité résiduel, fuite d'aléa
  non identifiée) ; (B) T0 dérive encore avec CRN (le biais ne serait pas
  entièrement résolu par la séparation des flux) ; (D) une autre
  condition que E1 maximise les deux simultanément, ou E1 maximise l'un
  sans l'autre (l'hypothèse de résonance ne serait alors pas la bonne
  lecture de sa réflexion élevée).

RESULTAT (2026-10-31) :

  (A) CONFIRMÉ, net : désignation identique à 6 décimales entre deux
      évaluations indépendantes avec la même graine `rng_eval` et le
      même W (0,825000 == 0,825000). Aucune fuite d'aléa résiduelle
      détectée -- le correctif CRN fonctionne comme prévu.

  (B) CONFIRMÉ pour T0 (le point qui comptait) -- et l'hypothèse du
      dictionnaire périmé est maintenant INFIRMÉE proprement, dans le
      sens OPPOSÉ à ce qui était espéré :
        T0 : périmé=0,700  frais=0,700  Δ=+0,000  (invariance EXACTE,
             confirmée -- le biais de -0,075 du spike précédent était
             bien un artefact du flux rng partagé, maintenant éliminé)
        E1 : périmé=0,975  frais=0,975  Δ=+0,000
        E4 : périmé=0,725  frais=0,675  Δ=-0,050  (DÉGRADATION, pas
             amélioration -- l'opposé de l'hypothèse de Bertrand/Gémini)
      Avec le confond retiré, rafraîchir le dictionnaire à chaque cycle
      ne répare PAS E4 -- il le dégrade légèrement. Le bug de
      dictionnaire périmé n'est PAS la cause de la sous-performance de
      R3 sur la désignation. (Note : les désignations T0/E1/E4 diffèrent
      des valeurs du spike précédent car le flux `rng_eval` lui-même a
      changé de construction -- comparaison valide seulement périmé vs
      frais À L'INTÉRIEUR de ce run, pas avec les chiffres antérieurs.)

  (C) Métrique passe-bas corrigée (remplace la bande q≈0 vide par
      construction) -- fonctionne, non triviale : T0 (W≡0) à 0,0000,
      T1 (mélangé) à 0,02 (bas, cohérent -- le mélange spatial détruit
      la structure lente, bon garde-fou), T2/E1-E4 entre 0,11 et 0,19
      (signal réel, pas vide). **Mais aucun pattern clair avec la
      désignation** : E1 (meilleure désignation, 0,975) a une fraction
      passe-bas MOYENNE (0,1288), ni la plus haute (T2, 0,1807, pour une
      désignation de 0,700) ni la plus basse. L'hypothèse de la
      "lentille" est maintenant TESTABLE (le bug est corrigé) mais ne
      montre, sur ce run, aucune corrélation exploitable avec la
      qualité de transmission.

  (D) NON CONCLUANT -- métrique mal choisie, pas une réfutation propre.
      `trans`/`refl_A`/`stored_A` tels que calculés (puissance de
      Frobenius agrégée sur les P/Q canaux BRUTS de E_A/R_B, pas sur le
      canal dominant qui porte réellement le "mot") donnent E1 avec la
      transmission ET le stockage les PLUS BAS de toutes les conditions
      apprenantes (trans≈0, stored_A=0,0027, contre 0,0190-0,0400 pour
      les autres) -- l'inverse de l'hypothèse de résonance. **Mais cette
      métrique ne mesure probablement pas ce qui compte** : la
      désignation dépend du canal SVD dominant (σ_j²/σ_1², cf. mesure
      M1 de la spec), pas de la puissance agrégée sur tous les canaux
      bruts -- un W très absorbant (grand Im W, borné par κε) peut
      réduire la puissance totale transmise tout en concentrant/isolant
      mieux le canal dominant. Erreur de conception de ma part, pas un
      résultat physique établi -- à refaire en mesurant spécifiquement
      σ1²(T_BA) et l'énergie le long du vecteur singulier dominant dans
      Ω_A, pas la somme de Frobenius sur les canaux bruts. NON FAIT ici.

DECISION : le point le plus solide et le plus utile de ce spike est (B) --
  le bug de dictionnaire périmé, une fois le confond du flux rng retiré,
  N'EXPLIQUE PAS la sous-performance d'E4/R3, et va même dans le sens
  opposé. Cette piste (déjà proposée deux fois, par Bertrand et relayée
  comme venant de Gémini) peut être close : ELLE N'EST PAS LA CAUSE.
  (A) valide le correctif méthodologique CRN -- à adopter pour tout
  futur balayage de conditions sur ce fil (comparaisons appariées,
  variance réduite). (C) donne un outil passe-bas désormais fiable, sans
  signal exploitable pour l'instant. (D) est à refaire avec la bonne
  métrique (canal SVD dominant) avant de pouvoir dire quoi que ce soit
  sur l'hypothèse de résonance d'E1 -- ni confirmée ni infirmée, la
  mesure actuelle ne répond pas à la question posée.
"""
import sys

import numpy as np
from scipy.ndimage import uniform_filter

sys.path.insert(0, ".")
from dataclasses import replace

from scripts.spike_triade_bicausale import (
    CONDITIONS, Config, Geometry, PRESETS, Solver, apply_update, build_codebook,
    cycle_gradient, evaluate,
)
from scripts.spike_triade_bragg_spectrum import extract_agent_block


def train_condition_crn(cond_name, cfg, geo_seed, noise_seed, refresh_every_cycle=False, log=print):
    """Boucle d'entrainement avec flux rng separes (train/eval) -- correctif
    de Bertrand pour le biais de reseriencement du flux rng partage."""
    rule, shuffle, sinai = CONDITIONS[cond_name]
    if sinai is not None:
        cfg = replace(cfg, has_sinai=sinai)
    geo = Geometry(cfg, geo_seed)
    rng_train = np.random.default_rng([noise_seed, 0])
    freqs = np.linspace(cfg.band[0], cfg.band[1], cfg.n_freq) * cfg.k0
    W = np.zeros(geo.N, dtype=complex)
    book = None
    for t in range(cfg.cycles + 1):
        if refresh_every_cycle:
            book, _, _ = build_codebook(geo, W, freqs, cfg)
        elif t % cfg.eval_every == 0 or book is None:
            rng_eval = np.random.default_rng([noise_seed, 1, t])
            metrics, book = evaluate(geo, W, freqs, cfg, rng_eval)
            log(f"  [{cond_name}] t={t:4d}  designation={metrics['acc_designation']:.2f}")
        if t == cfg.cycles:
            break
        G = cycle_gradient(rule, geo, W, freqs, book, cfg, rng_train)
        W = apply_update(W, G, cfg, geo, rng_train, shuffle)
    rng_eval_final = np.random.default_rng([noise_seed, 1, cfg.cycles])
    metrics_final, _ = evaluate(geo, W, freqs, cfg, rng_eval_final)
    return geo, W, metrics_final


def lowpass_variance_fraction(block, h, lam0):
    cells = max(1, round(lam0 / h))
    lowpass = (uniform_filter(block.real, size=cells, mode="nearest")
               + 1j * uniform_filter(block.imag, size=cells, mode="nearest"))
    var_total = float(np.var(block))
    var_low = float(np.var(lowpass))
    return var_low / var_total if var_total > 0 else 0.0


def transmission_reflection_storage(geo, W, freqs, cfg):
    ys = np.linspace(0.2 * cfg.L, 0.8 * cfg.L, cfg.P)
    R_A = geo._sampler(0.75 * cfg.L, ys)
    trans_tot, refl_tot, stored_tot = 0.0, 0.0, 0.0
    for k in freqs:
        sol = Solver(geo, k, W, geo.scene_potential(0))
        G_EA = sol.lu.solve(geo.E_A)
        T_BA = geo.R_B @ G_EA
        T_AA = R_A @ G_EA
        trans_tot += float(np.sum(np.abs(T_BA) ** 2))
        refl_tot += float(np.sum(np.abs(T_AA) ** 2))
        stored_tot += float(np.sum(np.abs(G_EA[geo.mask_A, :]) ** 2))
    return trans_tot, refl_tot, stored_tot


if __name__ == "__main__":
    print("=== Spike -- CRN, métrique passe-bas, triple transmission/réflexion/stockage ===\n")

    cfg = replace(Config(), **PRESETS["medium"])

    print("--- [A] test de cohérence CRN (W fixe, même graine -> métriques identiques ?) ---")
    geo0 = Geometry(cfg, 0)
    freqs0 = np.linspace(cfg.band[0], cfg.band[1], cfg.n_freq) * cfg.k0
    W_fixed = 0.1 * cfg.k0 ** 2 * (np.random.default_rng(999).standard_normal(geo0.N)
                                    + 1j * np.random.default_rng(998).standard_normal(geo0.N))
    W_fixed[~geo0.mask_agents] = 0.0
    rng_a = np.random.default_rng([1, 1, 0])
    rng_b = np.random.default_rng([1, 1, 0])
    m_a, _ = evaluate(geo0, W_fixed, freqs0, cfg, rng_a)
    m_b, _ = evaluate(geo0, W_fixed, freqs0, cfg, rng_b)
    identical = (m_a["acc_designation"] == m_b["acc_designation"]
                 and m_a["agreement_AB"] == m_b["agreement_AB"]
                 and m_a["R_m"] == m_b["R_m"])
    print(f"  désignation A={m_a['acc_designation']:.6f}  B={m_b['acc_designation']:.6f}  "
          f"identiques={identical}\n")

    print("--- [B] dictionnaire frais vs périmé, avec CRN (T0 doit être invariant) ---")
    for cond in ("T0", "E1", "E4"):
        _, _, m_stale = train_condition_crn(cond, cfg, geo_seed=0, noise_seed=1,
                                             refresh_every_cycle=False, log=lambda *a, **k: None)
        _, _, m_fresh = train_condition_crn(cond, cfg, geo_seed=0, noise_seed=1,
                                             refresh_every_cycle=True, log=lambda *a, **k: None)
        d = m_fresh["acc_designation"] - m_stale["acc_designation"]
        print(f"  [{cond}]  périmé={m_stale['acc_designation']:.3f}  "
              f"frais={m_fresh['acc_designation']:.3f}  Δ={d:+.3f}")

    print("\n--- [C]+[D] métrique passe-bas, triple transmission/réflexion/stockage (CRN, dict. périmé) ---")
    conditions = ["T0", "T1", "T2", "E1", "E2", "E3", "E4"]
    lam0 = cfg.lam0_frac * cfg.L
    rows = {}
    for cond in conditions:
        geo, W, metrics = train_condition_crn(cond, cfg, geo_seed=0, noise_seed=1,
                                               refresh_every_cycle=False, log=lambda *a, **k: None)
        freqs = np.linspace(cfg.band[0], cfg.band[1], cfg.n_freq) * cfg.k0
        lowpass = {agent: lowpass_variance_fraction(extract_agent_block(geo, W, mask), geo.h, lam0)
                   for agent, mask in (("A", geo.mask_A), ("B", geo.mask_B))}
        trans, refl, stored = transmission_reflection_storage(geo, W, freqs, cfg)
        rows[cond] = {"lowpass_A": lowpass["A"], "lowpass_B": lowpass["B"],
                      "trans": trans, "refl": refl, "stored": stored,
                      "designation": metrics["acc_designation"]}
        print(f"  [{cond}]  lowpass_A={lowpass['A']:.4f}  lowpass_B={lowpass['B']:.4f}  "
              f"trans={trans:.4f}  refl_A={refl:.4f}  stored_A={stored:.4f}  "
              f"désignation={metrics['acc_designation']:.3f}")

    best_trans = max(conditions, key=lambda c: rows[c]["trans"])
    best_stored = max(conditions, key=lambda c: rows[c]["stored"])
    print(f"\n  meilleure transmission : {best_trans}  --  meilleur stockage dans Ω_A : {best_stored}")
