#!/usr/bin/env python3
"""
Spike -- triade (2026-10-31) : résidu de g(x,y)⊗(1,e^{iKθ}) contre W appris
librement (condition E4).

Branche : explore/triade-residual-g-tensor-direction
Suite de la discussion avec Bertrand/Gémini sur l'interprétation de la
mémoire holographique M=g(x,y)⊗(1,e^{iKθ})/√2 (déjà codée et validée dans
`spike_spatiotemporal_pivot.py` pour le billard de Sinaï -- lecture 2,
spineur en C², PAS lecture 1). Gémini propose un protocole en deux temps
pour tester si la même structure SÉPARABLE émerge spontanément dans
l'admittance W des agents de la triade bicausale :
  1. Laisser W libre apprendre (condition E4, R3 contrastive).
  2. Ajuster sur W appris la forme candidate (réduction scalaire de
     lecture 1, puisque W_A/W_B sont scalaires ici, pas des spineurs) :
       W_fit(x,y) = a · exp(-((x-xc)²+(y-yc)²)/(2σ²)) · (1 + cos(K·θ(x,y)))
     θ(x,y) = atan2(y-yc, x-xc), a ∈ C, K entier, (xc,yc,σ) réels -- un
     gaussien centré multiplié par une rosace à K pétales, exactement
     2 g(x,y)(1+cos Kθ) de la lecture 1 de Gémini, avec g gaussien.
  3. Mesurer le résidu relatif ‖W - W_fit‖/‖W‖.

HYPOTHÈSE (avant tout calcul) : le résidu relatif, minimisé sur (xc, yc,
σ, K entier, a complexe), est FAIBLE (<0,5, >75% de l'énergie de W
expliquée) pour au moins un agent -- ET le terme angulaire (K≥1) apporte
un gain substantiel (réduction du résidu ≥20% relatif) par rapport au
même gaussien SANS rosace (K=0, qui réduit 1+cos(Kθ) à la constante 1 --
un gaussien pur, témoin "pas de structure directionnelle").

L'hypothèse est fausse si : le résidu minimal reste élevé (>0,8) pour les
deux agents quel que soit K, OU si K=0 (gaussien pur, sans direction)
explique déjà l'essentiel du signal (le gain angulaire est négligeable) --
dans les deux cas, W appris librement n'adopte pas spontanément cette
structure séparable.

Seuils fixés AVANT le calcul, pas ajustés après coup (falsifiabilité,
`CLAUDE.md`) :
  - résidu < 0,5 ET gain_angulaire ≥ 0,20 (relatif à K=0)  -> OUI
  - résidu > 0,8 OU gain_angulaire < 0,05                   -> NON
  - entre les deux                                           -> PARTIEL

Protocole minimal :
  [1] Entraîner E4 (même preset/géométrie/graine que le balayage déjà
      fait : --preset medium, geo_seed=0, noise_seed=1, cf.
      `docs/results/triade_bicausale_medium_exploratory_2026-10-31.json`)
      jusqu'à convergence (cfg.cycles), capturer le W complexe FINAL --
      pas seulement |W| comme dans le run précédent (`run_condition` ne
      renvoyait que `final_W_abs`).
  [2] Pour chaque agent (A, B séparément -- deux zones physiquement
      distinctes, pas de raison a priori qu'elles partagent (xc,yc,K)) :
      pour K=0..6, ajustement non linéaire multi-départs de (xc,yc,σ)
      (scipy.optimize.minimize, Nelder-Mead, bornes), amplitude complexe
      a par moindres carrés fermés (régression linéaire complexe sur un
      régresseur réel).
  [3] Comparer le meilleur K≥1 trouvé à K=0 (gain angulaire).

RESULTAT (2026-10-31) : NON -- hypothèse infirmée sur les deux agents,
  sans ambiguïté selon les seuils pré-enregistrés.

  E4 entraîné (preset medium, geo_seed=0, noise_seed=1, 60 cycles,
  mêmes paramètres que le balayage exploratoire déjà archivé).

  Agent A (1560 nœuds) : résidu minimal = 0,8456 (K=0), le meilleur K≥1
    (K=1) ne fait pas mieux (0,8464) -- gain angulaire = -0,0009
    (NÉGATIF : la rosace n'aide pas du tout, elle dégrade légèrement).
  Agent B (1521 nœuds) : résidu minimal = 0,7971 (K=4), K=0 donne 0,8312
    -- gain angulaire = 0,0411, loin du seuil de 0,20 fixé a priori.

  Dans les deux cas : résidu > 0,79 (bien au-dessus du seuil de succès
  0,5) ET gain angulaire < 0,05 (sous le seuil minimal 0,05 pour A,
  à peine au-dessus pour B mais très loin de 0,20) -- les deux
  conditions d'échec pré-enregistrées sont réunies indépendamment.

  Diagnostic méthodologique (pas un ajustement du résultat, une
  observation sur le fit lui-même) : σ optimal bute systématiquement sur
  la borne supérieure de recherche (0,975 pour A sur une borne à 1,0 ;
  0,95 pour B sur la même borne) -- l'optimiseur préfère un gaussien le
  plus large possible, c'est-à-dire un fond quasi constant sur toute la
  zone, plutôt qu'un blob localisé. Signe que W appris n'a PAS une
  structure en blob+rosace à une échelle intermédiaire : soit il reste
  proche d'un bruit non structuré à cet horizon d'entraînement (60
  cycles, η_rel=0.01 -- peu de cycles au regard de T=200 recommandé par
  la spec), soit sa structure réelle vit à une échelle spatiale plus
  fine que ce que peut capturer un gaussien unique quelle que soit sa
  largeur. Les deux causes sont distinctes de "pas de structure
  angulaire" et mériteraient un test séparé (ex. refaire ce même fit sur
  W après T=200 cycles complets) avant de généraliser la conclusion au
  régime de pleine convergence -- NON FAIT ici, hors scope de ce spike.

DECISION : la forme candidate g(x,y)⊗(1,e^{iKθ}) (réduite à sa version
  scalaire 2g(1+cosKθ), lecture 1 de Gémini) N'EST PAS adoptée
  spontanément par W appris sous E4 à ce stade d'entraînement -- résidu
  élevé et gain angulaire négligeable, sur les deux agents, sans
  ambiguïté. Ceci NE TRANCHE PAS la question plus générale posée par
  Gémini (contraindre W à cette forme dès le départ et comparer la
  qualité du vocabulaire, nouvelle condition) -- cette étape suivante,
  explicitement proposée par Gémini, reste à faire si jugée utile.
  Avant de la lancer, vérifier si le diagnostic méthodologique ci-dessus
  (sous-entraînement à 60 cycles, ou échelle spatiale trop fine) change
  la conclusion à T=200 cycles complets -- sinon le résultat NON tiendrait
  pour un W jamais assez structuré pour qu'un test de forme ait un sens.
"""
import math
import sys

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, ".")
from dataclasses import replace

from scripts.spike_triade_bicausale import (
    CONDITIONS, Config, Geometry, PRESETS, apply_update, cycle_gradient, evaluate,
)


def train_condition(cond_name, cfg, geo_seed, noise_seed, log=print):
    """Reprend exactement la boucle de `run_condition` (spike_triade_bicausale.py),
    mais renvoie le W COMPLEXE final (pas seulement |W|) -- seul besoin
    nouveau pour ce spike."""
    rule, shuffle, sinai = CONDITIONS[cond_name]
    if sinai is not None:
        cfg = replace(cfg, has_sinai=sinai)
    geo = Geometry(cfg, geo_seed)
    rng = np.random.default_rng(noise_seed)
    freqs = np.linspace(cfg.band[0], cfg.band[1], cfg.n_freq) * cfg.k0
    W = np.zeros(geo.N, dtype=complex)
    book = None
    for t in range(cfg.cycles + 1):
        if t % cfg.eval_every == 0 or book is None:
            metrics, book = evaluate(geo, W, freqs, cfg, rng)
            log(f"  [{cond_name}] t={t:4d}  open={metrics['n_open']:.2f}  "
                f"designation={metrics['acc_designation']:.2f}")
        if t == cfg.cycles:
            break
        G = cycle_gradient(rule, geo, W, freqs, book, cfg, rng)
        W = apply_update(W, G, cfg, geo, rng, shuffle)
    return geo, W


def fit_candidate(x, y, w, K, n_starts=6, rng=None):
    """Ajuste a*gauss(x,y;xc,yc,sigma)*(1+cos(K*atan2(y-yc,x-xc))) sur w (complexe),
    multi-depart Nelder-Mead sur (xc,yc,log_sigma), amplitude complexe a fermee."""
    rng = rng or np.random.default_rng(0)
    xr, yr = x.max() - x.min(), y.max() - y.min()
    norm_w2 = float(np.sum(np.abs(w) ** 2))

    def template(xc, yc, sigma):
        g = np.exp(-((x - xc) ** 2 + (y - yc) ** 2) / (2 * sigma ** 2))
        if K == 0:
            return g
        theta = np.arctan2(y - yc, x - xc)
        return g * (1.0 + np.cos(K * theta))

    def residual2(params):
        xc, yc, log_sigma = params
        sigma = math.exp(log_sigma)
        T = template(xc, yc, sigma)
        denom = float(np.sum(T ** 2))
        if denom < 1e-12:
            return norm_w2
        a = np.sum(T * w) / denom
        r = w - a * T
        return float(np.sum(np.abs(r) ** 2))

    cx0, cy0 = float(np.sum(x * np.abs(w)) / np.sum(np.abs(w))), float(np.sum(y * np.abs(w)) / np.sum(np.abs(w)))
    starts = [(cx0, cy0, math.log(0.2 * max(xr, yr)))]
    for _ in range(n_starts - 1):
        starts.append((
            x.min() + rng.uniform() * xr, y.min() + rng.uniform() * yr,
            math.log(rng.uniform(0.05, 0.4) * max(xr, yr)),
        ))

    bounds = [(x.min() - 0.1 * xr, x.max() + 0.1 * xr),
              (y.min() - 0.1 * yr, y.max() + 0.1 * yr),
              (math.log(0.01 * max(xr, yr)), math.log(1.0 * max(xr, yr)))]

    best = None
    for p0 in starts:
        res = minimize(residual2, p0, method="Nelder-Mead", bounds=bounds,
                        options={"xatol": 1e-5, "fatol": 1e-8, "maxiter": 2000})
        if best is None or res.fun < best.fun:
            best = res

    xc, yc, log_sigma = best.x
    sigma = math.exp(log_sigma)
    T = template(xc, yc, sigma)
    a = np.sum(T * w) / np.sum(T ** 2)
    rel_residual = float(np.sqrt(best.fun / norm_w2)) if norm_w2 > 0 else float("inf")
    return {"K": K, "xc": xc, "yc": yc, "sigma": sigma, "a": a, "rel_residual": rel_residual}


if __name__ == "__main__":
    print("=== Spike -- résidu de g(x,y)⊗(1,e^{iKθ}) contre W appris (E4) ===\n")

    cfg = replace(Config(), **PRESETS["medium"])
    geo, W = train_condition("E4", cfg, geo_seed=0, noise_seed=1)
    print(f"\nEntraînement terminé -- ‖W_A‖={np.linalg.norm(W[geo.mask_A]):.4f}  "
          f"‖W_B‖={np.linalg.norm(W[geo.mask_B]):.4f}\n")

    rng = np.random.default_rng(42)
    for agent, mask in (("A", geo.mask_A), ("B", geo.mask_B)):
        x = geo.X.ravel()[mask]
        y = geo.Y.ravel()[mask]
        w = W[mask]
        print(f"--- agent {agent} ({mask.sum()} nœuds) ---")
        fits = {K: fit_candidate(x, y, w, K, rng=rng) for K in range(0, 7)}
        for K, f in sorted(fits.items()):
            print(f"  K={K}  résidu_relatif={f['rel_residual']:.4f}  "
                  f"(xc,yc)=({f['xc']:.3f},{f['yc']:.3f})  sigma={f['sigma']:.3f}  "
                  f"|a|={abs(f['a']):.4f}")
        best_k_pos = min((K for K in fits if K >= 1), key=lambda K: fits[K]["rel_residual"])
        r0, rbest = fits[0]["rel_residual"], fits[best_k_pos]["rel_residual"]
        gain = (r0 - rbest) / r0 if r0 > 0 else 0.0
        verdict = "OUI" if (rbest < 0.5 and gain >= 0.20) else (
            "NON" if (rbest > 0.8 or gain < 0.05) else "PARTIEL")
        print(f"  meilleur K≥1 = {best_k_pos}  résidu={rbest:.4f}  "
              f"(K=0 : résidu={r0:.4f})  gain_angulaire={gain:.4f}  --  {verdict}\n")
