#!/usr/bin/env python3
"""
Bicausal Helmholtz triad -- PoC v2.2
====================================

Emergence of a shared vocabulary between two resonant agents A and B that
never touch: everything passes through a non-plastic medium C in which
successive scenes O_m are presented (spec "Triade de resonateurs bicausaux :
specification v2", sections 1-11).

Main ideas implemented here
---------------------------
* Operator      H(k, W) = L/h^2 + k^2 (I - V) + i*eps*I - diag(W),  W = W_A (+) 0_C (+) W_B
* Cycle 69      phi_f = H^-1 E_A c                      ("6", A emits)
                s_B   = R_B^T M R_B phi_f               ("9", B sends back what it receives)
                phi_b = (H^dagger)^-1 s_B               (adjoint = time reversal)
                dJ/dconj(W) = phi_b * conj(phi_f)       (adjoint gradient, J = y^H M y)
* Words         dominant channel (v, u) of T_BA = R_B H^-1 E_A for each clean scene
                and frequency (fast scale: DORT / iterated time reversal).
* Language      slow plasticity of W_A, W_B shared across scenes.
* Rules         R1 (v1 Hebbian), R2 (transmission), R2log (diversity),
                R3 (contrastive designation).
* Controls      T0 (no plasticity), T1 (R3 updates, W spatially shuffled every cycle),
                T2 (R2 with a fixed Sinai disk, has_sinai=True).
* Measures      open channels, designation confusion matrix, joint-perception
                accuracy and A/B agreement, Kuramoto coherence R_m, word overlaps,
                and the (non-decisive) overlap of stationary fields inside Omega_C.
* Checks        reciprocity, adjoint gradient vs finite differences, resonance peaks.

v2.2 changes (spec section 5, 7, 8, 12)
---------------------------------------
* Fixed agent damping ("curtains"): +i*eps_ag on Omega_A and Omega_B, identical for all
  conditions except T0 (no curtains). Learned W is REAL (refraction only) by default.
* New baseline T3: curtains, no learning. Results are read against T3, not T0.
* Absolute reception noise: sigma_y is a fraction of the signal received by T3 (W=0),
  measured once per geometry. Emission noise stays relative.
* Common random numbers: training stream [noise_seed, 0]; evaluation stream rebuilt at
  each evaluation from [noise_seed, 1, t], identical for every condition.
* Legacy conditions E1c / E4c reproduce v2.1 (no curtains, complex W, asymmetric clip).
* --calibrate: designation of T3 for several sigma_y, to pick a difficulty where T3
  sits between 0.6 and 0.7 before running the comparison.

Usage
-----
    python triade_bicausale_v22.py --preset medium --calibrate 0.05,0.2,0.5,1,2
    python triade_bicausale_v22.py --preset medium --sigma-y 0.5 --checks \
        --conditions T0,T3,T1,E1,E2,E3,E4 --geo-seeds 0,1,2

Dependencies: numpy, scipy, matplotlib.

RESULTAT (2026-10-31, run demandé par Bertrand, vérifié et documenté par
Claude) : calibrage puis comparaison réelle, --preset medium.

  Calibrage (`--calibrate 0.5,0.75,1,1.5,2 --geo-seeds 0,1,2`) : grille
  grossière, une seule valeur dans [0,6;0,7] -- sigma_y=1,5 (T3=0,600,
  juste à la borne basse). Retenu tel quel (grille non affinée).

  Comparaison (`--sigma-y 1.5 --checks --geo-seeds 0,1,2,3,4`) :
  vérifications toutes vertes (réciprocité 1,16e-14, gradient médian
  3,20e-08, pics de résonance tous <0,1 espacement). Moyenne sur 5
  géométries, PUIS écart appariné par géométrie contre T3 (le correctif
  CRN rend cette comparaison appariée légitime) -- calculé après coup,
  résultat archivé dans
  `docs/results/triade_v22_medium_sigma1.5_5geoms_2026-10-31.json` :

    condition   désignation   Δ vs T3   erreur-type   z (apparié, 5 géom.)
    T3          0,605         --        --            --
    T0          0,660         (hors comparaison -- pas de rideaux, cf. doc)
    T1          0,600         -0,005    0,040         -0,13
    E1          0,620         +0,015    0,038         +0,40
    E2          0,560         -0,045    0,045         -1,00
    E3          0,590         -0,015    0,053         -0,28
    E4          0,705         +0,100    0,022         **+4,47**

  **T1 ≈ T3 (z=-0,13) : garde-fou de cohérence vert** -- mélanger
  spatialement W sans changer sa quantité ne change rien, comme attendu.

  **L'avantage d'E1 a DISPARU** (z=0,40, indistinguable du bruit) --
  confirme directement le diagnostic de `check_anechoic.py` (v2.1) :
  une fois l'amortissement de masse donné gratuitement à TOUTES les
  conditions (rideaux fixes) et W appris restreint au réel (plus de
  raccourci d'absorption apprise), il ne reste plus rien de l'avantage
  d'E1 -- c'était bien l'effet anéchoïque, pas un vocabulaire.

  **E4 (R3, contrastive) montre un avantage net, cohérent sur les 5/5
  géométries (jamais en dessous de T3), z≈4,47** -- en-dessous du seuil
  5σ habituel du projet mais un signal clair et consistant, pas un coup
  de chance isolé. E2 (R2 pure, transmission sans discrimination) et E3
  (R2-log, diversité) ne montrent AUCUN avantage (E2 même négatif,
  z=-1,00) -- cohérent avec la remarque de la spec elle-même ("R2
  maximise la transmission, ce qui ne garantit pas que les mots se
  distinguent").

DECISION : premier résultat propre et positif du fil triade pour
  l'hypothèse bicausale -- R3 (discrimination contrastive) est, pour
  l'instant, la SEULE règle de plasticité qui bat la bonne ligne de base
  (amortissement égal, bruit absolu calibré, W réel). Pas encore
  confirmatoire (5 géométries/1 graine de bruit, pas le plan 10×3 de la
  spec section 7 ; z=4,47 < seuil 5σ habituel du projet) -- mais c'est
  la première fois dans tout ce fil qu'une condition apprenante bat
  proprement son témoin sur une base méthodologique qui tient (curtains
  + CRN + bruit absolu calibré + réel).

RESULTAT 2 (2026-10-31, contrôle demandé par Bertrand, priorité 1 de ses
  "prochaines étapes") : condition E5 ajoutée -- R3 entraînée exactement
  comme E4, mais contre une cible délibérément MAL étiquetée, un
  dérangement redessiné à CHAQUE cycle (jamais la vraie scène, jamais la
  même erreur deux fois -- cf. `rule="R3shuf"`, `cycle_gradient`). A
  continue d'émettre le mot VRAI de la scène ; seule la cible utilisée
  par R3 pour juger "bon"/"mauvais" est faussée. Même preset/sigma_y/
  géométries que RESULTAT 1 (medium, sigma_y=1,5, 5 géométries),
  comparaison appariée (CRN) :

    condition   désignation   Δ vs T3   erreur-type   z (apparié)
    T3          0,605         --        --            --
    E4          0,705         +0,100    0,022         +4,47
    E5          0,550         -0,055    0,032         -1,72

    E4 - E5 (appariée) : +0,155  erreur-type=0,022  z=+7,21

  **L'avantage d'E4 DISPARAÎT avec des étiquettes fausses -- et devient
  même légèrement négatif** (4/5 géométries montrent E5 ≤ T3, une seule
  légèrement au-dessus). L'écart E4 contre E5, à bruit et géométrie
  strictement identiques (CRN), est énorme et sans ambiguïté (z=7,21).
  C'est exactement le résultat prédit par Bertrand pour départager les
  deux lectures : **R3 apprend bien une association objet↔mot
  spécifique, pas un effet générique de discrimination/séparation qui
  aurait survécu à un mauvais étiquetage.**

DECISION 2 : le contrôle le plus important et le plus direct de ce fil
  est passé -- l'avantage d'E4 EST un vocabulaire appris (association
  correcte scène↔mot), pas un artefact de structure générique. Reste à
  faire (priorités 2 et 3 de Bertrand, non lancées ici -- coût de calcul
  à discuter avant de lancer, saut d'échelle important par rapport à ce
  run) : étendre à 10 géométries × 3 graines avant toute citation
  formelle ; vérifier si l'avantage persiste/grandit/s'efface à T=200
  cycles complets (ce run reste au preset medium, 60 cycles).

RESULTAT 3 (2026-11-01, plan allégé 10×3 + test à 200 cycles, demandes 2
  et 3 de Bertrand) : les deux franchissent, et c'est désormais
  CONFIRMATOIRE au sens du projet (z≥5σ).

  **Plan 10 géométries × 3 graines de bruit, réduit à T3/E4/E5** (coût
  allégé comme suggéré par Bertrand -- divise le calcul par plus de 2),
  preset medium, sigma_y=1,5, mêmes correctifs (curtains, CRN, bruit
  absolu). 3 invocations séparées (`--noise-seed 1/2/3`, pas d'option
  multi-graines dans le script), résultats archivés dans
  `docs/results/triade_v22_10x3_seed{1,2,3}_2026-10-31.json`. Comparaison
  appariée sur les 30 combinaisons (géométrie, graine) :

    comparaison   moyenne Δ   erreur-type   z        positif
    E4 - T3       +0,1050     0,0095        **11,09**   29/30
    E5 - T3       -0,0075     0,0142        -0,53       13/30
    E4 - E5       +0,1125     0,0119        **9,44**    29/30

  Cohérent par graine (E4-T3 : +0,110/+0,112/+0,092 sur les graines
  1/2/3 respectivement -- jamais d'inversion). **z=11,09 et z=9,44
  dépassent le seuil 5σ habituel du projet** -- c'est la première fois
  dans tout le fil triade qu'un résultat franchit ce seuil.

  **200 cycles complets, 3 géométries (T3/E4/E5), même sigma_y** --
  résultat archivé dans `docs/results/triade_v22_200cycles_3geoms_
  2026-10-31.json`. Piège méthodologique rencontré et corrigé : le point
  final brut (une seule évaluation à t=200) donnait un écart E4-E5 quasi
  nul (+0,008, signe incohérent sur les 3 géométries) -- un artefact du
  bruit d'évaluation à un seul point (n_test=8×5 scènes=40 tirages,
  écart-type binomial≈0,08, exactement comme Bertrand l'avait anticipé).
  Corrigé en moyennant sur les derniers 20% des cycles (critère de
  stabilité déjà prescrit par la spec section 8) :

    comparaison (moyenne sur les 20% derniers cycles)   Δ        erreur-type
    E4 - T3                                             +0,0667  0,0159  (3/3 positif)
    E5 - T3                                             +0,0083  0,0183  (1/3 positif)
    E4 - E5                                              +0,0583  0,0249  (3/3 positif)

  **L'avantage d'E4 PERSISTE à T=200 cycles, sans effacement ni
  croissance dramatique** -- cohérent avec le plan 10×3 (même ordre de
  grandeur), sur un échantillon plus restreint (3 géométries, pas encore
  confirmatoire à lui seul).

DECISION 3 : le résultat central de ce fil (R3/E4 apprend un vrai
  vocabulaire objet↔mot, pas un artefact d'amortissement ni un effet
  générique de discrimination) est maintenant CONFIRMATOIRE au sens des
  règles Producteur du projet (z≥5σ, protocole pré-enregistré, plusieurs
  géométries ET graines, contrôle à étiquettes fausses passé). Reste
  avant toute citation dans `Simulations_API.md` : un plan de test formel
  dédié (`docs/test_plan.md` n'a pas encore d'entrée `triade`) et
  validation explicite avec Bertrand de la formulation exacte -- non
  fait ici, décision de citation hors du scope de ce tour."""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, asdict, replace
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


# =============================================================================
# 1. CONFIGURATION
# =============================================================================
@dataclass
class Config:
    # geometry / numerics (spec section 2)
    Ny: int = 60
    L: float = 1.0
    lam0_frac: float = 0.25            # lambda_0 = L / 4
    eps: float = 2.0                   # damping in units of k^2 (L = 1); sweep {0.5, 2, 5}
    V0: float = 50.0
    has_sinai: bool = False            # v2.1: free homogeneous medium by default
    eps_ag_rel: float = 3.4            # v2.2: fixed agent damping, in units of eps ("curtains")
    learn_imag: bool = False           # v2.2: learned W is real (refraction only)
    noise_abs: bool = True             # v2.2: absolute reception noise
    sinai_radius: float = 0.15
    P: int = 8                         # emission points in Z_A
    Q: int = 8                         # reception points in Z_B
    src_sigma_cells: float = 1.5
    band: tuple = (0.8, 1.2)           # probe band, in units of k0
    n_freq: int = 8
    # scenes (spec section 11)
    scenes: tuple = (0, 1, 2, 3, 4)
    scene_jitter_cells: float = 2.0
    scene_rot_deg: float = 10.0
    # plasticity (spec section 5)
    cycles: int = 200
    eval_every: int = 10
    lam: float = 0.95                  # remanence
    eta_rel: float = 0.01              # max |dW| per cycle = eta_rel * k0^2
    kappa: float = 0.8                 # Im W <= kappa * eps
    wmax_rel: float = 0.5              # |Re W|, -Im W <= wmax_rel * k0^2
    beta: float = 0.5                  # contrastive weight (R3)
    delta_rel: float = 1e-3            # regulariser of J_off, relative to J_on
    # measurement noise (spec sections 6 and 11)
    sigma_xi: float = 0.1              # emission noise (relative)
    sigma_y: float = 0.05              # reception noise: fraction of the T3 received signal (abs)
    n_test: int = 10                   # noisy presentations per scene at evaluation
    dort_iters: int = 8
    tau_c: float = 0.5

    @property
    def k0(self) -> float:
        return 2.0 * np.pi / (self.lam0_frac * self.L)


PRESETS = {
    "quick": dict(Ny=30, n_freq=3, scenes=(0, 1, 2, 3), cycles=20, eval_every=5,
                  n_test=6, dort_iters=6),
    "medium": dict(Ny=40, n_freq=4, cycles=60, eval_every=10, n_test=8),
    "full": dict(),
}

# condition name -> plasticity rule, shuffle W, has_sinai override,
#                   curtains (fixed agent damping), learn_imag (complex W, v2.1 behaviour)
CONDITIONS = {
    "T0":  dict(rule="none",  shuffle=False, sinai=None, curtains=False, learn_imag=False),
    "T3":  dict(rule="none",  shuffle=False, sinai=None, curtains=True,  learn_imag=False),
    "T1":  dict(rule="R3",    shuffle=True,  sinai=None, curtains=True,  learn_imag=False),
    "T2":  dict(rule="R2",    shuffle=False, sinai=True, curtains=True,  learn_imag=False),
    "E1":  dict(rule="R1",    shuffle=False, sinai=None, curtains=True,  learn_imag=False),
    "E2":  dict(rule="R2",    shuffle=False, sinai=None, curtains=True,  learn_imag=False),
    "E3":  dict(rule="R2log", shuffle=False, sinai=None, curtains=True,  learn_imag=False),
    "E4":  dict(rule="R3",    shuffle=False, sinai=None, curtains=True,  learn_imag=False),
    # v2.2 control (Bertrand, 2026-10-31): R3 trained against MISLABELLED
    # targets, redrawn every cycle (derangement, never the true scene) --
    # tests whether E4's advantage over T3 is a genuine object<->word
    # association, or a generic discrimination/separation effect that would
    # survive even wrong labels.
    "E5":  dict(rule="R3shuf", shuffle=False, sinai=None, curtains=True,  learn_imag=False),
    # legacy v2.1 behaviour, for reproduction only
    "E1c": dict(rule="R1",    shuffle=False, sinai=None, curtains=False, learn_imag=True),
    "E4c": dict(rule="R3",    shuffle=False, sinai=None, curtains=False, learn_imag=True),
}


def condition_cfg(cfg, name):
    c = CONDITIONS[name]
    cfg = replace(cfg, learn_imag=c["learn_imag"])
    if not c["curtains"]:
        cfg = replace(cfg, eps_ag_rel=0.0)
    if c["sinai"] is not None:
        cfg = replace(cfg, has_sinai=c["sinai"])
    return cfg


# =============================================================================
# 2. GEOMETRY, SCENES AND OPERATOR
# =============================================================================
class Geometry:
    """Node-based grid on [0, 3L] x [0, L] with homogeneous Dirichlet boundary."""

    def __init__(self, cfg: Config, seed: int):
        self.cfg = cfg
        rng = np.random.default_rng(seed)
        L, Ny = cfg.L, cfg.Ny
        self.h = h = L / Ny
        self.nx, self.ny = 3 * Ny - 1, Ny - 1
        x = (np.arange(self.nx) + 1) * h
        y = (np.arange(self.ny) + 1) * h
        self.X, self.Y = np.meshgrid(x, y, indexing="ij")
        self.N = self.nx * self.ny

        self.mask_A = (self.X <= L).ravel()
        self.mask_C = ((self.X > L) & (self.X <= 2 * L)).ravel()
        self.mask_B = (self.X > 2 * L).ravel()
        self.mask_agents = self.mask_A | self.mask_B

        # agent obstacles, slightly perturbed per geometry seed (spec section 7)
        jit = lambda: rng.uniform(-0.03, 0.03) * L
        V = np.zeros((self.nx, self.ny), bool)
        V |= self._disk(0.35 * L + jit(), 0.30 * L + jit(), 0.10 * L)
        V |= self._disk(2.65 * L + jit(), 0.70 * L + jit(), 0.10 * L)
        if cfg.has_sinai:
            V |= self._disk(1.5 * L, 0.5 * L, cfg.sinai_radius * L)
        self.V_static = cfg.V0 * V.ravel().astype(float)

        # emission zone Z_A and reception zone Z_B (vertical segments)
        self.E_A = self._gaussian_sources(0.75 * L, np.linspace(0.2 * L, 0.8 * L, cfg.P))
        self.R_B = self._sampler(2.25 * L, np.linspace(0.2 * L, 0.8 * L, cfg.Q))
        self.lap = self._laplacian()
        self.noise_ref = None          # absolute reception-noise reference, set by the runner

    # -- helpers ---------------------------------------------------------------
    def _disk(self, cx, cy, r):
        return (self.X - cx) ** 2 + (self.Y - cy) ** 2 <= r ** 2

    def _gaussian_sources(self, x0, ys):
        s = self.cfg.src_sigma_cells * self.h
        cols = []
        for y0 in ys:
            g = np.exp(-((self.X - x0) ** 2 + (self.Y - y0) ** 2) / (2 * s ** 2)).ravel()
            cols.append(g / np.linalg.norm(g))
        return np.array(cols, dtype=complex).T            # N x P

    def _sampler(self, x0, ys):
        i = int(np.argmin(np.abs(self.X[:, 0] - x0)))
        rows, cols = [], []
        for q, y0 in enumerate(ys):
            j = int(np.argmin(np.abs(self.Y[0, :] - y0)))
            rows.append(q)
            cols.append(i * self.ny + j)
        return sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(ys), self.N))

    def _laplacian(self):
        def d1(n):
            return sp.diags([np.ones(n - 1), -2 * np.ones(n), np.ones(n - 1)], [-1, 0, 1])
        return (sp.kron(d1(self.nx), sp.identity(self.ny))
                + sp.kron(sp.identity(self.nx), d1(self.ny))).tocsr()

    # -- scenes (spec section 11) ---------------------------------------------
    def scene_potential(self, scene_id: int, rng: np.random.Generator | None = None):
        cfg, L = self.cfg, self.cfg.L
        dx = dy = rot = 0.0
        if rng is not None:
            dx, dy = rng.uniform(-1, 1, 2) * cfg.scene_jitter_cells * self.h
            rot = np.deg2rad(rng.uniform(-1, 1) * cfg.scene_rot_deg)
        cx, cy = 1.5 * L + dx, 0.5 * L + dy
        Xr = (self.X - cx) * np.cos(rot) + (self.Y - cy) * np.sin(rot)
        Yr = -(self.X - cx) * np.sin(rot) + (self.Y - cy) * np.cos(rot)
        m = np.zeros_like(self.X, dtype=bool)
        if scene_id == 1:        # square, shifted toward A
            m = (np.abs(Xr + 0.15 * L) < 0.10 * L) & (np.abs(Yr) < 0.10 * L)
        elif scene_id == 2:      # wall with a double slit
            wall = np.abs(Xr) < 0.03 * L
            slits = (np.abs(Yr - 0.15 * L) < 0.06 * L) | (np.abs(Yr + 0.15 * L) < 0.06 * L)
            m = wall & ~slits
        elif scene_id == 3:      # bar oriented at 45 degrees
            a = np.deg2rad(45.0)
            u = Xr * np.cos(a) + Yr * np.sin(a)
            v = -Xr * np.sin(a) + Yr * np.cos(a)
            m = (np.abs(u) < 0.25 * L) & (np.abs(v) < 0.03 * L)
        elif scene_id == 4:      # triangle pointing toward A
            m = (Xr > -0.12 * L) & (Xr < 0.12 * L) & (np.abs(Yr) < 0.6 * (Xr + 0.12 * L))
        elif scene_id != 0:
            raise ValueError(f"unknown scene {scene_id}")
        m &= self.mask_C.reshape(m.shape)
        return cfg.V0 * m.ravel().astype(float)

    # -- operator (spec section 2) --------------------------------------------
    def H(self, k: float, W: np.ndarray, V_scene: np.ndarray):
        V = self.V_static + V_scene
        eps_ag = self.cfg.eps_ag_rel * self.cfg.eps
        diag = (k ** 2 * (1.0 - V) + 1j * self.cfg.eps
                + 1j * eps_ag * self.mask_agents.astype(float) - W)
        return (self.lap / self.h ** 2 + sp.diags(diag)).tocsc()


class Solver:
    """One LU factorisation reused for forward, adjoint and transmission solves."""

    def __init__(self, geo: Geometry, k: float, W: np.ndarray, V_scene: np.ndarray):
        self.geo = geo
        self.lu = spla.splu(geo.H(k, W, V_scene))
        self._T = None
        self._G_EA = None

    def fwd(self, s):
        return self.lu.solve(np.asarray(s, dtype=complex))

    def adj(self, s):
        return self.lu.solve(np.asarray(s, dtype=complex), trans="H")

    def T(self):
        """Transmission operator T_BA = R_B H^-1 E_A (Q x P), spec section 3."""
        if self._T is None:
            self._G_EA = self.lu.solve(self.geo.E_A)
            self._T = self.geo.R_B @ self._G_EA
        return self._T


# =============================================================================
# 3. CYCLE 69 AND ADJOINT GRADIENT (spec sections 4 and 11)
# =============================================================================
def transaction(sol: Solver, c: np.ndarray, M: np.ndarray):
    """Cycle 69 for the quadratic objective J = y^H M y, y = R_B phi_f.

    Returns phi_f, phi_b, J and the Wirtinger gradient dJ/dconj(W) = phi_b * conj(phi_f).
    """
    geo = sol.geo
    phi_f = sol.fwd(geo.E_A @ c)                        # "6"
    y = geo.R_B @ phi_f
    s_B = geo.R_B.T @ (M @ y)                           # "9": B sends back what it receives
    phi_b = sol.adj(s_B)                                # adjoint = time reversal
    J = float(np.real(np.vdot(y, M @ y)))
    return phi_f, phi_b, J, phi_b * np.conj(phi_f)


def dominant_channel(T: np.ndarray):
    U, S, Vh = np.linalg.svd(T)
    return U[:, 0], Vh[0].conj(), S


# =============================================================================
# 4. PLASTICITY (spec section 5)
# =============================================================================
def cycle_gradient(rule, geo, W, freqs, book, cfg, rng):
    """Average gradient over all (scene, frequency) presentations of one cycle."""
    if rule == "none":
        return None
    G = np.zeros(geo.N, dtype=complex)
    scenes = cfg.scenes
    wrong_scene = None
    if rule == "R3shuf":
        # fresh derangement every cycle (never the true scene) -- control
        # for E4 (Bertrand, 2026-10-31): mislabelled targets, redrawn each
        # cycle so no stable (even if wrong) mapping can be learned either.
        perm = rng.permutation(len(scenes))
        for i in range(len(perm)):
            if perm[i] == i:
                j = (i + 1) % len(perm)
                perm[i], perm[j] = perm[j], perm[i]
        wrong_scene = {scenes[i]: scenes[perm[i]] for i in range(len(scenes))}
    for m in scenes:
        V_s = geo.scene_potential(m, rng)               # slightly noisy presentation
        for n, k in enumerate(freqs):
            sol = Solver(geo, k, W, V_s)
            u, v = book[(m, n)]["u"], book[(m, n)]["v"]
            c = v                                       # A says the word of scene m
            if rule == "R1":
                phi_f = sol.fwd(geo.E_A @ c)
                G += np.abs(phi_f) * phi_f
            elif rule in ("R2", "R2log"):
                _, _, J, g = transaction(sol, c, np.eye(cfg.Q))
                G += g / J if rule == "R2log" else g
            elif rule == "R3":
                M_on = np.outer(u, u.conj())
                M_off = sum(np.outer(book[(mm, n)]["u"], book[(mm, n)]["u"].conj())
                            for mm in scenes if mm != m)
                _, _, J_on, g_on = transaction(sol, c, M_on)
                _, _, J_off, g_off = transaction(sol, c, M_off)
                delta = cfg.delta_rel * J_on
                G += g_on / J_on - cfg.beta * g_off / (J_off + delta)
            elif rule == "R3shuf":
                m_wrong = wrong_scene[m]                # A still says v(m) truthfully;
                u_wrong = book[(m_wrong, n)]["u"]        # the TARGET fed to R3 is wrong
                M_on = np.outer(u_wrong, u_wrong.conj())
                M_off = sum(np.outer(book[(mm, n)]["u"], book[(mm, n)]["u"].conj())
                            for mm in scenes if mm != m_wrong)
                _, _, J_on, g_on = transaction(sol, c, M_on)
                _, _, J_off, g_off = transaction(sol, c, M_off)
                delta = cfg.delta_rel * J_on
                G += g_on / J_on - cfg.beta * g_off / (J_off + delta)
            else:
                raise ValueError(rule)
    return G


def apply_update(W, G, cfg, geo, rng, shuffle):
    k02 = cfg.k0 ** 2
    agents = geo.mask_agents
    W = cfg.lam * W
    wmax = cfg.wmax_rel * k02
    if G is not None:
        # v2.2: real W -> steepest ascent on Re(W) is 2 Re(dJ/dconj W)
        D = G[agents] if cfg.learn_imag else G[agents].real
        gmax = np.abs(D).max()
        if gmax > 0:
            W[agents] += cfg.eta_rel * k02 * D / gmax
    if cfg.learn_imag:
        # legacy v2.1 projection (asymmetric: gain capped, absorption nearly free)
        W = np.clip(W.real, -wmax, wmax) + 1j * np.clip(W.imag, -wmax, cfg.kappa * cfg.eps)
    else:
        W = np.clip(W.real, -wmax, wmax).astype(complex)
    W[~agents] = 0.0                                    # W_C = 0: the medium is not plastic
    if shuffle:                                         # control T1
        for mask in (geo.mask_A, geo.mask_B):
            idx = np.flatnonzero(mask)
            W[idx] = W[rng.permutation(idx)]
    return W


# =============================================================================
# 5. MEASURES (spec sections 6 and 11)
# =============================================================================
def build_codebook(geo, W, freqs, cfg):
    """Words = dominant channels of the clean scenes; also open channels and C-field profiles."""
    book, n_open, profiles_C = {}, [], {}
    for m in cfg.scenes:
        V_s = geo.scene_potential(m)
        for n, k in enumerate(freqs):
            sol = Solver(geo, k, W, V_s)
            T = sol.T()
            u, v, S = dominant_channel(T)
            book[(m, n)] = {"u": u, "v": v, "sigma": S}
            n_open.append(int(np.sum(S ** 2 / S[0] ** 2 > cfg.tau_c)))
            if n == 0:
                phi_f, phi_b, _, _ = transaction(sol, v, np.eye(cfg.Q))
                prof = (phi_f * np.conj(phi_b))[geo.mask_C]
                profiles_C[m] = prof / np.linalg.norm(prof)
    return book, float(np.mean(n_open)), profiles_C


def _noisy(x, sigma, rng):
    noise = (rng.standard_normal(x.shape) + 1j * rng.standard_normal(x.shape)) / np.sqrt(2)
    return x + sigma * np.linalg.norm(x) / np.sqrt(x.size) * noise


def _noisy_rx(x, cfg, geo, rng):
    """Reception noise: absolute (fraction of the T3 reference signal) or relative."""
    if cfg.noise_abs and geo.noise_ref is not None:
        noise = (rng.standard_normal(x.shape) + 1j * rng.standard_normal(x.shape)) / np.sqrt(2)
        return x + cfg.sigma_y * geo.noise_ref / np.sqrt(x.size) * noise
    return _noisy(x, cfg.sigma_y, rng)


def evaluate(geo, W, freqs, cfg, rng):
    book, n_open, profiles_C = build_codebook(geo, W, freqs, cfg)
    S = list(cfg.scenes)
    K = len(S)
    conf_des = np.zeros((K, K))
    conf_A = np.zeros((K, K))
    conf_B = np.zeros((K, K))
    agree = 0
    R_m = []
    for i, m in enumerate(S):
        phases = [[] for _ in freqs]
        for _ in range(cfg.n_test):
            V_s = geo.scene_potential(m, rng)
            Ts = [Solver(geo, k, W, V_s).T() for k in freqs]
            # task 1: designation (A knows the scene and says its word)
            score = np.zeros(K)
            for n, T in enumerate(Ts):
                v = book[(m, n)]["v"]
                c = _noisy(v, cfg.sigma_xi, rng)
                y = _noisy_rx(T @ c, cfg, geo, rng)
                for j, mm in enumerate(S):
                    score[j] += abs(np.vdot(book[(mm, n)]["u"], y)) / np.linalg.norm(y)
                dtheta = np.angle(np.vdot(book[(m, n)]["u"], y)) - np.angle(np.vdot(v, c))
                phases[n].append(dtheta)
            conf_des[i, int(np.argmax(score))] += 1
            # task 2: joint perception (nobody knows the scene; iterated 6-9 = DORT)
            sA, sB = np.zeros(K), np.zeros(K)
            for n, T in enumerate(Ts):
                c = _noisy(np.zeros(cfg.P, complex) + 1e-12, 1.0, rng)
                c /= np.linalg.norm(c)
                for _ in range(cfg.dort_iters):
                    y = _noisy_rx(T @ c, cfg, geo, rng)
                    c = _noisy(T.conj().T @ y, cfg.sigma_xi, rng)
                    c /= np.linalg.norm(c)
                y = T @ c
                y /= np.linalg.norm(y)
                for j, mm in enumerate(S):
                    sA[j] += abs(np.vdot(book[(mm, n)]["v"], c))
                    sB[j] += abs(np.vdot(book[(mm, n)]["u"], y))
            a, b = int(np.argmax(sA)), int(np.argmax(sB))
            conf_A[i, a] += 1
            conf_B[i, b] += 1
            agree += int(a == b)
        R_m.append(float(np.mean([abs(np.mean(np.exp(1j * np.array(p)))) for p in phases])))

    def mean_overlap(key):
        vals = [abs(np.vdot(book[(m, n)][key], book[(mm, n)][key]))
                for n in range(len(freqs)) for m in S for mm in S if mm != m]
        return float(np.mean(vals))

    ovl_C = float(np.mean([abs(np.vdot(profiles_C[m], profiles_C[mm]))
                           for m in S for mm in S if mm != m]))
    n_pres = K * cfg.n_test
    return {
        "n_open": n_open,
        "acc_designation": float(np.trace(conf_des) / n_pres),
        "acc_joint_A": float(np.trace(conf_A) / n_pres),
        "acc_joint_B": float(np.trace(conf_B) / n_pres),
        "agreement_AB": agree / n_pres,
        "R_m": R_m,
        "overlap_words_A": mean_overlap("v"),
        "overlap_words_B": mean_overlap("u"),
        "overlap_fields_C": ovl_C,                       # reported, not decisive (spec 11)
        "confusion_designation": conf_des.tolist(),
    }, book


# =============================================================================
# 6. VERIFICATIONS (spec section 8)
# =============================================================================
def check_reciprocity(geo, k, W, rng, n_pairs=5):
    sol = Solver(geo, k, W, geo.scene_potential(2))
    nodes = rng.choice(geo.N, size=(n_pairs, 2), replace=False)
    errs = []
    for a, b in nodes:
        ea = np.zeros(geo.N, complex); ea[a] = 1
        eb = np.zeros(geo.N, complex); eb[b] = 1
        gab, gba = sol.fwd(eb)[a], sol.fwd(ea)[b]
        errs.append(abs(gab - gba) / abs(gab))
    return float(max(errs))


def check_adjoint_gradient(geo, k, W, rng, n_points=20):
    """Compare dJ/dconj(W) = phi_b conj(phi_f) with central finite differences."""
    V_s = geo.scene_potential(3)
    c = rng.standard_normal(geo.cfg.P) + 1j * rng.standard_normal(geo.cfg.P)
    M = np.eye(geo.cfg.Q)
    _, _, J0, g = transaction(Solver(geo, k, W, V_s), c, M)
    pts = rng.choice(np.flatnonzero(geo.mask_agents), n_points, replace=False)
    d = 1e-3 * geo.cfg.k0 ** 2
    errs = []
    for p in pts:
        dJ = []
        for step in (d, 1j * d):
            Wp, Wm = W.copy(), W.copy()
            Wp[p] += step
            Wm[p] -= step
            Jp = transaction(Solver(geo, k, Wp, V_s), c, M)[2]
            Jm = transaction(Solver(geo, k, Wm, V_s), c, M)[2]
            dJ.append((Jp - Jm) / (2 * d))
        g_fd = 0.5 * (dJ[0] + 1j * dJ[1])
        errs.append(abs(g_fd - g[p]) / max(abs(g[p]), 1e-30))
    return float(np.median(errs)), float(np.max(errs))


def check_resonances(geo, cfg, n_k=240):
    """Peaks of ||K_eff(k)|| should sit on the Dirichlet eigenvalues of the free medium C."""
    W0 = np.zeros(geo.N, complex)
    iC = np.flatnonzero(geo.mask_C)
    iA = np.flatnonzero(geo.mask_A)
    iB = np.flatnonzero(geo.mask_B)
    ks = np.linspace(cfg.band[0], cfg.band[1], n_k) * cfg.k0
    norms = []
    for k in ks:
        H = geo.H(k, W0, np.zeros(geo.N)).tocsr()
        H_C = H[iC][:, iC].tocsc()
        H_CB = H[iC][:, iB]
        H_AC = H[iA][:, iC]
        cols = np.unique(H_CB.nonzero()[1])
        X = spla.splu(H_C).solve(H_CB[:, cols].toarray().astype(complex))
        K_eff = H_AC @ X
        norms.append(float(np.linalg.norm(K_eff)))
    norms = np.array(norms)
    lap_C = (geo.lap / geo.h ** 2)[iC][:, iC]
    # all Dirichlet eigenvalues of the free medium C covering the scanned band
    mu_all = np.linalg.eigvalsh(-lap_C.toarray())
    lo, hi = ks[0] ** 2, ks[-1] ** 2
    mu = mu_all[(mu_all > lo - 0.1 * (hi - lo)) & (mu_all < hi + 0.1 * (hi - lo))]
    peaks = [i for i in range(1, n_k - 1) if norms[i] > norms[i - 1] and norms[i] > norms[i + 1]]
    k_peaks = ks[peaks] ** 2
    spacing = np.median(np.diff(mu)) if len(mu) > 1 else np.inf
    dist = [float(np.min(np.abs(mu - kp)) / spacing) for kp in k_peaks]
    return {"k_scan": (ks / cfg.k0).tolist(), "norm_K_eff": norms.tolist(),
            "peak_to_eigen_dist_in_spacings": dist}


# =============================================================================
# 7. RUNNER
# =============================================================================
def noise_reference(cfg, geo_seed, freqs):
    """Mean dominant singular value of T for the clean scenes, for the T3 baseline
    (curtains, W = 0). Same reference for every condition of a geometry."""
    geo = Geometry(replace(cfg, has_sinai=False), geo_seed)
    W0 = np.zeros(geo.N, complex)
    book, _, _ = build_codebook(geo, W0, freqs, cfg)
    return float(np.mean([b["sigma"][0] for b in book.values()]))


def run_condition(name, cfg, geo_seed, noise_seed, noise_ref, log=print):
    rule, shuffle = CONDITIONS[name]["rule"], CONDITIONS[name]["shuffle"]
    cfg = condition_cfg(cfg, name)
    geo = Geometry(cfg, geo_seed)
    geo.noise_ref = noise_ref
    rng_train = np.random.default_rng([noise_seed, 0])           # common random numbers
    freqs = np.linspace(cfg.band[0], cfg.band[1], cfg.n_freq) * cfg.k0
    W = np.zeros(geo.N, complex)
    history = []
    book = None
    t0 = time.time()
    for t in range(cfg.cycles + 1):
        if t % cfg.eval_every == 0 or book is None:
            rng_eval = np.random.default_rng([noise_seed, 1, t])  # same draws for every condition
            metrics, book = evaluate(geo, W, freqs, cfg, rng_eval)
            metrics["cycle"] = t
            metrics["W_rms_rel"] = float(np.sqrt(np.mean(np.abs(W[geo.mask_agents]) ** 2))
                                         / cfg.k0 ** 2)
            history.append(metrics)
            log(f"  [{name} g{geo_seed}] t={t:4d}  open={metrics['n_open']:.2f}  "
                f"designation={metrics['acc_designation']:.2f}  "
                f"joint A/B={metrics['acc_joint_A']:.2f}/{metrics['acc_joint_B']:.2f}  "
                f"agree={metrics['agreement_AB']:.2f}  R={np.mean(metrics['R_m']):.3f}  "
                f"({time.time() - t0:.0f}s)")
        if t == cfg.cycles:
            break
        G = cycle_gradient(rule, geo, W, freqs, book, cfg, rng_train)
        W = apply_update(W, G, cfg, geo, rng_train, shuffle)
    # final field of one scene for plotting
    sol = Solver(geo, freqs[0], W, geo.scene_potential(cfg.scenes[min(2, len(cfg.scenes) - 1)]))
    m_plot = cfg.scenes[min(2, len(cfg.scenes) - 1)]
    phi_f, phi_b, _, _ = transaction(sol, book[(m_plot, 0)]["v"], np.eye(cfg.Q))
    field = np.abs(phi_f * np.conj(phi_b)).reshape(geo.nx, geo.ny)
    return {"condition": name, "rule": rule, "shuffle": shuffle, "geo_seed": geo_seed,
            "noise_seed": noise_seed, "history": history,
            "final_field": field.tolist(),
            "final_W_abs": np.abs(W).reshape(geo.nx, geo.ny).tolist(),
            "scene_plotted": m_plot}


def calibrate(cfg, sigmas, geo_seeds, noise_seed, log=print):
    """Designation of T3 (curtains, no learning) for several absolute noise levels."""
    freqs = np.linspace(cfg.band[0], cfg.band[1], cfg.n_freq) * cfg.k0
    c3 = condition_cfg(cfg, "T3")
    rows = []
    for s_y in sigmas:
        accs = []
        for g in geo_seeds:
            geo = Geometry(replace(c3, sigma_y=s_y), g)
            geo.noise_ref = noise_reference(cfg, g, freqs)
            m, _ = evaluate(geo, np.zeros(geo.N, complex), freqs, replace(c3, sigma_y=s_y),
                            np.random.default_rng([noise_seed, 1, 0]))
            accs.append(m["acc_designation"])
        rows.append((s_y, float(np.mean(accs))))
        log(f"[calibrate] sigma_y={s_y:<6g} T3 designation={np.mean(accs):.3f}  "
            f"(geometries {geo_seeds})")
    good = [s for s, a in rows if 0.6 <= a <= 0.7]
    log(f"[calibrate] sigma_y giving T3 in [0.6, 0.7]: {good if good else 'none -- refine the grid'}")
    return rows


def run_checks(cfg, log=print):
    geo = Geometry(cfg, 0)
    rng = np.random.default_rng(123)
    k = cfg.k0
    W = np.zeros(geo.N, complex)
    W[geo.mask_agents] = 0.05 * cfg.k0 ** 2 * (rng.standard_normal(geo.mask_agents.sum())
                                               + 0.1j * rng.standard_normal(geo.mask_agents.sum()))
    rec = check_reciprocity(geo, k, W, rng)
    g_med, g_max = check_adjoint_gradient(geo, k, W, rng)
    res = check_resonances(geo, cfg)
    ok_rec, ok_grad = rec < 1e-10, g_med < 1e-4
    log(f"[check] reciprocity max rel. error   = {rec:.2e}   {'OK' if ok_rec else 'FAIL'}")
    log(f"[check] adjoint gradient rel. error  = median {g_med:.2e}, max {g_max:.2e}   "
        f"{'OK' if ok_grad else 'FAIL'}")
    d = res["peak_to_eigen_dist_in_spacings"]
    log(f"[check] K_eff peaks: {len(d)} found, distance to nearest eigenvalue of C "
        f"(in mean spacings) = {np.round(d, 2).tolist()}")
    return {"reciprocity": rec, "gradient_median": g_med, "gradient_max": g_max,
            "resonances": res, "passed": bool(ok_rec and ok_grad)}


# =============================================================================
# 8. FIGURES (6 panels)
# =============================================================================
def make_figure(results, checks, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    by_cond = {}
    for r in results:
        by_cond.setdefault(r["condition"], []).append(r)

    def series(cond_runs, key):
        cyc = [h["cycle"] for h in cond_runs[0]["history"]]
        vals = np.array([[np.mean(h[key]) for h in r["history"]] for r in cond_runs])
        return cyc, vals.mean(0), vals.std(0)

    fig, ax = plt.subplots(2, 3, figsize=(16, 9))
    main = next((c for c in ("E1", "E4", "E2", "E3") if c in by_cond), next(iter(by_cond)))
    r0 = by_cond[main][0]
    ax[0, 0].imshow(np.array(r0["final_field"]).T, origin="lower", extent=[0, 3, 0, 1],
                    cmap="magma", aspect="auto")
    ax[0, 0].set_title(f"|Phi_69|, scene {r0['scene_plotted']} ({main})")
    for xline in (1, 2):
        ax[0, 0].axvline(xline, color="w", lw=0.6, ls="--")

    if checks is not None:
        res = checks["resonances"]
        ax[0, 1].plot(res["k_scan"], res["norm_K_eff"])
        ax[0, 1].set_yscale("log")
        ax[0, 1].set_title("||K_AB^eff||(k)  (check)")
        ax[0, 1].set_xlabel("k / k0")
    else:
        ax[0, 1].imshow(np.array(r0["final_W_abs"]).T, origin="lower", extent=[0, 3, 0, 1],
                        cmap="viridis", aspect="auto")
        ax[0, 1].set_title(f"|W| final ({main})")

    panels = [(ax[0, 2], "n_open", "open channels N_open"),
              (ax[1, 0], "acc_designation", "designation accuracy (B decodes A)"),
              (ax[1, 1], "agreement_AB", "joint perception: A/B agreement")]
    for a, key, title in panels:
        for cond, runs in sorted(by_cond.items()):
            cyc, mu, sd = series(runs, key)
            a.plot(cyc, mu, label=cond)
            a.fill_between(cyc, mu - sd, mu + sd, alpha=0.15)
        a.set_title(title)
        a.set_xlabel("cycle")
        a.legend(fontsize=8)

    conf = np.array(r0["history"][-1]["confusion_designation"])
    ax[1, 2].imshow(conf, cmap="Blues")
    ax[1, 2].set_title(f"designation confusion, final ({main})")
    ax[1, 2].set_xlabel("decoded scene")
    ax[1, 2].set_ylabel("true scene")
    for i in range(conf.shape[0]):
        for j in range(conf.shape[1]):
            ax[1, 2].text(j, i, int(conf[i, j]), ha="center", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def summarise(results):
    by_cond = {}
    for r in results:
        by_cond.setdefault(r["condition"], []).append(r["history"][-1])
    rows = []
    for cond, finals in sorted(by_cond.items()):
        f = lambda k: float(np.mean([np.mean(x[k]) for x in finals]))
        rows.append({"condition": cond, "n_runs": len(finals),
                     "n_open": f("n_open"), "acc_designation": f("acc_designation"),
                     "acc_joint_A": f("acc_joint_A"), "acc_joint_B": f("acc_joint_B"),
                     "agreement_AB": f("agreement_AB"), "R_mean": f("R_m"),
                     "overlap_words_A": f("overlap_words_A"),
                     "overlap_words_B": f("overlap_words_B"),
                     "overlap_fields_C": f("overlap_fields_C")})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--preset", default="quick", choices=PRESETS)
    ap.add_argument("--conditions", default="T0,T3,T1,E1,E2,E3,E4")
    ap.add_argument("--geo-seeds", default="0")
    ap.add_argument("--noise-seed", type=int, default=1)
    ap.add_argument("--eps", type=float, default=None)
    ap.add_argument("--Ny", type=int, default=None)
    ap.add_argument("--cycles", type=int, default=None)
    ap.add_argument("--has-sinai", action="store_true", help="add the fixed Sinai disk everywhere")
    ap.add_argument("--checks", action="store_true", help="run verifications first")
    ap.add_argument("--sigma-y", type=float, default=None, help="absolute reception noise level")
    ap.add_argument("--calibrate", default=None,
                    help="comma-separated sigma_y values: report T3 designation and stop")
    ap.add_argument("--relative-noise", action="store_true", help="v2.1 relative reception noise")
    ap.add_argument("--out", default="results_triade")
    args = ap.parse_args()

    cfg = replace(Config(), **PRESETS[args.preset])
    for key in ("eps", "Ny", "cycles"):
        if getattr(args, key) is not None:
            cfg = replace(cfg, **{key: getattr(args, key)})
    if args.has_sinai:
        cfg = replace(cfg, has_sinai=True)
    if args.sigma_y is not None:
        cfg = replace(cfg, sigma_y=args.sigma_y)
    if args.relative_noise:
        cfg = replace(cfg, noise_abs=False)
    geo_seeds = [int(s) for s in args.geo_seeds.split(",")]
    if args.calibrate:
        calibrate(cfg, [float(x) for x in args.calibrate.split(",")], geo_seeds, args.noise_seed)
        return
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"config: {asdict(cfg)}")

    checks = run_checks(cfg) if args.checks else None
    results = []
    freqs = np.linspace(cfg.band[0], cfg.band[1], cfg.n_freq) * cfg.k0
    for seed in geo_seeds:
        ref = noise_reference(cfg, seed, freqs)
        print(f"geometry {seed}: absolute noise reference (T3 signal) = {ref:.3e}")
        for cond in args.conditions.split(","):
            results.append(run_condition(cond.strip(), cfg, seed, args.noise_seed, ref))

    summary = summarise(results)
    print("\nfinal summary (mean over geometries)")
    for row in summary:
        print("  " + "  ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}"
                               for k, v in row.items()))
    with open(out / "results.json", "w") as f:
        json.dump({"config": asdict(cfg), "checks": checks, "summary": summary,
                   "runs": [{k: v for k, v in r.items() if k not in ("final_field", "final_W_abs")}
                            for r in results]}, f, indent=1)
    make_figure(results, checks, out / "figure.png")
    print(f"\nwritten: {out / 'results.json'}, {out / 'figure.png'}")


if __name__ == "__main__":
    main()
