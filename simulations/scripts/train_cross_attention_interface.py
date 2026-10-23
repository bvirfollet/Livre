"""Entraînement de l'interface encodeur/décodeur (2026-09-28) —
`HermitianCrossAttention` seule, squelette + tête MLM gelés.

Protocole arbitré avec Bertrand le 2026-09-27/28 :
- Corpus : WikiText-2 (même source que la Phase 2), plafond pragmatique
  `T≤20` (mur cubique de `eigh` sur `T·d_model`, cf. `docs/TODO.md`,
  requalification `κ_i` local comme verrou de passage à l'échelle).
- Gelé : embeddings, squelette à 2 couches, tête MLM (tous déjà
  entraînés). Entraîné : uniquement `HermitianCrossAttention`.
- Collapse stochastique traité comme un événement physique, pas un
  paramètre appris : l'état post-effondrement est détaché du graphe de
  calcul avant la cross-attention. Ré-échantillonné à chaque epoch.
- Timeout ("non-résolu") : exemple ignoré pour ce pas d'entraînement,
  jamais de lecture forcée (cf. correction de Bertrand du 2026-09-27).

Optimisation (2026-09-28) : `W_total`/sa diagonalisation ne dépendent
que du squelette gelé, jamais de la cross-attention entraînée — calculés
une seule fois par exemple et mis en cache, réutilisés à chaque epoch.
Seules la dynamique stochastique et la cross-attention sont refaites à
chaque epoch — élargit ce qui tient dans le même budget de calcul.

**Correction du régime de collapse, 2026-09-28 (v2)** — remarque de
Bertrand après le premier run (perte plafonnée à ~8,5, accuracy 2-7%,
loin de la référence Phase 2 ~22-23%) : le premier run entraînait au
réglage `γ=4` (« K_ana optimal », pensé pour l'exploitation — laisser
une fenêtre de délibération). Mais l'entraînement a besoin d'une cible
stable, pas d'une fenêtre de délibération : à `γ=4`, l'état
post-effondrement varie fortement d'un tirage stochastique à l'autre
(la cross-attention apprend sur une cible mouvante). Distinction
introduite : **entraînement à `γ=2` (« K_ana fort », collapse rapide et
décisif, plus proche de l'état post-embedding donc plus consistant
d'un tirage à l'autre)**, **validation à `γ=4` (« K_ana optimal »,
réglage d'exploitation réel)** — teste à la fois la stabilité de
l'apprentissage et le transfert vers le régime d'exploitation visé.

**Correction v3 (2026-09-28, retour Gémini sur v2)** : v2 confondait deux
choses. (1) `γ` contrôle la sélectivité du déclencheur, pas l'intensité
de `K_ana` (`K0`) — abaisser `γ` à 2 ne « renforce » rien, ça rend le
déclencheur aveugle, sautant sur le bruit de fond (`R≈0,5`). (2) même
corrigé, un tirage de Born reste un tirage aléatoire — la cible resterait
mouvante. Fix correct : à l'entraînement, régime `K_ana/Y≫1` **dans sa
limite** — projection déterministe de `z0` sur le mode fondamental de
`W_total` (`dominant_mode_projection`), aucun tirage stochastique, aucun
timeout possible. La validation, elle, garde le régime d'exploitation
réel intact (`Y` implicite actif, `γ=4`, tirage de Born stochastique,
timeout possible) — pour vérifier que ce qui est appris sur cible fixe
se transfère au régime réel de délibération.
"""

import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from transformers import BertTokenizer

from run_order_effect_validation import D_MODEL, D_FF, MAX_POSITION, NORM_EPS, NUM_HEADS, NUM_LAYERS, TYPE_VOCAB_SIZE, VOCAB_SIZE, build_layer_operators
from src.hopfield.equivalence import build_dense_attention_generator
from src.hopfield.lanczos import lanczos_basis
from src.utils.profiling import PhaseTimer

TIMER = PhaseTimer()  # 2026-10-05 : mesure par phase (tokenisation, precompute, forward, backward, pas d'optimiseur) -- cf. TIMER.report() en fin de main()

# Correctif (2026-09-30) : `build_layer_operators` construit `w_att` en
# bloc-diagonal pur (aucun terme croisé (t,s), t≠s) — cause racine de
# l'extinction à 93% du mode dominant (cf. docs/DevPlan.md). Remplacé
# par `build_dense_attention_generator` (couplage inter-tokens réel,
# vérifié : fraction de tokens éteints 93,27%->0,90% sur données
# réelles). `w_ffn` de `build_layer_operators` conservé tel quel (son
# caractère bloc-diagonal reste une propriété structurelle du FFN
# position-wise, pas un bug).
ATTN_BETA = 1.0 / (D_MODEL // NUM_HEADS) ** 0.5
from train_mlm_wikitext import N_BOOTSTRAP_SENTENCES, N_TRAIN_LINES, N_VAL_LINES, load_wikitext_lines, mask_tokens
from src.hermitian.cross_attention import HermitianCrossAttention
from src.hermitian.embeddings import HermitianEmbeddings
from src.hermitian.layer import HermitianBertModel
from src.hermitian.norm import HermitianLayerNorm

HERMITIAN_MLM_CHECKPOINT = "docs/results/trained_mlm_bichannel_v20b_independent_theta90_2026-10-03.pt"  # v20b (2026-10-03) : theta_max=90deg, direction de phase independante (cf. docs/DevPlan.md) -- remplace le squelette theta_max=pi/10 multiplicatif du 2026-09-27
T_MAX = 20
N_TRAIN, N_VAL = 4000, 150  # v14 (2026-10-01) : test discriminant "plus de données" vs "maturation lente" — x5 par rapport à v9-v13, k/epochs/patience inchangés, cf. docs/DevPlan.md
PRECOMPUTE_WORKERS = 1  # v17d (2026-10-01) : multiprocessing abandonné (débit mesuré bout en bout plus lent que le séquentiel à 8 threads, cf. build_cached_examples) — conservé pour compatibilité de signature uniquement
K_CACHE = 16  # v14 : mur mémoire identifié (eigvecs (T·d)x(T·d) complet x4150 exemples -> OOM) — n'affecte que le cache d'ENTRAÎNEMENT (déterministe, k_modes<=K_CACHE suffit), jamais la validation (run_adaptive_collapse a besoin de la base complète)
LEXICAL_PHASE_SEED = 20261008  # 2026-10-08 (hypothèse Bertrand/Gémini, "phase lexicale") -- graine fixe, reproductible entre rebuilds du cache
STRUCTURED_PHASE_TABLE_PATH = "docs/results/lexical_phase_table_structured.pt"  # 2026-10-09 ("Petite Enfance"), cf. scripts/train_lexical_phase_table.py
_LEXICAL_PHASE_TABLE = None  # construite paresseusement par get_lexical_phase_table(), cf. ci-dessous


def get_lexical_phase_table(vocab_size, d_model, structured=False):
    """θ(mot)∈[0,2π)^d_model, UNE phase indépendante par (mot, canal).

    `structured=False` (défaut) : table ALÉATOIRE fixe (graine
      `LEXICAL_PHASE_SEED`), reconstruite identiquement à chaque import.
      Choisie aléatoire plutôt que dérivée de la géométrie des embeddings
      (ex. graph_laplacian_phase_word_init) précisément pour garantir la
      décorrélation avec la direction globale dominante de BERT (cf.
      docs/DevPlan.md, diagnostic d'anisotropie 2026-10-08 -- les
      embeddings brutes montrent déjà 0,95-0,97 de similarité inter-
      phrases sur leur direction dominante) : une table indépendante du
      contenu des embeddings ne peut, par construction, porter aucune
      corrélation résiduelle avec cette direction. A démontré un gain
      réel (val acc statique 0,0533->0,1000, cf. docs/DevPlan.md).

    `structured=True` (2026-10-09, "Petite Enfance", contribution Gémini
      `Tokenisation_stellaire`) : charge la table APPRISE par
      `scripts/train_lexical_phase_table.py` (cohérence locale sur les
      cooccurrences WikiText + dispersion anti-effondrement sur le
      sous-ensemble actif du vocabulaire, cf. ce script pour le détail
      complet des corrections de calibration). Remplace le bruit par une
      géométrie structurée -- hypothèse à valider empiriquement contre la
      référence aléatoire, pas acquise d'avance.

    PORTÉE: appliquée par rotation élément par élément
      (`q_rot[t,d]=q[t,d]·e^{iθ(mot_t,d)}`, idem pour `k`) AVANT le calcul
      de `H_scores` dans `_precompute_one_example` -- ne modifie ni les
      poids `q_proj`/`k_proj` ni les embeddings eux-mêmes, strictement
      une rotation de phase en aval, sur les Q/K déjà gelés.
    """
    global _LEXICAL_PHASE_TABLE
    if structured:
        return torch.load(STRUCTURED_PHASE_TABLE_PATH)
    if _LEXICAL_PHASE_TABLE is None:
        gen = torch.Generator().manual_seed(LEXICAL_PHASE_SEED)
        _LEXICAL_PHASE_TABLE = torch.rand(vocab_size, d_model, generator=gen) * 2 * math.pi
    return _LEXICAL_PHASE_TABLE
M_LANCZOS = 80  # 2026-10-05 : dimension du sous-espace de Krylov/Lanczos remplaçant eigh(w_total) -- valeur validée par le spike (fidélité ~3e-5 sur T=64, gain de coût ~11-12x), cf. scripts/spike_krylov_collapse_propagation.py. Remplace l'ancienne base propre complète -- K_CACHE truncature ensuite ce sous-espace (déjà réduit) au lieu de la base complète (T·d).
N_EPOCHS = 50
LR = 1e-3
WEIGHT_DECAY = 0.01
DROPOUT = 0.1
EARLY_STOP_PATIENCE = 8  # epochs sans amélioration de val acc (déterministe) avant arrêt
K0 = 1.0
GAMMA_EXPLOIT = 4.0  # "K_ana optimal" — fenêtre de délibération, régime d'exploitation réel (validation uniquement)
K_MODES = 8  # Piste 1 (2026-09-30) : nb de modes propres superposés pour la cible déterministe, casse la factorisation u⊗v — valeur de départ non calibrée
TEMPERATURE = 2.5  # v15 (2026-10-01) : pondération de Boltzmann P(k)∝exp(logit_k/τ) — relâche l'exigence de Dirac (P_target→1) de la cross-entropie standard sans changer sa structure (dénominateur toujours sur tout le vocabulaire, pas de risque d'effondrement dimensionnel, cf. option 3 écartée pour cette passe)
TEMPERATURE_SWEEP = [(1.5, "v18_tau1.5"), (2.0, "v18_tau2"), (3.0, "v18_tau3"), (3.5, "v18_tau3.5")]  # v18 (2026-10-01) : v16 (τ=5/20/50) confirme la falaise thermique (rang Born à τ=50 ≈ hasard) et place le sommet autour de v15 (τ=2.5) — balayage resserré pour isoler le sommet exact
N_NEG = 32  # v19 (2026-10-02) : taille de l'échantillon de négatifs pour resonance_harmonic_loss, cf. correction répulsive de Gémini pour l'option 3
LAMBDA_DISPERSION = 0.5  # v19 : poids du terme de répulsion — valeur de départ non calibrée, à ajuster selon le résultat
VICREG_BATCH_SIZE = 32  # v22 (2026-10-03) : plancher pratique pour d=128 — en dessous, l'estimation de covariance est trop bruyante pour contraindre utilement
LAMBDA_VAR = 0.3  # v22c (2026-10-03) : abaissé de 1.0 — v22b (rang Born médian=5563, cf. docs/DevPlan.md) montre que l'anti-effondrement fonctionne (74,45% variance 1ere composante, 8 modes pour 90%) mais sur-disperse (val acc Born=0.0000) ; resserre la focalisation tout en gardant la barrière anti-effondrement (proposition Gémini)
LAMBDA_COV = 0.1  # v22b (2026-10-03) : abaissé de 1.0 — B=32<<d=128 rend l'estimation de covariance bruitée (rang déficient), correction proposée par Gémini, indépendante du débat sur gamma
VICREG_GAMMA = 0.54  # v22b : recalibré empiriquement (0.9*sigma_init) -- mesure directe sur cross_attn NON ENTRAINE (64 exemples différents, WikiText-2) : sigma_j moyen=0.6039, PAS 0.088 (Gémini) ni 1.0 (estimation initiale de Claude, les deux infirmés par la mesure). Cf. scripts/audits/ si ce script de calibration est archivé.

# Γ=(γ_1..γ_128) -- plasticité homéostatique locale par canal (2026-10-04/06).
# Branchée ICI pour la première fois dans la vraie boucle d'entraînement
# (jusqu'ici isolée dans scripts/spike_gamma_d_plasticity.py, jamais
# connectée -- erreur signalée par Gémini, corrigée). H_eff=W-i(I_T⊗Γ)
# via scission de Trotter (partie unitaire exacte + amortissement par
# canal + renormalisation), mêmes constantes que le spike validé.
LAMBDA_CIBLE_GAMMA_D = 1.0 / D_MODEL  # cible neutre : distribution uniforme sur les 128 canaux
GAMMA_D_MAX = 5.0
ETA_GAMMA_D_0, ETA_GAMMA_D_MIN, ETA_GAMMA_D_TAU = 0.2, 0.01, 5000.0
# 2026-10-07 (correctif Gémini, saturation diagnostiquée le 2026-10-06) :
# une fuite passive FIXE (-eps*gamma_d) ne peut satisfaire à la fois la
# phase initiale (eta~eta_0=0.2, risque de saturation précoce si la
# fuite est trop faible) et la phase tardive (eta~eta_min, la fuite
# écrase tout signal si elle reste à la même échelle) -- confirmé par
# grille de calibration (smoke-test 72000 pas simulés, cf. DevPlan.md) :
# toute fuite fixe sature au plafond tôt OU décroît vers 0 en fin de run.
# Fuite rendue PROPORTIONNELLE à eta_n (coefficient sans dimension
# KAPPA_LEAK_GAMMA_D) -- le rapport poussée/fuite reste alors constant
# quelle que soit l'échelle de eta_n, l'équilibre théorique pour un canal
# passif (p_d~0) devient simplement cible/kappa, indépendant du temps.
# KAPPA_LEAK_GAMMA_D=0.0039 -> équilibre passif ~=2.0, loin du plafond
# 5.0, confirmé stable sur 72000 pas simulés (aucune saturation, aucune
# décroissance vers 0, canaux "gagnants" simulés restent proches de 0 --
# différenciation préservée).
KAPPA_LEAK_GAMMA_D = 0.0039


class GammaDState:
    """État persistant de Γ (vecteur d'amortissement par canal) à travers
    toute une boucle d'entraînement -- mise à jour homéostatique locale
    (pas de rétropropagation), cf. docs/DevPlan.md section plasticité
    locale. `n_exposures` compte les événements de collapse (PAS les
    timeouts -- cf. discussion du 2026-10-04 : timeout traité comme
    p_d=0 uniforme, poussant Γ à la hausse partout également)."""

    def __init__(self):
        self.vec = torch.zeros(D_MODEL)
        self.n_exposures = 0

    def update(self, p_d):
        eta_n = ETA_GAMMA_D_MIN + (ETA_GAMMA_D_0 - ETA_GAMMA_D_MIN) * math.exp(-self.n_exposures / ETA_GAMMA_D_TAU)
        self.vec = (self.vec + eta_n * (LAMBDA_CIBLE_GAMMA_D - p_d - KAPPA_LEAK_GAMMA_D * self.vec)).clamp(0.0, GAMMA_D_MAX)
        self.n_exposures += 1
SWEEP_N_TRAIN = 1000  # v18 : Bertrand demande ce balayage sur un sous-ensemble (1000/4000) du cache déjà construit — itération plus rapide pour une recherche d'hyperparamètre, pas le run de référence final
DT_TOTAL = 20.0
ALPHA, DELTA, DT_MAX = 0.05, 1e-6, 2.0
MASK_SEED = 4747
DYNAMICS_SEED = 5252
NEG_SAMPLE_SEED = 6363  # v19 (2026-10-02) : échantillonnage des négatifs pour resonance_harmonic_loss
CROSS_ATTN_SEED = 0
DREAM_SEED = 7474  # v23 (2026-10-03) : bruit complexe pur pour les cycles de sommeil, générateur dédié (disjoint de DYNAMICS_SEED/NEG_SAMPLE_SEED)
SLEEP_EVERY_N_BATCHES = 1  # v23 : un cycle de sommeil après chaque batch réel — interleaving le plus serré, choisi pour la première passe exploratoire ("voir ce qui induit la resynchronisation" avant de relâcher la fréquence)
N_DREAMS = VICREG_BATCH_SIZE  # v23 : même taille de lot que le batch réel, pour une estimation VICReg comparable
DREAM_POWER = 0.1  # v23 (2026-10-03, précision de Bertrand) : puissance TRÈS FAIBLE — superposed_mode_projection renormalise z_final à norme unité quelle que soit la puissance d'entrée, donc l'atténuation doit être appliquée APRÈS projection, pas avant ; valeur de départ non calibrée (facteur d'amplitude, pas de puissance au sens strict — énergie atténuée par DREAM_POWER²=0.01)
DREAM_K_MODES = 1  # v25 (2026-10-04, consensus Bertrand/Gémini) : porteur de synchronisation = UNIQUE mode de plus fort recouvrement de Born avec le bruit (pas k_modes=8 comme v23) — cohérent avec le seul critère de sélection de mode utilisé ailleurs dans ce pipeline (Born, jamais la fréquence/valeur propre, cf. correction du 2026-10-04 : "mode fondamental"=plus petite valeur propre n'est un critère utilisé nulle part ailleurs dans ce code). k_modes=8 (v23) répartissait le bruit sur 8 fréquences simultanées, pas physiologiquement fondé (bruit blanc ~infinité de fréquences) selon la remarque de Bertrand.
# Offsets disjoints des corpus déjà utilisés en Phase 2 (bootstrap:
# 0-150, train MLM: 150-1150, val MLM: 1150-1350).
SEARCH_OFFSET = 1350


def r_cross_token(z, num_tokens, d_model):
    def order_parameter(v):
        return v.sum().abs().item() / v.abs().sum().item()
    z_tokens = z.reshape(num_tokens, d_model)
    return torch.tensor([order_parameter(z_tokens[:, k]) for k in range(d_model)]).mean().item()


def dominant_mode_projection(eigvecs, z0):
    """Correctif (2026-09-28, v3, prescription Gémini) : pour l'entraînement,
    pas de tirage de Born du tout — régime `K_ana/Y≫1` (Zenon quantique,
    la mesure domine écrasamment le vol unitaire) au sens de sa LIMITE :
    projection déterministe de `z0` sur le vecteur propre de `W_total`
    de plus fort recouvrement (le mode fondamental dicté par l'entrée),
    sans aucun hasard. Élimine la cible mouvante à la source, plutôt que
    de la réduire en resélectionnant `γ` (erreur de v2 : `γ` contrôle la
    sélectivité du déclencheur, pas l'intensité de `K_ana` — et de toute
    façon la sortie du tirage de Born restait stochastique même à `γ`
    bas).

    PORTÉE: choix du régime de collapse (déterministe vs stochastique),
      indépendant de la construction de `eigvecs` en amont.
    INVALIDE_SI: `eigvecs` provient d'un `W_total` bloc-diagonal (cf.
      build_layer_operators, run_order_effect_validation.py) — corrigé
      ici après coup (2026-09-30) : cette fonction a été écrite le
      2026-09-28 en réutilisant ce générateur SANS relire cet
      avertissement, pourtant déjà documenté depuis le 2026-09-26 dans
      le même fichier source (cf. shared_ffn_attractor_projector). Le
      "mode fondamental" retourné ici est en réalité confiné à un seul
      token, jamais un mode global — cause racine de l'extinction à 93%
      constatée dans ce fil (docs/DevPlan.md, 2026-09-30).
    """
    overlaps = (eigvecs.conj().T @ z0).abs() ** 2
    dominant = overlaps.argmax().item()
    return eigvecs[:, dominant]


def superposed_mode_projection(eigvecs, z0, k):
    """Piste 1 (2026-09-30, prescription Gémini après diagnostic de la
    dégénérescence sémantique v12) : `dominant_mode_projection` projette
    sur UN SEUL vecteur propre. Or avec `w_total = H_scores⊗I_d +
    I_T⊗block_ffn` (somme de Kronecker exacte, cf. `docs/DevPlan.md`,
    2026-09-30), tout vecteur propre s'écrit `u⊗v` — donc `mem[t]=u[t]·v`
    porte le MÊME vecteur sémantique `v` sur toutes les positions, à un
    scalaire complexe près. C'est la cause du plafond ~4-5% de v9-v12,
    pas la taille du jeu d'entraînement.

    Remplace la projection dure par une combinaison pondérée des `k`
    modes de plus fort recouvrement de Born (déterministe — pas de tirage,
    la cible reste stable d'un epoch à l'autre, contrainte actée le
    2026-09-28 v3). Une somme `Σᵢ cᵢ·uᵢ⊗vᵢ` sur k≥2 modes n'est
    généralement plus factorisable en un seul produit — chaque position
    reçoit une combinaison différente des `vᵢ`, pondérée par `uᵢ[t]`.

    PORTÉE: cible d'entraînement déterministe pour l'interface
      encodeur/décodeur, remplace `dominant_mode_projection` (k=1 est le
      cas particulier qui s'y réduit).
    INVALIDE_SI: `k` trop grand relâche la sélectivité du collapse vers
      une simple identité (k=dim(eigvecs) redonne `z0` inchangé — aucun
      effondrement) ; pas encore calibré empiriquement, valeur de départ
      arbitraire à ajuster selon le résultat.
    """
    overlaps = eigvecs.conj().T @ z0  # (dim,) coefficients complexes <eigvec_i|z0>
    weights = overlaps.abs() ** 2
    top_k = torch.topk(weights, k=min(k, weights.shape[0])).indices
    z_final = (eigvecs[:, top_k] * overlaps[top_k].unsqueeze(0)).sum(dim=1)
    return z_final / z_final.norm()


def deterministic_relax_projection(eigvals, eigvecs, z0, t_relax):
    """Option A (2026-10-08, proposée par Gémini, recadrée par Bertrand) :
    évolution hamiltonienne UNITAIRE pure sur une fenêtre fixe `t_relax`
    (pas de tirage de Born, pas de pas adaptatif) -- combine une vraie
    interférence temporelle (contrairement à `superposed_mode_projection`,
    figée à t=0) avec une cible DÉTERMINISTE (contrairement à
    `run_collapse_dynamics`, où `t_jump` stochastique reparamètre `mem`
    différemment à chaque epoch, cf. docs/DevPlan.md -- "cible oscillante").
    Isole UNE SEULE variable face à la référence statique : le temps
    d'évolution, rien d'autre (même générateur `w_total`, mélangeur
    d'auto-attention inclus -- Bertrand, 2026-10-08 : l'amélioration
    cible le couple attention/FFN, pas une architecture FFN seule).

    PORTÉE: même famille que `superposed_mode_projection` (application
      déterministe unique, pas une trajectoire stochastique accumulée) --
      valide sur un cache tronqué `full_eigvecs=False` pour `train_cached`,
      exactement comme `superposed_mode_projection` (l'INVALIDE_SI de
      `build_cached_examples` ne vise que la dynamique STOCHASTIQUE
      trajectoire-dépendante, pas une rotation de phase ponctuelle).
    """
    c = eigvecs.conj().T @ z0
    c = c * torch.exp(-1j * eigvals * t_relax)
    z_final = eigvecs @ c
    return z_final / z_final.norm()


def build_dream_z0(dim, generator):
    """Étape 2 (2026-10-03, programme Gémini "croisée des chemins",
    relaxation périodique/"sommeil") — état initial SANS entrée réelle :
    bruit complexe gaussien pur, normalisé, indépendant de tout token/
    position (choix de Bertrand entre trois options proposées : bruit pur
    plutôt qu'une superposition de modes propres réels ou un mélange de
    z0 réels — entropie maximale, aucune information résiduelle sur un
    contexte spécifique).

    PORTÉE: `dim` doit correspondre à la dimension de `eigvecs` (T·D_MODEL)
      d'un W_total réel tiré du cache — ce bruit est ensuite projeté sur
      CETTE base propre (via `superposed_mode_projection`) pour que le
      "vol libre" ait lieu sous un paysage W_total réel, seule l'excitation
      initiale est non informative.
    """
    noise = torch.complex(torch.randn(dim, generator=generator), torch.randn(dim, generator=generator))
    return noise / noise.norm()


def train_sleep_cycle(cached, cross_attn, interface_norm, optimizer, dream_generator,
                       n_dreams=N_DREAMS, lambda_var=LAMBDA_VAR, lambda_cov=LAMBDA_COV,
                       gamma=VICREG_GAMMA, k_modes=DREAM_K_MODES, dream_power=DREAM_POWER):
    """Cycle de sommeil (2026-10-03, porteur corrigé le 2026-10-04) —
    "vol libre sous W_total sans entrée x_in, dissipation des attracteurs
    parasites" (programme Gémini, étape 2). Réutilise intégralement la
    machinerie existante (eigvecs/eigvals déjà en cache,
    `superposed_mode_projection`, `cross_attn`/`interface_norm` en cours
    d'apprentissage, `vicreg_terms`) — seule nouveauté : le z0 (bruit pur,
    `build_dream_z0`) et l'absence totale de `L_Born` (pas de cible, pas
    de phrase réelle, pas de label).

    Porteur de synchronisation (2026-10-04, consensus Bertrand/Gémini,
    corrige v23) : `k_modes=DREAM_K_MODES=1` (pas `K_MODES=8` comme v23)
    — projette le bruit sur son UNIQUE mode de plus fort recouvrement de
    Born, pas une superposition de 8 modes (qui répartissait le bruit sur
    8 fréquences simultanées à la fois, pas physiologiquement fondé selon
    Bertrand — un bruit blanc est déjà une infinité de fréquences, le
    répartir encore sur 8 modes n'ajoute rien). Le critère de sélection
    reste le recouvrement de Born (même mécanisme que partout ailleurs
    dans ce pipeline) -- PAS la valeur propre/fréquence ("mode fondamental"
    au sens d'état de plus basse énergie), critère écarté car jamais
    utilisé pour la sélection de mode nulle part ailleurs dans ce code
    (l'eigenvalue n'intervient que dans l'évolution temporelle, jamais
    dans le choix du mode).

    PORTÉE: appelé entre deux batches réels de `train_epoch_harmonic_vicreg`
      (fréquence `SLEEP_EVERY_N_BATCHES`) — modifie `cross_attn`/
      `interface_norm` par gradient (optimizer.step()), pas un diagnostic
      passif.
    INVALIDE_SI: la renormalisation par token du pipeline réel
      (`mem/raw_token_norm`) était réappliquée ici — `superposed_mode_projection`
      renormalise déjà `z_final` à norme unité quelle que soit la puissance
      de `z0`, donc toute atténuation appliquée AVANT projection serait
      silencieusement effacée ; `dream_power` est appliqué ICI, APRÈS
      projection, et la renormalisation par token est délibérément omise
      (elle ramènerait `mem` à l'échelle unité et annulerait l'atténuation,
      cf. précision de Bertrand du 2026-10-03 : "la puissance doit être
      très faible").
    """
    z_out_list = []
    for _ in range(n_dreams):
        ex = cached[torch.randint(0, len(cached), (1,), generator=dream_generator).item()]
        z0_dream = build_dream_z0(ex["eigvecs"].shape[0], dream_generator)
        z_final = superposed_mode_projection(ex["eigvecs"], z0_dream, k_modes)
        # Atténuation explicite, APRÈS projection (cf. INVALIDE_SI
        # ci-dessus) — pas de renormalisation par token ensuite.
        mem = (dream_power * z_final).detach().reshape(ex["T"], D_MODEL)
        mem_real, mem_imag = mem.real.unsqueeze(0), mem.imag.unsqueeze(0)
        # Pas de query réelle non plus (pas de position masquée) — même
        # bruit de rêve utilisé comme query, pris sur la première tranche
        # de dimension D_MODEL, atténué de la même façon (cohérent :
        # aucune information de position spécifique, excitation faible).
        query_dream = (dream_power * z0_dream[:D_MODEL]).reshape(1, 1, D_MODEL)
        query_real, query_imag = query_dream.real, query_dream.imag

        out_real, out_imag = cross_attn(query_real, query_imag, mem_real, mem_imag)
        norm_real, norm_imag = interface_norm(out_real[:, 0, :], out_imag[:, 0, :])
        z_out_list.append(torch.complex(norm_real[0], norm_imag[0]))

    Z = torch.stack(z_out_list)
    l_var, l_cov = vicreg_terms(Z, gamma=gamma)
    loss_sleep = lambda_var * l_var + lambda_cov * l_cov

    optimizer.zero_grad()
    loss_sleep.backward()
    optimizer.step()

    return l_var.item(), l_cov.item()


def run_adaptive_collapse(eigvals, eigvecs, z0, T, generator, gamma):
    def apply_phase(z, dt):
        c = eigvecs.conj().T @ z
        c = c * torch.exp(-1j * eigvals * dt)
        return eigvecs @ c

    z = z0.clone()
    t_elapsed = 0.0
    while t_elapsed < DT_TOTAL:
        r = r_cross_token(z, T, D_MODEL)
        rate = K0 * (r**gamma)
        dt_adapt = min(DT_MAX, ALPHA / (rate + DELTA))
        z = apply_phase(z, dt_adapt)
        t_elapsed += dt_adapt
        r_after = r_cross_token(z, T, D_MODEL)
        rate_after = K0 * (r_after**gamma)
        p_jump = 1.0 - math.exp(-rate_after * dt_adapt) if rate_after > 0 else 0.0
        if p_jump > 0 and torch.rand((), generator=generator).item() < p_jump:
            proj_env = eigvecs.conj().T @ z
            probs = (proj_env.abs() ** 2)
            probs = probs / probs.sum()
            outcome = torch.multinomial(probs, 1, generator=generator).item()
            return eigvecs[:, outcome]
    return None


def run_collapse_dynamics(eigvals, eigvecs, z0, T, generator, gamma, return_pre_jump, gamma_vec=None):
    """Évolution hamiltonienne stochastique jusqu'au premier collapse
    (2026-10-06) — réutilise exactement la dynamique de `run_adaptive_collapse`
    (même critère de déclenchement R_cross/K0/gamma, même tirage de Born),
    mais retourne soit l'état SUPERPOSÉ juste avant le tirage (`z⁻`,
    `return_pre_jump=True`), soit le mode propre unique après projection
    de Born (`z⁺`, `return_pre_jump=False`, identique au retour de
    `run_adaptive_collapse`) -- décision prise avec Bertrand/Gémini le
    2026-10-05/06 : comparer empiriquement les deux plutôt que trancher
    par argument seul (z⁻ = information riche mais "triche" par rapport à
    un effondrement physique réel ; z⁺ = fidèle à la mesure de Born mais
    le critère de déclenchement n'est que modérément corrélé à la
    concentration modale, corr(R_cross,lambda_max)=0.59 -- risque que z⁺
    soit tout aussi dégénéré, pour une raison différente).

    `gamma_vec` (2026-10-06, branchement Γ demandé par Gémini) : si fourni
    (D_MODEL,), applique H_eff=W-i(I_T⊗Γ) via scission de Trotter (phase
    unitaire exacte, puis amortissement par canal exp(-Γ·dt), puis
    renormalisation) -- équivalent mathématiquement à l'évaluation à
    temps absolu du spike (normalisation = rescaling uniforme, préserve
    les proportions relatives entre canaux), mais reste dans la structure
    de boucle incrémentale déjà existante, sans restructuration.

    PORTÉE: retourne (collapsed: bool, z_etat: tensor ou None, p_d: tensor
      ou None) -- `p_d` (trace partielle sur les positions de token du
      mode gagnant, Σ_t|v_tiré(t,d)|², distribution sur les 128 canaux)
      calculé systématiquement au moment du saut, QUELLE QUE SOIT la
      valeur de `return_pre_jump` -- nécessaire à la mise à jour
      homéostatique de Γ même quand on retourne z⁻. None/None si timeout.
    """
    def apply_phase(z, dt):
        c = eigvecs.conj().T @ z
        c = c * torch.exp(-1j * eigvals * dt)
        z_unitary = eigvecs @ c
        if gamma_vec is not None:
            decay = torch.exp(-gamma_vec * dt).repeat(T)
            z_damped = z_unitary * decay
            return z_damped / z_damped.norm().clamp(min=1e-12)
        return z_unitary

    z = z0.clone()
    t_elapsed = 0.0
    while t_elapsed < DT_TOTAL:
        r = r_cross_token(z, T, D_MODEL)
        rate = K0 * (r**gamma)
        dt_adapt = min(DT_MAX, ALPHA / (rate + DELTA))
        z = apply_phase(z, dt_adapt)
        t_elapsed += dt_adapt
        r_after = r_cross_token(z, T, D_MODEL)
        rate_after = K0 * (r_after**gamma)
        p_jump = 1.0 - math.exp(-rate_after * dt_adapt) if rate_after > 0 else 0.0
        if p_jump > 0 and torch.rand((), generator=generator).item() < p_jump:
            proj_env = eigvecs.conj().T @ z
            probs = (proj_env.abs() ** 2)
            probs = probs / probs.sum()
            outcome = torch.multinomial(probs, 1, generator=generator).item()
            v_tire = eigvecs[:, outcome]
            p_d = (v_tire.reshape(T, D_MODEL).abs() ** 2).sum(dim=0)
            p_d = p_d / p_d.sum().clamp(min=1e-12)
            if return_pre_jump:
                return True, z, p_d
            return True, v_tire, p_d
    return False, None, None


_WORKER_EMBEDDINGS = None
_WORKER_LAYER0 = None


def _init_precompute_worker(embeddings, layer0):
    # v17d (2026-10-01) : multiprocessing abandonné (cf. docstring de
    # build_cached_examples) — ne fait plus qu'enregistrer embeddings/layer0
    # pour l'appel séquentiel direct de _precompute_one_example.
    global _WORKER_EMBEDDINGS, _WORKER_LAYER0
    _WORKER_EMBEDDINGS, _WORKER_LAYER0 = embeddings, layer0


def _precompute_one_example(args):
    """
    PORTÉE: calcul lourd (forward gelé + construction Lanczos) d'UN
      exemple, destiné à `ProcessPoolExecutor` — reçoit `embeddings`/
      `layer0` via les globales de processus fixées par
      `_init_precompute_worker` (fork, copie mémoire du parent), jamais
      par pickling (le modèle n'est jamais sérialisé).

    `eigh(w_total)` (coût cubique O((T·d)³), mur de scalabilité
    documenté) remplacé le 2026-10-05 par une construction de Krylov/
    Lanczos (`lanczos_basis`, `scripts/spike_krylov_collapse_propagation.py`,
    spike validé : fidélité ~3e-5 à m=80, gain de coût ~11-12x mesuré sur
    T=64) -- `eigvals`/`eigvecs` retournés ici sont désormais approximés
    sur un sous-espace de dimension m=M_LANCZOS (pas la base complète),
    reconstruits dans l'espace plein (T·d) via `Q @ eigvecs_du_sous_espace`.
    Le sous-espace est construit UNE SEULE FOIS depuis `z0` (cf. mise en
    garde du spike : jamais reconstruit à chaque pas de la dynamique en
    aval, cette fonction ne construit le sous-espace qu'une fois, ici).

    INVALIDE_SI: appelé hors d'un processus initialisé par
      `_init_precompute_worker` — `_WORKER_EMBEDDINGS`/`_WORKER_LAYER0`
      resteraient `None`. Ou si `M_LANCZOS` s'avère insuffisant pour un
      `T` très différent de ceux testés dans le spike (T=12 et T=64
      validés, pas au-delà) -- la fidélité devrait être revérifiée si
      `T` s'éloigne beaucoup de cette plage.
    """
    input_ids, mask_pos, label_id, T, full_eigvecs, include_attn_mixer, use_lexical_phase, lexical_phase_structured = args
    embeddings, layer0 = _WORKER_EMBEDDINGS, _WORKER_LAYER0
    with torch.no_grad():
        x_real, x_imag = embeddings(input_ids)
        q_r, q_i = layer0.attention.q_proj(x_real, x_imag)
        k_r, k_i = layer0.attention.k_proj(x_real, x_imag)
    _, w_ffn = build_layer_operators(layer0, x_real, x_imag)
    if include_attn_mixer:
        q_real_for_mixer, q_imag_for_mixer = q_r[0], q_i[0]
        k_real_for_mixer, k_imag_for_mixer = k_r[0], k_i[0]
        if use_lexical_phase:
            # 2026-10-08 : rotation par phase lexicale -- casse le
            # masquage du mélangeur (cf. docs/DevPlan.md, Construction A',
            # var_frac 0,63-0,83 -> 0,25-0,43, similarité inter-phrases
            # 0,90-0,93 -> 0,19-0,32 sur le spike synthétique).
            theta = get_lexical_phase_table(VOCAB_SIZE, D_MODEL, structured=lexical_phase_structured)[input_ids[0]]  # (T, D_MODEL)
            cos_t, sin_t = torch.cos(theta), torch.sin(theta)
            q_real_for_mixer, q_imag_for_mixer = (
                q_real_for_mixer * cos_t - q_imag_for_mixer * sin_t,
                q_real_for_mixer * sin_t + q_imag_for_mixer * cos_t,
            )
            k_real_for_mixer, k_imag_for_mixer = (
                k_real_for_mixer * cos_t - k_imag_for_mixer * sin_t,
                k_real_for_mixer * sin_t + k_imag_for_mixer * cos_t,
            )
        w_att_dense = build_dense_attention_generator(q_real_for_mixer, q_imag_for_mixer, k_real_for_mixer, k_imag_for_mixer, beta=ATTN_BETA)
        w_total = w_att_dense + w_ffn
    else:
        # 2026-10-08 (hypothèse Bertrand) : retire le mélangeur
        # d'auto-attention (H_scores, quasi rang-1 non expliqué,
        # cf. docs/DevPlan.md 2026-10-04) du générateur spectral --
        # teste si cross_attn/interface_norm compensent mieux une
        # dynamique construite sur le FFN seul (position-wise, jamais
        # identifié comme pathologique) que sur l'ensemble complet.
        w_total = w_ffn
    z0 = torch.complex(x_real[0], x_imag[0]).reshape(-1).to(torch.complex64)
    z0 = z0 / z0.norm()

    m = min(M_LANCZOS, w_total.shape[0])
    Q, T_reduced = lanczos_basis(w_total, z0, m)
    eigvals_small, eigvecs_small = torch.linalg.eigh(T_reduced)
    eigvals = eigvals_small
    eigvecs = Q @ eigvecs_small  # (T*D_MODEL, m_eff) -- reconstruit dans l'espace plein

    if not full_eigvecs:
        overlaps = eigvecs.conj().T @ z0
        top_idx = torch.topk(overlaps.abs() ** 2, k=min(K_CACHE, eigvals.shape[0])).indices
        eigvals, eigvecs = eigvals[top_idx], eigvecs[:, top_idx]

    with torch.no_grad():
        pos_id = torch.tensor([mask_pos])
        pos_real = embeddings.position_embeddings_real(pos_id)[0]
        pos_imag = embeddings.position_embeddings_imag(pos_id)[0]
    pos_query = torch.complex(pos_real, pos_imag)
    pos_query = pos_query / pos_query.norm().clamp(min=1e-8)

    return {"eigvals": eigvals, "eigvecs": eigvecs, "z0": z0, "T": T,
            "mask_pos": mask_pos, "label_id": label_id, "pos_query": pos_query}


def build_cached_examples(embeddings, layer0, tokenizer, n_needed, offset, mask_generator, full_eigvecs=True,
                           include_attn_mixer=True, use_lexical_phase=False, lexical_phase_structured=False,
                           dataset_config="wikitext-2-raw-v1", n_workers=PRECOMPUTE_WORKERS):
    """
    PORTÉE: `full_eigvecs=False` tronque la base propre cachée aux `K_CACHE`
      vecteurs de plus fort recouvrement de Born avec `z0` AVANT stockage —
      réduit la mémoire de O((T·d)²) à O(K_CACHE·T·d) par exemple (mur OOM
      rencontré le 2026-10-01 à N_TRAIN=4000, cf. docs/DevPlan.md). Valide
      uniquement pour un exemple destiné à `superposed_mode_projection`/
      `dominant_mode_projection` (k_modes<=K_CACHE), jamais à
      `run_adaptive_collapse`.
    INVALIDE_SI: utilisé pour construire des exemples de VALIDATION — la
      dynamique stochastique (`run_adaptive_collapse`) applique une phase
      unitaire via la base propre complète (`eigvecs @ (c·exp(-iλdt))`),
      une base tronquée casserait silencieusement cette dynamique (pas
      d'erreur levée, résultat simplement faux).

    `include_attn_mixer=False` (2026-10-08, hypothèse Bertrand) : retire
      `w_att_dense` (le mélangeur d'auto-attention, H_scores quasi
      rang-1 non expliqué, cf. docs/DevPlan.md 2026-10-04) du générateur
      spectral -- `w_total=w_ffn` seul. Change la NATURE des exemples mis
      en cache (spectre différent) -- utiliser un `CACHE_PATH` distinct,
      jamais mélanger avec un cache `include_attn_mixer=True`.

    v17 (2026-10-01) — ESSAI PUIS ABANDON DE LA PARALLÉLISATION PAR PROCESSUS,
      consigné ici pour ne pas refaire le même essai : suite à l'observation
      CPU de Bertrand (boucle séquentielle à ~45-60% d'utilisation), testé
      `ProcessPoolExecutor` à plusieurs configs (16 proc. x1 thread, 4 proc.
      x4 threads, fork puis spawn après deadlock fork+OpenMP). Micro-benchmark
      isolé : un seul `eigh` (T·d≈1792) gagne ~10x de 1 à 8 threads
      (12,3s→1,27s, divide-and-conquer très parallèle en interne) — mais
      16 threads EFFONDRE la perf (30,15s/eigh, pire qu'1 thread). Débit réel
      mesuré bout en bout : séquentiel 8 threads = 0,795s/exemple ;
      multiprocess spawn 4x4 = 1,18s/exemple (PLUS LENT, overhead de
      réimport/pickling par worker). Conclusion : 8 threads intra-op
      (défaut PyTorch) était déjà quasi optimal — la boucle reste
      SÉQUENTIELLE, `torch.set_num_threads(8)` fixé explicitement.
    """
    torch.set_num_threads(8)
    print(f"Collecte de {n_needed} exemples (T<={T_MAX}, offset={offset})...")
    pending = []
    scanned = 0
    batch_size = max(n_needed * 8, 200)
    while len(pending) < n_needed:
        lines = load_wikitext_lines(batch_size, offset=offset + scanned, dataset_config=dataset_config)
        if not lines:
            print(f"  (fin du corpus atteinte à l'offset {offset + scanned}, "
                  f"{len(pending)}/{n_needed} exemples récupérés)")
            break
        scanned += len(lines)
        for line in lines:
            with TIMER.phase("tokenisation"):
                enc = tokenizer(line, return_tensors="pt", truncation=True, max_length=64)
            T = enc["input_ids"].shape[1]
            if T > T_MAX:
                continue
            input_ids, labels, _ = mask_tokens(enc["input_ids"], tokenizer, mask_generator)
            mask_positions = (labels[0] != -100).nonzero(as_tuple=True)[0]
            mask_pos = mask_positions[0].item()
            label_id = labels[0, mask_pos].item()
            pending.append((input_ids, mask_pos, label_id, T, full_eigvecs, include_attn_mixer, use_lexical_phase, lexical_phase_structured))
            if len(pending) >= n_needed:
                break
    print(f"{len(pending)} exemples scannés ({scanned} lignes), précompute séquentiel (8 threads)...")

    _init_precompute_worker(embeddings, layer0)
    cached = []
    for args in pending:
        with TIMER.phase("precompute_lanczos"):
            cached.append(_precompute_one_example(args))

    print(f"{len(cached)} exemples mis en cache ({scanned} lignes scannées).\n")
    return cached, offset + scanned


def tied_hermitian_logits(out_real, out_imag, word_emb_real, word_emb_imag):
    """v7 (retour Gémini) : weight tying hermitien canonique,
    `logits_k = Re(⟨w_k^emb|z⟩)`. Conservée pour référence — v8 a montré
    un plafond bas (0% en zéro-shot, ~4,7% après entraînement, même
    profil de surapprentissage que la tête gelée qu'elle remplaçait) :
    remplacée par `bichannel_hermitian_logits` ci-dessous."""
    return out_real @ word_emb_real.T + out_imag @ word_emb_imag.T


def bichannel_hermitian_logits(out_real, out_imag, word_emb_real, word_emb_imag, alpha, beta, eps=1e-8):
    """v9 (2026-09-28/29, proposition Gémini, revue critique + correctifs
    acceptés le 2026-09-28) : sépare l'identité sémantique (le module
    `A_k=|⟨w_k|z⟩|`, invariant de jauge U(1) — insensible à une dérive de
    phase globale de `z`) de la nuance de phase (`cos(Δθ_k)`, sensible à
    l'alignement relatif — porte les nuances fines, ex. négation).
    Corrections apportées à la proposition initiale : (1) le terme
    `γ_frust·(1-cosΔθ)` retiré — mathématiquement redondant avec `α`
    (une constante additive identique pour tous les tokens s'annule dans
    le softmax) ; (2) amplitude normalisée par `‖w_k‖·‖z‖` (sinon échelle
    incompatible avec `cos_phase∈[-1,1]`, et biais de fréquence des
    embeddings gelés non corrigé) ; (3) `alpha`/`beta` appris, pas fixés
    à la main."""
    proj_re = out_real @ word_emb_real.T + out_imag @ word_emb_imag.T
    proj_im = out_real @ word_emb_imag.T - out_imag @ word_emb_real.T
    amplitude = torch.sqrt(proj_re**2 + proj_im**2 + eps)
    cos_phase = proj_re / amplitude

    norm_w = torch.sqrt((word_emb_real**2 + word_emb_imag**2).sum(dim=-1))  # [vocab]
    norm_z = torch.sqrt((out_real**2 + out_imag**2).sum(dim=-1, keepdim=True))  # [batch,1]
    amplitude_norm = amplitude / (norm_w.unsqueeze(0) * norm_z + eps)

    return beta * amplitude_norm + alpha * cos_phase


def resonance_harmonic_loss(out_real, out_imag, label, neg_indices, word_emb_real, word_emb_imag,
                             lambda_dispersion=LAMBDA_DISPERSION, eps=1e-8):
    """Perte de résonance harmonique (2026-10-02, contribution Gémini
    `représentation_sémentique_résonnante`) — traduction exécutable de la
    partie réellement implémentable de la proposition : maximiser le
    recouvrement de Born normalisé avec la cible (`Y_k=Re(⟨w_k|z⟩)`,
    littéralement l'« admittance acoustique » du texte source, déjà
    calculée comme `amplitude_norm` dans `bichannel_hermitian_logits`)
    plutôt que d'écraser un softmax sur tout le vocabulaire.

    Honnêteté de traduction : la partie "somme d'harmoniques pondérées en
    1/n" (plusieurs modes propres partagés entre exemples) de la
    contribution originale NE SE TRADUIT PAS proprement ici — il n'existe
    pas de base d'harmoniques partagée entre phrases différentes dans
    cette architecture (chaque `W_total` est propre à son exemple). Ce qui
    est implémenté est le cœur testable : alignement direct + terme de
    dispersion/répulsion explicite — converge avec l'option 3 corrigée
    (Gémini, même session, correctif repoussant l'effondrement de
    représentation sans terme répulsif).

    PORTÉE: remplace `cross_entropy(logits/τ, label)` — pas de softmax sur
      tout le vocabulaire, coût `O(|B_neg|·d)` au lieu de `O(|V|·d)`.
    INVALIDE_SI: `neg_indices` contient `label` ou `mask_token_id` (fausse
      le terme répulsif) ou est vide (`lambda_dispersion` sans effet,
      risque d'effondrement dimensionnel réintroduit, cf. réserve posée
      lors de la discussion de l'option 3).
    """
    proj_re = out_real @ word_emb_real.T + out_imag @ word_emb_imag.T
    proj_im = out_real @ word_emb_imag.T - out_imag @ word_emb_real.T
    amplitude_sq = proj_re**2 + proj_im**2
    norm_w_sq = (word_emb_real**2 + word_emb_imag**2).sum(dim=-1)
    norm_z_sq = (out_real**2 + out_imag**2).sum(dim=-1, keepdim=True)
    overlap_norm_sq = amplitude_sq / (norm_w_sq.unsqueeze(0) * norm_z_sq + eps)  # [batch, vocab], = amplitude_norm**2

    loss_attract = 1.0 - overlap_norm_sq[:, label]
    loss_dispersion = overlap_norm_sq[:, neg_indices].mean()
    return loss_attract.squeeze() + lambda_dispersion * loss_dispersion


def run_epoch(cached, cross_attn, interface_norm, word_emb_real, word_emb_imag, alpha, beta, mask_token_id, dynamics_generator, gamma, optimizer=None, deterministic=False, k_modes=K_MODES, temperature=TEMPERATURE, loss_mode="cross_entropy", neg_generator=None, t_relax=None):
    n_collapse, n_timeout = 0, 0
    total_loss, total_correct = 0.0, 0
    for ex in cached:
        if deterministic and t_relax is not None:
            # Option A (2026-10-08) : relaxation hamiltonienne unitaire
            # déterministe sur fenêtre fixe -- remplace la projection à
            # t=0, cf. deterministic_relax_projection.
            z_final = deterministic_relax_projection(ex["eigvals"], ex["eigvecs"], ex["z0"], t_relax)
        elif deterministic:
            # Entraînement (v3) : régime K_ana/Y≫1, projection déterministe
            # sur le mode fondamental — jamais de timeout, jamais de hasard.
            z_final = superposed_mode_projection(ex["eigvecs"], ex["z0"], k_modes)
        else:
            # Exploitation réelle : Y actif implicite, tirage de Born
            # stochastique, timeout possible (non-résolu).
            z_final = run_adaptive_collapse(ex["eigvals"], ex["eigvecs"], ex["z0"], ex["T"], dynamics_generator, gamma)
        if z_final is None:
            n_timeout += 1
            continue
        n_collapse += 1

        mem = z_final.detach().reshape(ex["T"], D_MODEL)
        # Correctif (2026-09-28, v6, retour Gémini) : `mem` est UNE tranche
        # d'un vecteur propre normalisé sur l'espace T·d entier — chaque
        # token individuel n'a donc qu'une fraction (~1/√T) de la norme
        # unité, très en-deçà de ce que la tête MLM attend (normalisation
        # par token, `RMSNorm`/`LayerNorm`, dans le modèle réel). Renormalisé
        # ici par token avant la cross-attention.
        # Correctif (2026-09-30, v10) : la précédente garde (`clamp(min=1e-8)`)
        # protège seulement contre la division par une norme EXACTEMENT
        # nulle — elle ne protège pas contre l'amplification de bruit
        # numérique résiduel (`eigh`) quand la vraie norme est minuscule
        # mais non nulle (ex. 1e-10) : diviser par une norme aussi petite
        # gonfle ce bruit à une magnitude unité, injectant du signal
        # fictif. Devenu critique dès que `[MASK]` a un embedding nul —
        # sa tranche dans le mode fondamental n'est alors plus « petite »
        # mais authentiquement du bruit de calcul. Corrigé : les tokens
        # sous un seuil explicite (bien au-dessus du bruit flottant, bien
        # en-deçà d'une norme réelle) sont mis à zéro plutôt que normalisés.
        raw_token_norm = mem.norm(dim=-1, keepdim=True)
        has_signal = raw_token_norm > 1e-4
        mem = torch.where(has_signal, mem / raw_token_norm.clamp(min=1e-8), torch.zeros_like(mem))
        mem_real, mem_imag = mem.real.unsqueeze(0), mem.imag.unsqueeze(0)
        # Query découplée (2026-09-30) : coordonnée de position pure de la
        # case masquée, jamais dérivée de `mem` — cf. cache, `pos_query`.
        query_real = ex["pos_query"].real.reshape(1, 1, D_MODEL)
        query_imag = ex["pos_query"].imag.reshape(1, 1, D_MODEL)

        out_real, out_imag = cross_attn(query_real, query_imag, mem_real, mem_imag)
        with torch.set_grad_enabled(optimizer is not None):
            # Correctif (2026-09-28, v6) : le modèle réel normalise
            # toujours après attention (attention_norm) avant de continuer
            # — la cross-attention n'avait, elle, aucune normalisation de
            # sortie avant la tête gelée. Ajoutée ici (mêmes paramètres
            # `HermitianLayerNorm` que le modèle gelé), entraînée avec la
            # cross-attention.
            norm_real, norm_imag = interface_norm(out_real[:, 0, :], out_imag[:, 0, :])
            logits = bichannel_hermitian_logits(norm_real, norm_imag, word_emb_real, word_emb_imag, alpha, beta)
            # [MASK] n'est jamais une cible valide, et sa ligne d'embedding
            # est nulle (v10) -> amplitude_norm y explose (division par
            # ||w_k||=0, seulement rattrapee par epsilon). Exclue du choix.
            logits[:, mask_token_id] = -1e9
            label = torch.tensor([ex["label_id"]])

            if loss_mode == "harmonic":
                # v19 (2026-10-02) : perte de résonance harmonique — exclut
                # label ET mask_token_id de l'échantillon de négatifs (sinon
                # le terme répulsif pousse accidentellement la cible, ou
                # bute sur l'embedding nul de [MASK], cf. INVALIDE_SI de
                # resonance_harmonic_loss).
                excluded = {ex["label_id"], mask_token_id}
                neg_indices = []
                while len(neg_indices) < N_NEG:
                    cand = torch.randint(0, word_emb_real.shape[0], (1,), generator=neg_generator).item()
                    if cand not in excluded:
                        neg_indices.append(cand)
                neg_indices = torch.tensor(neg_indices)
                loss = resonance_harmonic_loss(norm_real, norm_imag, ex["label_id"], neg_indices, word_emb_real, word_emb_imag)
            else:
                loss = torch.nn.functional.cross_entropy(logits / temperature, label)

        if optimizer is not None:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        total_loss += loss.item()
        if loss_mode == "harmonic":
            # Correctif (2026-10-03, retour Gémini) : alpha/beta ne reçoivent
            # aucun gradient sous la perte harmonique (resonance_harmonic_loss
            # ne les utilise jamais, cf. commentaire "inerte" dans
            # train_one_config_harmonic_vicreg) — ils restent figés à leur
            # valeur d'initialisation (1.0) pendant tout l'entraînement.
            # Évaluer l'accuracy via `logits` (bichannel_hermitian_logits,
            # qui LES utilise) pénalise donc artificiellement ce mode :
            # le décodeur n'a jamais appris à exploiter la géométrie
            # ouverte par VICReg. Utilise à la place le recouvrement de
            # Born brut |<w_k|z>|^2 (même métrique que `train_epoch_harmonic_vicreg`
            # utilise déjà pour `train acc`, cf. `correct_flags`) — cohérence
            # train/val, et fondement sur le signal que la perte optimise
            # réellement.
            with torch.no_grad():
                proj_re = norm_real @ word_emb_real.T + norm_imag @ word_emb_imag.T
                proj_im = norm_real @ word_emb_imag.T - norm_imag @ word_emb_real.T
                amp_sq = proj_re ** 2 + proj_im ** 2
                amp_sq[0, mask_token_id] = -1.0
                total_correct += int(amp_sq.argmax(dim=-1).item() == ex["label_id"])
        else:
            total_correct += int(logits.argmax(dim=-1).item() == ex["label_id"])

    n_total = len(cached)
    avg_loss = total_loss / n_collapse if n_collapse else float("nan")
    acc = total_correct / n_collapse if n_collapse else float("nan")
    return avg_loss, acc, n_collapse, n_total


def vicreg_terms(Z, gamma=VICREG_GAMMA, eps=1e-4):
    """Régulateur de covariance complexe (2026-10-03, contribution Gémini
    `croisée_des_chemins`, étape 1 — adaptation hermitienne de VICReg,
    Bardes et al. 2021) — anti-effondrement par contrainte de volume
    d'espace habité, plutôt que par répulsion lexicale seule (diagnostic
    v19 : le terme répulsif sur négatifs du vocabulaire repousse `z_out`
    des mots non pertinents, mais ne compare jamais `z_out` de deux
    EXEMPLES différents entre eux — rien n'empêche tous les contextes de
    converger vers le même point moyen).

    `Z` : (B, d) complexe, un lot de `z_out` (sortie post-`interface_norm`).

    PORTÉE: nécessite un vrai lot de plusieurs exemples DIFFÉRENTS (pas un
      seul exemple répété) — B trop petit (<~32 pour d=128) rend
      l'estimation de covariance trop bruyante pour être une contrainte
      utile, cf. discussion du 2026-10-03.
    INVALIDE_SI: `Z` ne porte le gradient que d'un sous-ensemble des
      paramètres entraînables (ex. si une partie du lot a été détachée
      par erreur) — casserait silencieusement la pression de
      décorrélation sans lever d'erreur.
    """
    mu = Z.mean(dim=0, keepdim=True)
    centered = Z - mu
    B, d = Z.shape

    var = (centered.abs() ** 2).mean(dim=0)  # (d,), réel
    sigma = torch.sqrt(var + eps)
    l_var = torch.clamp(gamma - sigma, min=0.0).mean()

    cov = (centered.transpose(0, 1) @ centered.conj()) / B  # (d, d), hermitienne
    off_diag_sq_sum = (cov.abs() ** 2).sum() - (cov.abs() ** 2).diagonal().sum()
    l_cov = off_diag_sq_sum / d

    return l_var, l_cov


def train_epoch_crossentropy_vicreg(cached, cross_attn, interface_norm, word_emb_real, word_emb_imag, alpha, beta,
                                     mask_token_id, optimizer, batch_size=VICREG_BATCH_SIZE, lambda_var=LAMBDA_VAR,
                                     lambda_cov=LAMBDA_COV, gamma=VICREG_GAMMA, k_modes=K_MODES, temperature=TEMPERATURE):
    """v24 (2026-10-03) — test décisif demandé par Bertrand avant de
    poursuivre l'étape 2 (sommeil) : VICReg appliqué à la perte
    cross-entropy+température déjà validée (v15/v21, Top-50=33,3%/25,3%),
    PAS à la perte harmonique. Contrairement à `train_epoch_harmonic_vicreg`,
    `alpha`/`beta` REÇOIVENT ici un gradient (la cross-entropy dépend des
    logits bicanal, qui en dépendent) — le diagnostic "décodeur jamais
    calibré" qui invalidait l'évaluation en mode harmonique ne s'applique
    pas ici, `run_epoch(loss_mode="cross_entropy")` reste valide tel quel
    pour la validation.

    Question posée : VICReg peut-il casser l'effondrement déjà mesuré sur
    v21 (98,81% de variance sur 1 composante) SANS détruire son accuracy
    (Top-10=8,0%/Top-50=25,3%) ? Un seul changement par rapport à v21 :
    l'ajout du régulateur VICReg en minibatch (même λ_var/λ_cov/γ que
    v22c, seule config VICReg déjà jugée stable) — même squelette v20b,
    même K_MODES, même température.

    PORTÉE: entraînement déterministe uniquement (même régime que
      `train_epoch_harmonic_vicreg`) — pas de validation stochastique ici.
    """
    n_collapse, n_total = 0, len(cached)
    total_loss_ce, total_loss_var, total_loss_cov = 0.0, 0.0, 0.0
    total_correct, n_batches = 0, 0

    for batch_start in range(0, len(cached), batch_size):
        batch = cached[batch_start:batch_start + batch_size]
        z_out_list, loss_ce_list, correct_flags = [], [], []

        for ex in batch:
            z_final = superposed_mode_projection(ex["eigvecs"], ex["z0"], k_modes)
            mem = z_final.detach().reshape(ex["T"], D_MODEL)
            raw_token_norm = mem.norm(dim=-1, keepdim=True)
            has_signal = raw_token_norm > 1e-4
            mem = torch.where(has_signal, mem / raw_token_norm.clamp(min=1e-8), torch.zeros_like(mem))
            mem_real, mem_imag = mem.real.unsqueeze(0), mem.imag.unsqueeze(0)
            query_real = ex["pos_query"].real.reshape(1, 1, D_MODEL)
            query_imag = ex["pos_query"].imag.reshape(1, 1, D_MODEL)

            out_real, out_imag = cross_attn(query_real, query_imag, mem_real, mem_imag)
            norm_real, norm_imag = interface_norm(out_real[:, 0, :], out_imag[:, 0, :])

            logits = bichannel_hermitian_logits(norm_real, norm_imag, word_emb_real, word_emb_imag, alpha, beta)
            logits[:, mask_token_id] = -1e9
            label = torch.tensor([ex["label_id"]])
            loss_ce = torch.nn.functional.cross_entropy(logits / temperature, label)

            correct_flags.append(int(logits.argmax(dim=-1).item() == ex["label_id"]))
            z_out_list.append(torch.complex(norm_real[0], norm_imag[0]))
            loss_ce_list.append(loss_ce)

        Z = torch.stack(z_out_list)
        loss_ce_mean = torch.stack(loss_ce_list).mean()
        l_var, l_cov = vicreg_terms(Z, gamma=gamma)
        loss_total = loss_ce_mean + lambda_var * l_var + lambda_cov * l_cov

        optimizer.zero_grad()
        loss_total.backward()
        optimizer.step()

        total_loss_ce += loss_ce_mean.item() * len(batch)
        total_loss_var += l_var.item() * len(batch)
        total_loss_cov += l_cov.item() * len(batch)
        total_correct += sum(correct_flags)
        n_collapse += len(batch)
        n_batches += 1

    avg_loss_ce = total_loss_ce / n_collapse if n_collapse else float("nan")
    avg_loss_var = total_loss_var / n_collapse if n_collapse else float("nan")
    avg_loss_cov = total_loss_cov / n_collapse if n_collapse else float("nan")
    acc = total_correct / n_collapse if n_collapse else float("nan")
    return avg_loss_ce, avg_loss_var, avg_loss_cov, acc, n_collapse, n_total


def train_one_config_crossentropy_vicreg(embeddings, layer0, word_emb_real, word_emb_imag, mask_token_id,
                                          train_cached, val_cached, run_label, temperature=TEMPERATURE,
                                          batch_size=VICREG_BATCH_SIZE, lambda_var=LAMBDA_VAR, lambda_cov=LAMBDA_COV):
    """v24 — orchestration complète (bootstrap/epochs/early stopping),
    miroir de `train_one_config_harmonic_vicreg` mais pour cross-entropy.
    """
    torch.manual_seed(CROSS_ATTN_SEED)
    cross_attn = HermitianCrossAttention(D_MODEL, NUM_HEADS, dropout=DROPOUT)
    interface_norm = HermitianLayerNorm(D_MODEL, eps=NORM_EPS)
    alpha = torch.nn.Parameter(torch.tensor(1.0))
    beta = torch.nn.Parameter(torch.tensor(1.0))
    trainable_params = list(cross_attn.parameters()) + list(interface_norm.parameters()) + [alpha, beta]
    optimizer = torch.optim.AdamW(trainable_params, lr=LR, weight_decay=WEIGHT_DECAY)

    dynamics_generator = torch.Generator().manual_seed(DYNAMICS_SEED)
    neg_generator = torch.Generator().manual_seed(NEG_SAMPLE_SEED)
    best_path = f"docs/results/trained_cross_attention_{run_label}_best.pt"
    final_path = f"docs/results/trained_cross_attention_{run_label}.pt"

    print(f"\n########## {run_label} (cross-entropy τ={temperature} + VICReg, batch={batch_size}, λ_var={lambda_var}, λ_cov={lambda_cov}) ##########")
    print(f"{'epoch':>5}  {'L_ce':>8}  {'L_var':>8}  {'L_cov':>8}  {'train acc':>10}  "
          f"{'val acc (det)':>13}  {'val acc (stoch)':>15}  {'val collapse%':>14}")

    cross_attn.eval()
    interface_norm.eval()
    with torch.no_grad():
        _, val_acc_det0, _, _ = run_epoch(val_cached, cross_attn, interface_norm, word_emb_real, word_emb_imag, alpha, beta, mask_token_id, dynamics_generator, gamma=None, optimizer=None, deterministic=True, temperature=temperature, loss_mode="cross_entropy", neg_generator=neg_generator)
    print(f"   -1 (avant tout entraînement)  val acc (det)={val_acc_det0:.4f}\n")

    t_start = time.perf_counter()
    best_val_acc_det, best_epoch, epochs_without_improvement = -1.0, -1, 0
    for epoch in range(N_EPOCHS):
        cross_attn.train()
        interface_norm.train()
        tr_loss_ce, tr_loss_var, tr_loss_cov, tr_acc, tr_collapse, tr_total = train_epoch_crossentropy_vicreg(
            train_cached, cross_attn, interface_norm, word_emb_real, word_emb_imag, alpha, beta, mask_token_id,
            optimizer, batch_size=batch_size, lambda_var=lambda_var, lambda_cov=lambda_cov, temperature=temperature)

        cross_attn.eval()
        interface_norm.eval()
        with torch.no_grad():
            _, val_acc_det, _, _ = run_epoch(val_cached, cross_attn, interface_norm, word_emb_real, word_emb_imag, alpha, beta, mask_token_id, dynamics_generator, gamma=None, optimizer=None, deterministic=True, temperature=temperature, loss_mode="cross_entropy", neg_generator=neg_generator)
            val_loss, val_acc, val_collapse, val_total = run_epoch(val_cached, cross_attn, interface_norm, word_emb_real, word_emb_imag, alpha, beta, mask_token_id, dynamics_generator, GAMMA_EXPLOIT, optimizer=None, deterministic=False, temperature=temperature, loss_mode="cross_entropy", neg_generator=neg_generator)

        print(f"{epoch:>5}  {tr_loss_ce:>8.4f}  {tr_loss_var:>8.4f}  {tr_loss_cov:>8.4f}  {tr_acc:>10.4f}  "
              f"{val_acc_det:>13.4f}  {val_acc:>15.4f}  {100*val_collapse/val_total:>13.1f}%  "
              f"alpha={alpha.item():.3f}  beta={beta.item():.3f}")

        checkpoint = {"cross_attn": cross_attn.state_dict(), "interface_norm": interface_norm.state_dict(),
                      "alpha": alpha.item(), "beta": beta.item()}
        if val_acc_det > best_val_acc_det:
            best_val_acc_det, best_epoch, epochs_without_improvement = val_acc_det, epoch, 0
            torch.save(checkpoint, best_path)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= EARLY_STOP_PATIENCE:
                print(f"\nArrêt anticipé à l'epoch {epoch} "
                      f"(pas d'amélioration de val acc (det) depuis {EARLY_STOP_PATIENCE} epochs, "
                      f"meilleur : {best_val_acc_det:.4f} à l'epoch {best_epoch})")
                break
        torch.save(checkpoint, final_path)

    elapsed = time.perf_counter() - t_start
    print(f"\nTemps total (précompute exclu) : {elapsed:.0f}s")
    print(f"Meilleur val acc (det) : {best_val_acc_det:.4f} à l'epoch {best_epoch} (checkpoint : {best_path})")
    print(f"Checkpoint sauvegardé : {final_path}")
    return best_val_acc_det, best_epoch


def train_epoch_harmonic_vicreg(cached, cross_attn, interface_norm, word_emb_real, word_emb_imag, mask_token_id,
                                 optimizer, batch_size=VICREG_BATCH_SIZE, lambda_var=LAMBDA_VAR, lambda_cov=LAMBDA_COV,
                                 gamma=VICREG_GAMMA, k_modes=K_MODES, dream_generator=None,
                                 sleep_every_n_batches=SLEEP_EVERY_N_BATCHES, n_dreams=N_DREAMS, dream_power=DREAM_POWER,
                                 t_relax=None):
    """Boucle d'entraînement PAR MINIBATCH (2026-10-03) — restructuration
    nécessaire pour la perte harmonique + VICReg : `run_epoch` traite un
    exemple à la fois (`optimizer.step()` après chaque exemple), ce qui ne
    permet aucune estimation de covariance inter-exemples significative.
    Ici, on accumule `z_out` (avec gradient) sur `batch_size` exemples
    avant de calculer `L_var`/`L_cov` et de rétropropager une seule fois
    par lot — la contribution de Gémini présentait ceci comme "sans
    changer l'architecture", ce qui est faux pour notre boucle actuelle
    (per-example) ; le calcul lui-même est bon marché, la restructuration
    de la boucle ne l'est pas autant qu'annoncé.

    Étape 2 (2026-10-03) : si `dream_generator` est fourni, un cycle de
    sommeil (`train_sleep_cycle`) est inséré après chaque `sleep_every_n_batches`
    batch réel — `optimizer.step()` supplémentaire, sur `z_out` de rêve
    (bruit pur, pas de `L_Born`), cf. `train_sleep_cycle`.

    PORTÉE: entraînement déterministe uniquement (mode K_ana/Y≫1,
      `superposed_mode_projection`) — pas de validation stochastique ici,
      cf. `run_epoch` pour ce régime.
    """
    n_collapse, n_total = 0, len(cached)
    total_loss_born, total_loss_var, total_loss_cov = 0.0, 0.0, 0.0
    total_correct, n_batches = 0, 0
    total_sleep_var, total_sleep_cov, n_sleep_cycles = 0.0, 0.0, 0

    for batch_start in range(0, len(cached), batch_size):
        batch = cached[batch_start:batch_start + batch_size]
        z_out_list, loss_born_list, correct_flags = [], [], []

        for ex in batch:
            with TIMER.phase("forward"):
                if t_relax is not None:
                    z_final = deterministic_relax_projection(ex["eigvals"], ex["eigvecs"], ex["z0"], t_relax)
                else:
                    z_final = superposed_mode_projection(ex["eigvecs"], ex["z0"], k_modes)
                mem = z_final.detach().reshape(ex["T"], D_MODEL)
                raw_token_norm = mem.norm(dim=-1, keepdim=True)
                has_signal = raw_token_norm > 1e-4
                mem = torch.where(has_signal, mem / raw_token_norm.clamp(min=1e-8), torch.zeros_like(mem))
                mem_real, mem_imag = mem.real.unsqueeze(0), mem.imag.unsqueeze(0)
                query_real = ex["pos_query"].real.reshape(1, 1, D_MODEL)
                query_imag = ex["pos_query"].imag.reshape(1, 1, D_MODEL)

                out_real, out_imag = cross_attn(query_real, query_imag, mem_real, mem_imag)
                norm_real, norm_imag = interface_norm(out_real[:, 0, :], out_imag[:, 0, :])

            with TIMER.phase("loss_compute"):
                excluded = {ex["label_id"], mask_token_id}
                neg_indices = []
                while len(neg_indices) < N_NEG:
                    cand = torch.randint(0, word_emb_real.shape[0], (1,)).item()
                    if cand not in excluded:
                        neg_indices.append(cand)
                neg_indices = torch.tensor(neg_indices)
                loss_born = resonance_harmonic_loss(norm_real, norm_imag, ex["label_id"], neg_indices, word_emb_real, word_emb_imag)

                with torch.no_grad():
                    proj_re = norm_real @ word_emb_real.T + norm_imag @ word_emb_imag.T
                    proj_im = norm_real @ word_emb_imag.T - norm_imag @ word_emb_real.T
                    amp_sq = proj_re ** 2 + proj_im ** 2
                    amp_sq[0, mask_token_id] = -1.0
                    correct_flags.append(int(amp_sq.argmax(dim=-1).item() == ex["label_id"]))

            z_out_list.append(torch.complex(norm_real[0], norm_imag[0]))
            loss_born_list.append(loss_born)

        with TIMER.phase("loss_compute"):
            Z = torch.stack(z_out_list)  # (batch_size, D_MODEL), garde le gradient
            loss_born_mean = torch.stack(loss_born_list).mean()
            l_var, l_cov = vicreg_terms(Z, gamma=gamma)
            loss_total = loss_born_mean + lambda_var * l_var + lambda_cov * l_cov

        with TIMER.phase("backward"):
            optimizer.zero_grad()
            loss_total.backward()

        with TIMER.phase("optimizer_step"):
            optimizer.step()

        total_loss_born += loss_born_mean.item() * len(batch)
        total_loss_var += l_var.item() * len(batch)
        total_loss_cov += l_cov.item() * len(batch)
        total_correct += sum(correct_flags)
        n_collapse += len(batch)
        n_batches += 1

        if dream_generator is not None and n_batches % sleep_every_n_batches == 0:
            # k_modes du sommeil VOLONTAIREMENT distinct de k_modes de
            # l'entraînement réel (8) -- cf. DREAM_K_MODES, porteur unique
            # (2026-10-04), ne pas réutiliser `k_modes` ici.
            sleep_l_var, sleep_l_cov = train_sleep_cycle(
                cached, cross_attn, interface_norm, optimizer, dream_generator,
                n_dreams=n_dreams, lambda_var=lambda_var, lambda_cov=lambda_cov,
                gamma=gamma, dream_power=dream_power)
            total_sleep_var += sleep_l_var
            total_sleep_cov += sleep_l_cov
            n_sleep_cycles += 1

    avg_loss_born = total_loss_born / n_collapse if n_collapse else float("nan")
    avg_loss_var = total_loss_var / n_collapse if n_collapse else float("nan")
    avg_loss_cov = total_loss_cov / n_collapse if n_collapse else float("nan")
    acc = total_correct / n_collapse if n_collapse else float("nan")
    avg_sleep_var = total_sleep_var / n_sleep_cycles if n_sleep_cycles else float("nan")
    avg_sleep_cov = total_sleep_cov / n_sleep_cycles if n_sleep_cycles else float("nan")
    return avg_loss_born, avg_loss_var, avg_loss_cov, acc, n_collapse, n_total, avg_sleep_var, avg_sleep_cov


CACHE_PATH = "docs/results/cache_examples_v14_n4000.pt"  # précompute (eigh) indépendant de temperature/run_label — construit une fois, réutilisé pour tout balayage


def train_one_config(embeddings, layer0, word_emb_real, word_emb_imag, mask_token_id,
                      train_cached, val_cached, temperature, run_label, loss_mode="cross_entropy"):
    torch.manual_seed(CROSS_ATTN_SEED)
    cross_attn = HermitianCrossAttention(D_MODEL, NUM_HEADS, dropout=DROPOUT)
    interface_norm = HermitianLayerNorm(D_MODEL, eps=NORM_EPS)
    # v9 : alpha (cohérence de phase) / beta (amplitude normalisée) appris,
    # pas fixés à la main — initialisés à 1.0 chacun.
    alpha = torch.nn.Parameter(torch.tensor(1.0))
    beta = torch.nn.Parameter(torch.tensor(1.0))
    trainable_params = list(cross_attn.parameters()) + list(interface_norm.parameters()) + [alpha, beta]
    optimizer = torch.optim.AdamW(trainable_params, lr=LR, weight_decay=WEIGHT_DECAY)

    dynamics_generator = torch.Generator().manual_seed(DYNAMICS_SEED)
    neg_generator = torch.Generator().manual_seed(NEG_SAMPLE_SEED)
    best_path = f"docs/results/trained_cross_attention_{run_label}_best.pt"
    final_path = f"docs/results/trained_cross_attention_{run_label}.pt"

    print(f"\n########## {run_label} (température τ={temperature}, perte={loss_mode}) ##########")
    print(f"{'epoch':>5}  {'train loss':>10}  {'train acc':>10}  {'train collapse%':>16}  "
          f"{'val acc (det)':>13}  {'val acc (stoch)':>15}  {'val collapse%':>14}")

    # Test demandé explicitement (retour Gémini, 2026-09-28) : impact du
    # weight tying dès l'époque 0, AVANT tout entraînement de la
    # cross-attention (poids aléatoires) — isole l'effet du seul
    # changement de décodeur.
    cross_attn.eval()
    interface_norm.eval()
    with torch.no_grad():
        _, val_acc_det0, _, _ = run_epoch(val_cached, cross_attn, interface_norm, word_emb_real, word_emb_imag, alpha, beta, mask_token_id, dynamics_generator, gamma=None, optimizer=None, deterministic=True, temperature=temperature, loss_mode=loss_mode, neg_generator=neg_generator)
        _, val_acc0, _, val_total0 = run_epoch(val_cached, cross_attn, interface_norm, word_emb_real, word_emb_imag, alpha, beta, mask_token_id, dynamics_generator, GAMMA_EXPLOIT, optimizer=None, deterministic=False, temperature=temperature, loss_mode=loss_mode, neg_generator=neg_generator)
    print(f"   -1 (avant tout entraînement)  val acc (det)={val_acc_det0:.4f}  val acc (stoch)={val_acc0:.4f}\n")

    t_start = time.perf_counter()
    best_val_acc_det, best_epoch, epochs_without_improvement = -1.0, -1, 0
    for epoch in range(N_EPOCHS):
        cross_attn.train()
        interface_norm.train()
        tr_loss, tr_acc, tr_collapse, tr_total = run_epoch(train_cached, cross_attn, interface_norm, word_emb_real, word_emb_imag, alpha, beta, mask_token_id, dynamics_generator, gamma=None, optimizer=optimizer, deterministic=True, temperature=temperature, loss_mode=loss_mode, neg_generator=neg_generator)

        cross_attn.eval()
        interface_norm.eval()
        with torch.no_grad():
            # Test témoin (retour Gémini, 2026-09-28) : validation en mode
            # déterministe (même régime que l'entraînement) — isole la
            # part de généralisation lexicale de la part de transfert
            # spectral (orthogonalité des modes propres non vus à
            # l'entraînement).
            _, val_acc_det, _, _ = run_epoch(val_cached, cross_attn, interface_norm, word_emb_real, word_emb_imag, alpha, beta, mask_token_id, dynamics_generator, gamma=None, optimizer=None, deterministic=True, temperature=temperature, loss_mode=loss_mode, neg_generator=neg_generator)
            val_loss, val_acc, val_collapse, val_total = run_epoch(val_cached, cross_attn, interface_norm, word_emb_real, word_emb_imag, alpha, beta, mask_token_id, dynamics_generator, GAMMA_EXPLOIT, optimizer=None, deterministic=False, temperature=temperature, loss_mode=loss_mode, neg_generator=neg_generator)

        print(f"{epoch:>5}  {tr_loss:>10.4f}  {tr_acc:>10.4f}  {100*tr_collapse/tr_total:>15.1f}%  "
              f"{val_acc_det:>13.4f}  {val_acc:>15.4f}  {100*val_collapse/val_total:>13.1f}%  "
              f"alpha={alpha.item():.3f}  beta={beta.item():.3f}")

        # Early stopping (2026-09-28, réponse au surapprentissage constaté
        # v4) : le meilleur point est celui qui maximise val acc en régime
        # APPARIÉ (déterministe) — signal propre, pas bruité par le tirage
        # stochastique de la validation en régime d'exploitation.
        checkpoint = {"cross_attn": cross_attn.state_dict(), "interface_norm": interface_norm.state_dict(),
                      "alpha": alpha.item(), "beta": beta.item()}
        if val_acc_det > best_val_acc_det:
            best_val_acc_det, best_epoch, epochs_without_improvement = val_acc_det, epoch, 0
            torch.save(checkpoint, best_path)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= EARLY_STOP_PATIENCE:
                print(f"\nArrêt anticipé à l'epoch {epoch} "
                      f"(pas d'amélioration de val acc (det) depuis {EARLY_STOP_PATIENCE} epochs, "
                      f"meilleur : {best_val_acc_det:.4f} à l'epoch {best_epoch})")
                break
        torch.save(checkpoint, final_path)

    elapsed = time.perf_counter() - t_start
    print(f"\nTemps total (précompute exclu) : {elapsed:.0f}s")
    print(f"Meilleur val acc (det) : {best_val_acc_det:.4f} à l'epoch {best_epoch} (checkpoint : {best_path})")
    print(f"Checkpoint sauvegardé : {final_path}")
    return best_val_acc_det, best_epoch


def train_epoch_collapse(cached, cross_attn, interface_norm, word_emb_real, word_emb_imag, mask_token_id,
                          optimizer, dynamics_generator, return_pre_jump, gamma_state, use_gamma=True,
                          batch_size=VICREG_BATCH_SIZE, lambda_var=LAMBDA_VAR, lambda_cov=LAMBDA_COV,
                          gamma=VICREG_GAMMA, gamma_exploit=GAMMA_EXPLOIT):
    """Entraînement par minibatch sur l'état de collapse stochastique
    (2026-10-06, z⁻/z⁺) -- remplace `superposed_mode_projection`
    (statique, t=0) par `run_collapse_dynamics` (évolution hamiltonienne
    réelle jusqu'au premier saut). Les exemples en timeout (jamais de
    saut dans DT_TOTAL) sont exclus du batch -- pas de signal de
    gradient exploitable (cf. discussion explicite avec Bertrand).

    `gamma_state` (2026-10-06, branchement Γ demandé par Gémini) :
      instance persistante `GammaDState`, partagée entre tous les
      batches/epochs d'un même run -- `gamma_state.vec` lu à chaque appel
      de `run_collapse_dynamics` (amortissement H_eff=W-i(I⊗Γ)),
      `gamma_state.update(p_d)` appelé après chaque collapse réel (pas
      les timeouts, cf. ci-dessous).

    PORTÉE: même structure que `train_epoch_harmonic_vicreg` (perte
      harmonique + VICReg, minibatch), sans le sommeil (hors scope de ce
      test -- une seule variable isolée : source de `mem`).
    """
    n_total = len(cached)
    total_loss_born, total_loss_var, total_loss_cov = 0.0, 0.0, 0.0
    total_correct, n_batches, n_collapsed, n_timeout = 0, 0, 0, 0

    for batch_start in range(0, len(cached), batch_size):
        batch = cached[batch_start:batch_start + batch_size]
        z_out_list, loss_born_list, correct_flags = [], [], []

        for ex in batch:
            with TIMER.phase("dynamique_collapse"):
                collapsed, z_state, p_d = run_collapse_dynamics(
                    ex["eigvals"], ex["eigvecs"], ex["z0"], ex["T"], dynamics_generator, gamma_exploit,
                    return_pre_jump, gamma_vec=gamma_state.vec if use_gamma else None)
            if not collapsed:
                n_timeout += 1
                if use_gamma:
                    gamma_state.update(torch.zeros(D_MODEL))  # timeout = dispersion pure, cf. docstring GammaDState
                continue
            n_collapsed += 1
            if use_gamma:
                gamma_state.update(p_d)

            with TIMER.phase("forward"):
                mem = z_state.detach().reshape(ex["T"], D_MODEL)
                raw_token_norm = mem.norm(dim=-1, keepdim=True)
                has_signal = raw_token_norm > 1e-4
                mem = torch.where(has_signal, mem / raw_token_norm.clamp(min=1e-8), torch.zeros_like(mem))
                mem_real, mem_imag = mem.real.unsqueeze(0), mem.imag.unsqueeze(0)
                query_real = ex["pos_query"].real.reshape(1, 1, D_MODEL)
                query_imag = ex["pos_query"].imag.reshape(1, 1, D_MODEL)

                out_real, out_imag = cross_attn(query_real, query_imag, mem_real, mem_imag)
                norm_real, norm_imag = interface_norm(out_real[:, 0, :], out_imag[:, 0, :])

            with TIMER.phase("loss_compute"):
                excluded = {ex["label_id"], mask_token_id}
                neg_indices = []
                while len(neg_indices) < N_NEG:
                    cand = torch.randint(0, word_emb_real.shape[0], (1,)).item()
                    if cand not in excluded:
                        neg_indices.append(cand)
                neg_indices = torch.tensor(neg_indices)
                loss_born = resonance_harmonic_loss(norm_real, norm_imag, ex["label_id"], neg_indices, word_emb_real, word_emb_imag)

                with torch.no_grad():
                    proj_re = norm_real @ word_emb_real.T + norm_imag @ word_emb_imag.T
                    proj_im = norm_real @ word_emb_imag.T - norm_imag @ word_emb_real.T
                    amp_sq = proj_re ** 2 + proj_im ** 2
                    amp_sq[0, mask_token_id] = -1.0
                    correct_flags.append(int(amp_sq.argmax(dim=-1).item() == ex["label_id"]))

            z_out_list.append(torch.complex(norm_real[0], norm_imag[0]))
            loss_born_list.append(loss_born)

        if len(z_out_list) < 2:  # VICReg exige au moins 2 exemples (covariance)
            continue

        with TIMER.phase("loss_compute"):
            Z = torch.stack(z_out_list)
            loss_born_mean = torch.stack(loss_born_list).mean()
            l_var, l_cov = vicreg_terms(Z, gamma=gamma)
            loss_total = loss_born_mean + lambda_var * l_var + lambda_cov * l_cov

        with TIMER.phase("backward"):
            optimizer.zero_grad()
            loss_total.backward()
        with TIMER.phase("optimizer_step"):
            optimizer.step()

        total_loss_born += loss_born_mean.item() * len(z_out_list)
        total_loss_var += l_var.item() * len(z_out_list)
        total_loss_cov += l_cov.item() * len(z_out_list)
        total_correct += sum(correct_flags)
        n_batches += 1

    avg_loss_born = total_loss_born / n_collapsed if n_collapsed else float("nan")
    avg_loss_var = total_loss_var / n_collapsed if n_collapsed else float("nan")
    avg_loss_cov = total_loss_cov / n_collapsed if n_collapsed else float("nan")
    acc_sur_collapses = total_correct / n_collapsed if n_collapsed else float("nan")
    acc_totale = total_correct / n_total  # timeouts comptés comme faux, vue honnête de la config complète
    return avg_loss_born, avg_loss_var, avg_loss_cov, acc_sur_collapses, acc_totale, n_collapsed, n_timeout, n_total


def evaluate_collapse(cached, cross_attn, interface_norm, word_emb_real, word_emb_imag, mask_token_id,
                       dynamics_generator, return_pre_jump, gamma_vec=None, gamma_exploit=GAMMA_EXPLOIT):
    """Validation : un essai stochastique par exemple -- accuracy totale
    (timeout = faux) pour une vue honnête de la config complète, cf.
    `train_epoch_collapse`.

    `gamma_vec` (2026-10-06) : lu tel quel (snapshot de `gamma_state.vec`
      en fin d'entraînement), JAMAIS mis à jour ici -- la validation
      n'apprend pas, elle mesure l'état de Γ déjà appris."""
    n_total = len(cached)
    n_collapsed, n_timeout, total_correct = 0, 0, 0
    with torch.no_grad():
        for ex in cached:
            collapsed, z_state, _ = run_collapse_dynamics(
                ex["eigvals"], ex["eigvecs"], ex["z0"], ex["T"], dynamics_generator, gamma_exploit,
                return_pre_jump, gamma_vec=gamma_vec)
            if not collapsed:
                n_timeout += 1
                continue
            n_collapsed += 1
            mem = z_state.reshape(ex["T"], D_MODEL)
            raw_token_norm = mem.norm(dim=-1, keepdim=True)
            has_signal = raw_token_norm > 1e-4
            mem = torch.where(has_signal, mem / raw_token_norm.clamp(min=1e-8), torch.zeros_like(mem))
            mem_real, mem_imag = mem.real.unsqueeze(0), mem.imag.unsqueeze(0)
            query_real = ex["pos_query"].real.reshape(1, 1, D_MODEL)
            query_imag = ex["pos_query"].imag.reshape(1, 1, D_MODEL)
            out_real, out_imag = cross_attn(query_real, query_imag, mem_real, mem_imag)
            norm_real, norm_imag = interface_norm(out_real[:, 0, :], out_imag[:, 0, :])
            proj_re = norm_real @ word_emb_real.T + norm_imag @ word_emb_imag.T
            proj_im = norm_real @ word_emb_imag.T - norm_imag @ word_emb_real.T
            amp_sq = proj_re ** 2 + proj_im ** 2
            amp_sq[0, mask_token_id] = -1.0
            total_correct += int(amp_sq.argmax(dim=-1).item() == ex["label_id"])
    acc_totale = total_correct / n_total
    acc_sur_collapses = total_correct / n_collapsed if n_collapsed else float("nan")
    return acc_totale, acc_sur_collapses, n_collapsed, n_timeout, n_total


def train_one_config_collapse(embeddings, layer0, word_emb_real, word_emb_imag, mask_token_id,
                               train_cached, val_cached, run_label, return_pre_jump, use_gamma=True,
                               batch_size=VICREG_BATCH_SIZE, lambda_var=LAMBDA_VAR, lambda_cov=LAMBDA_COV):
    """Orchestration complète (2026-10-06) pour z⁻ (return_pre_jump=True)
    / z⁺ (return_pre_jump=False) -- même structure (epochs, arrêt
    anticipé, checkpoint) que `train_one_config_harmonic_vicreg`, critère
    d'arrêt anticipé = acc_totale (timeouts comptés comme faux, vue
    honnête de la config complète, pas seulement de sa partie qui collapse).

    `use_gamma=False` désactive complètement Γ (jamais lu, jamais mis à
      jour) -- baseline propre pour comparaison, cf. discussion sur le
      cache corrigé (2026-10-06, Gémini).
    """
    torch.manual_seed(CROSS_ATTN_SEED)
    cross_attn = HermitianCrossAttention(D_MODEL, NUM_HEADS, dropout=DROPOUT)
    interface_norm = HermitianLayerNorm(D_MODEL, eps=NORM_EPS)
    alpha = torch.nn.Parameter(torch.tensor(1.0))  # inerte (perte harmonique ne les utilise pas)
    beta = torch.nn.Parameter(torch.tensor(1.0))
    trainable_params = list(cross_attn.parameters()) + list(interface_norm.parameters()) + [alpha, beta]
    optimizer = torch.optim.AdamW(trainable_params, lr=LR, weight_decay=WEIGHT_DECAY)

    dynamics_generator = torch.Generator().manual_seed(DYNAMICS_SEED)
    gamma_state = GammaDState()  # persiste sur tout le run (toutes epochs), pas réinitialisé par epoch
    best_path = f"docs/results/trained_cross_attention_{run_label}_best.pt"
    final_path = f"docs/results/trained_cross_attention_{run_label}.pt"

    tag = "z⁻ (superposé, pré-saut)" if return_pre_jump else "z⁺ (mode tiré, post-Born)"
    print(f"\n########## {run_label} (collapse stochastique, {tag}, batch={batch_size}, λ_var={lambda_var}, λ_cov={lambda_cov}) ##########")
    print(f"{'epoch':>5}  {'L_born':>8}  {'L_var':>8}  {'L_cov':>8}  {'acc/collapse':>12}  "
          f"{'acc_totale':>10}  {'val_totale':>10}  {'val/collapse':>12}  {'train %collapse':>16}  {'val %collapse':>14}")

    t_start = time.perf_counter()
    best_acc_totale, best_epoch, epochs_without_improvement = -1.0, -1, 0
    for epoch in range(N_EPOCHS):
        cross_attn.train()
        interface_norm.train()
        (tr_loss_born, tr_loss_var, tr_loss_cov, tr_acc_collapse, tr_acc_totale,
         tr_n_collapsed, tr_n_timeout, tr_n_total) = train_epoch_collapse(
            train_cached, cross_attn, interface_norm, word_emb_real, word_emb_imag, mask_token_id,
            optimizer, dynamics_generator, return_pre_jump, gamma_state, use_gamma=use_gamma, batch_size=batch_size,
            lambda_var=lambda_var, lambda_cov=lambda_cov)

        cross_attn.eval()
        interface_norm.eval()
        val_acc_totale, val_acc_collapse, val_n_collapsed, val_n_timeout, val_n_total = evaluate_collapse(
            val_cached, cross_attn, interface_norm, word_emb_real, word_emb_imag, mask_token_id,
            dynamics_generator, return_pre_jump, gamma_vec=gamma_state.vec if use_gamma else None)

        print(f"{epoch:>5}  {tr_loss_born:>8.4f}  {tr_loss_var:>8.4f}  {tr_loss_cov:>8.4f}  {tr_acc_collapse:>12.4f}  "
              f"{tr_acc_totale:>10.4f}  {val_acc_totale:>10.4f}  {val_acc_collapse:>12.4f}  "
              f"{100*tr_n_collapsed/tr_n_total:>15.1f}%  {100*val_n_collapsed/val_n_total:>13.1f}%")

        checkpoint = {"cross_attn": cross_attn.state_dict(), "interface_norm": interface_norm.state_dict(),
                      "alpha": alpha.item(), "beta": beta.item()}
        if val_acc_totale > best_acc_totale:
            best_acc_totale, best_epoch, epochs_without_improvement = val_acc_totale, epoch, 0
            torch.save(checkpoint, best_path)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= EARLY_STOP_PATIENCE:
                print(f"\nArrêt anticipé à l'epoch {epoch} "
                      f"(pas d'amélioration de val acc totale depuis {EARLY_STOP_PATIENCE} epochs, "
                      f"meilleur : {best_acc_totale:.4f} à l'epoch {best_epoch})")
                break
        torch.save(checkpoint, final_path)

    elapsed = time.perf_counter() - t_start
    print(f"\nTemps total (précompute exclu) : {elapsed:.0f}s")
    print(f"Meilleur val acc totale : {best_acc_totale:.4f} à l'epoch {best_epoch} (checkpoint : {best_path})")
    print(f"Checkpoint sauvegardé : {final_path}")
    print(f"Γ final (2026-10-07) : moyenne={gamma_state.vec.mean().item():.4f}  "
          f"std={gamma_state.vec.std().item():.4f}  "
          f"min={gamma_state.vec.min().item():.4f}  max={gamma_state.vec.max().item():.4f}  "
          f"n_expositions={gamma_state.n_exposures}")
    return best_acc_totale, best_epoch


def train_one_config_harmonic_vicreg(embeddings, layer0, word_emb_real, word_emb_imag, mask_token_id,
                                      train_cached, val_cached, run_label,
                                      batch_size=VICREG_BATCH_SIZE, lambda_var=LAMBDA_VAR, lambda_cov=LAMBDA_COV,
                                      use_sleep=False, t_relax=None):
    """v22 (2026-10-03) — reprise de la perte harmonique (v19) avec
    régulateur VICReg hermitien (contribution Gémini `croisée_des_chemins`,
    étape 1 du programme en trois temps). Entraînement par minibatch
    (`train_epoch_harmonic_vicreg`), validation par `run_epoch`
    (loss_mode="harmonic", inchangé — mesure seule, pas de gradient).

    `use_sleep=True` (étape 2, 2026-10-03) active les cycles de sommeil
    (`train_sleep_cycle`, interleavés dans `train_epoch_harmonic_vicreg`
    via `dream_generator`) — comparaison directe avec/sans sommeil à
    λ_var/λ_cov/γ identiques (v22c), seule variable isolée.
    """
    torch.manual_seed(CROSS_ATTN_SEED)
    cross_attn = HermitianCrossAttention(D_MODEL, NUM_HEADS, dropout=DROPOUT)
    interface_norm = HermitianLayerNorm(D_MODEL, eps=NORM_EPS)
    alpha = torch.nn.Parameter(torch.tensor(1.0))  # inerte (perte harmonique ne les utilise pas), conservé pour compat avec run_epoch
    beta = torch.nn.Parameter(torch.tensor(1.0))
    trainable_params = list(cross_attn.parameters()) + list(interface_norm.parameters()) + [alpha, beta]
    optimizer = torch.optim.AdamW(trainable_params, lr=LR, weight_decay=WEIGHT_DECAY)

    dynamics_generator = torch.Generator().manual_seed(DYNAMICS_SEED)
    neg_generator = torch.Generator().manual_seed(NEG_SAMPLE_SEED)
    dream_generator = torch.Generator().manual_seed(DREAM_SEED) if use_sleep else None
    best_path = f"docs/results/trained_cross_attention_{run_label}_best.pt"
    final_path = f"docs/results/trained_cross_attention_{run_label}.pt"

    sleep_tag = f", sommeil tous les {SLEEP_EVERY_N_BATCHES} batch(s), dream_power={DREAM_POWER}" if use_sleep else ""
    print(f"\n########## {run_label} (perte harmonique + VICReg, batch={batch_size}, λ_var={lambda_var}, λ_cov={lambda_cov}{sleep_tag}) ##########")
    print(f"{'epoch':>5}  {'L_born':>8}  {'L_var':>8}  {'L_cov':>8}  {'train acc':>10}  "
          f"{'val acc (det)':>13}  {'val acc (stoch)':>15}  {'val collapse%':>14}  {'sleep L_var':>12}  {'sleep L_cov':>12}")

    cross_attn.eval()
    interface_norm.eval()
    with torch.no_grad():
        _, val_acc_det0, _, _ = run_epoch(val_cached, cross_attn, interface_norm, word_emb_real, word_emb_imag, alpha, beta, mask_token_id, dynamics_generator, gamma=None, optimizer=None, deterministic=True, loss_mode="harmonic", neg_generator=neg_generator, t_relax=t_relax)
    print(f"   -1 (avant tout entraînement)  val acc (det)={val_acc_det0:.4f}\n")

    t_start = time.perf_counter()
    best_val_acc_det, best_epoch, epochs_without_improvement = -1.0, -1, 0
    for epoch in range(N_EPOCHS):
        cross_attn.train()
        interface_norm.train()
        tr_loss_born, tr_loss_var, tr_loss_cov, tr_acc, tr_collapse, tr_total, sleep_var, sleep_cov = train_epoch_harmonic_vicreg(
            train_cached, cross_attn, interface_norm, word_emb_real, word_emb_imag, mask_token_id, optimizer,
            batch_size=batch_size, lambda_var=lambda_var, lambda_cov=lambda_cov, dream_generator=dream_generator, t_relax=t_relax)

        cross_attn.eval()
        interface_norm.eval()
        with torch.no_grad():
            _, val_acc_det, _, _ = run_epoch(val_cached, cross_attn, interface_norm, word_emb_real, word_emb_imag, alpha, beta, mask_token_id, dynamics_generator, gamma=None, optimizer=None, deterministic=True, loss_mode="harmonic", neg_generator=neg_generator, t_relax=t_relax)
            val_loss, val_acc, val_collapse, val_total = run_epoch(val_cached, cross_attn, interface_norm, word_emb_real, word_emb_imag, alpha, beta, mask_token_id, dynamics_generator, GAMMA_EXPLOIT, optimizer=None, deterministic=False, loss_mode="harmonic", neg_generator=neg_generator)

        print(f"{epoch:>5}  {tr_loss_born:>8.4f}  {tr_loss_var:>8.4f}  {tr_loss_cov:>8.4f}  {tr_acc:>10.4f}  "
              f"{val_acc_det:>13.4f}  {val_acc:>15.4f}  {100*val_collapse/val_total:>13.1f}%  "
              f"{sleep_var:>12.4f}  {sleep_cov:>12.4f}")

        checkpoint = {"cross_attn": cross_attn.state_dict(), "interface_norm": interface_norm.state_dict(),
                      "alpha": alpha.item(), "beta": beta.item()}
        if val_acc_det > best_val_acc_det:
            best_val_acc_det, best_epoch, epochs_without_improvement = val_acc_det, epoch, 0
            torch.save(checkpoint, best_path)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= EARLY_STOP_PATIENCE:
                print(f"\nArrêt anticipé à l'epoch {epoch} "
                      f"(pas d'amélioration de val acc (det) depuis {EARLY_STOP_PATIENCE} epochs, "
                      f"meilleur : {best_val_acc_det:.4f} à l'epoch {best_epoch})")
                break
        torch.save(checkpoint, final_path)

    elapsed = time.perf_counter() - t_start
    print(f"\nTemps total (précompute exclu) : {elapsed:.0f}s")
    print(f"Meilleur val acc (det) : {best_val_acc_det:.4f} à l'epoch {best_epoch} (checkpoint : {best_path})")
    print(f"Checkpoint sauvegardé : {final_path}")
    return best_val_acc_det, best_epoch


def main() -> None:
    checkpoint = torch.load(HERMITIAN_MLM_CHECKPOINT, map_location="cpu")
    tokenizer = BertTokenizer.from_pretrained("prajjwal1/bert-tiny")
    embeddings = HermitianEmbeddings(
        vocab_size=VOCAB_SIZE, d_model=D_MODEL, max_position_embeddings=MAX_POSITION,
        type_vocab_size=TYPE_VOCAB_SIZE, norm_cls=HermitianLayerNorm, norm_eps=NORM_EPS,
    )
    model = HermitianBertModel(D_MODEL, NUM_HEADS, NUM_LAYERS, D_FF, norm_cls=HermitianLayerNorm, norm_eps=NORM_EPS)
    embeddings.load_state_dict(checkpoint["embeddings"])
    model.load_state_dict(checkpoint["model"])

    # v10 (2026-09-30) : mise à zéro de l'embedding de [MASK] testée et
    # infirmée (piège du couplage circulaire, cf. docs/DevPlan.md) — pas
    # reconduite ici. `mask_token_id` conservé uniquement pour exclure
    # [MASK] des sorties possibles du décodeur (jamais une cible valide,
    # indépendamment de cette expérience).
    mask_token_id = tokenizer.mask_token_id

    for module in (embeddings, model):
        module.eval()
        for p in module.parameters():
            p.requires_grad_(False)
    layer0 = model.layers[0]
    # Weight tying hermitien (v7, retour Gémini) : plus de tête MLM
    # séparée — décodage directement via la table d'embeddings du modèle
    # (gelée elle aussi, comme le reste du squelette).
    word_emb_real = embeddings.word_embeddings_real.weight
    word_emb_imag = embeddings.word_embeddings_imag.weight

    # v16 (2026-10-01) : précompute (eigh sur 4150 exemples) mis en cache
    # sur disque — indépendant de température/toute config d'entraînement,
    # ne refaire ce calcul qu'une fois pour tout un balayage d'hyperparamètre.
    if os.path.exists(CACHE_PATH):
        print(f"Cache de précompute trouvé ({CACHE_PATH}), rechargement...")
        cache = torch.load(CACHE_PATH)
        train_cached, val_cached = cache["train_cached"], cache["val_cached"]
    else:
        mask_generator = torch.Generator().manual_seed(MASK_SEED)
        # v14 (2026-10-01) : WikiText-2 plafonne à 1528 exemples valides
        # (T<=20) au total, insuffisant pour N_TRAIN=4000 (test discriminant
        # "plus de données") — bascule du jeu d'ENTRAÎNEMENT sur
        # WikiText-103 (même famille/distribution de texte, corpus ~100x
        # plus grand). Validation inchangée sur WikiText-2.
        # 2026-10-06 (correctif Gémini) : full_eigvecs=False (troncature
        # K_CACHE=16) n'est valide QUE pour superposed_mode_projection/
        # dominant_mode_projection (statique, t=0) -- run_collapse_dynamics
        # (v26/v27) applique une évolution unitaire réelle, qui exige la
        # base complète de Lanczos (M_LANCZOS=80 modes, déjà réduite par
        # Lanczos lui-même -- le mur OOM qui motivait K_CACHE=16 datait
        # d'avant Lanczos, ne s'applique plus). full_eigvecs=True par
        # défaut, cohérent avec val_cached.
        train_cached, _ = build_cached_examples(embeddings, layer0, tokenizer, N_TRAIN, 0, mask_generator, dataset_config="wikitext-103-raw-v1")
        val_cached, _ = build_cached_examples(embeddings, layer0, tokenizer, N_VAL, SEARCH_OFFSET, mask_generator)
        if not val_cached:
            raise RuntimeError("Corpus WikiText épuisé avant de trouver des exemples de validation — réduire N_TRAIN/N_VAL ou revoir les offsets.")
        torch.save({"train_cached": train_cached, "val_cached": val_cached}, CACHE_PATH)
        print(f"Cache de précompute sauvegardé ({CACHE_PATH}).")

    # v19 (2026-10-02) : test de resonance_harmonic_loss (contribution Gémini
    # représentation_sémentique_résonnante, traduite via la correction
    # répulsive déjà validée pour l'option 3) — comparaison directe contre
    # la référence v15 (N=4000 complet, k=8, même squelette/cache).
    # TEMPERATURE n'a aucun effet en mode "harmonic" (logits non utilisés
    # pour le gradient), valeur passée uniquement pour la signature de
    # `train_one_config`/les logs.
    # v21 (2026-10-03) : reproduit la config v15 (cross-entropy, tau=2.5,
    # meilleur point trouve avant cette session) sur le nouveau squelette
    # a direction de phase independante -- reference saine pour refaire le
    # scan d'angles (v19, perte harmonique, est connu pour son effondrement
    # de representation, sans rapport avec le probleme d'embeddings).
    # v22 (2026-10-03) : reprise de la perte harmonique (v19, abandonnée
    # pour effondrement) avec régulateur VICReg hermitien — contribution
    # Gémini `croisée_des_chemins`, étape 1. Squelette v20b (meme que v21).
    # v23 (2026-10-03) : étape 2 du programme Gémini -- cycles de sommeil
    # (relaxation periodique, z0 de reve = bruit pur de faible puissance,
    # cf. train_sleep_cycle) ajoutes a la config v22c (meme lambda_var=0.3,
    # lambda_cov=0.1, gamma=0.54) -- seule variable isolee : use_sleep.
    # v24 (2026-10-03) : test décisif demandé par Bertrand avant de
    # poursuivre l'étape 2 (sommeil) -- VICReg (lambda_var=0.3/lambda_cov=0.1/
    # gamma=0.54, config v22c) applique a cross-entropy+tau=2.5 (config v21,
    # PAS a la perte harmonique) -- alpha/beta recoivent un gradient ici,
    # question : VICReg casse-t-il l'effondrement de v21 (98.81% variance)
    # SANS detruire son Top-50 (25.3%) ?
    # v25 (2026-10-04) : branche de référence confirmée = v22c (harmonique
    # + VICReg, lambda_var=0.3) -- Top-K sémantique (k=20) le plus élevé de
    # toute la lignée (0.1333, cf. docs/DevPlan.md), devant v23/v24/v21.
    # Sommeil repris sur v22c avec le porteur corrigé (DREAM_K_MODES=1,
    # consensus Bertrand/Gémini du 2026-10-04 -- v23 utilisait k_modes=8,
    # jugé non physiologiquement fondé). Objectif du sommeil (Bertrand,
    # 2026-10-04) : régularisation à long terme -- lisser le paysage
    # énergétique en affaiblissant l'apprentissage des exemples porteurs
    # d'incohérence interne (gradients trop forts), favoriser des
    # attracteurs larges -- indépendant du choix de perte harmonique vs
    # cross-entropy.
    # v22c_lanczos (2026-10-05) : relance EXACTE de la config de référence
    # v22c (lambda_var=0.3, lambda_cov=0.1, gamma=0.54, sans sommeil) sur
    # le nouveau precompute Lanczos (remplace eigh, cf. _precompute_one_example)
    # -- mesure l'effet réel de ce changement sur la boucle d'entraînement.
    # v26_z_moins / v26_z_plus (2026-10-06) : test décisif demandé par
    # Bertrand/Gémini -- évolution hamiltonienne stochastique réelle
    # jusqu'au premier collapse (run_collapse_dynamics), remplace
    # superposed_mode_projection (statique, t=0). Comparaison directe à
    # v22c_lanczos (référence, 0.0533) ET entre les deux variantes.
    # z⁻ (état superposé pré-saut) lancé en premier, puis z⁺ (mode tiré
    # post-Born) enchaîné dans le même process -- cache de précompute
    # partagé, pas reconstruit deux fois.
    # Résultat (2026-10-06) : v26_z_moins et v26_z_plus battus par
    # v22c_lanczos (0.0133 contre 0.0533) -- cf. docs/DevPlan.md.
    # ⚠️ INVALIDÉ (2026-10-06, retour Gémini, confirmé en relisant le
    # code) : v26/v27 tournaient sur train_cached construit avec
    # full_eigvecs=False (troncature K_CACHE=16 modes de Lanczos/80) --
    # le docstring de build_cached_examples dit explicitement que c'est
    # INVALIDE_SI utilisé par une dynamique à évolution unitaire réelle
    # (run_collapse_dynamics en est une, contrairement à
    # superposed_mode_projection/dominant_mode_projection qui sont
    # statiques). Corrigé : train_cached construit maintenant avec
    # full_eigvecs=True (défaut) -- Lanczos limite déjà à M_LANCZOS=80
    # modes, le mur OOM qui motivait K_CACHE=16 datait d'avant Lanczos et
    # ne s'applique plus. Cache sur disque régénéré en conséquence.
    # v28_z_moins_sans_gamma / v28_z_moins_gamma (2026-10-06) : premier
    # test VALIDE de l'effet de Γ sur le taux de collapse moyen -- même
    # cache corrigé, seule variable isolée = use_gamma. z⁺ volontairement
    # omis de cette passe (déjà montré identique à z⁻ sur le cache
    # invalide -- à reprendre séparément si ce résultat se confirme ici).
    # Résultat (2026-10-06) : hausse transitoire du taux de collapse
    # (pic epoch 2, +14 pts) qui s'estompe -- Γ sature au plafond pour la
    # quasi-totalité des canaux (moyenne finale 4.64/5.0, cf. DevPlan.md).
    # v28_z_moins_sans_gamma reste la référence baseline (use_gamma=False
    # n'est pas affecté par le correctif ci-dessous, pas rejoué).
    # v29_z_moins_gamma (2026-10-07, correctif Gémini) : fuite passive
    # proportionnelle à eta_n (KAPPA_LEAK_GAMMA_D) remplace l'absence de
    # régularisation -- smoke-test à 500 et 72000 pas confirmé stable
    # (équilibre ~1.26±0.26, aucune saturation, contraste préservé entre
    # canaux). Mesure si Γ, maintenant stable au lieu de saturer, relève
    # réellement et DURABLEMENT le taux de collapse moyen.
    # v28_z_moins_sans_gamma (baseline, use_gamma=False) N'EST PAS
    # rejoué -- ce chemin ne passe jamais par GammaDState.update, donc
    # n'est pas affecté par le correctif ci-dessus ; résultat déjà
    # acquis (0.0133, epoch 7) réutilisé tel quel comme référence.
    # Résultat v29_z_moins_gamma (2026-10-07) : +10.3 points de collapse
    # moyen, DURABLE (pas de retombée, Γ final loin du plafond) -- mais
    # val acc totale = 0.0133, identique à la baseline (aucun gain).
    # v29_z_plus_gamma (2026-10-07, hypothèse Gémini) : z⁺ non rejoué --
    # déjà exécuté, résultat acquis (0.0200, 3/150 atteint dès l'epoch 0,
    # avant tout apprentissage réel -- artefact d'échantillon, pas un
    # signal, cf. docs/DevPlan.md). Hypothèse NON confirmée : z⁺ et z⁻
    # restent statistiquement indiscernables sous Γ stable.
    #
    # v30_ffn_only_static (2026-10-08, hypothèse Bertrand) : retour au
    # régime STATIQUE (t=0, superposed_mode_projection, comme v22c_lanczos)
    # mais avec `include_attn_mixer=False` -- retire le mélangeur
    # d'auto-attention (H_scores, quasi rang-1 non expliqué, cf.
    # docs/DevPlan.md 2026-10-04) du générateur spectral, w_total=w_ffn
    # seul. Isole UNE SEULE variable (présence du mélangeur), sans aucun
    # confondant de stochasticité (contrairement aux tests z⁻/z⁺) --
    # teste si cross_attn/interface_norm compensent mieux une dynamique
    # bâtie sur le FFN seul (jamais identifié comme pathologique) que sur
    # l'ensemble complet (référence connue : 0.0533). Cache séparé
    # (nouveau fichier, jamais mélangé avec le cache include_attn_mixer=
    # True) -- même recette que v22c (λ_var=0.3, λ_cov=0.1, γ=0.54,
    # defaults du module, sans sommeil).
    # v30_ffn_only_static déjà exécuté (résultat acquis : 0.0800, 12/150,
    # montée progressive et stable -- cf. docs/DevPlan.md). N'est PAS
    # rejoué ici -- cache dédié conservé (`cache_examples_ffn_only_n4000.pt`)
    # comme outil de diagnostic du FFN seul, pas comme direction
    # d'entraînement à poursuivre (recadrage de Bertrand, 2026-10-08 :
    # amputer le mélangeur forcerait à tout recommencer à sa
    # réintroduction -- l'amélioration doit cibler le COUPLE
    # attention/FFN, pas FFN seul).
    #
    # v31_relax_t* déjà exécuté -- résultat acquis : dégradation monotone
    # (0,0533 -> 0,0267 -> 0,0200 -> 0,0067), non rejoué ici, cf.
    # docs/DevPlan.md.
    #
    # v32_lexical_phase_static (2026-10-08, hypothèse Gémini/Bertrand
    # "hologramme") : rotation des Q/K EXISTANTS (poids inchangés) par
    # une table de phase lexicale FIXE, aléatoire, indépendante par
    # (mot, canal) -- cf. get_lexical_phase_table. Le spike synthétique
    # (DevPlan.md) a montré un effondrement massif du masquage
    # (var_frac 0,63-0,83 -> 0,25-0,43, similarité inter-phrases
    # 0,90-0,93 -> 0,19-0,32). Teste ici si cet effet se traduit en gain
    # d'accuracy réel, en régime STATIQUE (t=0, comme v22c_lanczos,
    # élimine tout confondant de dynamique temporelle) -- référence
    # connue : 0,0533. Cache séparé (nouveau fichier), même recette que
    # v22c (λ_var=0,3, λ_cov=0,1, γ=0,54, sans sommeil).
    lexphase_cache_path = "docs/results/cache_examples_lexphase_n4000.pt"
    if os.path.exists(lexphase_cache_path):
        print(f"Cache phase lexicale trouvé ({lexphase_cache_path}), rechargement...")
        lex_cache = torch.load(lexphase_cache_path)
        train_cached_lex, val_cached_lex = lex_cache["train_cached"], lex_cache["val_cached"]
    else:
        mask_generator_lex = torch.Generator().manual_seed(MASK_SEED)
        train_cached_lex, _ = build_cached_examples(embeddings, layer0, tokenizer, N_TRAIN, 0, mask_generator_lex,
                                                     full_eigvecs=False, use_lexical_phase=True,
                                                     dataset_config="wikitext-103-raw-v1")
        val_cached_lex, _ = build_cached_examples(embeddings, layer0, tokenizer, N_VAL, SEARCH_OFFSET, mask_generator_lex,
                                                   use_lexical_phase=True)
        if not val_cached_lex:
            raise RuntimeError("Corpus WikiText épuisé avant de trouver des exemples de validation (cache phase lexicale).")
        torch.save({"train_cached": train_cached_lex, "val_cached": val_cached_lex}, lexphase_cache_path)
        print(f"Cache phase lexicale sauvegardé ({lexphase_cache_path}).")

    # v33 (2026-10-09, correctif Gémini) : train_cached_lex (ci-dessus,
    # full_eigvecs=False) est valide pour v32 (projection statique t=0,
    # même famille que superposed_mode_projection) mais PAS pour une
    # relaxation t_relax>0 -- les 16 modes retenus le sont par
    # recouvrement de Born À t=0 ; rien ne garantit que ce sous-ensemble
    # reste pertinent une fois l'état évolué (l'évolution peut faire
    # émerger des modes exclus, précisément le genre d'interférence
    # qu'on cherche à mesurer). Cache séparé en base complète construit
    # ici, jamais confondu avec celui de v32.
    lexphase_full_cache_path = "docs/results/cache_examples_lexphase_full_n4000.pt"
    if os.path.exists(lexphase_full_cache_path):
        print(f"Cache phase lexicale (base complète) trouvé ({lexphase_full_cache_path}), rechargement...")
        lex_full_cache = torch.load(lexphase_full_cache_path)
        train_cached_lex_full, val_cached_lex_full = lex_full_cache["train_cached"], lex_full_cache["val_cached"]
    else:
        mask_generator_lex_full = torch.Generator().manual_seed(MASK_SEED)
        train_cached_lex_full, _ = build_cached_examples(embeddings, layer0, tokenizer, N_TRAIN, 0, mask_generator_lex_full,
                                                          use_lexical_phase=True, dataset_config="wikitext-103-raw-v1")
        val_cached_lex_full, _ = build_cached_examples(embeddings, layer0, tokenizer, N_VAL, SEARCH_OFFSET, mask_generator_lex_full,
                                                        use_lexical_phase=True)
        if not val_cached_lex_full:
            raise RuntimeError("Corpus WikiText épuisé avant de trouver des exemples de validation (cache phase lexicale, base complète).")
        torch.save({"train_cached": train_cached_lex_full, "val_cached": val_cached_lex_full}, lexphase_full_cache_path)
        print(f"Cache phase lexicale (base complète) sauvegardé ({lexphase_full_cache_path}).")

    # v32_lexical_phase_static (phase aléatoire) déjà exécuté -- 0,1000,
    # meilleur score de la série avant v34. v33_relax_lex_t* (relaxation
    # sous phase aléatoire) déjà exécuté -- t=0,5:0,0867, t=1,0:0,0067
    # (effondré, mécanisme non élucidé). Aucun des deux rejoué ici.
    #
    # v34_lexical_phase_structured_static (2026-10-09, "Petite Enfance",
    # contribution Gémini `Tokenisation_stellaire`) : remplace la table
    # de phase ALÉATOIRE par une table APPRISE (cohérence locale sur les
    # cooccurrences WikiText + dispersion anti-effondrement, cf.
    # scripts/train_lexical_phase_table.py -- trois corrections de
    # calibration successives avant d'obtenir un entraînement sain,
    # détail complet dans ce script). Régime STATIQUE (t=0, comme v32),
    # même recette (λ_var=0,3, λ_cov=0,1, γ=0,54) -- seule variable
    # isolée face à v32 : phase apprise vs aléatoire. Cache séparé.
    lexphase_struct_cache_path = "docs/results/cache_examples_lexphase_structured_n4000.pt"
    if os.path.exists(lexphase_struct_cache_path):
        print(f"Cache phase lexicale structurée trouvé ({lexphase_struct_cache_path}), rechargement...")
        lex_struct_cache = torch.load(lexphase_struct_cache_path)
        train_cached_struct, val_cached_struct = lex_struct_cache["train_cached"], lex_struct_cache["val_cached"]
    else:
        mask_generator_struct = torch.Generator().manual_seed(MASK_SEED)
        train_cached_struct, _ = build_cached_examples(embeddings, layer0, tokenizer, N_TRAIN, 0, mask_generator_struct,
                                                        full_eigvecs=False, use_lexical_phase=True, lexical_phase_structured=True,
                                                        dataset_config="wikitext-103-raw-v1")
        val_cached_struct, _ = build_cached_examples(embeddings, layer0, tokenizer, N_VAL, SEARCH_OFFSET, mask_generator_struct,
                                                      use_lexical_phase=True, lexical_phase_structured=True)
        if not val_cached_struct:
            raise RuntimeError("Corpus WikiText épuisé avant de trouver des exemples de validation (cache phase lexicale structurée).")
        torch.save({"train_cached": train_cached_struct, "val_cached": val_cached_struct}, lexphase_struct_cache_path)
        print(f"Cache phase lexicale structurée sauvegardé ({lexphase_struct_cache_path}).")

    best_acc_struct, best_epoch_struct = train_one_config_harmonic_vicreg(
        embeddings, layer0, word_emb_real, word_emb_imag, mask_token_id,
        train_cached_struct, val_cached_struct, "v34_lexical_phase_structured_static")
    print(f"\nv34_lexical_phase_structured_static : meilleur val acc (det)={best_acc_struct:.4f}  epoch={best_epoch_struct}")
    TIMER.report()

    print(f"\n\n=== Résumé comparatif ===")
    print(f"  v22c_lanczos (statique, t=0, mélangeur inclus)         : val acc (det) = 0.0533")
    print(f"  v30_ffn_only_static (statique, SANS mélangeur)         : val acc (det) = 0.0800 (diagnostic)")
    print(f"  v31_relax_t* (relaxation, SANS phase lex., 0.5/1.0/2.0): val acc (det) = 0.0267 / 0.0200 / 0.0067")
    print(f"  v32_lexical_phase_static (phase ALÉATOIRE, t=0)        : val acc (det) = 0.1000")
    print(f"  v33_relax_lex_t* (relaxation, phase alea., 0.5/1.0)    : val acc (det) = 0.0867 / 0.0067")
    print(f"  v34_lexical_phase_structured_static (phase APPRISE, t=0): val acc (det) = {best_acc_struct:.4f}")


if __name__ == "__main__":
    main()
