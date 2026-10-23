"""Expérience A (2026-10-10, proposée par Gémini, validée par Bertrand) --
capacité de rappel d'un réseau de Hopfield hermitien sur grille 10x10
(N=100), DÉCOUPLÉE de tout le pipeline NLP (pas d'embeddings BERT, pas de
tokenizer, pas de VICReg) -- isole la physique pure du moteur de mémoire
avant de retoucher à l'interface encodeur/décodeur.

Origine (Bertrand) : réévaluer les conditions d'évaluation -- la métrique
`val acc (det)` utilisée jusqu'ici mesure une capacité d'EXTRAPOLATION
(trouver le bon mot dans un ensemble de 30522 candidats sur des phrases
JAMAIS vues), pas une capacité de MÉMORISATION (rappel fiable de motifs
déjà stockés). Question posée : la mesure de qualité du rappel doit-elle
se faire au temps `t=0` (instantané), à un `t_relax` fixe, ou sur une
FENÊTRE temporelle -- jugée a priori la meilleure mesure par Bertrand,
confirmée ici empiriquement plutôt que supposée (on trace `m(t)` sur
toute la plage et on lit `t_opt`/la largeur de fenêtre directement).

PORTÉE: réutilise `build_n_pattern_weights` (déjà validé, `src/superposition/`)
  pour la construction hebbienne hermitienne -- seule nouveauté : le
  protocole de corruption/évolution/mesure d'overlap à cette échelle (N=100,
  P∈[5,150]) et le balayage de capacité.
INVALIDE_SI: confondu avec le test "transfert entre bassins" du
  2026-09-20 (`docs/DevPlan.md`) -- celui-là portait sur EXACTEMENT 2
  motifs stockés (P_B_max=1 trivial, aucune compétition). Ici P va
  jusqu'à 150 sur N=100 noeuds (au-delà de la capacité), régime où
  l'interférence entre motifs redevient le phénomène dominant -- pas le
  même test, pas le même artefact.
"""
import math

import torch

import sys
sys.path.insert(0, ".")
from src.superposition.patterns import build_n_pattern_weights

N_NODES = 100  # grille 10x10
T_MAX = 5.0
N_T_POINTS = 200
NOISE_SIGMA = 0.5  # écart-type du bruit de phase ajouté au motif cible avant rappel
P_VALUES = [5, 10, 20, 30, 50, 75, 100, 125, 150]
N_TRIALS_PER_P = 10  # moyenne sur plusieurs tirages de motifs + bruit, pas un seul essai


def generate_random_phasor_patterns(n_nodes, n_patterns, generator):
    """P motifs de phase 2D unitaires z_mu in C^n_nodes, |z_j|=1 (phaseurs
    purs sur le tore U(1)^n_nodes)."""
    theta = torch.rand(n_patterns, n_nodes, generator=generator) * 2 * math.pi
    return torch.complex(torch.cos(theta), torch.sin(theta))


def corrupt_pattern(pattern, sigma, generator):
    """Ajoute un bruit de phase gaussien independant par canal."""
    noise = torch.randn(pattern.shape[0], generator=generator) * sigma
    theta = torch.angle(pattern) + noise
    return torch.complex(torch.cos(theta), torch.sin(theta))


def overlap_curve(w, target_pattern, z0, t_values):
    """m(t) = (1/N)|<z_mu|z(t)>| sur toute la plage t_values, via UNE
    seule diagonalisation (eigh), réévaluée pour chaque t -- même principe
    que `deterministic_relax_projection` déjà utilisé ailleurs dans ce
    projet (construit une fois, évalué à tout t sans recoût cubique)."""
    n = w.shape[0]
    eigvals, eigvecs = torch.linalg.eigh(w)
    c0 = eigvecs.conj().T @ z0
    overlaps = []
    for t in t_values:
        c_t = c0 * torch.exp(-1j * eigvals * t)
        z_t = eigvecs @ c_t
        m_t = (target_pattern.conj() @ z_t).abs().item() / n
        overlaps.append(m_t)
    return overlaps


def measure_window(t_values, m_values, threshold_frac=0.5):
    """t_opt (pic), valeur au pic, et largeur de la fenêtre où m(t) reste
    au-dessus de `threshold_frac` du pic (mesure directe de la question
    de Bertrand : instantané vs t_relax fixe vs fenêtre)."""
    m_tensor = torch.tensor(m_values)
    peak_idx = m_tensor.argmax().item()
    peak_val = m_tensor[peak_idx].item()
    threshold = threshold_frac * peak_val
    above = (m_tensor >= threshold).nonzero(as_tuple=True)[0]
    t_opt = t_values[peak_idx]
    window_width = t_values[above[-1].item()] - t_values[above[0].item()] if len(above) > 0 else 0.0
    m_at_t0 = m_values[0]
    return t_opt, peak_val, window_width, m_at_t0


def run_capacity_sweep(n_nodes=N_NODES, p_values=P_VALUES, n_trials=N_TRIALS_PER_P,
                        noise_sigma=NOISE_SIGMA, t_max=T_MAX, n_t_points=N_T_POINTS, seed=0):
    t_values = [t_max * i / (n_t_points - 1) for i in range(n_t_points)]
    results = []
    for p in p_values:
        trial_t_opt, trial_peak, trial_window, trial_m0 = [], [], [], []
        for trial in range(n_trials):
            gen = torch.Generator().manual_seed(seed + p * 1000 + trial)
            patterns = generate_random_phasor_patterns(n_nodes, p, gen)
            w = build_n_pattern_weights(list(patterns), zero_diagonal=True) / n_nodes
            target = patterns[0]
            z0 = corrupt_pattern(target, noise_sigma, gen)
            m_values = overlap_curve(w, target, z0, t_values)
            t_opt, peak_val, window_width, m0 = measure_window(t_values, m_values)
            trial_t_opt.append(t_opt)
            trial_peak.append(peak_val)
            trial_window.append(window_width)
            trial_m0.append(m0)
        results.append({
            "P": p,
            "t_opt_mean": sum(trial_t_opt) / n_trials,
            "peak_mean": sum(trial_peak) / n_trials,
            "window_mean": sum(trial_window) / n_trials,
            "m_at_t0_mean": sum(trial_m0) / n_trials,
        })
    return results


def run_dissipative_recall(patterns, target_idx, z0, k0, gamma, dt_small, t_max, generator):
    """Expérience A', canal dissipatif (2026-10-10) -- ajoute le
    mécanisme de collapse endogène déjà validé ailleurs dans ce projet
    (`λ_saut(t)=K0·p_max(t)^γ`, Born, cf. `run_n_basin_endogenous_kana.py`,
    docs/DevPlan.md 2026-09-20) à l'évolution unitaire pure d'Expérience A
    -- SEULE façon, déjà établie qualitativement (protocole Leggett-Garg),
    de faire converger le système vers un attracteur mémorisé plutôt que
    de maintenir indéfiniment la superposition.

    `p_max(t) = max_μ |⟨z_μ|z(t)⟩|² / N²` (recouvrement de Born normalisé
    avec CHAQUE motif stocké, pas seulement la cible -- le système ne
    "triche" pas, il collapse sur celui qu'il reconnaît le mieux, pas
    forcément le bon). Au saut : tirage de Born pondéré par ces
    recouvrements, collapse z(t) <- motif tiré (rappel = s'installer
    exactement dans l'attracteur, interprétation standard Hopfield).

    Retourne (collapsed, correct, t_collapse) -- `correct` = le motif
    tiré est bien `patterns[target_idx]` (le motif corrompu à l'origine
    du rappel). Timeout (`collapsed=False`) compté comme incorrect par
    convention (vue honnête, cf. `train_cross_attention_interface.py`,
    discussion `acc_totale`)."""
    n = z0.shape[0]
    p = patterns.shape[0]
    w = build_n_pattern_weights(list(patterns), zero_diagonal=True) / n
    eigvals, eigvecs = torch.linalg.eigh(w)

    def apply_phase(z, dt):
        c = eigvecs.conj().T @ z
        c = c * torch.exp(-1j * eigvals * dt)
        return eigvecs @ c

    z = z0.clone()
    t_elapsed = 0.0
    while t_elapsed < t_max:
        z = apply_phase(z, dt_small)
        t_elapsed += dt_small
        overlaps_sq = (patterns.conj() @ z).abs() ** 2 / (n ** 2)  # (P,)
        p_max = overlaps_sq.max().item()
        rate = k0 * (p_max ** gamma)
        p_jump = 1.0 - math.exp(-rate * dt_small) if rate > 0 else 0.0
        if p_jump > 0 and torch.rand((), generator=generator).item() < p_jump:
            probs = overlaps_sq / overlaps_sq.sum().clamp(min=1e-12)
            drawn_idx = torch.multinomial(probs, 1, generator=generator).item()
            return True, drawn_idx == target_idx, t_elapsed
    return False, False, None


def run_dissipative_capacity_sweep(n_nodes=N_NODES, p_values=P_VALUES, n_trials=N_TRIALS_PER_P,
                                    noise_sigma=NOISE_SIGMA, k0=1.0, gamma=8.0, dt_small=0.05, t_max=20.0, seed=0):
    results = []
    for p in p_values:
        n_correct, n_collapsed, n_total = 0, 0, n_trials
        for trial in range(n_trials):
            gen = torch.Generator().manual_seed(seed + p * 1000 + trial)
            patterns = generate_random_phasor_patterns(n_nodes, p, gen)
            target_idx = 0
            z0 = corrupt_pattern(patterns[target_idx], noise_sigma, gen)
            collapsed, correct, t_collapse = run_dissipative_recall(
                patterns, target_idx, z0, k0, gamma, dt_small, t_max, gen)
            if collapsed:
                n_collapsed += 1
            if correct:
                n_correct += 1
        results.append({
            "P": p,
            "acc_totale": n_correct / n_total,  # timeout = incorrect, vue honnête
            "acc_sur_collapses": n_correct / n_collapsed if n_collapsed else float("nan"),
            "taux_collapse": n_collapsed / n_total,
        })
    return results


def barycentric_grid(step=0.1):
    """Grille de coefficients (a,b,c) non négatifs, a+b+c=1, pas `step`
    (ex. step=0.1 -> 66 points) -- paramétrise un mélange linéaire convexe
    de 3 motifs."""
    n_steps = round(1.0 / step)
    points = []
    for i in range(n_steps + 1):
        for j in range(n_steps + 1 - i):
            k = n_steps - i - j
            points.append((i * step, j * step, k * step))
    return points


def run_dissipative_selection_precomputed(patterns, eigvals, eigvecs, z0, k0, gamma, dt_small, t_max, generator):
    """Expérience B (2026-10-10) -- variante de `run_dissipative_recall`
    SANS cible privilégiée : retourne l'indice du motif effectivement tiré
    au moment du collapse (ou `None` en timeout). `eigvals`/`eigvecs`
    précalculés une fois par appelant (ne dépendent que des motifs stockés,
    pas de `z0`) -- évite de rediagonaliser `W` à chaque point de la grille
    de mélange, les motifs restant fixes sur tout le balayage.

    PORTÉE: construit la mesure de sélection nécessaire pour un diagramme
    de phase (quel attracteur gagne pour un état initial en mélange
    linéaire de plusieurs motifs appris) -- remplace la corruption par
    bruit de phase gaussien (`corrupt_pattern`) de l'Expérience A' par une
    ambiguïté structurée (superposition d'autres figures déjà apprises),
    en réponse à la question de Bertrand sur la nature du "bruit"."""
    n = z0.shape[0]

    def apply_phase(z, dt):
        c = eigvecs.conj().T @ z
        c = c * torch.exp(-1j * eigvals * dt)
        return eigvecs @ c

    z = z0.clone()
    t_elapsed = 0.0
    while t_elapsed < t_max:
        z = apply_phase(z, dt_small)
        t_elapsed += dt_small
        overlaps_sq = (patterns.conj() @ z).abs() ** 2 / (n ** 2)
        p_max = overlaps_sq.max().item()
        rate = k0 * (p_max ** gamma)
        p_jump = 1.0 - math.exp(-rate * dt_small) if rate > 0 else 0.0
        if p_jump > 0 and torch.rand((), generator=generator).item() < p_jump:
            probs = overlaps_sq / overlaps_sq.sum().clamp(min=1e-12)
            drawn_idx = torch.multinomial(probs, 1, generator=generator).item()
            return drawn_idx, t_elapsed
    return None, None


def run_mixture_selection_diagram(n_nodes=N_NODES, n_components=3, n_trials=20,
                                   k0=500.0, gamma=8.0, dt_small=0.05, t_max=20.0,
                                   step=0.1, seed=0):
    """Expérience B -- diagramme de phase de sélection sur mélange linéaire
    de motifs appris (2026-10-10, proposé par Bertrand en remplacement du
    bruit gaussien pour tester la discrimination entre figures connues,
    pas seulement la résistance à un bruit non structuré).

    P=`n_components` motifs stockés SEULS (pas de compétiteurs
    supplémentaires -- teste la discrimination la plus simple d'abord),
    état initial = combinaison convexe `z0=Σ wᵢ·ξᵢ` normalisée, `(w₁,...,
    w_{n})` balayés sur une grille barycentrique (`barycentric_grid`).
    Pour chaque point, `n_trials` tirages indépendants du processus de
    collapse (seule source de hasard -- motifs et mélange fixes) ;
    rapporte la fraction de sélection de chaque motif et le taux de
    timeout.

    PORTÉE: `n_components=3` seulement (grille 2-simplexe, visualisable).
    INVALIDE_SI: confondu avec l'Expérience A' (corruption par bruit de
    phase gaussien d'un seul motif cible) -- ici aucun bruit non structuré
    n'est ajouté, l'ambiguïté vient uniquement du mélange de motifs déjà
    appris."""
    assert n_components == 3, "grille barycentrique 2D seulement pour l'instant"
    gen_base = torch.Generator().manual_seed(seed)
    patterns = generate_random_phasor_patterns(n_nodes, n_components, gen_base)
    w = build_n_pattern_weights(list(patterns), zero_diagonal=True) / n_nodes
    eigvals, eigvecs = torch.linalg.eigh(w)

    grid = barycentric_grid(step=step)
    results = []
    for (a, b, c) in grid:
        z0 = a * patterns[0] + b * patterns[1] + c * patterns[2]
        z0 = z0 / z0.norm() * math.sqrt(n_nodes)  # convention du projet : norme sqrt(N), cf. motifs stockés (phaseurs unitaires)
        counts = [0, 0, 0]
        n_timeout = 0
        for trial in range(n_trials):
            gen = torch.Generator().manual_seed(
                seed + 1_000_000 + round(a * 100) * 10_000 + round(b * 100) * 100 + trial)
            drawn_idx, t_collapse = run_dissipative_selection_precomputed(
                patterns, eigvals, eigvecs, z0, k0, gamma, dt_small, t_max, gen)
            if drawn_idx is None:
                n_timeout += 1
            else:
                counts[drawn_idx] += 1
        results.append({
            "a": a, "b": b, "c": c,
            "p_select_0": counts[0] / n_trials,
            "p_select_1": counts[1] / n_trials,
            "p_select_2": counts[2] / n_trials,
            "p_timeout": n_timeout / n_trials,
        })
    return results


class KAnaHomeostatic:
    """État homéostatique pour `K0` (urgence du canal dissipatif,
    2026-10-10) -- adapté directement de `GammaDState`
    (`train_cross_attention_interface.py`, 2026-10-06/07 : cible, fuite
    proportionnelle à `eta_n`, pas de rétropropagation) en réponse à la
    critique méthodologique de Gémini sur l'Expérience A' : `k0=500`
    n'avait été choisi que par balayage manuel pour forcer le saut dans
    la fenêtre impartie, pas dérivé d'un principe. Remplace le balayage
    par un ajustement EN LIGNE : `k0` (en espace log, `k0` variant sur
    plusieurs ordres de grandeur) monte quand le système timeout trop
    souvent (pression vers la décision), redescend par une fuite
    proportionnelle sinon -- même structure que la mise à jour de Γ
    (`vec += eta_n·(cible - p_d - kappa·vec)`), avec le signal de
    rétroaction = indicateur de timeout (0 ou 1) au lieu de `p_d`, et la
    cible = taux de timeout TOLÉRÉ (pas zéro -- un taux cible non nul
    laisse `k0` se stabiliser plutôt que diverger vers l'infini).

    PORTÉE: un seul scalaire `log_k0` (pas de structure par canal,
    contrairement à Γ∈R^128 -- ce montage Hopfield-jouet n'a pas
    d'analogue aux 128 canaux de l'interface NLP, juste un rapport
    urgence/sélectivité global).
    INVALIDE_SI: utilisé sans réinitialisation entre deux valeurs de `P`
      très différentes -- `log_k0` doit repartir d'un état frais par `P`
      pour mesurer sa propre vitesse de convergence (sinon on mesure la
      mémoire du run précédent, pas l'auto-calibration)."""

    def __init__(self, log_k0_init=0.0, timeout_cible=0.05, eta_0=0.3, eta_min=0.02,
                 eta_tau=20.0, kappa_leak=0.05, log_k0_max=10.0):
        self.log_k0 = log_k0_init
        self.timeout_cible = timeout_cible
        self.eta_0, self.eta_min, self.eta_tau = eta_0, eta_min, eta_tau
        self.kappa_leak = kappa_leak
        self.log_k0_max = log_k0_max
        self.n_exposures = 0

    @property
    def k0(self):
        return math.exp(self.log_k0)

    def update(self, timed_out):
        eta_n = self.eta_min + (self.eta_0 - self.eta_min) * math.exp(-self.n_exposures / self.eta_tau)
        signal = 1.0 if timed_out else 0.0
        self.log_k0 = max(0.0, min(self.log_k0_max,
            self.log_k0 + eta_n * (signal - self.timeout_cible - self.kappa_leak * self.log_k0)))
        self.n_exposures += 1


def run_homeostatic_trace(n_nodes=N_NODES, p=150, n_trials=N_TRIALS_PER_P,
                           noise_sigma=NOISE_SIGMA, gamma=8.0, dt_small=0.05, t_max=20.0,
                           seed=0, timeout_cible=0.05, k0_init=1.0):
    """Trace essai-par-essai d'un run homéostatique à `P` fixe (2026-10-10,
    demande de Bertrand -- visualiser le FONCTIONNEMENT du mécanisme, pas
    seulement son résultat agrégé). Retourne une liste de `n_trials`
    dicts `{trial, k0, collapsed, correct}` -- `k0` est la valeur d'ÉTAT
    AVANT l'essai (seule des trois quantités définie ponctuellement sur
    l'axe « indice d'essai » -- `collapsed`/`correct` sont des événements
    binaires par essai, pas des taux ; les agréger en taux lissés
    (fenêtre glissante) est la responsabilité de l'appelant/du code de
    tracé, pas de cette fonction.

    `k0_init` (2026-10-10, démarrage à chaud) -- remplace le démarrage à
    froid par défaut (`k0=1,0`) par une valeur initiale différente, ex.
    dérivée par régression d'une trace homéostatique observée sur un `P`
    plus difficile -- la rétroaction normale continue de s'appliquer
    ENSUITE (hybride amorce+adaptation, pas un calendrier figé)."""
    state = KAnaHomeostatic(timeout_cible=timeout_cible, log_k0_init=math.log(max(k0_init, 1e-6)))
    trace = []
    for trial in range(n_trials):
        gen = torch.Generator().manual_seed(seed + p * 1000 + trial)
        patterns = generate_random_phasor_patterns(n_nodes, p, gen)
        target_idx = 0
        z0 = corrupt_pattern(patterns[target_idx], noise_sigma, gen)
        k0_before = state.k0
        collapsed, correct, t_collapse = run_dissipative_recall(
            patterns, target_idx, z0, k0_before, gamma, dt_small, t_max, gen)
        state.update(timed_out=not collapsed)
        trace.append({"trial": trial, "k0": k0_before, "collapsed": collapsed, "correct": correct})
    return trace


def run_dissipative_capacity_sweep_homeostatic(n_nodes=N_NODES, p_values=P_VALUES, n_trials=N_TRIALS_PER_P,
                                                noise_sigma=NOISE_SIGMA, gamma=8.0, dt_small=0.05, t_max=20.0,
                                                seed=0, timeout_cible=0.05, k0_init=1.0):
    """Variante de `run_dissipative_capacity_sweep` où `k0` n'est plus
    fixé en dur mais piloté par `KAnaHomeostatic`, réinitialisé à chaque
    `P` (cf. INVALIDE_SI ci-dessus) -- teste si l'auto-calibration
    converge seule vers une zone productive, sans balayage manuel
    préalable. `k0_init` -- cf. `run_homeostatic_trace` (démarrage à
    chaud optionnel, 2026-10-10)."""
    results = []
    for p in p_values:
        trace = run_homeostatic_trace(n_nodes, p, n_trials, noise_sigma, gamma, dt_small, t_max, seed, timeout_cible, k0_init)
        k0_trace = [t["k0"] for t in trace]
        n_collapsed = sum(1 for t in trace if t["collapsed"])
        n_correct = sum(1 for t in trace if t["correct"])
        n_total = n_trials
        results.append({
            "P": p,
            "acc_totale": n_correct / n_total,
            "acc_sur_collapses": n_correct / n_collapsed if n_collapsed else float("nan"),
            "taux_collapse": n_collapsed / n_total,
            "k0_initial": k0_trace[0],
            "k0_final": k0_trace[-1],
            "k0_trace": k0_trace,
        })
    return results


def delta_E(z0, w):
    """Dispersion d'énergie de `z0` sous l'hamiltonien `w` (2026-10-10,
    proposition Gémini) -- ΔE=‖(W-⟨E⟩I)z0‖/‖z0‖, `⟨E⟩=⟨z0|W z0⟩/‖z0‖²`.
    Mesure LOCALE (ne dépend que de `z0` et `w`, jamais de `P`/`N`
    explicitement) -- un état propre pur de `w` donne ΔE=0 (stationnaire,
    aucune urgence), une superposition de modes d'énergies différentes
    donne ΔE>0 (Mandelstam-Tamm : borne le temps de décorrélation).

    PORTÉE: usage PONCTUEL à `t=0` pour calibrer une amorce `k0_init`,
    PAS comme signal continu pendant la trajectoire -- ΔE(z(t)) est
    CONSERVÉ sous l'évolution unitaire générée par `w` lui-même (déjà
    établi, `docs/DevPlan.md`, 2026-09-20, section "Vers un signal de
    collapse réellement interne" -- `ΔE²(ψ)` y est trouvé structurellement
    figé comme signal dynamique). Ce n'est pas une contradiction : la
    conservation est justement ce qui rend une mesure unique à `t=0`
    valide pour toute la trajectoire."""
    n = z0.norm() ** 2
    wz0 = w @ z0
    e_mean = (z0.conj() @ wz0).real / n
    dev = wz0 - e_mean * z0
    return (dev.norm() / z0.norm()).item()


def run_mixture_selection_diagram_homeostatic(n_nodes=N_NODES, n_components=3, n_trials=30,
                                               gamma=8.0, dt_small=0.05, t_max=20.0,
                                               step=0.1, seed=0, timeout_cible=0.05, k0_init=1.0,
                                               k0_init_beta=None):
    """Variante homéostatique de `run_mixture_selection_diagram`
    (2026-10-10, demande de Bertrand -- même diagramme de phase, mais
    `k0` piloté par `KAnaHomeostatic` plutôt que fixé à 500, pour
    cohérence avec le mécanisme adopté pour l'Expérience A'). `k0` est
    RÉINITIALISÉ à chaque point de grille (même convention que
    `run_dissipative_capacity_sweep_homeostatic` -- chaque point du
    simplexe est traité comme une tâche propre, `n_trials` essais pour
    converger, pas de mémoire inter-points). `k0_init` -- démarrage à
    chaud optionnel (cf. `run_homeostatic_trace`), défaut `1,0` =
    démarrage à froid inchangé. `k0_init_beta` -- si fourni, REMPLACE
    `k0_init` par une amorce LOCALE `k0_init=k0_init_beta*ΔE(z0)`
    recalculée à chaque point de grille (cf. `delta_E` ci-dessus)."""
    assert n_components == 3, "grille barycentrique 2D seulement pour l'instant"
    gen_base = torch.Generator().manual_seed(seed)
    patterns = generate_random_phasor_patterns(n_nodes, n_components, gen_base)
    w = build_n_pattern_weights(list(patterns), zero_diagonal=True) / n_nodes
    eigvals, eigvecs = torch.linalg.eigh(w)

    grid = barycentric_grid(step=step)
    results = []
    for (a, b, c) in grid:
        z0 = a * patterns[0] + b * patterns[1] + c * patterns[2]
        z0 = z0 / z0.norm() * math.sqrt(n_nodes)
        point_k0_init = k0_init_beta * delta_E(z0, w) if k0_init_beta is not None else k0_init
        state = KAnaHomeostatic(timeout_cible=timeout_cible, log_k0_init=math.log(max(point_k0_init, 1e-6)))
        counts = [0, 0, 0]
        n_timeout = 0
        k0_trace = []
        for trial in range(n_trials):
            gen = torch.Generator().manual_seed(
                seed + 1_000_000 + round(a * 100) * 10_000 + round(b * 100) * 100 + trial)
            k0_trace.append(state.k0)
            drawn_idx, t_collapse = run_dissipative_selection_precomputed(
                patterns, eigvals, eigvecs, z0, state.k0, gamma, dt_small, t_max, gen)
            state.update(timed_out=(drawn_idx is None))
            if drawn_idx is None:
                n_timeout += 1
            else:
                counts[drawn_idx] += 1
        results.append({
            "a": a, "b": b, "c": c,
            "p_select_0": counts[0] / n_trials,
            "p_select_1": counts[1] / n_trials,
            "p_select_2": counts[2] / n_trials,
            "p_timeout": n_timeout / n_trials,
            "k0_final": k0_trace[-1],
            "k0_init_point": point_k0_init,
        })
    return results


def run_dissipative_capacity_sweep_scheduled(n_nodes=N_NODES, p_values=P_VALUES, n_trials=N_TRIALS_PER_P,
                                              noise_sigma=NOISE_SIGMA, gamma=8.0, dt_small=0.05, t_max=20.0,
                                              seed=0, k0_schedule_fn=None):
    """Ablation en BOUCLE OUVERTE (2026-10-10, demande de Bertrand) --
    remplace la rétroaction homéostatique de `KAnaHomeostatic` (qui réagit
    au timeout observé) par un calendrier déterministe `k0=k0_schedule_fn
    (trial)`, dérivé par régression de la trace homéostatique déjà
    observée (`docs/results/homeostatic_trace_P150_2026-10-10.json`) --
    AUCUNE rétroaction sur le résultat de l'essai, seulement une fonction
    de l'indice d'essai. Teste si la forme de la courbe suffit à elle
    seule à reproduire le comportement, sans le mécanisme de rétroaction
    qui l'a produite.

    PORTÉE: `k0_schedule_fn` réutilisé TEL QUEL pour chaque `P` de
    `p_values` (pas réajusté par `P`) -- teste explicitement si un
    calendrier dérivé d'UN SEUL `P` (150, le plus difficile) transfère ou
    non aux autres `P`, contrairement à l'auto-calibration homéostatique
    qui s'adapte nativement à chaque `P`."""
    results = []
    for p in p_values:
        n_correct, n_collapsed, n_total = 0, 0, n_trials
        for trial in range(n_trials):
            gen = torch.Generator().manual_seed(seed + p * 1000 + trial)
            patterns = generate_random_phasor_patterns(n_nodes, p, gen)
            target_idx = 0
            z0 = corrupt_pattern(patterns[target_idx], noise_sigma, gen)
            k0 = max(1e-6, k0_schedule_fn(trial))
            collapsed, correct, t_collapse = run_dissipative_recall(
                patterns, target_idx, z0, k0, gamma, dt_small, t_max, gen)
            if collapsed:
                n_collapsed += 1
            if correct:
                n_correct += 1
        results.append({
            "P": p,
            "acc_totale": n_correct / n_total,
            "acc_sur_collapses": n_correct / n_collapsed if n_collapsed else float("nan"),
            "taux_collapse": n_collapsed / n_total,
        })
    return results


def run_dissipative_capacity_sweep_deltaE(n_nodes=N_NODES, p_values=P_VALUES, n_trials=N_TRIALS_PER_P,
                                           noise_sigma=NOISE_SIGMA, gamma=8.0, dt_small=0.05, t_max=20.0,
                                           seed=0, beta=31.6602):
    """Version la plus radicale de l'amorce ΔE (2026-10-10, proposition
    Gémini) -- `k0=beta*ΔE(z0)` recalculé fraîchement à CHAQUE ESSAI à
    partir du `z0` corrompu réel de cet essai, SANS aucune rétroaction
    homéostatique (pas d'état `KAnaHomeostatic`, pas de mémoire
    inter-essais) -- teste si une urgence purement endogène et locale
    suffit à elle seule, sans aucun mécanisme d'apprentissage."""
    results = []
    for p in p_values:
        n_correct, n_collapsed, n_total = 0, 0, n_trials
        for trial in range(n_trials):
            gen = torch.Generator().manual_seed(seed + p * 1000 + trial)
            patterns = generate_random_phasor_patterns(n_nodes, p, gen)
            target_idx = 0
            z0 = corrupt_pattern(patterns[target_idx], noise_sigma, gen)
            w = build_n_pattern_weights(list(patterns), zero_diagonal=True) / n_nodes
            k0 = max(1e-6, beta * delta_E(z0, w))
            collapsed, correct, t_collapse = run_dissipative_recall(
                patterns, target_idx, z0, k0, gamma, dt_small, t_max, gen)
            if collapsed:
                n_collapsed += 1
            if correct:
                n_correct += 1
        results.append({
            "P": p,
            "acc_totale": n_correct / n_total,
            "acc_sur_collapses": n_correct / n_collapsed if n_collapsed else float("nan"),
            "taux_collapse": n_collapsed / n_total,
        })
    return results


def run_scheduled_trace(n_nodes=N_NODES, p=150, n_trials=N_TRIALS_PER_P,
                         noise_sigma=NOISE_SIGMA, gamma=8.0, dt_small=0.05, t_max=20.0,
                         seed=0, k0_schedule_fn=None):
    """Trace essai-par-essai d'un calendrier en boucle ouverte (2026-10-10,
    pendant pour `run_homeostatic_trace` -- même format de sortie,
    `{trial,k0,collapsed,correct}`), pour comparaison visuelle directe sur
    les mêmes figures. `k0=k0_schedule_fn(trial)`, aucune rétroaction."""
    trace = []
    for trial in range(n_trials):
        gen = torch.Generator().manual_seed(seed + p * 1000 + trial)
        patterns = generate_random_phasor_patterns(n_nodes, p, gen)
        target_idx = 0
        z0 = corrupt_pattern(patterns[target_idx], noise_sigma, gen)
        k0 = max(1e-6, k0_schedule_fn(trial))
        collapsed, correct, t_collapse = run_dissipative_recall(
            patterns, target_idx, z0, k0, gamma, dt_small, t_max, gen)
        trace.append({"trial": trial, "k0": k0, "collapsed": collapsed, "correct": correct})
    return trace


def run_deltaE_trace(n_nodes=N_NODES, p=150, n_trials=N_TRIALS_PER_P,
                      noise_sigma=NOISE_SIGMA, gamma=8.0, dt_small=0.05, t_max=20.0,
                      seed=0, beta=31.6602):
    """Trace essai-par-essai de l'amorce ΔE pure (2026-10-10, pendant pour
    `run_homeostatic_trace` -- même format de sortie), `k0=beta*ΔE(z0)`
    recalculé à chaque essai, aucune rétroaction."""
    trace = []
    for trial in range(n_trials):
        gen = torch.Generator().manual_seed(seed + p * 1000 + trial)
        patterns = generate_random_phasor_patterns(n_nodes, p, gen)
        target_idx = 0
        z0 = corrupt_pattern(patterns[target_idx], noise_sigma, gen)
        w = build_n_pattern_weights(list(patterns), zero_diagonal=True) / n_nodes
        k0 = max(1e-6, beta * delta_E(z0, w))
        collapsed, correct, t_collapse = run_dissipative_recall(
            patterns, target_idx, z0, k0, gamma, dt_small, t_max, gen)
        trace.append({"trial": trial, "k0": k0, "collapsed": collapsed, "correct": correct})
    return trace


if __name__ == "__main__":
    print(f"Balayage de capacité -- N={N_NODES}, bruit de phase sigma={NOISE_SIGMA}, "
          f"{N_TRIALS_PER_P} essais par P\n")
    print(f"{'P':>5}  {'P/N':>6}  {'t_opt moyen':>12}  {'pic m(t) moyen':>15}  "
          f"{'largeur fenetre':>16}  {'m(t=0) moyen':>13}")
    results = run_capacity_sweep()
    for r in results:
        print(f"{r['P']:>5}  {r['P']/N_NODES:>6.2f}  {r['t_opt_mean']:>12.4f}  "
              f"{r['peak_mean']:>15.4f}  {r['window_mean']:>16.4f}  {r['m_at_t0_mean']:>13.4f}")
