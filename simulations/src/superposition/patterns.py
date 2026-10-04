"""Construction du réseau hermitien à partir de motifs mémorisés.

Sous-track « Superposition Leggett-Garg » (cf. `docs/DevPlan.md`, section
dédiée) — régime unitaire cohérent (`γ=0`), distinct de la dynamique
dissipative de `src/hermitian`/`src/hopfield`.

Représentation : `torch.complex64` natif (pas la paire réel/imag utilisée
dans `src/hermitian`) — ce module ne participe à aucune boucle
d'entraînement BF16, la contrainte qui motivait la paire réel/imag ne
s'applique pas ici.
"""

import torch


def build_n_pattern_weights(
    patterns: list[torch.Tensor], zero_diagonal: bool = True
) -> torch.Tensor:
    """W = Σᵢ ξⁱξⁱ† (stockage hebbien complexe, `N` motifs quelconques),
    généralisation de `build_two_pattern_weights`. Hermitien par
    construction pour tout `N`.

    PORTÉE: tester la superposition/collapse entre bassins de poids
      hebbien **égal** — tous les motifs stockés avec la même norme,
      par construction.
    INVALIDE_SI: utilisé pour représenter une asymétrie d'énergie
      classique réelle entre bassins (ex. un test de type « effet
      tunnel ») — ce stockage efface l'écart d'énergie réel entre motifs
      avant même de commencer : `P_B_max=1` exactement dès que le
      recouvrement est non nul, indépendamment de toute barrière
      classique (artefact de construction identifié le 2026-09-20,
      `docs/DevPlan.md` — corrélation gap classique/vitesse de transfert
      mesurée `r=-0,058`, nulle). Pour une vraie asymétrie, pondérer le
      stockage ou discrétiser directement le paysage d'énergie (piste
      tight-binding, même section).
    """
    w = None
    for pattern in patterns:
        pattern = pattern.to(torch.complex64)
        term = torch.outer(pattern, pattern.conj())
        w = term if w is None else w + term
    if zero_diagonal:
        w = w - torch.diag(torch.diagonal(w))
    return w


def build_two_pattern_weights(
    pattern1: torch.Tensor, pattern2: torch.Tensor, zero_diagonal: bool = True
) -> torch.Tensor:
    """W = ξ¹ξ¹† + ξ²ξ²† (stockage hebbien complexe), hermitien par construction.

    `zero_diagonal=True` (par défaut) : impose Wᵢᵢ=0, hypothèse standard de
    Hopfield. `zero_diagonal=False` : garde le self-couplage — piste notée
    dans `docs/DevPlan.md` pour discriminer non-classicité locale (nœud)
    vs relationnelle (couplage), enfreint volontairement le modèle Hopfield
    standard.
    """
    pattern1 = pattern1.to(torch.complex64)
    pattern2 = pattern2.to(torch.complex64)
    w = torch.outer(pattern1, pattern1.conj()) + torch.outer(pattern2, pattern2.conj())
    if zero_diagonal:
        w = w - torch.diag(torch.diagonal(w))
    return w


def global_axis(pattern1: torch.Tensor, pattern2: torch.Tensor) -> torch.Tensor:
    """Axe de `Q_global` : direction séparant les deux motifs concurrents,
    normalisée. `P₊ = |a⟩⟨a|` sélectionne « penche vers ξ¹ », `P₋ = I−P₊`
    le reste (cf. `docs/DevPlan.md`)."""
    diff = (pattern1 - pattern2).to(torch.complex64)
    return diff / diff.norm()


def local_axis(pattern1: torch.Tensor, pattern2: torch.Tensor, node: int) -> torch.Tensor:
    """Axe de `Q_i` pour le nœud `node` : vecteur nul partout sauf à la
    position `node`, où il porte la phase de `ξ¹ᵢ−ξ²ᵢ` (module 1).

    Simplification actée (cf. `docs/DevPlan.md`) : dans la représentation
    phasor scalaire (un seul espace de Hilbert composite `C^nN`, pas un
    produit tensoriel de sous-espaces par nœud), il n'existe pas de notion
    native de « mesure d'un sous-système ». Ce choix reste une mesure
    projective légitime sur l'espace complet (`P₊+P₋=I`), mais interprétée
    comme un test *local* au nœud plutôt qu'un test *de sous-système*
    rigoureux au sens de l'intrication (réservé au modèle qubit de
    l'Objectif 2, non implémenté ici).

    PORTÉE: test `Q_i` local dans la représentation phasor scalaire
      (espace de Hilbert composite unique, pas de produit tensoriel
      par nœud).
    INVALIDE_SI: interprété comme une vraie mesure de sous-système au
      sens de l'intrication quantique (nécessiterait le modèle qubit de
      l'Objectif 2, jamais implémenté) — ne pas citer comme test
      d'intrication rigoureux.
    """
    pattern1 = pattern1.to(torch.complex64)
    pattern2 = pattern2.to(torch.complex64)
    diff_i = pattern1[node] - pattern2[node]
    axis = torch.zeros_like(pattern1)
    if torch.abs(diff_i) > 1e-12:
        axis[node] = diff_i / torch.abs(diff_i)
    else:
        axis[node] = 1.0
    return axis
