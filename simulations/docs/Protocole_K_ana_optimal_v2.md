# K_ana optimal — mode opératoire v2

> **Revue du 2026-12-29** (`Revue_protocoles_2026-12-29.md`) : C1 dérivable ; C3 est un contrôle (ablation) ; C4 et veto sont vides (c* = 100).

Rédigé le 2026-12-27. **Statut : validé par Bertrand le 2026-12-27. Aucune série lancée.**
Commité, ce document vaut préenregistrement et remplace `Protocole_K_ana_optimal.md` (v1),
conservé tel quel pour l'historique. Aucune donnée de la série n'a été produite sous la v1.

## Pourquoi une v2

La phase linéaire avec sauts, jusqu'au premier saut, équivaut à une seule mesure (POVM) sur l'indice ψ₀. La réussite
moyenne pour départager A de A′ est donc bornée par Helstrom (environ 0,76 à δ = 0,6, indices exacts). En v1,
les sauts sur motifs orthogonalisés (option A) atteignent déjà cette borne par la mesure immédiate : C1 ne pouvait
être rempli qu'en favorisant A′ aux dépens de A.

## 1. Question

> **Question A (testée ici).** Quand les questions posées se recouvrent (sauts sur les motifs bruts ξ_p, non
> orthogonaux), un temps d'exploration fixé par K_ana permet-il de répondre mieux que la décision immédiate, donc de
> se rapprocher de la borne de Helstrom ?
>
> **Question B (hors de ce protocole).** Quand les sauts ne regardent qu'**une partie** du système, le temps
> d'exploration permet-il à H₀ d'y amener une information présente ailleurs dans l'indice ψ₀ ?
>
> **Ce qu'aucune version ne peut faire** : dépasser la borne de Helstrom calculée sur les indices eux-mêmes.

**Le plafond d'environ 0,76 est propre à ce jouet** : deux motifs fortement recouverts (|⟨A|A′⟩|² ≈ 0,74), qui ne
diffèrent que par un mode de détail. Ce n'est pas une limite du cadre général. En grande dimension, des motifs appris
indépendamment sont quasi orthogonaux et la borne tend vers 1 ; des concepts proches peuvent en revanche y rester
recouverts. Avec des motifs orthogonaux et un indice complet, la mesure immédiate adaptée répond déjà. L'enjeu de K_ana y
porterait sur l'exploration avant la mesure (indice partiel, sauts locaux) : c'est une hypothèse, **non testée ici**.

La question A ne teste pas la question B. Elle fera l'objet d'un protocole distinct.

### Ce qui ne serait pas une preuve

- La cloche seule : à K_ana trop faible rien n'est tranché avant T, ce qui fait baisser la courbe par construction.
- Le déplacement de l'optimum en 1/τ : identité d'échelle, utilisée comme test.
- Un optimum sans échéance : T est fixé d'avance.

## 2. Système

Plaque de l'oracle 9, 144 modes (m, n) ≤ 12, Ω = 0.

- 8 motifs ξ_p : 6 motifs de base orthogonaux, 2 illusions A′ = A + δ·détail, renormalisées.
- **δ = 0,6, fixé** (valeur par défaut de l'oracle 9). Pas de calibrage de δ : la règle de la v1 servait le critère C2,
  retiré (§6).
- W = Σ_p w_p ξ_p ξ_p† (w = 1,5 pour A1 et A2, 1 sinon), correction diagonale omise ; H₀ = κ(−Δ) − W, κ = 0,05.
- **Sauts : L_p = √K · |ξ_p⟩⟨ξ_p|, motifs bruts (option B).** Le premier saut est la décision.
- H_eff = H₀ − (i/2)·K·Σ_p |ξ_p⟩⟨ξ_p| ; P_p = K ∫₀ᵀ |⟨ξ_p|ψ̃(t)⟩|² dt ; N = ‖ψ̃(T)‖² ; Σ_p P_p + N = 1,
  exact sans orthogonalité.
- τ = 2π / (E_max − E_min) de H₀ restreint aux 8 motifs ; T = 10·τ ; c = K·τ, 25 valeurs logarithmiques de 0,01
  à 100.

L'option A n'est plus rapportée.

## 3. Indices et mesures

- ψ₀ = normalisé(ξ_c + σ·z), avec **z dans le sous-espace des 8 motifs** : coefficients gaussiens complexes sur la base
  de Löwdin e_p, z normé à 1. **σ = 0,3, fixé.**
- Par graine : 100 indices pour chacun de A1, A1′, A2, A2′ (400 au total). Les mêmes servent à tous les c et à tous
  les comparateurs.
- **Mesure principale P(c) : moyenne équilibrée des réussites** sur les quatre groupes. Juste = saut sur le motif
  d'origine de l'indice. Non résolu compte comme « pas juste ».
- Rapporté séparément : A, A′ ; juste, fausse, non résolue ; juste / résolue.

### Borne de Helstrom (plafond des lecteurs linéaires)

Pour chaque paire, avec ρ_A et ρ_A′ les moyennes de |ψ₀⟩⟨ψ₀| sur les 100 indices réellement tirés :

H_paire = 1/2 + (1/4)·‖ρ_A − ρ_A′‖₁ ; H = moyenne des deux paires.

H borne exactement la moyenne P(c) du système quantique et de la marche classique, pour tout c. Elle **ne borne pas la
descente de Hopfield**, qui est une fonction non linéaire de ψ₀. H est écrite dans le JSON par graine et tracée sur les
figures.

Pour mémoire, indices exacts, deux motifs isolés, |⟨A|A′⟩|² ≈ 0,74 : limite K → ∞ = 1 − |⟨A|A′⟩|²/2 ≈ 0,63 ;
H ≈ 0,76. Avec le bruit, les deux valeurs changent ; elles sont recalculées.

### Indicateurs de paysage (descriptifs)

R_F, ΔE(A, A′), fuite ‖(1 − Π) H₀ Π‖, par graine, hors critères.

## 4. Comparateurs

1. **Décision immédiate** : le même système à c = 100.
2. **Marche aléatoire classique** (C3) : sites = e_p (Löwdin) complétés en base orthonormée ; Γ_ij =
   |⟨i|H₀|j⟩|²·τ (ħ = 1) ; population initiale |⟨i|ψ₀⟩|² ; **depuis le site e_i, absorption dans le canal p au taux
   K·|⟨e_i|ξ_p⟩|²** (taux total K sur chacun des 8 sites de motifs, nul ailleurs) ; même T. Elle reçoit son propre c,
   choisi sur les graines de calibrage.
   Sur des indices exacts, sa limite K → ∞ coïncide avec la limite quantique : C3 isole l'effet des cohérences.
3. **Descente de Hopfield** (β = 16, reconnaissance |⟨ξ_p|ψ_final⟩|² > 0,9) : **descriptive**.

## 5. Étapes

| Étape | Contenu | Graines | Sortie |
|---|---|---|---|
| 0 | Commit de la v2 | — | préenregistrement |
| 1 | Adaptation du code et tests (§7) | 9910 | tests verts |
| 2 | Contrôle de marge, puis c* quantique et c* classique | 9910-9912 | valeurs gelées, commitées |
| 3 | Série | 9200-9229 | JSON, tableau, courbes |
| 4 | Lecture avec Bertrand | — | si validé : `test_plan.md`, puis `Simulations_API.md` |

- **Contrôle de marge (avant de regarder P(c)) :** H − P(c = 100) ≥ 0,05 sur chacune des trois graines de calibrage.
  Sinon C1 est impossible ou presque : on le dit et on s'arrête.
- **c\*** : la valeur de c qui maximise la moyenne de P(c) sur les graines 9910-9912. Gelée.

## 6. Critères (fixés avant toute donnée)

Unité : la graine. Seuil : au moins 22 graines sur 30 (test des signes unilatéral, p ≈ 0,008). Marge : 0,05.

| Critère | Énoncé | S'il échoue |
|---|---|---|
| C1 | P(c*) − P(c = 100) ≥ 0,05 | attendre n'apporte rien par rapport à trancher tout de suite |
| C3 | P(c*) − P(marche classique à son c*) ≥ 0,05 | les interférences n'y sont pour rien |
| C4 | max_c P(c) − P(c*) ≤ 0,02 | le réglage ne se transfère pas d'un paysage à l'autre |

**Veto :** au moins 22 graines sur 30 doivent vérifier P_A(c*) ≥ P_A(c = 100) − 0,05 (réussite sur les seuls indices
A). Sinon la lecture est « libère A′, mais abîme ce qui était juste ».

**C2 (avantage sur la descente de Hopfield) est retiré.** La descente n'est pas soumise à H et peut réussir près de
100 % des indices A : le critère et le veto de la v1 risquaient d'échouer par construction. La comparaison est
rapportée sans seuil. **Aucune affirmation d'avantage sur la mémoire classique de Hopfield ne sortira de ce protocole.**

Rapporté à titre descriptif : la courbe P(c), H, et la fraction de marge récupérée
(P(c*) − P(100)) / (H − P(100)).

**Lecture.**
- C1, C3, C4 et veto : un K_ana intermédiaire utile et transférable est établi **dans ce modèle**, pour des questions
  qui se recouvrent.
- C1 sans C3 : attendre aide, sans que la cohérence quantique y soit nécessaire.
- C1 en échec : sur ce paysage, avec ces sauts et sous H₀, attendre ne compense pas le recouvrement des questions. La
  prédiction du §5 du manuscrit n'est pas soutenue ici. La question B reste ouverte.

## 7. Tests avant la série

Unitaires : K = 0 ; fermeture Σ_p P_p + N = 1 à 10⁻⁸ près ; cas à deux niveaux analytique ; indices dans le sous-espace
des motifs ; marche classique (conservation des probabilités, taux total K par site de motif) ; H sur deux états purs
contre la formule fermée.

Intégration (graine 9910) : invariance d'échelle ; indice exact A1′ à c = 10⁵ → 1 − |⟨A|A′⟩|²/2 ; P(100) proche de
P(10⁵) ; P(c) ≤ H par paire pour tout c (quantique et classique) ; intégrale exacte contre pas à pas (conditionnement
rapporté) ; contre-épreuve par 2 000 trajectoires.

Si un test échoue, la série n'est pas lancée.

## 8. Règle d'arrêt et limites

- Un seul amendement est admis après le calibrage, commité avant la série. Aucun après.
- **Un échec est plausible :** trancher tout de suite peut rester optimal sur ce paysage.
- Portée : 144 modes, mémoire linéaire, sauts projectifs, paires (A, A′) isolées (systèmes à deux niveaux). Aucun
  énoncé sur la cognition humaine n'en découle directement.
- *K_ana est ici constant et imposé. L'asservissement à l'état (γ) — c'est-à-dire la synchronisation dynamique
  de l'intensité de mesure sur les périodes de Rabi propres au paysage — et le lien K_ana ↔ β ne sont pas testés
  dans ce protocole.*
- Un échec de C1 reste un échec de ce préenregistrement. Toute remédiation (poids w_p, κ, δ) fait l'objet d'un nouveau
  préenregistrement, sur des graines neuves.

## Constats antérieurs à la série

- Diagnostic statique (graines 9910-9912, sans dynamique avec sauts) : aucune barrière sous H₀ ; chaque paire (A, A′)
  est un système à deux niveaux isolé ; descente en tout ou rien avec le bruit dilué sur 144 modes.
- Depuis A1′ exact (graine 9910, δ = 0,6), sous H₀ sans mesure, la probabilité de la direction orthogonalisée e_A1′
  passe de 0,76 à 0,45 en moyenne temporelle.
- Valeurs analytiques du §3 (0,63 ; 0,76). Les tests de l'étape 1 de la v1 ont exécuté l'option B (fermeture).
- **Aucun taux de réussite à K fini en option B n'a été calculé.**

## 9. Livrables

`scripts/exp_kana_optimal.py`, `tests/test_kana_optimal.py`, `docs/results/kana_optimal_*.json`, entrées dans
`docs/TODO.md` et `docs/DevPlan.md`. Commits au format Conventional Commits, portée `triade`, sans mention d'IA.
