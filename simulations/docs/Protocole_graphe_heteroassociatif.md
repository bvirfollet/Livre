# Graphe à branchements sur mémoire hétéro-associative complexe — mode opératoire (version 2)

> **Revue du 2026-12-29** (`Revue_protocoles_2026-12-29.md`) : H1 et H2 sont des contrôles ; la lecture S a une forme close.

Rédigé le 2026-12-27, révisé le 2026-12-28. **Statut : validé par Bertrand le 2026-12-28, comme test de composant, sans prétention cognitive
(cf. `Cahier_admissibilite.md`). Aucune donnée au moment du gel.**

## 1. Question

Une cause est reconnue par un premier étage non linéaire, puis ses conséquences sont lues par une matrice complexe de
taille fixe. Rend-on la liste des conséquences avec leurs probabilités, et que gagne-t-on à **garder plusieurs causes
ouvertes** plutôt qu'à trancher sur la cause ?

Ce protocole ne teste ni K_ana, ni A = (W − W†)/2, ni un avantage quantique.

## 2. Monde

- S = 50 états x_s, vecteurs complexes unitaires de dimension N = 256, non orthogonaux.
- Graphe orienté : 1 à 4 successeurs par état (tirage uniforme du nombre), probabilités selon une loi de Dirichlet
  uniforme. Des causes différentes peuvent partager des effets.
- Mémoire apprise sur des observations : 50 transitions par état source ; p_st = comptes / 50.
- Deux familles : **séparés** (tirages indépendants) ; **voisins** (groupes de 4 avec |⟨x_i|x_j⟩|² = 0,5, chaque membre
  ayant ses propres successeurs).
- Indice : q = normalisé(e^{iφ}·x_s + σ·g), φ uniforme, g gaussien complexe avec E‖g‖² = 1.

## 3. Architecture testée

**Étage 1 (non linéaire, auto-associatif, une passe de Hopfield moderne)** :
α_s = softmax_s(β·|⟨x_s|q⟩|²). Sortie a = Σ_s √α_s·x_s.
Une seule passe : des itérations ramèneraient l'état sur un attracteur et perdraient les autres causes.

**Étage 2 (linéaire, hétéro-associatif)** : W = Σ √p_st · x_t x̃_s†, où les x̃_s sont les états **duaux**
(⟨x̃_s|x_s'⟩ = δ_ss', règle de projection). Canaux L_t = |x_t⟩⟨x̃_t|·W.

**Lecture en une passe** : P̂(t) ∝ |⟨x̃_t|W·a⟩|². Aucune dynamique, donc aucun K.

- Les duaux sont nécessaires : avec la somme simple x_t x_s† et des états aléatoires, les recouvrements parasites
  (environ 1/N par état, 49 états) créent un écart estimé entre 0,15 et 0,3, même sur une cause nette.
- Σ_t L_t†L_t n'est pas l'identité quand des causes partagent des effets. La restitution exacte de p_st vaut pour la
  lecture en une passe ; une dynamique de sauts avec K mélangerait ces causes avant le saut.

## 4. Lecteurs

| Nom | Définition | Rôle |
|---|---|---|
| **S (souple)** | étage 1 à β fini, puis étage 2 | **testé** |
| D (trancher) | β → ∞ : la cause la plus proche, puis étage 2 | comparateur |
| B (Bayes) | P(t\|q) = Σ_s P(s\|q)·p_st, P(s\|q) ∝ ₁F₁(N ; 1 ; N·\|⟨x_s\|q⟩\|²/σ²) | plafond |
| T (table) | Σ_s α_s·p_st, mélange classique hors de la matrice | descriptif |

S et T ne diffèrent que par l'interférence entre causes dans W. **T − S mesure le prix de la superposition.**

β est choisi sur les graines 9930-9932 (minimum de TV(S, B)), puis gelé par famille et par σ.

## 5. Mesure et critères

Écart en variation totale TV(P̂, B), moyenné sur 500 indices par graine. Grille : σ ∈ {0 ; 1 ; 4 ; 6 ; 8}, deux familles.
Graines 9400-9429 ; seuil : 22 graines sur 30.

| Critère | Énoncé | Nature | S'il échoue |
|---|---|---|---|
| H1 | séparés, σ = 1 : TV(S, B) ≤ 0,10 | **vérification**, succès attendu | l'assemblage est défaillant |
| H2 | voisins, σ = 6 : TV(D, B) − TV(S, B) ≥ 0,05 | **test** | garder les causes ouvertes dans la matrice n'apporte rien |

**Choix de σ pour H2** (estimation analytique à phase connue, sans simulation) : la probabilité de confondre une cause
avec l'une de ses trois voisines est d'environ 4 % à σ = 4 et 20 % à σ = 6. À σ plus faible, D et B se confondent.

**Contrôle de marge (graines 9930-9932, avant la série)** : en famille voisins, σ = 6, il faut TV(D, B) ≥ 0,10. Sinon
H2 est impossible ou presque : on le dit et on s'arrête. On ne change pas σ après coup.

## 6. Garde-fous (vrais par construction)

- σ = 0, D : P̂(t) = p_st à 10⁻⁶ près, états non orthogonaux compris.
- ⟨x̃_s|x_s'⟩ = δ_ss' à 10⁻¹⁰ près ; conditionnement de la matrice de Gram rapporté.
- S = 2, un successeur chacun : solution à la main.
- ₁F₁ calculé en logarithme, vérifié contre un tirage de Monte-Carlo en petite dimension.

Si un garde-fou échoue, la série n'est pas lancée.

## 7. Descriptif

- **Branches rares** (p < 0,1) : part retrouvée avec P̂ ≥ p/2.
- **Deux pas, amplitudes contre Markov** : Δ(t|s) = P_amp(t|s) − P_Markov(t|s), avec
  P_amp ∝ |⟨x̃_t|W²|x_s⟩|² (renormalisé sur t) et P_Markov = Σ_m p_sm·p_mt. Rapporté : TV moyenne, selon qu'il existe
  ou non des chemins convergents. Ici les poids √p sont réels positifs : les interférences ne peuvent être que
  constructives. Δ ≠ 0 est attendu par construction et n'indique aucune compatibilité entre indices.
- **Trois pas** : liste de branches tenue hors du réseau, contre vecteur réinjecté tel quel.
- **Remontée** : W† depuis un effet, contre la loi de Bayes des causes (a priori uniforme).
- **Charge** : S = 100 et 200 (conditionnement des duaux).

## 8. Limites

- Les états sont donnés ; les duaux exigent des états linéairement indépendants (S ≤ N) et la connaissance de tous les
  états au moment de l'écriture.
- Chaîne de Markov : ni contexte ni mémoire du chemin.
- Les phases complexes permettent un indice à phase globale inconnue ; elles ne jouent pas d'autre rôle dans les
  critères.
- Les critères portent sur un assemblage : un succès montre que le graphe se loge dans le réseau, pas qu'il fait mieux
  qu'une table classique (B et T sont des tables).

## Hors de ce protocole

A = (W − W†)/2, exploration avant et arrière, recoupement d'une cause partielle et d'un effet lointain, K_ana :
protocole distinct.

## Précisions d'implémentation (fixées avant tout code)

- Familles : voisins = 12 groupes de 4 et un groupe de 2 ; dans un groupe, x_i = 2^(−1/4)·c + √(1 − 2^(−1/2))·u_i,
  avec c et les u_i orthonormés, ce qui donne |⟨x_i|x_j⟩|² = 0,5 exactement. Séparés : tirages gaussiens complexes
  normalisés.
- Successeurs : distincts, la source exclue.
- Indices : 500 par graine, cause tirée uniformément. σ = 0 : B = ligne p_s de la cause.
- β : grille de 41 valeurs en progression géométrique de 1 à 10⁴ ; minimum de TV(S, B) moyennée sur les trois graines
  de calibrage.
- Contrôle de marge : TV(D, B) ≥ 0,10 sur **chacune** des graines 9930-9932.
- Descriptif : deux et trois pas et remontée à partir de causes nettes ; remontée lue de deux façons (entrée x_t et
  lecture sur x_s ; entrée x̃_t et lecture sur x̃). Charge : S = 100 et 200, mêmes règles de construction, σ ∈ {1 ; 6},
  β gelés à S = 50.
