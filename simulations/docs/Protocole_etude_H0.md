# Étude H₀ : existe-t-il une intensité optimale, et est-ce fréquent ? (préenregistrement)

> **Revue du 2026-12-29** (`Revue_protocoles_2026-12-29.md`) : les deux volets sont couverts par un théorème.

Rédigé le 2026-12-28. **Statut : validé par Bertrand le 2026-12-28, avant tout code.** Ordre d'exécution : volet F,
puis volet E. Branche `dev/kana-optimal`.

## 1. Question et ce qui reste fixe

K_ana v2 n'a pas trouvé d'optimum pour une forme de H₀. Deux questions distinctes :

- **volet E (existence)** : un H₀ construit pour cela fait-il apparaître un optimum ?
- **volet F (fréquence)** : parmi des H₀ tirés sans regarder le résultat, quelle part en montre un ?

Inchangés par rapport à `Protocole_K_ana_optimal_v2.md` : 144 amplitudes, six motifs et deux illusions, poids de la
mémoire, sauts sur les motifs bruts, horizon T = 10·τ, grille de c (25 valeurs), batterie d'indices, marche classique,
borne de Helstrom. Seul l'opérateur κ·M de H₀ = κ·M − W change. Tout M est ramené à la même étendue spectrale que le
laplacien de la plaque, pour que κ garde le même sens.

## 2. « Cloche » : la définition

Deux jeux d'indices indépendants par tirage (mêmes motifs, bruits différents) : **choix** et **test**. c* (quantique) et
c*_cl (classique) sont pris sur le jeu de choix, tout est mesuré sur le jeu de test.

Un tirage a une cloche si, sur le jeu de test :

1. P(c*) − P(100) ≥ 0,05 ;
2. P(c*) − P_classique(c*_cl) ≥ 0,05 ;
3. P_A(c*) ≥ P_A(100) − 0,05 (les indices justes ne sont pas sacrifiés).

Un tirage sans marge (H − P(100) < 0,05) compte comme « sans cloche » ; leur nombre est rapporté à part.

## 3. Volet F : les familles

Dans chaque famille, κ est tiré log-uniformément dans [0,005 ; 0,5]. δ = 0,6 et σ = 0,3, sauf en F1.

| Famille | Opérateur M | Explication physique | Ce qu'elle isole |
|---|---|---|---|
| F1 plaque de référence | laplacien de la plaque carrée ; δ ∈ [0,3 ; 1] et σ ∈ [0,1 ; 0,6] tirés aussi | raideur d'une plaque contre profondeur des puits de mémoire | les réglages, à géométrie fixe |
| F2 forme de la cavité | spectre d'un rectangle de côtés incommensurables, ou d'un stade (moitié des tirages chacun) | résonateur régulier contre résonateur chaotique (billard) : les niveaux se regroupent ou se repoussent | la statistique du spectre |
| F3 réseau de positions | laplacien d'un réseau de 144 sites, carré ou « petit monde » | excitation qui saute de proche en proche, avec ou sans raccourcis (réseau de neurones, réseau social) | la topologie du transport |
| F4 désordre | réseau carré plus potentiel aléatoire par site, amplitude dans [0,5 ; 5] fois la bande | impuretés d'un cristal, localisation d'Anderson : l'excitation reste piégée | le blocage du transport |
| F5 flux magnétique | réseau carré avec phases de Peierls, flux par maille dans ]0 ; 1[ | particule chargée dans un champ : les chemins qui se rejoignent interfèrent (Aharonov-Bohm), le temps n'est plus réversible | les phases de chemin |
| F6 hermitien aléatoire | matrice gaussienne unitaire (GUE) | système très complexe sans géométrie, comme un noyau lourd (Wigner) | la référence sans structure |

**Base des motifs, à ne pas confondre.** En F1, F2 et F6, les motifs sont écrits dans les modes propres du résonateur,
comme en v2 ; en F2, seul le spectre change (valeurs propres rangées dans le même ordre que celles de la plaque). En F3,
F4 et F5, les motifs sont écrits sur les **positions** (10 sites chacun, mêmes règles de tirage) : la géométrie agit
alors réellement sur eux. Les deux groupes ne se comparent pas chiffre à chiffre.

**Tirages :** 100 par famille, graines 9600-9699. **Rapporté :** part de cloches avec intervalle de Wilson à 95 %,
distribution de P(c*) − P(100), nombre de tirages sans marge. Jamais le meilleur cas seul.

**Lecture, fixée d'avance :**

- au moins 10 cloches sur 100 : famille favorable, à confirmer sur 100 tirages neufs (graines 9800-9899), même seuil ;
- 1 à 9 : cloche présente mais rare ;
- 0 : non observée (borne haute de Wilson : environ 4 %).

## 4. Volet E : construire un H₀

- H₀' = H₀(plaque, κ = 0,05) + E·h·E†, avec E la base de Löwdin des motifs et h hermitienne 8 × 8 (64 réels),
  ‖h‖ ≤ 10 fois l'étendue des énergies de H₀ sur les motifs.
- Objectif sur le jeu de choix : min[ P(c) − P(100) ; P(c) − P_classique(c) ], c fixé par relance parmi
  {0,1 ; 0,3 ; 1 ; 3 ; 10}.
- Recherche aléatoire à pas adaptatif, 3 000 évaluations par relance, 5 relances, graines de motifs 9700-9704.
- Verdict sur le jeu de test (§2). **Existence établie** si au moins une des 25 recherches donne une cloche.
  Sinon : « non trouvée avec ce budget », ce qui ne prouve pas l'inexistence.

Lecture physique d'un succès : h joue le rôle d'un circuit interférométrique placé avant les détecteurs, qui tourne
l'état pendant l'attente. Un tel H₀ est fait sur mesure pour ces motifs : il dit que la chose est possible, pas qu'elle
est naturelle.

## 5. Garde-fous

- F1 avec κ = 0,05, δ = 0,6, σ = 0,3 redonne les chiffres de v2.
- H₀ hermitien ; même étendue spectrale pour tous les M ; flux nul en F5 et désordre nul en F4 redonnent F3 carré.
- P(c) ≤ borne de Helstrom pour tout tirage et tout c.
- Fonction de verdict vérifiée sur des courbes fabriquées, avec et sans cloche.
- Essai de faisabilité sur les graines 9950-9952 (durées et conditionnement seulement) ; aucun seuil n'en dépend.

Durée estimée d'après la v2 (environ 1,3 s par tirage pour les 25 valeurs de c) : volet F, de l'ordre de 20 minutes ;
volet E, de l'ordre d'une heure et demie.

## 6. Limites

- Mémoire à huit motifs, un seul saut, une seule question : rien sur les séquences ni sur la cognition.
- Six familles choisies par nous : le volet F ne dit rien au-delà d'elles.
- Une cloche, même fréquente, ne dépasse pas la borne de Helstrom : elle dirait qu'attendre aide à s'en approcher.

## 7. Précisions d'implémentation (fixées avant tout code)

**Commun.**
- Jeu de choix : la batterie de la v2 (graine du tirage). Jeu de test : même construction, graine + 100 000.
- Un décalage de M par un multiple de l'identité ne change aucune probabilité ; « même étendue » veut dire
  λ_max − λ_min.
- τ est recalculé pour chaque H₀ (définition de la v2).
- Un tirage dont la fermeture |ΣP + N − 1| dépasse 1e-6 à un c (vecteurs propres mal conditionnés) compte comme
  « sans cloche » et il est rapporté à part.

**Volet F.** Les paramètres d'un tirage sont tirés avec la graine (graine, numéro de famille).
- F2 : graines paires, rectangle de rapport des côtés uniforme dans [1,1 ; 2] (144 niveaux les plus bas). Graines
  impaires, **quart de stade** (le stade entier mélange quatre classes de symétrie et masque la répulsion des
  niveaux), longueur droite / rayon uniforme dans [0,5 ; 2], différences finies.
- F3 : graines paires, réseau 12 × 12 à bords libres ; graines impaires, petit monde (chaque lien recâblé avec une
  probabilité uniforme dans [0,05 ; 0,3]).
- F4 : potentiel uniforme dans [−A/2 ; A/2], A = a × bande, a uniforme dans [0,5 ; 5].
- F5 : jauge de Landau.
- F3 à F5 : les motifs de la v2 sont placés sur les sites par une permutation aléatoire propre au tirage (sinon ils
  seraient tous dans un coin du réseau).

**Volet E.**
- 25 recherches : 5 graines de motifs × 5 relances, la relance r utilisant le r-ième c de la liste. Au verdict, c* est
  ce c ; c*_cl est pris sur la grille, sur le jeu de choix.
- Recherche : départ h aléatoire de norme uniforme dans [0 ; borne] ; proposition h + s·G (G hermitienne gaussienne de
  norme 1), ramenée sous la borne ; acceptée si l'objectif croît. s₀ = 0,2 × borne, × 1,5 après un succès,
  × 1,5^(−1/4) après un échec, remis à s₀ sous 1e-4 × borne.
- La norme ‖h‖ est la norme spectrale.

**Calcul.** P est linéaire en |ψ₀⟩⟨ψ₀| : chaque groupe d'indices est remplacé par au plus 8 vecteurs de même matrice
densité (valeurs identiques, moins de calcul). Tirages répartis sur plusieurs processus.

## 8. Diagnostics descriptifs (ajoutés le 2026-12-28, APRÈS lecture du volet F, à la demande de Bertrand)

Hors critères : ils ne modifient aucun verdict. `scripts/diag_etude_h0.py`.

- **Pente asymptotique** a : P(c) = P(∞) + a/c + O(1/c²). a > 0 garantit un maximum à c fini, sans rien dire de sa
  hauteur ; a ≤ 0 n'exclut pas une bosse à c intermédiaire. a est linéaire en H₀ restreint aux motifs.
- **Commutateur** ‖[H₀, |ξ⟩⟨ξ|]‖ · τ, moyenne et maximum sur les motifs. Non nul : nécessaire, pas suffisant.
- **Bosse** : quand a > 0, maximum de P(c) − P(∞) pour c de 100 à 100 000 (au-delà de la grille préenregistrée).
