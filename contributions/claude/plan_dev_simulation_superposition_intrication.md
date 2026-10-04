# Plan de développement — outil de simulation Monte-Carlo :
# superposition à N arbitraire, puis intrication entre deux réseaux

Préparé par Claude, 2026-08-11, en réponse à une demande de session de
travail dédiée sur le glissement identifié dans
`contributions/gémini/Hopfield_Géométrie_Sacrée_atome_Mémoire` (lignes
~9016-9106) : les scripts Python de Gémini simulent une évolution unitaire
pure U(τ)=e^{-iWτ} et l'appellent « réseau de Hopfield », alors qu'un réseau
de Hopfield authentique repose sur une dynamique **dissipative** convergeant
vers un attracteur — une évolution purement unitaire, elle, ne converge
jamais, elle oscille indéfiniment. Ce document est un plan, pas du code : il
pose les choix à trancher avant d'écrire la moindre ligne.

## 0. Préalable — séparer ce qui a été confondu

L'outil actuel mélange deux régimes physiquement distincts sous un seul nom :

- **Dynamique de récupération/convergence** (ce qui définit la « mémoire » au
  sens Hopfield) : dissipative, pilotée par un taux γ (Lindblad ou descente
  de gradient), converge vers un minimum d'énergie.
- **Dynamique d'interférence** (ce que teste Leggett-Garg) : au contraire
  nécessite une évolution cohérente, non dissipée, pendant la fenêtre de
  mesure — sinon les franges d'interférence qu'on cherche à observer
  s'effacent avant d'être mesurées.

Le futur outil doit exposer γ comme paramètre explicite et permettre de
choisir where on se place entre ces deux régimes, plutôt que de les
confondre implicitement. C'est la correction structurelle qui doit précéder
tout le reste.

## 1. Objectif 1 — Test de superposition généralisé à N arbitraire

- **Modèle** : réseau hermitien W (N×N), état zⱼ=Rⱼe^{iθⱼ}, énergie
  E=−½z†Wz.
- **Protocole** : généraliser l'inégalité de Leggett-Garg (actuellement
  testée à la main sur 2-3 nœuds dans le document source) à un réseau de
  taille N. Il existe une littérature établie sur les inégalités de
  Leggett-Garg à plusieurs temps/plusieurs systèmes (voir la revue
  Emary, Lambert & Nori, *Rep. Prog. Phys.* 76, 2013) — à consulter avant de
  fixer la forme exacte de l'indice K généralisé, plutôt que d'en inventer
  une variante ad hoc.
- **Monte-Carlo** : tirages de matrices W hermitiennes aléatoires
  structurées (motifs ξᵘ appris), évolution *unitaire sans dissipation
  pendant la fenêtre de test* (γ=0 localement), mesure de la visibilité
  V(θ) et de l'indice K sur un grand nombre de tirages, pour N variable
  (2, 3, 5, 10, 50…).
- **Question ouverte à explorer** : la violation moyenne décroît-elle avec N ?
  Si oui, y a-t-il un lien avec la limite de capacité 0,14·N déjà présente
  au §4 — deux phénomènes de dégradation liés à la dimension, ou deux choses
  sans rapport ? À traiter comme hypothèse à tester, pas comme acquis.
- **Critère de falsifiabilité** (absent du code actuel) : fixer *avant* de
  lancer les tirages un seuil de significativité (p-value, taille
  d'échantillon, intervalle de confiance sur K) pour distinguer
  « superposition détectée » de « compatible avec un mélange classique ». Une
  valeur ponctuelle de K sans test statistique n'est pas un résultat.

## 2. Objectif 2 — Deux réseaux face à face : intrication spontanée

- **Modèle de couplage** : deux réseaux W_A (N_A) et W_B (N_B), couplés par
  un bloc hors-diagonal C, formant W_total = [[W_A, C],[C†, W_B]].
- **Attention de vocabulaire, à trancher explicitement avec Bertrand avant de
  coder** : ce que ce modèle testerait n'est pas une intrication quantique
  au sens propre — c'est une extension du sens du terme, comme le fait déjà
  le manuscrit (§2, annexe A.12 : « le livre élargit le sens technique strict
  de l'intrication quantique à toute interaction mutuellement dépendante »).
  Le protocole ci-dessous doit donc être présenté comme un test de
  *corrélation de phase non factorisable*, pas comme une preuve
  d'intrication physique littérale.
- **Trois métriques possibles, à choisir avant de coder (pas toutes à la
  fois)** :
  1. Test de factorisabilité de la corrélation croisée ⟨zₐᵢ z̄_Bⱼ⟩ sur un
     ensemble de tirages — nulle/négligeable = pas de couplage émergent ;
     significativement non nulle et non factorisable en produit de moyennes
     marginales = couplage de phase émergent.
  2. Information mutuelle (classique) entre les distributions de phase θ_A
     et θ_B, estimée par Monte-Carlo sur les trajectoires.
  3. Un critère de séparabilité façon Peres-Horodecki adapté — mais ceci
     suppose une vraie structure d'espace de Hilbert (donc le modèle qubit
     Mⱼ=a₀I+a·σ du document source, pas le phasor scalaire seul). Option la
     plus coûteuse et la plus rigoureuse, à réserver si le temps de la
     session le permet.
- **Prédiction à tester** : la force de couplage C et le taux de dissipation
  γ devraient définir ensemble un seuil critique d'apparition du couplage —
  chercher un diagramme de phase (couplage vs dissipation), pas un résultat
  binaire « intrication : oui/non ».

## 3. Choix de représentation à trancher en début de session

- **Phasor scalaire** (zⱼ=e^{iθⱼ}) : léger, cohérent avec la majorité du
  dialogue Gémini/Bertrand, scalable à grand N — mais ne porte pas nativement
  de structure d'espace de Hilbert à 2 niveaux (la « superposition » n'y est
  qu'une interférence de phase, pas une matrice densité).
- **Qubit par nœud** (Mⱼ, matrice 2×2 hermitienne) : porte une vraie
  structure d'espace de Hilbert, permet Lindblad et mesures projectives
  standards — mais l'espace total croît en 2^N si on veut une intrication
  multipartite rigoureuse, ce qui devient vite intraitable numériquement.
- **Recommandation** : phasor scalaire pour l'objectif 1 (scalable, suffit
  pour Leggett-Garg généralisé) ; modèle qubit réservé à l'objectif 2, mais
  limité à quelques nœuds représentatifs par réseau (pas le réseau entier),
  faute de quoi le calcul explose.

## 4. Livrables proposés

- Un module unique remplaçant les scripts dispersés de Gémini, avec :
  - une classe séparant explicitement évolution unitaire et dissipative
    (paramètre γ visible, pas implicite) ;
  - une fonction de test de superposition généralisée (Leggett-Garg
    multi-nœuds) retournant un résultat statistique complet, pas une valeur
    ponctuelle ;
  - une classe de couplage à deux réseaux avec la métrique retenue au
    point 2 ;
  - une suite de tests de non-régression sur les cas déjà validés à la main
    dans le dialogue source (N=2 et N=3, calculs déjà vérifiés ligne à ligne)
    — pour garantir qu'aucune régression silencieuse n'apparaisse par
    rapport à ce qui a déjà été contrôlé.

## 5. Décisions à prendre ensemble avant de coder

- Un seul outil pour les deux objectifs, ou deux scripts séparés (plus
  simples à faire évoluer indépendamment) ?
- Budget de calcul acceptable (N max, nombre de tirages Monte-Carlo) pour
  cette première itération ?
- Pour l'objectif 2, quelle métrique d'intrication retenir en priorité
  (factorisabilité, information mutuelle, ou Peres-Horodecki adapté) ?
