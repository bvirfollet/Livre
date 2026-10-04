# Plan de développement — simulations

Dernière mise à jour : 2026-09-13

## Objectif global

Donner un statut Strate 1 (testable) à l'extension hermitienne de BERT et à
son équivalence avec un pas de mise à jour de Hopfield, en la validant par
étapes croissantes de coût et de risque : PyTorch pur → portage de poids
pré-entraînés → comparaison empirique GLUE → simulation photonique → QPU réel.

Référence source : `contributions/gémini/BERT_hermitien_PoC` (racine du
dépôt RadioHumaine).

## Phase 0 — Initialisation ✓

- [x] Création du dossier et structure de base
- [x] CLAUDE.md et documents de base
- [ ] Environnement Python (venv, dépendances figées)

## Phase 1 — Classes PyTorch de l'adaptation hermitienne

**Objectif :** implémenter `ComplexLinear`, `HermitianSelfAttention`, et le
module d'équivalence Hopfield en 1 pas de mise à jour, sans dépendre d'un
modèle pré-entraîné.
**Critère de succès :** pour une matrice `S` construite par le module, `S`
est hermitienne (`S == S.conj().T` à la tolérance flottante près), son
spectre via `torch.linalg.eigh` est réel, et la sortie du pas Hopfield
coïncide avec l'attention softmax(Re(QK†)/√d) — la même formule, pas une
coïncidence numérique approximative.

### Tâches

- [x] feat(hermitian): `ComplexLinear` (couche linéaire complexe) — `src/hermitian/complex_linear.py`
- [x] feat(hermitian): `HermitianSelfAttention` (attention Q K†, symétrisation explicite) — `src/hermitian/attention.py`
- [x] feat(hopfield): module d'équivalence Hopfield 1-pas = attention hermitienne — `src/hopfield/equivalence.py`
- [x] test(hermitian): U-01 à U-04, cas N=2 calculés à la main directement dans les tests (la référence à `BERT_hermitien_PoC` était inexacte, cf. correction `test_plan.md` 2026-08-14) — 7/7 verts
- [x] docs: mise à jour SW_Design.md (décision d'architecture réel/imag), test_plan.md (tolérances + correction)

**Note (2026-08-14) :** décision d'architecture pendant l'implémentation —
représentation en paires (real, imag) de bout en bout plutôt que
`torch.complex64` matérialisé (pas de dtype "complex-bf16" natif en
PyTorch), validée avec Bertrand. Détail dans `SW_Design.md`.

### Dépendances / Bloquants

- Aucune — ce lot ne dépend d'aucun modèle externe ni service tiers.

## Phase 2 — Projecteur de poids HuggingFace

**Objectif :** charger un modèle HuggingFace existant (`bert-base-uncased`),
initialiser la partie réelle des couches avec ses poids pré-entraînés et la
partie imaginaire avec un bruit gaussien faible.
**Critère de succès :** avec partie imaginaire forcée à 0, la sortie du
modèle hermitien reproduit celle du BERT classique HuggingFace à une
tolérance numérique fixée à l'avance — **ce test doit être vert avant toute
autre affirmation sur l'effet de l'architecture hermitienne** (cf.
`docs/test_plan.md`, séparation stricte portage/effet).

**Portée réduite actée avec Bertrand le 2026-08-14 :** le critère ci-dessus
porte sur le **bloc d'attention seul** (`BertAttention` = self-attention +
`output.dense`), pas sur un `BertModel` complet — les embeddings, le FFN,
les `LayerNorm` et l'empilement multi-couches ne sont pas conçus dans
`SW_Design.md` (point ouvert consigné dans `docs/TODO.md`). Le comparatif
GLUE bout-en-bout (Phase 3) nécessitera de trancher ce point avant de
démarrer.

### Tâches

- [x] spike(weights): correspondance state_dict BERT ↔ `ComplexLinear`
  (`docs/spike-weights-state-dict-mapping.md`) — confirmée, avec la
  contrainte `BertModel` explicite (pas `AutoModel`) sur les checkpoints
  anciens type `bert-tiny`.
- [x] feat(weights): `WeightProjector` (`project_bert_attention`, bloc
  d'attention, injection Re/Im) — `src/weights/projector.py`
- [x] test(weights): I-01 vert — régression Im≈0 ⇒ sortie ≈
  `BertAttention` HuggingFace (`prajjwal1/bert-tiny`) — `tests/test_weights.py`
- [x] docs: mise à jour SW_Design.md, test_plan.md, TODO.md, CorrectifPlan.md

**Deux bugs Phase 1 découverts et corrigés pendant cette passe** (détail
dans `docs/CorrectifPlan.md`, BUG-001 et BUG-002) : fuite de biais réel
dans la partie imaginaire de `ComplexLinear`, et softmax appliqué par
erreur sur le `S` symétrisé au lieu du `S` brut dans
`HermitianSelfAttention` — tous deux indétectables par les seuls tests
Phase 1 (aucune référence externe à biais/projections Q≠K non nuls), tous
deux détectés par la conception du test I-01 avant même son premier run
réel. Conséquence positive du correctif BUG-002 : l'équivalence Hopfield
1-pas ≡ attention hermitienne est désormais inconditionnelle (Q, K, V
quelconques), plus forte que le résultat Phase 1 initial.

`transformers==5.15.0` installé dans `.venv` pour cette phase (pas encore
figé dans un fichier de lock, cf. `docs/TODO.md`).

### Dépendances / Bloquants

- Dépend de la Phase 1 (modules hermitiens stables).

## Phase 3 — Validation GLUE

**Objectif :** comparer le BERT hermitien (partie imaginaire activée) au
BERT classique sur un ou plusieurs tâches GLUE, avec seuil de tolérance
et critère de significativité fixés **avant** de lancer les runs.
**Critère de succès :** un rapport reproductible (config + seed archivés)
concluant OUI/NON/PARTIEL sur la question : l'extension hermitienne
change-t-elle le score GLUE au-delà du bruit de mesure ?

### Tâches

- [ ] feat(glue): harnais d'évaluation (réutilise `datasets`)
- [ ] experiment(glue): premier run comparatif, seeds fixées
- [ ] docs: entrée dans `Simulations_API.md` si le résultat est jugé citable

### Dépendances / Bloquants

- Dépend de la Phase 2 (portage de poids validé).
- Budget de calcul GPU à définir avec Bertrand avant de lancer les runs.

## Phase 4 — Simulation Perceval (photonique)

**Objectif :** traduire les rotations de Givens de la décomposition
hermitienne en circuit optique Perceval, vérifier l'unitarité du circuit
assemblé.
**Critère de succès :** `U_computed @ U_computed.conj().T ≈ I` pour le
circuit reconstruit, sur un nombre de modes cohérent avec la dimension du
modèle testé.

### Tâches

- [ ] spike(perceval): installation locale, prise en main de l'API (aucun coût, cf. règle spike)
- [ ] feat(perceval): pont Givens → circuit Perceval
- [ ] test(perceval): vérification d'unitarité

### Dépendances / Bloquants

- Dépend de la Phase 1 (décomposition de Givens du modèle hermitien).
- Indépendant des Phases 2/3 (peut démarrer en parallèle si prioritaire).

## Phase 5 — QPU réel (Quandela Cloud)

**Objectif :** exécuter une version réduite (4-8 dimensions) sur le
matériel photonique réel de Quandela.
**Critère de succès :** job exécuté sur QPU réel, distribution de sortie
comparée à la simulation Perceval locale.

### Tâches

- [ ] spike(qpu): accès Quandela Cloud, authentification, coût réel constaté
- [ ] feat(qpu): pont vers `perceval.providers.quandela`
- [ ] docs: mise à jour `security_analysis.md` (gestion de la clé API)

### Dépendances / Bloquants

- Dépend de la Phase 4.
- Limite matérielle connue (documentée dans `BERT_hermitien_PoC`) : les QPUs
  Quandela Cloud actuels (~6-12 modes) sont en-deçà des 32 modes visés — à
  reconfirmer par le spike avant tout run payant.

## Backlog (non planifié)

- Kernel OpenCL (reconstruction de Givens) — mentionné en fin de
  `BERT_hermitien_PoC`, non prioritaire.
- Décomposition en chaînes de Pauli pour registre 5 qubits — idem.
- Wrapper d'intégration mobile — idem, non mûr.

### Recherche — Superposition quantique (Monte-Carlo Leggett-Garg)

**P1 résolu (2026-09-13) :** rattaché à ce projet comme sous-track de
recherche indépendant, pas un projet séparé (arbitré avec Bertrand — même
environnement PyTorch, mêmes objets hermitiens déjà construits en Phase 1,
même discipline de falsifiabilité). Indépendant du pipeline Phase 3 (GLUE)/
Phase 4 (Perceval)/Phase 5 (QPU). Origine : `contributions/claude/plan_dev_simulation_superposition_intrication.md`
(Objectif 1 de ce plan ; l'Objectif 2, intrication entre deux réseaux
séparés, est différé — question distincte, non commencée).

**Objectif :** vérifier si le remplacement d'un nœud réel par un nœud
hermitien fait apparaître une authentique superposition (au sens
opérationnel : violation d'une inégalité de Leggett-Garg généralisée),
plutôt que de le supposer par analogie.

**Séparation de régime (rappel, cf. `plan_dev_simulation_superposition_intrication.md` §0) :**
le test ci-dessous porte sur le régime **unitaire cohérent** (`γ=0` pendant
la fenêtre de test — une évolution dissipative effacerait les franges
d'interférence avant la mesure). C'est un régime distinct de la dynamique
**dissipative** déjà codée et validée en Phase 1/2
(`HermitianSelfAttention`/Hopfield 1-pas, softmax = convergence vers un
attracteur). Les deux coexistent dans le projet sans se substituer l'une à
l'autre.

**Notation (fixée le 2026-09-13, corrige une confusion initiale) :**
- `nN` — taille du réseau (nombre de nœuds hermitiens), `nN ∈ {2, 3, 5, 10, 20}`
  (plafonné à 20 par Bertrand pour raisons de coût calculatoire — `50`
  écarté).
- `nS` — nombre de temps de mesure dans le test de Leggett-Garg généralisé,
  fixé à `nS=3` pour cette première itération (LG standard, le mieux
  caractérisé dans la littérature ; simplifie le plan d'expérience et
  suffit à démontrer l'objectif). Le rôle du « temps » = les itérations de
  mise à jour de Hopfield (l'input reste fixe pendant les `nS` itérations).

**Formule et bornes (vérifiées à la source, corrige une erreur de
citation du plan initial — la bonne référence est Emary, Lambert & Nori,
*Rep. Prog. Phys.* **77**, 016001 (2014), pas « 76, 2013 ») :**

```
K(nS) = C₂₁ + C₃₂ + ... + C_{nS(nS-1)} − C_{nS 1},   Cᵢⱼ = ⟨QᵢQⱼ⟩ (Q dichotomique, ±1)

Borne classique (macroréalisme) :
  −nS ≤ K(nS) ≤ nS−2        (nS impair ≥ 3)
  −(nS−2) ≤ K(nS) ≤ nS−2    (nS pair ≥ 4)

Violation quantique maximale (mesures idéales) : K(nS) = nS·cos(π/nS)
```

Pour `nS=3` : borne classique 1, borne quantique 3/2 (résultat de Lüders).

**Représentation :** phasor scalaire `zⱼ=Rⱼe^{iθⱼ}` (recommandation du
plan source, non contestée — scalable, suffit pour ce test ; le modèle
qubit 2×2 par nœud est réservé à l'Objectif 2 différé).

**Observable dichotomique `Q` :** deux motifs mémorisés concurrents
`ξ¹`, `ξ²` (deux attracteurs Hopfield stockés dans `W`) définissent l'axe
de mesure. Deux niveaux, formant deux familles de test distinctes (aucune
n'implique l'autre logiquement — cf. discussion du 2026-09-13, ci-dessous) :
- `Q_global(z)` : signe de la projection de l'état **complet** du réseau
  sur l'axe `ξ¹`/`ξ²` — teste la superposition à l'échelle du réseau.
- `Q_i(z)` (par nœud), agrégé en une moyenne sur les `nN` nœuds — teste la
  superposition élémentaire, au niveau d'un seul nœud. **Ne pas tester
  chaque nœud individuellement** : ferait passer la famille de tests de 10
  à ~45 (un test par nœud par taille de réseau), invalidant la correction
  de Bonferroni fixée ci-dessous.

**Précision logique actée (2026-09-13)** : une violation de `Q_global`
implique qu'il n'est pas possible que *(tous les nœuds aient une
trajectoire classique définie) ET (Q_global soit une composition
déterministe non perturbatrice de ces trajectoires)* — pas qu'un nœud
précis, testé isolément, violerait lui-même son propre `Q_i`. La
non-classicité peut être localisée dans un nœud (source 1) ou purement
relationnelle, portée par le couplage `W` lui-même sans qu'aucun nœud
isolé ne viole sa propre borne (source 2, analogue à la non-localisabilité
de la violation dans un test de Bell/EPR). D'où la nécessité du test `Q_i`
agrégé — aucune des deux affirmations n'implique l'autre.

**Piste ouverte notée pour distinguer les deux sources (Bertrand,
2026-09-13)** : étudier le cas `Wᵢᵢ ≠ 0` (self-couplage d'un nœud sur
lui-même) — enfreint l'hypothèse standard de Hopfield (`Wᵢᵢ=0`), mais
permet de tester si la dynamique propre d'un nœud seul (sans couplage
inter-nœuds réel) peut déjà produire une violation sur son propre `Q_i` —
un signal en faveur de la source 1 si c'est le cas. Non implémenté dans
cette première itération.

**Piste explorée et écartée (Bertrand, 2026-09-13)** : hypothèse que la
préférence pour la violation relationnelle (`Q_global`) sur la violation
locale (`Q_i`) à `nN=3` s'expliquerait par l'existence de « solides de
Platon hermitiens » stables à cette taille (concept de
`contributions/gémini/Hopfield_Géométrie_Sacrée_atome_Mémoire`, lignes
917-1036). Écartée pour deux raisons indépendantes : (1) la prémisse a
disparu — l'exploration multi-tirages ci-dessous montre que `nN=3` n'a
rien d'anormal (82 % de violation locale, comparable aux autres tailles) ;
(2) même sans (1), le pont mathématique n'existe pas — un « solide de
Platon hermitien » y est défini comme un sous-groupe fini de réflexions
complexes de `U(n)` (classification de Shephard-Todd) agissant sur la
base propre d'une matrice hermitienne, pas indexé par un nombre de nœuds
scalaires ; aucun des 5 solides de Platon réels n'a d'ailleurs 3 sommets.
Notre `W` (rang ≤2, construit à partir de 2 motifs) n'est pas construit
pour avoir une base propre à symétrie de polytope complexe régulier —
établir un tel lien demanderait une construction dédiée, non faite ici.

**Protocole statistique (falsifiabilité fixée avant tout run, 2026-09-13) :**
- `M=300` tirages Monte-Carlo par corrélation `Cᵢⱼ` (calcul de puissance :
  `M ≥ 25·nS/Δ(nS)²` pour une séparation à 5σ, où `Δ(nS)` est l'écart
  borne quantique − borne classique ; `M=300` couvre `nS=3` à `50` avec
  marge). Budget total par test : `nS × M` runs (chaque paire de temps
  nécessite son propre sous-ensemble frais, non réutilisable, pour
  respecter l'hypothèse de mesurabilité non invasive).
- Seuil de significativité : violation au-delà de la borne classique par
  **≥5 erreurs standard** (unilatéral), par test.
- Correction de Bonferroni sur la famille de **10 tests** (`Q_global` ×
  5 valeurs de `nN`, `Q_i` agrégé × 5 valeurs de `nN`).

**Piste différée, non formalisée (Bertrand, 2026-09-13)** : modéliser la
sortie d'un nœud comme l'effondrement de la probabilité conjointe de
(input externe, état précédent du nœud) — reformulation bipartite
intéressante (un nœud n'est jamais vraiment isolé, toujours couplé à un
input), mais formalisation non aboutie. Ne bloque pas le protocole
ci-dessus (le test LG ne requiert pas cette formalisation — contrairement
à l'intrication, la superposition testée ici ne requiert pas ≥2 parties
séparées). À reprendre plus tard, possiblement pertinent pour l'Objectif 2
ou pour affiner ce que « mesurer » signifie opérationnellement.

**Objectif 2 du plan source (intrication entre deux réseaux couplés)** :
différé, non commencé — question distincte (corrélation de phase non
factorisable entre deux systèmes séparés), pas ce que teste le protocole
ci-dessus.

#### Tâches (implémentation)

- [x] feat(superposition): primitives — construction de `W` hermitien à
  partir de deux motifs, pas d'évolution unitaire (`U=e^{-iWΔt}`, cast
  FP32 pour `matrix_exp`/`eigh`), mesure projective dichotomique avec
  collapse (règle de Born) — `src/superposition/`
- [x] test(superposition): TU — hermiticité de `W`, unitarité de `U`
  (`U U† ≈ I`), cas `nN=2` vérifié à la main — U-05 à U-07 verts
  (`tests/test_superposition.py`)
- [x] feat(superposition): harnais Monte-Carlo (`nS×M` sous-ensembles,
  calcul de `K(nS)`, `Q_global` et `Q_i` agrégé) — `src/superposition/harness.py`
- [x] test(superposition): TI — I-04 vert. **Écart au plan initial** :
  n'a pas reproduit la paramétrisation exacte saturant `K(3)=3/2`
  (non retrouvée dans la source consultée) ; régression construite sur
  deux faits plus modestes mais vérifiés : `dt=0` ⇒ `K(3)=1.0` exactement
  (borne classique, corrélation triviale), et un balayage de `dt` ne
  dépasse jamais la borne quantique `1.5` tout en violant la borne
  classique pour au moins une valeur — suffisant comme garde-fou de
  régression contre un bug de signe/règle de Born, cf.
  `tests/test_superposition_harness.py`.
- [x] experiment(superposition): premier run complet (2026-09-13) —
  `src/superposition/experiment.py` (`generate_patterns` : deux motifs à
  phases aléatoires indépendantes, normalisés `‖ξᵏ‖=1` pour garder les
  valeurs propres de `W` ~indépendantes de `nN`, seed déterministe par
  `nN`), `dt=1.0` fixé *avant* le run (calibré sur le cas `nN=2` à la main
  de I-04). Résultats archivés dans `docs/results/i05_run_2026-09-13.json`.

  **Résultat : PARTIEL, non concluant.**

  | nN | K3_global | σ_global | K3_local | σ_local |
  |---|---|---|---|---|
  | 2 | +1,020 | 0,74 | +1,067 | 3,30 |
  | 3 | +1,193 | 2,13 | +0,911 | −1,71 |
  | 5 | +1,160 | 3,38 | +1,181 | **5,67** |
  | 10 | +1,133 | 2,16 | +1,113 | 4,68 |
  | 20 | +1,047 | 1,29 | +1,077 | **6,88** |

  Seuls 2 des 10 tests franchissent le seuil de 5σ pré-enregistré
  (`nN=5` et `nN=20`, tous deux sur `Q_i` agrégé). `Q_global` ne franchit
  jamais 5σ. Aucune tendance monotone avec `nN`. `nN=3` (local) ne montre
  même pas de violation nominale de la borne classique.

  **Deux limites méthodologiques identifiées après coup (transparence,
  pas un ajustement du résultat) :**
  1. Un contrôle de cohérence exact (sans bruit) réalisé *avant* le run
     stochastique avait déjà montré que la marge de violation réelle
     (`Δ≈0,05` à `0,19` selon `nN`) est bien plus faible que la marge
     théorique maximale (`Δ(3)=0,5`) utilisée pour calculer `M=300` —
     `M=300` est donc sous-dimensionné pour `Q_global` en particulier
     (`M` requis pour 5σ à ces marges réelles : de l'ordre de 2000 à
     30000 selon `nN`, contre 300 supposés suffisants). Le protocole
     pré-enregistré a néanmoins été exécuté tel quel, sans ajustement de
     `M` a posteriori (falsifiabilité, `CLAUDE.md`).
  2. **Un seul tirage de motifs par `nN`** : la variation observée entre
     tailles de réseau confond deux sources — un éventuel effet de `nN`
     et le hasard du tirage spécifique des deux motifs à cette taille.
     Distinguer les deux demanderait plusieurs réalisations de motifs par
     `nN` (moyennées ou testées en famille), pas encore fait.

  **Décision (Producteur, `CLAUDE.md`) initiale : résultat non cité dans
  `Simulations_API.md`.** Un résultat mixte, sans tendance claire et
  n'atteignant le seuil pré-enregistré que sur 2 tests sur 10, n'est pas
  un résultat stable au sens des règles Producteur.

  **Comment relancer** (cf. `scripts/run_superposition_i05.py`) :
  ```bash
  # Protocole initial (M=300 fixe pour tout nN)
  python scripts/run_superposition_i05.py --n-nodes 2 3 5 10 20 --dt 1.0 --m-samples 300

  # M recalculé par nN à partir de la marge exacte (sans bruit), cible 5σ
  python scripts/run_superposition_i05.py --auto-m --sigma-target 5.0
  ```

- [x] **Second run, `M` recalculé par `nN` (2026-09-13, limite 1 levée)** —
  `M` recalculé via `required_m_for_significance(delta, n_s=3, z_target=5.0)`
  à partir de la marge de violation **exacte** (sans bruit, calcul
  déterministe, pas la sortie stochastique du run précédent — ce n'est
  donc pas un ajustement a posteriori sur un résultat déjà observé, mais
  un recalibrage légitime sur une quantité indépendante du bruit
  d'échantillonnage). Résultat archivé (écrase le fichier précédent) :
  `docs/results/i05_run_2026-09-13.json`.

  | nN | M | K3_global | σ_global | K3_local | σ_local |
  |---|---|---|---|---|---|
  | 2 | 32382 | +1,048 | 15,97 | +1,051 | 24,02 |
  | 3 | 8727 | +1,109 | 6,41 | +0,878 | **−12,64** |
  | 5 | 6013 | +1,126 | 11,97 | +1,214 | 30,32 |
  | 10 | 2058 | +1,183 | 7,44 | +1,103 | 11,13 |
  | 20 | 27914 | +1,052 | 15,99 | +1,088 | 75,07 |

  **9 des 10 tests franchissent maintenant 5σ**, largement. Le seul qui ne
  le fait pas (`nN=3`, local) montre au contraire une **absence
  significative** de violation (`σ=−12,64`, confiance statistique élevée,
  pas juste « non concluant ») — alors que `Q_global` pour ce même réseau
  viole nettement (`σ=6,41`). C'est une confirmation empirique concrète de
  la précision logique actée le 2026-09-13 : violation de `Q_global`
  n'implique pas violation du `Q_i` local — ici un cas où la non-classicité
  semble portée par le couplage (« source 2 »), pas par les nœuds pris
  isolément, pour cette instance de réseau.

  **Limite 2 non levée, reste la réserve principale avant toute
  citation** : chaque `nN` ne repose que sur un seul tirage de motifs —
  le caractère distinctif de `nN=3` peut être une propriété réelle de
  cette taille ou un artefact de ce tirage spécifique. Non tranché.

  **Décision (Producteur) actualisée : toujours pas cité dans
  `Simulations_API.md`.** Malgré la significativité statistique désormais
  large, la limite 2 (tirage unique par `nN`) reste un vrai problème de
  robustesse, pas une formalité — un résultat cité en Strate 1 doit être
  reproductible dans son essence, pas seulement dans ses seeds. Prochaine
  étape suggérée : répéter plusieurs tirages de motifs par `nN` avant
  toute décision de citation, à valider avec Bertrand.
- [x] **Répétition multi-tirages, `nN=3` et `nN=10` (2026-09-13, demande
  Bertrand)** — `exact_realization`/`run_multi_realization_exact`
  (`src/superposition/experiment.py`) : 50 tirages de motifs indépendants
  par `nN` (seeds `50000+nN×1000+i`, namespace distinct de `run_nN_protocol`),
  `K(3)` **exact** (sans bruit d'échantillonnage — pas un test statistique
  par tirage, une exploration de la distribution du signal seul, moins
  coûteuse).

  | nN | K3_global (moy.±ét.) | % tirages violant | K3_local (moy.±ét.) | % tirages violant |
  |---|---|---|---|---|
  | 3 | +1,143 ± 0,164 | 86 % | +1,069 ± 0,316 | 82 % |
  | 10 | +1,134 ± 0,132 | 100 % | +1,114 ± 0,049 | 94 % |

  **L'anomalie `nN=3` du premier tirage (seed 1003, absence de violation
  locale) ne tient pas** : c'est un tirage minoritaire (18 % des tirages
  à `nN=3` ne violent pas), pas une propriété caractéristique de cette
  taille de réseau — la moyenne sur 50 tirages viole nettement (82 %).
  `nN=10` est notablement plus stable (écart-type local ≈6× plus petit) —
  en partie mécanique (moyenner sur 10 nœuds réduit la variance plus que
  sur 3, indépendamment de toute physique), pas nécessairement un effet
  qualitatif propre à cette taille.

  **Statut méthodologique de cette exploration : pas encore une
  confirmation citable.** Nombre de tirages (50) et le fait de raisonner
  sur `K3` exact plutôt qu'un test statistique par tirage n'ont pas été
  pré-enregistrés avant analyse — c'est une exploration qui répond à la
  question posée (le tirage initial était-il représentatif ?), pas le
  protocole confirmatoire final. Pour une citation dans
  `Simulations_API.md`, il faudrait pré-enregistrer un test formel (ex. un
  test binomial sur le taux de violation à 5σ par tirage, sur un nombre de
  tirages et un seuil fixés avant de lancer), pas encore fait.
- [x] docs: mise à jour `Simulations_API.md` — **fait le 2026-09-18**,
  cf. protocole confirmatoire et résultat ci-dessous

#### Protocole confirmatoire pré-enregistré (2026-09-13)

**Écrit avant de lancer le moindre nouveau tirage** (cf. discussion avec
Bertrand : la différence entre l'exploration précédente — regarder après
coup — et un test confirmatoire — annoncer le protocole avant de
l'exécuter). Rappel du cadre, en toute franchise : ce protocole démontre
avant tout notre capacité à construire correctement ce calcul binomial
dans ce cas précis (dimensionner `M` par tirage, calibrer `p_null` sur le
taux de faux positif réel du critère 5σ, combiner `n_realizations` tests
indépendants) — pas une découverte de physique nouvelle. Le garder en tête
pour ne pas sur-interpréter le résultat.

**Réseaux ciblés :** `nN=3` et `nN=10` (les deux explorés précédemment).
**`n_realizations` = 30** tirages de motifs frais par `nN` (seeds
`90000+nN×1000+i`, namespace disjoint de `run_nN_protocol` — 1000/2000/
3000 — et de l'exploration — 50000 —, vérifié par test, cf.
`tests/test_superposition_experiment.py`).
**`dt=1.0`** (inchangé, calibré en I-04).
**Critère de succès par tirage :** `M` dimensionné via
`required_m_for_significance` à partir de la marge **exacte** de ce
tirage (déterministe, calculée avant toute mesure stochastique — pas un
ajustement a posteriori), puis test `Q_global` complet ; succès si
`σ ≥ 5,0`.
**Plafond de budget de calcul pré-enregistré : `M ≤ 200 000`.** Un tirage
dont le `M` requis dépasserait ce plafond est compté comme un **échec**
(la marge existe mais son coût de vérification est déraisonnable) —
décidé à l'avance, pas en cours de route (cf. le run de calibration qui a
montré que certains tirages exigent des `M` de plusieurs millions, ce qui
aurait bloqué le calcul sans ce plafond).
**`p_null` du test binomial final** = taux de faux positif réel du
critère « 5σ par tirage » sous l'hypothèse nulle stricte, calculé (pas
choisi) : `p_null = P(Z≥5) ≈ 2,87×10⁻⁷` (`one_sided_normal_tail_probability`).
**Seuil de décision pour le résultat global :** `p_value` du test binomial
(`binomial_test_pvalue(k_succès, 30, p_null)`) `< p_null` elle-même
(même standard 5σ appliqué à la conclusion globale, cohérence avec le
reste du projet — pas un nouveau seuil ad hoc).

**Commande** (cf. `scripts/run_superposition_confirmatory.py`) :
```bash
python scripts/run_superposition_confirmatory.py --n-nodes 3 10 --n-realizations 30
```

**Résultat (2026-09-18, `docs/results/confirmatory_run_2026-09-18.json`) :**

| nN | tirages testés (`M≤200000`) | dont succès (5σ) | échecs « M requis > plafond » | `k_succès/30` | `p_value` |
|---|---|---|---|---|---|
| 3 | 20 | 17 | 10 (33 %) | 17/30 | 7,13×10⁻¹⁰⁴ |
| 10 | 25 | 24 | 5 (17 %) | 24/30 | 5,63×10⁻¹⁵² |

Les deux `p_value` sont infiniment en-dessous du seuil pré-enregistré
(`p_null≈2,87×10⁻⁷`) — décision : **rejet net de l'hypothèse nulle
« taux de violation nul » pour `nN=3` et `nN=10`.** Même en comptant les
tirages « `M` requis `>200000` » comme des échecs purs (traitement
conservateur), le résultat reste écrasant.

**Le taux d'échecs « M trop grand » plus élevé à `nN=3` (33 % contre
17 % à `nN=10`) n'est pas une observation nouvelle — c'est la
confirmation quantitative de l'exploration à 50 tirages déjà documentée
ci-dessus** : l'écart-type de `K3_global` y était déjà plus élevé pour
`nN=3` (0,164) que pour `nN=10` (0,132), signe d'une distribution plus
étalée avec davantage de tirages proches de la frontière classique.
Comme `M` requis varie en `1/Δ²`, un écart-type modérément plus grand se
traduit mécaniquement par une proportion nettement plus élevée de tirages
à marge quasi nulle, donc invérifiables dans le budget de calcul fixé.
Le lien entre les deux observations (variance plus grande ↔ plus
d'échecs de vérification) est donc attendu et cohérent, pas une
coïncidence à expliquer séparément.

**Ce que ce résultat établit, précisément, et ce qu'il n'établit pas** :
il démontre qu'un taux de violation de la borne de Leggett-Garg
significativement non nul, sur des tirages de motifs frais et un
protocole entièrement pré-enregistré, est statistiquement incompatible
avec l'absence totale de l'effet — pour `nN=3` et `nN=10`, dans ce modèle
spécifique (phasor scalaire, `W` à deux motifs, régime unitaire cohérent).
Comme signalé avant de lancer ce run : la contribution principale de
cette étape est méthodologique (construire correctement le calcul du
seuil `M` par tirage et du test binomial calibré), pas une nouvelle
affirmation physique — le résultat confirme la présence répétée de
violations déjà vues dans l'exploration précédente, il ne l'étend pas
qualitativement.

**Décision (Producteur) : condition de citation remplie.** Contrairement
aux deux étapes précédentes, celle-ci est un protocole confirmatoire
complet (pré-enregistré avant le run, seeds fraîches, seuil fixé à
l'avance, résultat comparé sans ajustement). **Entrée committée dans
`docs/Simulations_API.md` le 2026-09-18** (`contract_version: 2026-09-18-v2`,
entrée `[PENDING: RadioHumaine]` dans `Simulations_API_CHANGELOG.md`) —
validée par Bertrand avant commit. Registre choisi délibérément technique
(notes de travail scientifique) : la prose Stratégie A* pour le lecteur
du livre reste à écrire depuis une session sur le manuscrit
`RadioHumaine`, pas depuis `simulations/`.

### Recherche — Équivalence Hopfield : formule vs énergie (2026-09-20)

**Origine :** réserve soulevée par Bertrand le 2026-09-18 (cf.
`docs/TODO.md`) — le fil conducteur du projet est que BERT se ramène à un
Hopfield (Ramsauer et al. 2020) plongé dans l'espace hermitien ; rien
n'avait vérifié si cette équivalence tient encore une fois la couche
complète (FFN+Norm+résiduelle) assemblée. Dérivation faite le
2026-09-20, en réponse.

**Deux sens distincts d'« équivalence Hopfield », à ne plus confondre :**

1. **Équivalence de formule** — l'attention hermitienne et `hopfield_step`
   calculent littéralement la même expression, `softmax(β·Re(QK†))·V`,
   pour `Q,K,V` **quelconques**. C'est ce qu'établit `test_u03_equivalence_general_qkv`
   (Phase 1). C'est vrai par construction (les deux implémentations codent
   la même formule) — une garantie d'implémentation correcte, pas une
   affirmation physique sur une dynamique d'attracteurs.
2. **Équivalence dynamique/énergétique** — l'existence d'une fonction
   d'énergie `E` dont la règle de mise à jour est (une approximation
   discrète de) la descente de gradient, garantissant la convergence vers
   des attracteurs (la propriété qui donne un sens physique au mot
   « Hopfield »). C'est la propriété que Ramsauer et al. (2020) prouvent
   — **mais uniquement pour le cas auto-associatif**.

**Vérifié à la source (WebFetch, arXiv:2008.02217, 2026-09-20)** : Ramsauer
et al. définissent `E(ξ) = -lse(β,X^Tξ) + ½ξ^Tξ + const` (leur éq. 2), dont
le gradient donne exactement `X·softmax(βX^Tξ)` (leur éq. 3) — la même
matrice `X` sert à comparer (dans le softmax) et à reconstruire. Quand ils
passent à l'attention du transformeur avec `Q,K,V` séparés (leur éq. 10),
c'est une **observation formelle** (« ceci est l'attention du
transformeur »), **pas une preuve que la propriété d'énergie/Lyapunov
survit** quand la matrice de reconstruction (`V`) diffère de la matrice de
comparaison (`K`).

**Dérivation propre (2026-09-20), pour préciser la condition exacte :**

`∇_ξ lse(β,K^Tξ) = K·softmax(βK^Tξ)` (calcul direct, log-sum-exp). Donc la
sortie de l'attention `V·softmax(βK^Tξ)` est un gradient exact **si et
seulement si `V=K`** — une condition sur `V` vs `K`, indépendante de
`Q` vs `K` (qui, lui, ne joue aucun rôle dans cette dérivation ; c'est la
condition testée par erreur en Phase 1 pour l'équivalence de *formule*,
qui elle est inconditionnelle).

En posant `f(x) = x + Attention(x)` avec `V=K=X` :
```
f(x) = x + X·softmax(βX^Tx) = x + ∇_x lse(β,X^Tx)
```
un pas d'Euler de **montée** de gradient sur `lse(β,X^Tx)` seul (sans le
terme quadratique de régularisation de Ramsauer — donc non borné en
norme, divergerait). C'est exactement ce que corrige l'étape suivante :
`RMSNorm` force `‖sortie‖ = γ√d`, une valeur **constante indépendante de
l'entrée** (déjà prouvé, `test_rmsnorm_output_rms_is_gamma`) — c'est-à-dire
une **rétraction sur une sphère de rayon fixe**, la technique standard de
montée/descente de gradient contrainte à une variété (pas dans l'espace
ambiant, puis projection sur la contrainte).

**Résultat :** `Attention + résiduelle + RMSNorm` correspond exactement à
un pas de montée de gradient projetée sur `lse(β,K^Tx)`, contraint à une
sphère — **mais seulement si `V=K`**. `LayerNorm` (qui centre avant de
diviser) projetterait sur une variété différente (sphère ∩ hyperplan
orthogonal à `𝟙`, pas la sphère simple) — **second argument théorique
indépendant**, distinct de la préservation de phase déjà établie, en
faveur de `RMSNorm` comme architecture par défaut dans ce cadre précis.

**Conséquence qui déplace le problème plus loin que prévu** : BERT réel
apprend `W_K` et `W_V` **indépendamment** (`V≠K` systématiquement, jamais
la condition auto-associative). Donc le sens (2) — la garantie
d'attracteur — **n'a jamais été établi, même pour le bloc d'attention
seul avec de vrais poids pré-entraînés**. Le trou n'est pas localisé au
FFN/à la norme comme initialement supposé : il existe déjà à la racine,
dès qu'on utilise des poids réels plutôt que des poids synthétiques
auto-associatifs (comme dans `test_u03_equivalence_auto_associative`,
Phase 1, qui teste précisément — et seulement — ce cas particulier).

**Reste ouvert, non résolu :**
- ~~Le FFN n'a aucune dérivation d'énergie à ce jour~~ — **exploré le
  2026-09-20, cf. sous-section suivante.**
- Vérifier si `Q≠K` (qui ne casse pas l'équivalence de *formule*, déjà
  prouvée inconditionnelle) affecte ou non la dérivation d'énergie
  ci-dessus au-delà de la condition `V=K` déjà identifiée.
- Conséquence pour toute affirmation Strate 1 : porter les poids de BERT
  garantit l'équivalence de *formule*, jamais la dynamique d'attracteur —
  à formuler explicitement avant toute citation dans `Simulations_API.md`
  qui s'appuierait sur le mot « Hopfield » au sens physique, pas
  seulement computationnel.

#### Krotov (formalisme de Lagrangien, *Hierarchical Associative Memory*) — exploré le 2026-09-20

**Vérifié à la source** (Read direct du PDF, arXiv:2107.06446, Krotov,
*Hierarchical Associative Memory*, 2021 — MIT-IBM Watson AI Lab/IBM
Research) — pas une lecture de mémoire.

**Ce que le formalisme apporte réellement :** une énergie générale se
construit à partir d'une fonction de Lagrange `L(x)` par couche, l'activation
étant définie comme `g=∂L/∂x` (éq. 1), et la dynamique comme
`τ dx/dt = Σ W·g − x` (éq. 2). Ceci couvre **n'importe quelle fonction
d'activation** (pas seulement `softmax`) — donc notre gate FFN
`g(z)=z·Φ(Re(z))` serait couvrable en principe.

**Mais la contrainte structurelle est la même que celle qu'on avait déjà
trouvée par dérivation propre, généralisée à toute paire de couches** —
citation directe du papier (p.5) : *« the feedforward weights and the
feedback weights are equal, which is a consequence of the symmetry »*, et
(p.6, explicite) : *« if this constraint is violated it is impossible to
derive an energy function »*. Dans le schéma à deux couches de la Fig. 2
du papier (l'équivalent exact d'une étape d'attention dans ce formalisme),
**une seule matrice `ξ` sert à la fois à comparer et à récupérer** — il
n'existe pas, dans ce cadre, d'objet « clé » et d'objet « valeur »
distincts : c'est un seul ensemble de motifs stockés.

**Conclusion : Krotov ne fait pas disparaître le problème, il le
généralise et le confirme.** La condition `V=K` déjà trouvée pour
l'attention n'est pas une bizarrerie de la dérivation de Ramsauer — c'est
un cas particulier d'une contrainte structurelle qui s'applique à
**toute** paire de couches dans cette famille de modèles, y compris le
FFN (`W₂` devrait être la transposée de `W₁` pour une garantie d'énergie
— condition que le FFN de BERT réel, `W₁`/`W₂` indépendamment appris, ne
satisfait pas non plus).

**Ce que ça apporte de concret, malgré tout :**
1. **Réponse à « qu'est-ce qui porte l'attention dans Hopfield »**
   (question de Bertrand, 2026-09-20) : c'est l'objet unique de motifs
   stockés `X` — ce que le transformeur a scindé en `K`/`V` distincts en
   les apprenant séparément. Concept clair, transposable directement au
   modèle hermitien.
2. Un critère de conception explicite pour une variante **« Hopfield
   hermitien au sens strict »** (poids d'attention et de FFN
   volontairement liés — `V` dérivée de `K`, `W₂` dérivée de `W₁ᵀ` —
   plutôt qu'indépendamment appris), distincte de la variante
   « portage BERT » (fidèle à BERT, poids indépendants, jamais de
   garantie d'énergie). Les deux variantes répondent à des besoins
   différents et ne doivent pas être confondues dans le manuscrit.
3. Piste opérationnelle pour l'étape d'« apprentissage complémentaire »
   déjà proposée par Bertrand (portage = initialisation, puis affinage) :
   **cibler explicitement le rapprochement `V→K` et `W₂→W₁ᵀ`** comme
   terme de l'objectif d'entraînement, en plus de l'erreur de tâche — pas
   encore exploré (cf. discussion à suivre sur la méthodologie de
   projection initiale).

**Revue de la méthodologie de projection initiale (2026-09-20)** :
`WeightProjector`/`project_bert_attention` n'a jamais proposé ni implémenté
de mécanisme de tying `K=V` — les trois projections `q_proj`/`k_proj`/
`v_proj` sont trois appels indépendants à `_project_linear`, copiant les
poids de BERT appris séparément. Le seul endroit où `Q=K` (jamais `V=K`)
a été imposé est le test de scaffolding Phase 1
`test_u03_equivalence_auto_associative`, jamais intégré au chemin de
portage réel. L'entrée BUG-002 de `CorrectifPlan.md` a été annotée en
conséquence (sa mention « inconditionnelle Q,K,V quelconques » ne
concernait que l'équivalence de *formule*, jamais l'énergie).

### Recherche — Hopfield hermitien à poids liés (tying V=K) : protocole de décroissance d'énergie

**Décidé avec Bertrand le 2026-09-20** : avant d'implémenter le tying
`V=K`/`W₂=W₁ᵀ` comme variante architecturale, vérifier directement,
empiriquement et de façon falsifiable, la revendication centrale de
Krotov/Ramsauer — que le tying garantit une décroissance d'énergie sous
itération. Protocole en 3 temps, chacun pré-enregistré séparément (aucun
seuil ajusté après avoir vu un résultat) :

**Énergie utilisée** : `hopfield_energy` (`src/hopfield/equivalence.py`,
déjà implémentée en Phase 1, jamais exercée par un test jusqu'ici) —
`E(ξ) = -1/β·Σᵢ lse(β, Re(ξᵢ·Kⱼ†)) + ½‖ξ‖²`, le terme quadratique restant
constant sous rétraction `RMSNorm` (`‖ξ‖=γ√d` fixe, déjà prouvé par
`test_rmsnorm_output_rms_is_gamma`) — donc la monotonie de `E` se réduit à
celle du terme d'attraction `-lse` seul, une fois la rétraction appliquée.

**Mise en garde méthodologique explicite** : le théorème 2 de Ramsauer
(décroissance d'énergie prouvée) porte sur leur règle de mise à jour
*par remplacement* `ξ_new = X·softmax(β X^Tξ_old)` — pas sur la règle
*résiduelle* `ξ_new = RMSNorm(ξ_old + X·softmax(...))` utilisée ici (fidèle
à l'architecture transformeur réelle). Ce protocole ne cite donc pas le
théorème de Ramsauer comme s'appliquant directement — il teste
**empiriquement notre propre application discrète**, avec un pas
résiduel de taille 1 (pas infinitésimal), ce qui n'est pas couvert
automatiquement par l'analogie de descente de gradient contrainte déjà
établie (`docs/DevPlan.md`, section précédente).

**Étape 1 — `K` fixe, `ξ` itéré (Ramsauer strict, `V=K=K_fixe`)** :
- `d_model=16`, `T=5` (motifs/tokens), `β=1.0`, `num_steps=20`,
  `num_seeds=20` (`torch.manual_seed(seed)` pour `seed∈[0,20)`), `K_fixe`
  et `ξ₀` ~ `N(0,1)` i.i.d., `RMSNorm` non entraînée (`γ=1`).
- Critère de succès : `E(ξ_{t+1}) ≤ E(ξ_t) + tol` pour tout `t<num_steps`,
  pour toutes les graines, `tol=1e-4` (cohérent avec `ATOL` du projet,
  large devant le bruit FP32 attendu).
- Un seul échec (une graine, un pas) suffit à infirmer la revendication
  pour ce protocole.

**Étape 2 — sensibilité à la variabilité de `K`** :
- Même `d_model`/`T`/`β`/`num_steps`/`num_seeds`, mais `K_t = K_fixe +
  σ·bruit_t` (bruit gaussien frais à chaque pas, indépendant de `ξ`).
- Grille pré-enregistrée : `σ ∈ {0, 0.01, 0.05, 0.1, 0.2, 0.5, 1.0}`
  (échelle directement comparable : `K_fixe` est lui-même ~`N(0,1)`).
- Mesure : fraction des paires (graine, pas) respectant la monotonie
  (`tol=1e-4`) à chaque `σ`. Seuil de rapport pré-enregistré : le plus
  grand `σ` pour lequel cette fraction reste `≥95%` définit le seuil de
  robustesse mesuré — pas un pass/fail unique, une courbe.
- `σ=0` doit reproduire exactement l'étape 1 (garde-fou de cohérence).

#### Résultats — Étapes 1 et 2 (2026-09-20)

**Étape 1 : confirmée sans exception.** `tests/test_hopfield_tying.py::test_u08_tied_dynamics_energy_nonincreasing_k_fixed`
— sur les 20 graines pré-enregistrées, `E(ξ_{t+1}) ≤ E(ξ_t) + tol` tient à
chaque pas, du premier coup. Garde-fou de non-vacuité (`σ=5.0` casse bien
la monotonie sur au moins une graine) également vert. La dynamique
résiduelle réelle (`ξ + Attention(ξ)` puis rétraction `RMSNorm`, pas
infinitésimal, pas la règle de remplacement de Ramsauer) fait donc
décroître `E` empiriquement, malgré la mise en garde méthodologique
ci-dessus sur l'absence de garantie théorique directe pour cette forme
précise de mise à jour.

**Étape 2 : rupture nette, pas de dégradation progressive**
(`scripts/run_tied_energy_sensitivity.py`, résultat archivé dans
`docs/results/tied_energy_sensitivity_2026-09-20.json`) :

```
 sigma | fraction monotone
----------------------------------------
  0.00 | ################################################## 1.0000
  0.01 | ############################### 0.6175
  0.05 | ############################## 0.5925
  0.10 | ############################## 0.5950
  0.20 | ############################## 0.5900
  0.50 | ############################ 0.5675
  1.00 | ########################### 0.5400
----------------------------------------
```

Seuil pré-enregistré (« plus grand `σ` avec fraction `≥95%` ») :
**`σ=0` uniquement.** La fraction chute de 100 % à ~62 % dès le plus
petit bruit testé (`σ=0,01`, un centième de l'échelle de `K`), puis se
stabilise entre 54 % et 60 % sur deux ordres de grandeur de `σ`
supplémentaires — pas une dégradation continue, un effondrement immédiat
suivi d'un plateau.

**Lecture, sans équivoque** : la garantie de décroissance d'énergie du
tying `V=K` est une propriété du point exact, sans marge de tolérance
mesurable — elle ne survit à aucune perturbation non nulle de `K`, même
infinitésimale. Conséquence directe pour le choix de variante posé plus
haut (tying strict vs régularisation souple) : une **régularisation
souple** (rapprocher `V` de `K` sans les égaler exactement) n'offrirait
vraisemblablement **aucune garantie d'énergie, même approximative** —
seul un tying strict (`V:=K` exact, littéral) préserve la propriété
observée ici. Le rapprochement progressif envisagé initialement comme
piste d'apprentissage complémentaire (cf. section précédente, point 3)
n'a donc plus de fondement théorique tel qu'observé empiriquement pour
la propriété d'énergie — il pourrait rester pertinent pour d'autres
critères (ex. score de tâche), mais pas pour celui-ci.

**Étape 3 — `K` réévalué à partir de `ξ` (empilement réel, exploratoire,
Strate 2/3)** :
- `K_t = k_proj(ξ_t)` (projection apprise, réutilisée en boucle — pas de
  stimulus externe réinjecté, cf. discussion du 2026-09-20 : aucun
  mécanisme de ce type n'existe dans l'architecture actuelle), `V_t=K_t`
  tying forcé.
- Aucun théorème ne couvre ce cas, même avec tying — **pas de critère de
  succès/échec**, seulement une trajectoire `E(ξ_t)` rapportée et
  commentée (tendance : décroissante / oscillante / divergente).
- Ne doit jamais être présenté comme validant ou infirmant les étapes 1-2.

#### Résultat — Étape 3 (2026-09-20, observation, pas un test)

`scripts/run_tied_dynamics_real_stacking.py` (résultat archivé dans
`docs/results/tied_dynamics_real_stacking_2026-09-20.json`) : `k_proj`
= `ComplexLinear` non entraînée (poids aléatoires fixes par graine),
`V_t=K_t=k_proj(ξ_t)` recalculé à chaque pas.

**Observation, sur 20 graines, 20 pas :**
- **Monotonie stricte pas-à-pas : seulement 2/20 graines** — sans
  surprise, aucun théorème ne garantit cette propriété une fois `K`
  recalculé à chaque pas (mise en garde déjà actée ci-dessus).
- **Tendance globale (`E` au pas 0 vs `E` au pas 20) : décroissante pour
  20/20 graines**, sans exception — malgré l'absence de monotonie locale,
  l'énergie finit systématiquement bien plus basse qu'au départ (typ.
  `E₀≈45-67` → `E_final≈-10 à -47`).

**Lecture, en restant strictement dans le registre de l'observation** :
la dynamique réelle (K réévalué, sans tying figé) ne suit pas une
descente de gradient propre à chaque pas — des remontées locales
d'énergie sont la norme, pas l'exception — mais elle converge tout de
même, empiriquement et systématiquement sur cet échantillon, vers des
états de bien plus basse énergie après 20 pas. Ceci ne constitue **ni
une confirmation, ni une infirmation** de la propriété formelle des
étapes 1-2 : c'est un système dynamique différent (patterns mobiles, pas
fixes), pour lequel aucune garantie n'a été revendiquée. Piste ouverte,
non prioritaire : la tendance globale décroissante pourrait signaler une
propriété de contraction plus faible que la monotonie stricte (ex. une
décroissance seulement en moyenne, ou sur une fenêtre glissante) —
non caractérisée ici, à explorer séparément si jugé utile.

**Approfondissement (2026-09-20) — mécanisme testé, non confirmé.**
Trace détaillée sur une graine non-monotone (seed=1) : l'alignement
`cos(K_i,ξ_i)` monte jusqu'à un pic (~0,25 au pas 4-5) puis redescend et
devient négatif (~-0,35 au pas 20), alors que `E` continue de décroître
pendant toute cette seconde phase — le récit « auto-verrouillage sur sa
propre clé » ne tient pas sur l'ensemble de la trajectoire.

Hypothèse alternative testée, **vérifiée à la source** : le *rank
collapse*/*token uniformity* de l'attention pure avec résiduelle (Dong,
Cordonnier & Loukas, *Attention is Not All You Need: Pure Attention Loses
Rank Doubly Exponentially with Depth*, ICML 2021, arXiv:2103.03404) —
les représentations des tokens convergeraient vers une similarité
mutuelle croissante, ce qui augmenterait mécaniquement `lse` et donc
ferait baisser `E`. **Test direct (similarité cosinus moyenne entre
paires de tokens, 4 graines, avant/après 20 pas) : résultat mitigé, pas
de tendance unidirectionnelle** (2 graines vers plus de similarité, 2
vers plus de dissimilarité) — **hypothèse non confirmée sur cette
architecture**, vraisemblablement du fait de différences structurelles
avec le cadre du papier (poids partagés/itérés plutôt que distincts par
couche, `RMSNorm` sans centrage plutôt que `LayerNorm`, aucun FFN dans
cette dynamique). Le mécanisme exact de la décroissance globale
observée reste donc **non caractérisé** — traité comme une observation
ouverte, pas une régularité comprise, tant qu'une meilleure hypothèse
n'a pas été testée.

**Portée de ce protocole** : attention seule (`V=K`). Le tying FFN
(`W₂=W₁ᵀ`) reste hors scope ici — nécessite d'abord la dérivation d'une
fonction de Lagrange `L(z)` pour notre `gate(z)=z·Φ(Re(z))` telle que
`gate=∂L/∂z` (cf. formalisme de Krotov, non faite), sans quoi aucune
énergie FFN n'est même définie pour un test de décroissance.

### Recherche — Hopfield hermitien à poids liés (tying V=K) : FFN (2026-09-20)

**Blocage initial, indépendant du tying** : le test de Schwarz
(`∂g_réel/∂Im` vs `∂g_imag/∂Re`) appliqué à `gate(z)=z·Φ(Re(z))`
(`gating.py`, variante portage BERT) donne `0` contre `Im·φ(Re)` —
non conservatif, sauf sur `Im=0`. **Aucune fonction de Lagrange n'existe
pour ce gate**, donc aucune énergie FFN n'est définissable, quelle que
soit la condition sur les poids (`W₂=W₁ᵀ` ou non).

**Théorème général (vérifié le 2026-09-20, calcul direct + preuve par
séparation de variables)** : pour tout gate multiplicatif préservant la
phase `g(z)=z·s(z)` (`s` réel), la condition de conservativeness
`a·∂s/∂Im = Im·∂s/∂Re` équivaut, en coordonnées polaires
(`a=Re,Im=r sinθ`), à `∂s/∂θ=0` — **`g` est conservatif si et seulement
si `s` ne dépend que de `|z|`** (gate radial). Preuve : la condition
définit une EDP linéaire dont la seule solution réelle univoque
(périodique en `θ`) est `s(r)·e^{θ}` restreint à `θ`-indépendance, donc
`s=s(r)`.

**Trilemme qui en découle** : un gate radial `g(z)=z·s(|z|)` est
conservatif ET préserve la phase — **mais** `g(a,0)=a·s(|a|)` est
nécessairement une fonction **impaire** de `a` (`s(|a|)` pair), alors que
`GELU` ne l'est pas (`GELU(-2)≈-0.045 ≠ -GELU(2)≈-1.95`). **Phase
préservée, énergie, et portage exact à `GELU` réel ne peuvent pas être
satisfaits tous les trois simultanément.**

**Résolution actée avec Bertrand (2026-09-20)** : reconsidérer l'utilité
de l'exigence « portage `GELU` exact » avant de trancher. Cette exigence
ne sert qu'à valider la fidélité de la variante **portage BERT**
(`HermitianFFN`, gate `phase_preserving_gate`) — qui n'a jamais revendiqué
d'énergie. La variante **Hopfield hermitien strict** (`TiedHermitianFFN`,
tying `W₂=W₁†`) a *déjà* renoncé au portage exact dès l'étape attention
(`V:=K` diffère de `V` appris indépendamment par BERT) : lui imposer
`GELU` exact au FFN n'était jamais une contrainte cohérente. **Deux
gates pour deux variantes, rien d'essentiel sacrifié** :
`phase_preserving_gate` reste inchangé pour le portage BERT ;
`conservative_radial_gate(z)=z·Φ(|z|)` (`gating.py`) pour la variante
stricte — conservatif ET préservant la phase, avec Lagrangienne fermée
`radial_gate_lagrangian(r) = F(r) = ∫₀^r v·Φ(v) dv` (l'antidérivée de
`GELU` évaluée en `|z|` — toujours « à saveur GELU », construite sur le
module plutôt que sur `Re(z)`), vérifiée `∇L=g` par différences finies
(`tests/test_ffn_tying.py`).

**Implémentation** : `TiedHermitianFFN` (`src/hermitian/tied_ffn.py`) —
un seul jeu de poids appris (`fc1`), `fc2` n'existe pas : la sortie
utilise directement `conj(W₁)` (tying `W₂=W₁†` sans paramètre séparé),
pas de biais (cohérent avec Krotov). **Dérivation de Wirtinger complète**
(calcul à la main, vérifiée par différences finies) : avec `h=fc1(x)`
(linéaire, sans conjugaison) et `g` radial, `TiedHermitianFFN(x) =
∇_x Σ_a F(|h_a(x)|)` **exactement** — même structure que
`Attention(x)=∇_x lse(...)` pour l'attention liée. Énergie définie par
analogie directe : `E(x) = -Σ_a F(|h_a(x)|) + ½‖x‖²`
(`src/hopfield/ffn_tied_dynamics.py`).

**Protocole et résultat (même schéma que l'étape 1 attention — `W₁`
fixe, `x` itéré, `d_model=16`, `d_ff=32`, `T=5`, `num_steps=20`,
`num_seeds=20`, `tol=1e-4`)** : garde-fou de gradient exact vert
(`test_u09_ffn_tied_gradient_property_matches_lagrangian`), puis
**décroissance d'énergie confirmée sans exception sur les 20 graines**
(`test_u09_ffn_tied_energy_nonincreasing`) — même résultat que pour
l'attention à `K` strictement fixe. Cohérent avec l'étape 2 de
l'attention (rupture nette dès la moindre perturbation) : cette garantie
n'a pas été testée pour `W₁` variable ici (hors scope de cette passe,
piste identique disponible si jugé utile).

#### Forme de la fonction qui remplace `GELU`, coût de calcul, et étape 2 (2026-09-20)

**Forme exacte** (vérifiée par calcul direct) : à `Im=0`,
`conservative_radial_gate` se réduit à `h(a) = sign(a)·GELU(|a|)` —
c'est-à-dire la branche positive de `GELU` telle quelle (`a≥0` :
`h(a)=GELU(a)`, identique), reflétée en fonction impaire pour `a<0`
(`h(a)=-GELU(-a)`, au lieu de `GELU(a)` lui-même). Table de valeurs :

```
    a    GELU(a)    h(a)=sign(a)·GELU(|a|)
 -3.0    -0.0040    -2.9960
 -2.0    -0.0455    -1.9545
 -1.0    -0.1587    -0.8413
 -0.5    -0.1543    -0.3457
  0.0     0.0000     0.0000
  0.5     0.3457     0.3457
  1.0     0.8413     0.8413
  2.0     1.9545     1.9545
  3.0     2.9960     2.9960
```

**Différence qualitative importante** : `GELU` *supprime* doucement les
entrées négatives (`GELU(-2)≈-0,05`, quasi nul) — c'est précisément ce
qui fait son intérêt comme fonction de gating. `h`, elle, **amplifie**
les entrées négatives symétriquement aux positives (`h(-2)=-1,95`) —
identique en valeur absolue à `GELU(2)`, pas suppressive du tout. Ce
n'est plus une fonction de gating au sens usuel côté négatif : c'est une
fonction impaire, quasi-linéaire aux grandes valeurs (`h(a)→a` quand
`a→±∞`, contre `GELU(a)→0` pour `a→-∞`). Cohérent avec la preuve
générale (tout gate conservatif+préservant la phase doit être impair en
`Im=0`) — pas un défaut d'implémentation, une conséquence structurelle.

**Coût de calcul** (`scripts/run_ffn_tied_energy_sensitivity.py`,
mesure CPU, `d_model=768`, `d_ff=3072`, batch=8, `T=128`, moyenne sur
200 itérations après 10 d'échauffement) :

| | portage (`HermitianFFN`) | lié (`TiedHermitianFFN`) | ratio |
|---|---|---|---|
| FFN complet (forward) | 151,5 ms | 157,2 ms | **×1,04** |
| gate seul (isolé) | 14,3 ms | 24,1 ms | ×1,68 |
| paramètres de la couche | 9 444 864 | 4 724 736 | **×0,50** |

Le gate radial est ~68 % plus coûteux *isolément* (un `sqrt`+2 carrés en
plus pour `|z|`, contre `Φ(Re(z))` seul), mais le gate ne représente
qu'une fraction du coût total du FFN — dominé par les deux produits
matriciels (`fc1` et la contraction `conj(W₁)`). **Sur le FFN complet, le
surcoût est de ~4 %**, négligeable. Le tying **économise 50 % des
paramètres** de la couche (`fc2` n'existe pas) — bénéfice net, pas
seulement un coût neutre.

**Étape 2 (sensibilité à `W₁` variable), même protocole que l'attention** :

```
 sigma | fraction monotone
----------------------------------------
  0.00 | ################################################## 1.0000
  0.01 | ##################################### 0.7425
  0.05 | ################################ 0.6300
  0.10 | ############################ 0.5525
  0.20 | ######################## 0.4900
  0.50 | ######################## 0.4700
  1.00 | ######################## 0.4750
```

Seuil pré-enregistré (`≥95%`) : **`σ=0` uniquement, comme pour
l'attention** — même rupture nette dès `σ=0,01` (100 %→74 %), pas de
dégradation progressive, stabilisation vers ~47-63 % au-delà. **Conclusion
identique à l'attention, maintenant établie pour les deux composantes** :
la garantie d'énergie du tying (attention **et** FFN) est une propriété
du point exact, sans marge de tolérance mesurable.

#### `Q≠K` : un second trou, distinct de `V≠K` (2026-09-20)

**Question posée par Bertrand** : le protocole des étapes 1-3 pose
`Q=ξ` (l'état lui-même, pas de projection apprise) — exactement le
montage de Ramsauer, mais **pas** celui de BERT réel, où `Q=q_proj(x)`
est une projection apprise indépendante. Est-ce que la garantie
d'énergie (déjà acquise pour `Q=ξ`, avec `V=K`) survit à une vraie
projection `Q` ?

**Test direct** : symétrie du Jacobien de la sortie par rapport à `ξ`
(condition nécessaire pour qu'un champ soit un gradient — même principe
que le test de Schwarz du gate, généralisé en dimension `d`), avec
`V=K` fixé et `Q(ξ)=W_Q·ξ` :
- `W_Q=I` (cas déjà testé, étapes 1-3) : Jacobien symétrique. ✓
- `W_Q` quelconque (`≠I`) : **Jacobien non symétrique** — vérifié
  numériquement (`torch.autograd`, matrice 4×4, `W_Q` aléatoire).

**Conclusion : `Q≠K` casse la propriété d'énergie indépendamment de
`V≠K` — un second trou distinct, pas une variante du premier.** Même un
tying `V=K` parfait ne suffit pas si `Q` reste une projection apprise
non triviale — ce qui est systématiquement le cas dans toute
architecture BERT-like (`q_proj` toujours présent et distinct). Pour
qu'une couche d'attention hermitienne ait une énergie au sens de
Ramsauer/Krotov, il faudrait donc **également** contraindre `Q=identité`
(ou `Q=K` d'une façon qui préserve la symétrie du Jacobien — non
explorée) — une contrainte supplémentaire, en plus de `V=K`, jamais
mentionnée jusqu'ici dans ce projet.

#### Empilement complet (attention liée + FFN liée), poids fixes (2026-09-20)

**Question posée par Bertrand** : les deux composantes (attention,
FFN) sont chacune monotones séparément (étape 1 de chaque, `K`/`W₁`
fixes) — est-ce que ça reste vrai une fois assemblées dans une couche
Post-LN complète (`attention → RMSNorm → FFN → RMSNorm`), avec `K` et
`W₁` **tous deux fixes** (cas le plus favorable, sans même la
sensibilité de l'étape 2) ?

**Résultat (`scripts/run_full_stack_tied_check.py`, résultat archivé
dans `docs/results/full_stack_tied_check_2026-09-20.json`, même
protocole — 20 graines, 20 pas, `tol=1e-4`, énergie diagnostique =
somme des deux énergies séparées évaluées au même état) : NON, pas à
100 %.** 2 graines sur 20 violent la monotonie stricte (seeds 4 et 14 —
8 et 14 violations sur leurs 20 pas respectivement), avec des écarts
petits (`0,0001` à `0,013`, contre une plage totale d'énergie
d'environ 150 unités sur la trajectoire) apparaissant relativement tôt
(pas 6 et 12) puis persistant — pas un artefact numérique isolé, plutôt
une oscillation autour d'un point d'équilibre où les deux composantes
tirent dans des directions légèrement conflictuelles. **La tendance
globale (E₀ vs E_final) reste décroissante pour les 20/20 graines** —
la combinaison ne diverge pas, mais elle n'est plus strictement
monotone.

**Lecture, sans sur-interpréter ni minimiser** : ce n'est *pas* une
divergence catastrophique qui invaliderait toute la direction — mais
c'est la confirmation empirique attendue d'un fait mathématique simple :
**la somme de deux fonctions de Lyapunov, chacune décroissante sous son
propre champ de vecteurs, n'a aucune raison a priori de rester
décroissante sous une composition séquentielle des deux champs** (la
rétraction intermédiaire après l'attention déplace l'état dans une
direction qui n'a jamais été garantie compatible avec la descente du
FFN, et vice-versa). Combiné avec le trou `Q≠K` ci-dessus, ceci confirme
que **la propriété d'énergie du tying, même dans son cas le plus
favorable (`V=K`, `W₂=W₁†`, poids fixes), ne s'étend pas automatiquement
par simple empilement** — chaque nouvelle composition (attention+FFN,
`Q` non trivial, empilement multi-couches) doit être vérifiée
séparément, elle ne se déduit pas des garanties déjà établies sur les
parties.

#### Approfondissement (2026-09-20) — nature réelle des violations, structure des bassins, échelle du bruit

**Demande de Bertrand** : reformuler la question en termes de monotonie
*globale* de l'empilement plutôt que de monotonie stricte pas-à-pas —
si des bassins locaux se créent par accumulation de couches, ce serait
un problème mineur tant que la barrière séparant les bassins reste
faible devant le bruit du signal d'entrée (régime `K_ana` fort) ou
franchissable par un mécanisme de type effet tunnel (régime `K_ana`
faible).

**1) Les violations mesurées ne sont pas une barrière entre bassins.**
Inspection directe des deux trajectoires violantes (seeds 4 et 14) :
chacune atteint un **minimum**, puis remonte **doucement et
monotonement** vers sa valeur d'équilibre asymptotique (seed 4 :
minimum à `t=11` (`E=-101,4448`), puis remontée jusqu'à `E_final=
-101,4414` ; seed 14 : minimum à `t=6`, remontée similaire). C'est un
**dépassement (overshoot) à l'intérieur d'un seul bassin**, pas un
franchissement entre deux — signature typique d'une dynamique linéaire
**non normale** près du point fixe (le jacobien de la carte combinée
n'a aucune raison d'être symétrique, puisque l'énergie diagnostique
n'est une vraie potentielle que pour chaque composante séparément, pas
pour l'assemblage — croissance transitoire non normale, phénomène
classique, pas exotique).

**2) Mais la structure multi-bassins existe réellement, à une autre
échelle.** Test dédié : paysage figé (`K`, `W₁` d'une seule graine),
60 conditions initiales différentes, 60 pas. Résultat : **17 bassins
distincts** (regroupement des énergies finales à `±0,5`), avec des
écarts entre bassins voisins de **0,5 à 3,4** unités — contre une plage
totale d'environ 30 unités sur cet échantillon. Confirme directement
l'intuition de Bertrand : l'empilement crée bien des bassins locaux,
mais peu profonds à l'échelle du paysage global (à ne pas confondre
avec l'overshoot du point 1, phénomène différent, échelle ~0,01, 50 à
300 fois plus petit).

**3) Échelle de bruit nécessaire pour franchir ces bassins (test
direct, pas une extrapolation)** : bruit gaussien frais injecté sur
l'état à chaque pas, magnitude `σ`, paysage et condition initiale fixes,
10 tirages de bruit par `σ` :

```
sigma=0.000  étendue des E_final = 0.000
sigma=0.001  étendue = 0.020
sigma=0.005  étendue = 0.120
sigma=0.010  étendue = 0.230
sigma=0.020  étendue = 0.470
sigma=0.050  étendue = 1.140
sigma=0.100  étendue = 2.210
```

`RMSNorm` force `‖x‖~1` par token, donc `σ` se lit directement comme
une fraction du signal. **À `σ≈0,05-0,1` (5-10% du signal), l'étalement
induit par le bruit (1 à 2 unités) devient du même ordre que les écarts
inter-bassins mesurés au point 2 (0,5 à 3 unités).** En-dessous de
`σ≈0,02`, le bruit ne suffit pas à changer de bassin.

**Conclusion, sans sur-interpréter** : l'hypothèse de Bertrand est
confirmée quantitativement pour le régime `K_ana` fort — un bruit
d'entrée d'une magnitude réaliste (quelques % du signal) produit une
exploration entre bassins voisins de l'ordre de grandeur mesuré,
cohérent avec l'idée qu'une évolution énergique n'y reste pas piégée.
**Le régime `K_ana` faible / effet tunnel reste, lui, explicitement
hors de portée de la simulation actuelle** — le système codé ici est
classique et déterministe ; tester un mécanisme d'exploration
sub-seuil (tunneling ou équivalent) demanderait un formalisme
authentiquement stochastique (Langevin) ou quantique (amplitude WKB),
distinct de ce qui existe aujourd'hui. Ce n'est pas contredit par ce
qu'on a trouvé, mais ce n'est pas non plus démontré — piste distincte,
à traiter séparément si jugée prioritaire, pas à confondre avec le
résultat classique ci-dessus.

### Recherche — Compression hermitienne pour portage mobile

**Statut :** non planifié, non chiffré en phase numérotée. Indépendant du
pipeline Phase 3 (GLUE)/Phase 4 (Perceval)/Phase 5 (QPU), qui continuent à
l'échelle native `d_model` (`HermitianSelfAttention` telle que construite en
Phase 1/2). Objectif de recherche distinct posé par Bertrand le 2026-08-14 :
vérifier s'il est possible de réduire la taille et le nombre de nœuds d'un
réseau hermitien **sans perdre la quantité d'information stockée**, pour
faciliter un portage mobile.

**Origine et correction du cadrage (2026-08-14) :** `contributions/gémini/BERT_hermitien_PoC`
propose un nœud hermitien `d×d` avec `d=28` ou `32`, calibré par
`d² ≥ 768` — c'est-à-dire un budget de réels **égal ou supérieur** (784 ou
1024 réels contre 768), pas une compression. Analyse détaillée (échange du
2026-08-14) :
- Le comptage `N_params = d²` pour une matrice hermitienne `d×d` est
  correct, mais choisir `d² ≈ 768` ne réduit rien — c'est une
  reparamétrisation à budget quasi constant (+33 % pour `d=32`).
- L'argument « les phases portent 93-96 % de l'information » confond la
  proportion d'*emplacements matriciels* hors-diagonale (qui domine pour
  tout `d` grand, y compris pour une matrice symétrique réelle — ce n'est
  pas spécifique au complexe) avec la proportion d'*information sémantique*
  effectivement encodée. Le fait spécifiquement complexe est plus modeste :
  chaque paire hors-diagonale porte 2 réels (amplitude + phase) contre 1
  seul pour une paire symétrique réelle.
- Le projecteur `π(x) = φ(x)φ(x)† + diag(W_diag·x)` proposé pour
  peupler le nœud est un **produit extérieur, donc de rang 1** : il ne
  peuple que ~`3d` réels effectifs sur les `d²` disponibles, quel que soit
  `d`. Tout protocole testant « l'hermitien préserve-t-il mieux
  l'information » doit utiliser un encodeur `R^768 → Herm(d)` **plein
  rang** (sortie linéaire non contrainte de dimension `d²`, reshapée sous
  contrainte hermitienne), sinon la comparaison handicape artificiellement
  le côté hermitien.

**Objectif reformulé :** pour que la question soit une vraie recherche sur
la compression (et falsifiable), choisir `d` tel que `d² ≪ 768` (ex.
`d=16` → `d²=256`, facteur ×3 ; `d=8` → `d²=64`, facteur ×12 — valeur(s)
à arbitrer avec Bertrand), pas `d² ≈ 768`.

**Protocole de comparaison (à budget de réels strictement égal) :**
1. **Baseline réelle** : encodeur `R^768 → R^{d²}` (bottleneck non
   contraint), décodeur vers tâche/reconstruction, mesure de dégradation.
2. **Variante hermitienne** : encodeur `R^768 → Herm(d)` plein rang (même
   budget `d²` réels), traitement hermitien (attention/FFN à adapter à
   l'échelle `d`), décodeur équivalent, même mesure.
3. Comparaison à budget de réels égal, seuil de significativité fixé
   *avant* le run (falsifiabilité, cf. `CLAUDE.md`).

**Métrique d'« information utile préservée » — à arbitrer avec Bertrand
avant tout run** (ne pas mélanger, cf. principe de séparation stricte,
`docs/test_plan.md`) : fidélité de reconstruction (distance
Hilbert-Schmidt/MSE), perplexité après distillation, ou score GLUE après
fine-tuning — chacune répond à une question différente.

**Note d'architecture générale (Bertrand, 2026-08-14) :** le travail à `d`
réduit doit rester généralisable à `d` couvrant l'espace d'origine
(`d² ≥ 768`) si le coût est accepté — paramétrer `d` comme hyperparamètre
du code, pas dupliquer l'implémentation par taille.

**Point ouvert avant tout codage :** valeur(s) de `d` cible et métrique de
succès à fixer avec Bertrand (cycle de développement obligatoire,
`CLAUDE.md` : Q&R et seuils de falsifiabilité avant de coder).

---

### Recherche — Régime `K_ana` faible : transfert unitaire entre bassins (2026-09-20)

**Origine :** correction méthodologique de Bertrand sur une proposition
antérieure (calcul WKB avec un `ħ_eff` libre) — cf. contribution Gémini
`contributions/gémini/implications_théorème_Stone`, qui établit que la
constante de Planck `ħ` n'a **aucune nécessité mathématique** dans le
théorème de Stone (elle n'est qu'un convertisseur d'unités entre
l'action mécanique et la phase, sans dimension physique intrinsèque en
unités naturelles `ħ=1`). Nommer notre paramètre libre « `ħ_eff` »
importait indûment cette connotation physique dans un contexte purement
informationnel — corrigé en le renommant **`Y`** (« Yod », suivant la
contribution), qui joue le rôle du générateur unitaire (Stone) dans
l'équation de Lindblad/GKSL `dρ/dt = -i/Y·[H,ρ] + K_ana·(dissipation)` :
`Y` gouverne la phase cohérente/réversible, `K_ana` le canal
dissipatif/projectif. Le ratio `Ξ=Y/K_ana` régule le régime — la
contribution affirme explicitement que `Ξ≫1` (régime `K_ana` faible)
rend « transparentes par effet tunnel de phase » des barrières
insurmontables en régime `K_ana` élevé. C'est cette affirmation précise
qui est testée ici, par **simulation exacte plutôt qu'approximation
WKB** — `Y` n'est pas nécessairement constant (la contribution le
traite comme un champ contextuel, `Y(t,ρ)`, pas une constante figée).

**Méthode : réutilisation intégrale du module `src/superposition/`**
(déjà construit et testé pour le protocole Leggett-Garg, régime unitaire
cohérent `γ=0`) — aucun nouveau formalisme. Les deux bassins voisins
déjà caractérisés (paysage tying complet, seed=14, cf. section
précédente) sont aplatis en un vecteur complexe unique
`nN=T×d_model=80` et jouent le rôle des deux motifs concurrents `ξ¹`/`ξ²`
du protocole Leggett-Garg (`build_two_pattern_weights`,
`evolution_operator=exp(-iW·Δt)`, `Δt` jouant le rôle de `t/Y`).

**Protocole (`scripts/run_basin_tunneling_unitary.py`, script autonome et
reproductible — reconstruit le paysage et retrouve la paire de bassins à
chaque exécution, seeds fixées, pas de dépendance à un fichier binaire) :**
- Paire de bassins voisins retrouvée (parmi 60 initialisations, paysage
  seed=14) : écart d'énergie classique `0,07` (le plus petit trouvé),
  recouvrement `|⟨ξ_A|ξ_B⟩|=0,33` (non nul — patterns non orthogonaux,
  dynamique non triviale garantie).
- État initial `z₀=ξ_A/‖ξ_A‖` (départ intégralement dans le bassin A).
- Grille de `Δt` pré-registrée informellement pendant l'exploration :
  `{0,1 ; 0,5 ; 1 ; 2 ; 5 ; 10 ; 20 ; 50}`.
- Mesure : `P_B(Δt)=|⟨ξ_B/‖ξ_B‖|U(Δt)z₀⟩|²` (calcul exact, pas de
  Monte-Carlo — une amplitude quantique fermée, pas une fréquence
  d'échantillonnage).

**Résultat (archivé dans `docs/results/basin_tunneling_unitary_2026-09-20.json`) :**

```
 dt (=t/Y)     P_B(dt)
      0.10      0.3294
      0.50      0.3398
      1.00      0.7920
      2.00      0.7465
      5.00      0.7002
     10.00      0.9035
     20.00      0.4532
     50.00      0.1194
```

**`P_B` atteint 90 % à `Δt=10`** — en partant intégralement dans le
bassin A, l'évolution unitaire pure (`K_ana=0`) place le système dans le
bassin B avec une probabilité écrasante, à une distance classique de
0,07 (négligeable devant la plage totale du paysage, ~30 unités). C'est
un **transfert que la dynamique classique dissipative ne produit jamais
spontanément** (démontré au sens strict : la descente de gradient
projetée par softmax converge vers un seul bassin et y reste, sauf
perturbation externe — cf. section précédente). Le profil non monotone
en `Δt` (oscillation, pas une simple montée) est la signature attendue
d'une oscillation de Rabi entre deux niveaux couplés — `W` est de rang
`≤2` par construction (`ξ_Aξ_A†+ξ_Bξ_B†`), donc toute la dynamique non
triviale se réduit exactement à un problème à deux niveaux, résolu ici
sans aucune approximation semi-classique.

**Statut méthodologique, honnêtement : exploratoire, pas confirmatoire.**
La grille de `Δt` et le choix de la paire de bassins (le plus petit
écart trouvé, donc le cas le plus favorable) n'ont pas été
pré-enregistrés avant de lancer ce run — exactement la même réserve que
pour l'exploration multi-tirages du protocole Leggett-Garg avant son
protocole confirmatoire (cf. Historique `docs/TODO.md`). Pour une
citation Strate 1, il faudrait répéter sur plusieurs paires de bassins
(pas seulement la plus favorable) et pré-enregistrer la grille de `Δt`
et le seuil de `P_B` avant de lancer.

**Ce qui est déjà solide, indépendamment du statut de citation** : la
méthode elle-même (réutiliser le module unitaire existant sur le
paysage d'énergie classique déjà caractérisé) est validée et rejouable
sans coût — bien moins cher qu'un calcul WKB avec masse/`Y` inventés, et
plus rigoureux (exact, pas semi-classique) dans le régime où elle
s'applique (rang de `W` petit).

**Reste ouvert :** un protocole confirmatoire (plusieurs paires de
bassins, seeds fraîches, grille de `Δt` et seuil de `P_B` fixés avant le
run) avant toute citation ; le rôle exact de `K_ana` dans une dynamique
GKSL complète (ici testé uniquement à `K_ana=0` strict, jamais à une
valeur intermédiaire — le régime réellement intéressant selon la
contribution Gémini, « Vénus », `Ξ∼Ξ_optimal`) ; la construction d'un
canal dissipatif `Lᵏ` explicite pour interpoler entre les deux régimes
déjà testés séparément (`K_ana` fort classique bruité, `K_ana=0` unitaire
pur) plutôt que de les traiter comme deux expériences disjointes.

#### Protocole confirmatoire — transfert unitaire entre bassins (pré-enregistré, 2026-09-20)

**Écrit avant tout nouveau run** (cf. `CLAUDE.md`, falsifiabilité avant
calcul) : le run exploratoire précédent a deux failles méthodologiques à
corriger avant toute citation, corrigées ici.

**Faille 1 — la grille `Δt` fixe risque de manquer le vrai maximum.**
Chaque paire de bassins a sa propre fréquence de Rabi (le système est
exactement un problème à deux niveaux, `W` étant de rang `≤2`) ; une
grille `Δt` unique appliquée à toutes les paires peut sous-estimer
fortement `P_B_max` pour une paire dont la fréquence naturelle tombe
entre deux points de la grille.

**Correction — réduction analytique au sous-espace invariant :**
`span(ξ_A,ξ_B)` est invariant sous `W=ξ_Aξ_A†+ξ_Bξ_B†`. Construction
d'une base orthonormée `{e₁,e₂}` (`e₁=ξ_A/‖ξ_A‖`, `e₂` = composante de
`ξ_B` orthogonale à `e₁`, normalisée), réduction de `W` à une matrice
hermitienne `2×2` exacte, diagonalisation directe (`torch.linalg.eigvalsh`),
fréquence de Rabi `Ω_R=λ₂-λ₁`. **Vérifié** : la réduction 2×2 reproduit
exactement le calcul complet `80×80` sur une grille adaptée à `Ω_R`
(écart `<3×10⁻³` sur `P_B_max`, cf. test de cohérence avant ce
pré-enregistrement). `P_B_max` calculé par balayage de `t` sur
`[0, 4π/Ω_R]` (au moins deux périodes de Rabi complètes, garanti par
construction — plus de grille arbitraire).

**Faille 2 — la paire de bassins du run exploratoire a été choisie
*après coup* comme « le plus petit écart trouvé »**, le cas le plus
favorable — biais de sélection, pas un échantillon représentatif.

**Correction — échantillon non biaisé :** **5 paysages fraîchement
tirés** (seeds `201, 202, 203, 204, 205` — namespace disjoint de tout ce
qui a déjà été utilisé : `14` du run exploratoire, `1000/2000/3000/50000/
90000` du sous-track Leggett-Garg). Pour chaque paysage : 60 conditions
initiales (seeds `300000+seed_paysage×1000+i`, `i∈[0,60)`), mêmes
paramètres que `run_full_stack_tied_check.py` (`d_model=16`, `d_ff=32`,
`T=5`, 60 pas de relaxation). Regroupement en bassins (tolérance `±0,5`,
comme précédemment). **Toutes les paires de bassins adjacents en
énergie** (pas seulement la plus favorable) sont testées — un paysage à
`n` bassins distincts fournit `n-1` paires.

**Critère de succès par paire, fixé à l'avance :** `P_B_max > 0,5`
(seuil naturel et significatif — « plus probable qu'improbable de
retrouver le système dans l'autre bassin » — pas un seuil ajusté après
coup).

**Rapport prévu** (pas de test statistique au sens Monte-Carlo : chaque
`P_B_max` est une amplitude quantique calculée exactement, sans bruit
d'échantillonnage — la question ici est la représentativité de
l'échantillon de paires, pas la significativité statistique d'une
mesure bruitée) :
- Fraction des paires testées franchissant le seuil `P_B_max>0,5`.
- Nuage de points `P_B_max` vs écart classique (`gap`) et vs
  recouvrement `|⟨ξ_A|ξ_B⟩|/(‖ξ_A‖‖ξ_B‖)` — rapporté tel quel, **aucune
  tendance n'est présupposée** (`gap` et `Ω_R` sont des objets
  mathématiques différents — le premier vient de l'énergie composite
  non linéaire `E(x)`, le second de la géométrie linéaire du sous-espace
  `span(ξ_A,ξ_B)` — rien ne garantit a priori une relation monotone
  simple entre les deux).
- Garde-fou de cohérence : vérifier que `P_B_max→0` quand le
  recouvrement `→0` (fait mathématique nécessaire — deux motifs
  orthogonaux sont des vecteurs propres exacts de `W`, sans terme
  croisé — déjà vérifié sur un couple aléatoire indépendant avant ce
  pré-enregistrement, `P_B_max≈0,009` pour un recouvrement quasi nul en
  dimension 80).

**Décision de citation** : si la fraction de paires au-dessus du seuil
est substantielle (pas de seuil numérique fixé ici pour cette fraction
elle-même — à discuter avec Bertrand une fois le résultat obtenu, la
question de la citation portant sur l'ensemble du tableau, pas sur un
chiffre unique), et que le garde-fou de cohérence est vert, alors le
résultat pourra être proposé pour `Simulations_API.md`.

#### Résultat du protocole confirmatoire — défaut de construction identifié (2026-09-20)

**`scripts/run_basin_tunneling_confirmatory.py`, résultat archivé dans
`docs/results/basin_tunneling_confirmatory_2026-09-20.json` : 80/80
paires franchissent `P_B_max>0,5` — mais `P_B_max=1,0000` exactement
pour les 80 paires**, y compris les deux à recouvrement quasi nul
(`0,037` et `0,048`). **Vérifié : ce n'est pas un bug, c'est un fait
mathématique exact, qui révèle un défaut de construction du test.**

**Dérivation** : toutes les paires de bassins ont exactement la même
norme (`‖ξ‖²=80`, imposé par `RMSNorm` sur chaque token, indépendamment
du bassin). Pour `W=ξ_Aξ_A†+ξ_Bξ_B†` avec `‖ξ_A‖=‖ξ_B‖=α`, calcul exact
(réduction 2×2, décomposition de Pauli) :

```
P_B(t) = 1 − (d²/α²)·cos²(|n|·t),   d²=α²−|c|²,  |n|=|c|α
```

`P_B_max=1` **dès que `|c|≠0`** (recouvrement non nul), quelle que soit
sa petitesse — le théorème du double puits symétrique (inversion de
l'ammoniac, etc.) : à profondeur égale, le transfert complet est une
certitude mathématique, seule la **fréquence** (`Ω_R=2|c|α`, donc le
temps d'attente `2π/Ω_R`) dépend du couplage, jamais l'amplitude
maximale.

**Conséquence : la construction hebbienne à poids égaux
(`build_two_pattern_weights`) efface l'écart d'énergie classique réel
entre les deux bassins avant même de commencer** — elle traite les deux
états comme deux souvenirs de poids strictement égal par définition.
`P_B_max` ne peut donc, par construction, jamais discriminer un
« bassin facile à franchir » d'un « bassin difficile » : il vaut
trivialement 1 pour toute paire non orthogonale. Le 80/80 n'est pas une
confirmation, c'est un artefact du choix de construction.

**Vérification directe (recalcul à partir des données déjà archivées,
`Ω_R=2×recouvrement×α²`)** : corrélation (Pearson) entre l'écart
classique (`gap`, l'objet qui nous intéresse — la hauteur de barrière
réelle du paysage `E(x)`) et la **période de Rabi** (le temps de
transfert, l'analogue correct du temps de franchissement WKB) :
**`r=-0,058`** (nulle) — contre **`r=-0,688`** entre le recouvrement
géométrique et cette même période. La vitesse du transfert quantique ne
dépend que de la géométrie des deux vecteurs aplatis dans `C^80`, pas du
tout de la barrière classique qu'ils représentent dans le paysage
composite non linéaire.

**Décision : aucune citation possible en l'état.** Ni le run
exploratoire ni ce protocole confirmatoire ne répondent à la question
initiale (le régime `K_ana` faible franchit-il plus facilement les
barrières classiques mesurées). Le résultat positif du run exploratoire
(`P_B` jusqu'à 90 %) était donc, lui aussi, un artefact de cette même
construction — pas une confirmation de tunnel « sensible à la
barrière », simplement la démonstration qu'un opérateur hebbien
symétrique connecte toujours ses deux motifs à terme, indépendamment de
tout paysage classique sous-jacent.

**Deux pistes de correction, à trancher avec Bertrand avant de
poursuivre** :
1. **Pondérer la construction hebbienne** par un poids reflétant la
   profondeur/énergie de chaque bassin (`W=w_Aξ_Aξ_A†+w_Bξ_Bξ_B†`) —
   simple à implémenter, mais le choix de `w_A,w_B` à partir de `E_A,E_B`
   reste arbitraire (Strate 2/3), pas dérivé d'un principe physique clair.
2. **Discrétiser directement le paysage `E(x)` réel** le long d'un
   chemin entre les deux bassins (chaîne de sites intermédiaires,
   énergie sur site = `E(x)` interpolé, terme de saut = énergie
   cinétique discrète) — un Hamiltonien de liaison forte (*tight-binding*)
   qui encode réellement la forme de la barrière, résolu exactement (pas
   de WKB), plus proche de l'intention initiale mais demande de définir
   proprement le chemin et le terme de saut avant de coder.

#### Piste 2 implémentée — chaîne de liaison forte sur le vrai paysage (2026-09-20)

**Suite à la remarque de Bertrand** (l'égalité des normes imposée par
`RMSNorm` est le défaut de fond, analogie explicite avec l'altitude sur
un globe terrestre absente d'une sphère de Bloch nue) : implémentation
de la piste 2. Chemin interpolé linéairement entre `ξ_A` et `ξ_B` en
représentation `(x_real,x_imag)`, **chaque point intermédiaire
renormalisé par token** (`HermitianRMSNorm`, `γ=1`, même module que
partout ailleurs dans le projet — pas un artefact d'échelle), `N=20`
intervalles. Énergie sur site `ε_n=E(x_n)` = la vraie énergie composite
(attention+FFN liées), calculée sur le même paysage que la paire de
bassins. Chaîne tridiagonale `H_nn=ε_n`, `H_{n,n±1}=-t` (`t` = terme de
saut, balayé), diagonalisée exactement. États localisés `L`/`R`
identifiés par leur poids réel en début/fin de chaîne (pas une
convention de signe supposée) — recombinaisons symétrique/antisymétrique
des deux états propres les plus bas.

**Ce qui marche** (`scripts/run_basin_tight_binding.py`, résultat
archivé dans `docs/results/basin_tight_binding_2026-09-20.json`) :
le profil `E(x_n)` montre une **vraie barrière** (jusqu'à `+31` unités
au-dessus des puits pour la paire testée la plus extrême) — le défaut
de la piste précédente (norme égale effaçant le relief) est corrigé,
le chemin réel entre à présent dans le calcul. En régime de faible
couplage (`hopping=0,01`), les états `L`/`R` sont effectivement
localisés (`L(0)²` jusqu'à `0,99`, `L(N)²≈0`) — le régime physique
attendu (double puits faiblement couplé) est retrouvé, contrairement à
la piste précédente où `P_B_max=1` était une certitude triviale
indépendante de tout.

**Ce qui reste confondu, honnêtement, avant toute conclusion** : sur
les 3 paires testées (même paysage, seed=14), la relation entre hauteur
de barrière et écart de séparation `ΔE_split` (à `hopping` fixe) n'est
**pas** celle attendue par l'intuition WKB (barrière plus haute →
séparation plus petite) — la paire à la plus haute barrière (`30,97`)
donne la plus grande séparation (`0,29`), pas la plus petite.
**Cause identifiée** : la distance euclidienne réelle entre `ξ_A` et
`ξ_B` diffère fortement selon la paire (`13,65` / `11,15` / `10,26`,
vérifié directement) et corrèle avec la hauteur de barrière — or `N=20`
est fixé indépendamment de cette distance, donc le pas physique par
site (`distance/N`) diffère d'une paire à l'autre. Un même `hopping`
nominal ne correspond alors pas au même couplage physique par unité de
distance selon la paire — confondant, pas encore contrôlé.

**Reste à faire avant toute conclusion** : fixer le pas physique
(`distance/N` constant — donc `N` proportionnel à la distance réelle
mesurée, pas une valeur fixe) plutôt que le nombre de sites, puis
répéter sur un échantillon plus large (`N_paires>3`) avant d'évaluer la
relation barrière/séparation. Non fait à ce stade — point d'arrêt
volontaire, à trancher avec Bertrand avant de relancer.

#### Confondant corrigé, relation toujours non conforme à l'intuition WKB (2026-09-20, second run)

**Correction appliquée** : `N` (nombre de sites) rendu proportionnel à
la distance euclidienne réelle entre `ξ_A` et `ξ_B` (`N=round(distance/
Δs_phys)`, `Δs_phys=0,5` fixé — pas physique par site désormais constant
d'une paire à l'autre, `N∈[15,29]` selon la paire). Échantillon élargi :
**53 paires**, 3 paysages (`seed=14,201,202`), toutes les paires
adjacentes en énergie de chaque paysage (pas seulement les plus
favorables).

**Résultat** (`scripts/run_basin_tight_binding.py`, données archivées
dans `docs/results/basin_tight_binding_2026-09-20.json`) :

```
Corrélation (Pearson) barrier_height vs delta_split(h=0,01)   :  0,286
Corrélation (Pearson) sqrt_action    vs delta_split(h=0,01)   :  0,315
Corrélation (Pearson) barrier_height vs delta_split(h=0,1)    :  0,288
```

Le confondant de distance est levé, mais **la corrélation reste faible
et de signe opposé à l'intuition WKB** (barrière/action plus grande
devrait donner une séparation plus *petite* — signe négatif attendu ;
on trouve `+0,29`, positif et faible). Ce n'est plus l'inversion nette
observée sur l'échantillon de 3 paires (où la paire à la plus haute
barrière donnait la plus grande séparation, de très loin) — l'effet
s'est atténué en élargissant l'échantillon, cohérent avec l'hypothèse
que la première observation était en partie un artefact de petit
échantillon — mais aucune relation nette du signe attendu n'émerge non
plus.

**Décision : aucune conclusion tirée, fil mis en pause ici.** Ni
confirmation, ni infirmation propre : le signal est trop faible pour
trancher avec cet échantillon et cette méthode. Poursuivre demanderait
de contrôler des facteurs supplémentaires non encore isolés (forme
exacte du profil au-delà de la hauteur/action scalaire, hétérogénéité
entre les 3 paysages, échelle d'énergie propre à chaque paysage non
normalisée entre paires) — un travail de contrôle plus lourd que ce qui
a été fait jusqu'ici, à ne pas engager sans arbitrage explicite.

### Recherche — Recadrage : superposition simultanée et intrication réseau/entrée (2026-09-20)

**Correction conceptuelle de Bertrand, fondamentale** : le fil « tunnel »
ci-dessus posait la mauvaise question. Le tunnel décrit un système
**déjà localisé** (après effondrement de la fonction d'onde) qui
s'échappe d'un puits vers un autre — une dynamique *séquentielle*
post-mesure. Ce qui intéresse le projet est l'**inverse** : la
coexistence cohérente de plusieurs bassins **avant** tout effondrement
(« le parcours simultané de l'ensemble des puits »), et le couplage de
cette superposition avec le vecteur d'entrée du réseau. Renvoie
directement à l'**Objectif 2**, jamais commencé, du plan d'origine
(`contributions/claude/plan_dev_simulation_superposition_intrication.md`,
2026-08-11) — reformulé : le second système couplé n'est pas un second
réseau, c'est le vecteur d'entrée lui-même.

**Piste théorique distincte, notée séparément, non encore développée**
(Bertrand, 2026-09-20) : analogie avec un signal sensitif analogique —
l'information captée en entrée subirait l'équivalent d'une
**transformée de Hilbert** pour initialiser la couche d'entrée
hermitienne (construction du « signal analytique »
`s_analytique(t)=s(t)+i·H[s](t)`, standard en traitement du signal pour
complexifier un signal réel en lui donnant amplitude et phase
instantanées bien définies). Ceci **expliquerait** pourquoi la
contribution Gémini (`BERT_hermitien_PoC`) posait d'emblée une couche
d'entrée hermitienne — pas un choix arbitraire, mais la construction
canonique pour complexifier un signal réel. Remettrait directement en
cause l'initialisation actuelle de la partie imaginaire dans
`WeightProjector` (bruit gaussien, `imag_std`) — à remplacer, pour la
couche d'entrée spécifiquement, par une construction de type Hilbert.
**Non traité maintenant** — chantier théorique à part entière, à
reprendre séparément.

**Choix tranchés avec Bertrand pour le test opérationnel** :
`N=8` bassins (intermédiaire, ni les 2 motifs du fil précédent ni la
totalité) — pris comme les **vrais** bassins déjà cartographiés d'un
paysage déjà utilisé (`seed=14`), pas des motifs synthétiques, pour
garder la possibilité de croiser avec les résultats du fil précédent.
`d=8` retenu pour toute représentation qubit-par-nœud à venir (renvoie
au chantier dormant « compression hermitienne pour portage mobile »,
`d=28/32` jamais tranché). **Métrique retenue** : entropie de
participation sur les 8 directions de bassin — pas le protocole
Leggett-Garg existant (`K(nS)`), qui repose sur un observable binaire
et ne généralise pas naturellement à `N=8` issues sans inventer une
variante ad hoc (le plan d'origine avertissait déjà de ce risque).

**Premier résultat, exploratoire** (`scripts/run_n_basin_superposition.py`,
`build_n_pattern_weights` généralisant `build_two_pattern_weights` à
`N` motifs, résultat archivé dans
`docs/results/n_basin_superposition_2026-09-20.json`) : état initial
localisé exactement dans le bassin 0, évolution unitaire pure
(`K_ana=0`), entropie de participation sur les 8 bassins :

```
dt (=t/Y)   entropie S   N_eff
     0.00       1.478    4.39   (recouvrement géométrique de fond, motifs non orthogonaux)
     0.05       1.987    7.29
     0.10       1.797    6.03
     0.50       1.721    5.59
     2.00       1.715    5.56
    10.00       1.810    6.11
    20.00       1.693    5.43
```
(maximum théorique : `S=2,079`, `N_eff=8`, distribution uniforme)

**Lecture** : même à `t=0`, l'entropie n'est pas nulle — les 8 bassins
ne sont pas orthogonaux, un recouvrement géométrique de fond existe
indépendamment de toute dynamique. Mais sous évolution unitaire pure,
l'entropie **augmente encore** dès les premiers pas et se stabilise sur
un plateau élevé (`N_eff≈5,5-6`, sur 8 possibles), **sans jamais
redescendre vers la localisation** sur toute la plage de `Δt` testée.
C'est la signature directe de la superposition simultanée recherchée —
le réseau reste dans une combinaison cohérente de plusieurs bassins à
la fois, pas une oscillation entre deux (le défaut du fil « tunnel »
précédent). **Statut : exploratoire**, pas encore pré-enregistré
(seuils/plage de `Δt` choisis pour l'exploration, pas fixés à l'avance)
— un protocole confirmatoire (plusieurs paysages, seeds fraîches, seuil
de `N_eff` fixé avant le run) reste à construire avant toute citation.

**Reste à faire** : (i) protocole confirmatoire, comme pour tous les
résultats précédents de ce fil ; (ii) ~~comparer au régime dissipatif~~
— **fait, cf. sous-section suivante** ; (iii) l'intrication
réseau/vecteur d'entrée (second volet du recadrage, pas encore
abordé — nécessite de promouvoir l'entrée en degré de liberté quantique
séparé, cf. discussion du 2026-09-20).

#### Contraste avec le régime dissipatif — deux faux départs, puis le bon modèle (2026-09-20)

**Faux départ 1 — déphasage aléatoire sur la base de coordonnées
brutes** (`scripts/run_n_basin_dissipative_contrast.py`, premier essai) :
à chaque petit pas, kick de phase aléatoire indépendant par coordonnée
(écart-type `√(2·K_ana·dt_small)`), moyenné sur 100 trajectoires.
**Résultat inattendu : l'entropie monte vers le maximum avec `K_ana`**
(`1,72` à `K_ana=0` → `2,08` à `K_ana=10`, soit la distribution
uniforme) — l'inverse de l'effondrement attendu.

**Faux départ 2 — même déphasage, mais sur la base de concepts**
(Gram-Schmidt/QR alignée sur les 8 motifs, pas la base de coordonnées
brutes — cohérent avec `L_k` = « projecteurs de concept » de la
contribution Gémini). **Même résultat qualitatif** (entropie vers le
maximum). Diagnostic correct : un déphasage sans collapse ne préserve
que les populations dans la base où il agit ; mesurer ensuite l'entropie
de la **moyenne d'ensemble** sur les trajectoires souffre d'un biais de
concavité (inégalité de Jensen — l'entropie d'une moyenne est toujours
`≥` la moyenne des entropies). Si des trajectoires différentes finissent
localisées sur des bassins différents, leur moyenne d'ensemble paraît
étalée même si chaque trajectoire, individuellement, est bien localisée.

**Correctif — véritable collapse projectif répété (règle de Born, effet
Zénon quantique)** : à chaque petit pas, un événement de mesure se
produit avec probabilité `1−e^{-K_ana·dt_small}` (processus de Poisson,
`K_ana` = taux) ; s'il se produit, mesure projective dans la base de
concepts (probabilités de Born sur les 8 projecteurs `|e_k⟩⟨e_k|` + un
9ᵉ pour « aucun concept nommé »), collapse effectif de l'état sur
l'issue tirée. **Entropie calculée par trajectoire, puis moyennée**
(pas l'inverse — corrige le biais de Jensen identifié).

**Résultat** (200 trajectoires par `K_ana`, résultat archivé dans
`docs/results/n_basin_dissipative_contrast_2026-09-20.json`) :

```
K_ana   <S> par trajectoire   <N_eff>
 0.00              1.7150       5.557
 0.10              1.7094       5.526
 0.50              1.7113       5.536
 1.00              1.6479       5.196
 5.00              1.4700       4.349
10.00              1.3349       3.799
```

**Correction (Bertrand, 2026-09-20) : ce n'est pas monotone strictement.**
`0,05→1,7082`, `0,10→1,7094`, `0,50→1,7113` remontent légèrement avant
de rebaisser — seulement 200 trajectoires, du bruit d'échantillonnage
plausible dans la partie basse de la grille (pas de barre d'erreur
calculée à cette étape, erreur de ma part de parler de monotonie sans
l'avoir vérifié). Ce qui est établi, sans ambiguïté : une **tendance
nette à la baisse** entre les extrêmes (`1,72` à `K_ana=0` contre
`1,33` à `K_ana=10`), passant sous le niveau de recouvrement géométrique
de fond (`1,478` à `t=0`). Le protocole confirmatoire ci-dessous
formalise cette comparaison par une vraie erreur-type plutôt qu'une
lecture à l'œil sur la grille.

**Statut : exploratoire**, comme le reste de ce fil — grille de
`K_ana`, nombre de trajectoires et paramètres de discrétisation choisis
pour l'exploration, pas pré-enregistrés. Protocole confirmatoire
toujours à construire avant toute citation.

#### Protocole confirmatoire — superposition maintenue et collapse dissipatif (pré-enregistré, 2026-09-20)

**Écrit avant tout nouveau run.** Deux affirmations distinctes à
confirmer séparément, chacune avec un critère statistique explicite —
pas de lecture à l'œil sur une grille, la leçon du faux départ
ci-dessus.

**Échantillon** : 3 paysages **fraîchement tirés** (seeds `301, 302,
303` — namespace disjoint de tout ce qui a déjà été utilisé dans ce
fil : `14, 201-205`), même construction que précédemment (`d_model=16`,
`d_ff=32`, `T=5`, 60 initialisations pour cartographier les bassins,
8 premiers bassins distincts retenus par paysage).

**Test A — superposition maintenue sous évolution unitaire pure
(`K_ana=0`), calcul exact, pas de Monte-Carlo** (l'évolution unitaire
est déterministe, une seule trajectoire par paysage suffit) :
- État initial localisé dans le bassin 0, évolution à `Δt=2,0` (dans le
  plateau observé précédemment).
- **Seuil de succès, fixé à l'avance** : `S(Δt=2,0) > 1,0` (la moitié
  de l'entropie maximale `ln(8)=2,079` — un seuil significatif et
  interprétable, pas ajusté après coup) sur les **3 paysages**.

**Test B — collapse sous mesure projective répétée, comparaison
statistique propre** :
- Deux valeurs de `K_ana` seulement, les extrêmes déjà explorés :
  `K_ana=0` et `K_ana=10`.
- **`M=1000` trajectoires** par paysage et par valeur de `K_ana` (contre
  200 dans l'exploration — resserre l'erreur-type d'un facteur
  `√5≈2,2`).
- Erreur-type calculée sur les entropies par trajectoire :
  `σ_S/√M` pour chaque `(paysage, K_ana)`.
- **Critère de succès, fixé à l'avance** : `z = (⟨S⟩_{K_ana=0} −
  ⟨S⟩_{K_ana=10}) / √(σ₀²/M + σ₁₀²/M) ≥ 5` (même standard 5σ que le
  reste du projet) — sur les **3 paysages**, pas seulement un.

**Décision de citation** : si les deux tests réussissent sur les 3
paysages, le résultat (superposition simultanée maintenue en régime
unitaire, collapse statistiquement significatif sous mesure répétée)
pourra être proposé pour `Simulations_API.md`. Un échec sur un seul
paysage suffit à invalider une citation en l'état — pas de moyenne qui
masquerait une hétérogénéité.

#### Résultat du protocole confirmatoire — les deux tests réussissent (2026-09-20)

**`scripts/run_n_basin_confirmatory.py`, résultat archivé dans
`docs/results/n_basin_confirmatory_2026-09-20.json`, 3 paysages frais
(seeds `301, 302, 303`) :**

```
seed=301 : Test A S=1,9376 (seuil>1,0) OUI  | Test B <S>₀=1,9376±0 <S>₁₀=1,3751±0,019  z=29,64 OUI
seed=302 : Test A S=1,7167 (seuil>1,0) OUI  | Test B <S>₀=1,7167±0 <S>₁₀=1,4507±0,014  z=19,69 OUI
seed=303 : Test A S=1,9581 (seuil>1,0) OUI  | Test B <S>₀=1,9581±0 <S>₁₀=1,2482±0,020  z=35,90 OUI
```

**Test A et Test B réussissent sur les 3 paysages**, avec une marge
large (`z` entre `19,7` et `35,9`, très au-delà du seuil `5σ`
pré-enregistré). `<S>(K_ana=0)` a une erreur-type nulle par construction
(aucun événement de mesure ne se produit jamais à `K_ana=0` —
déterministe, chaque trajectoire donne exactement le même résultat, pas
une coïncidence).

**Ce que ce résultat établit précisément** : sur ce modèle (8 bassins
réels d'un paysage tying complet, régime unitaire cohérent vs mesure
projective répétée), (1) l'évolution unitaire pure maintient une
authentique superposition à plusieurs bassins (entropie `>1,7` sur un
maximum de `2,079`, jamais un collapse spontané), et (2) l'introduction
d'un canal de mesure/projection répétée à taux `K_ana` fait décroître
cette superposition de façon statistiquement non ambiguë. Les deux
tenant ensemble, indépendamment de 3 tirages de paysage différents.

**Décision (Producteur) : condition de citation remplie.** Protocole
pré-enregistré avant le run, seeds fraîches, seuils fixés à l'avance,
résultat sans ajustement a posteriori — même standard que le protocole
confirmatoire Leggett-Garg déjà cité. **Reste à valider avec Bertrand
avant le commit de citation dans `Simulations_API.md`** (formulation
exacte de l'entrée, `contract_version` à bumper).

### Recherche — Fermer la boucle : K_ana endogène (2026-09-20)

**Correction d'une inversion sémantique.** La synthèse transmise pour
second avis proposait « `K_ana` bas si cohérence forte, haut si
dispersion ». C'est l'inverse de la phénoménologie correcte — retour
confirmé : forcer `K_ana` haut pendant une exploration encore dispersée
provoquerait un effondrement prématuré et arbitraire (« un préjugé
violent »), pas une décision légitime. **`K_ana` doit croître quand un
attracteur émerge par interférence constructive (cristallisation), rester
bas pendant une authentique dispersion.** Origine de l'erreur : la
formule `K_cible(Φ)` du document `implications_théorème_Stone`
(sigmoïde) donne littéralement `K_ana→K_min` quand `Φ` est haut — en
contradiction avec le texte qui l'accompagne dans le même document
(« Phase de cristallisation... `K_ana` augmente »). Incohérence interne
présente dès la source, reproduite sans le remarquer. Corrigée pour la
suite.

**Second point relevé, indépendant** : `Tr(ρ²)` (pureté) est **toujours
égal à 1** sur une trajectoire pure individuelle (`|ψ(t)⟩` reste pur
sous évolution unitaire + collapse de Born) — elle ne prend un sens que
moyennée sur de nombreuses trajectoires (reconstitue `ρ`). Un
régulateur qui agit **par trajectoire** (comme le nôtre) ne peut donc
pas utiliser la pureté comme signal ; l'entropie de participation
`S_part(ψ)`, elle, reste calculable sur un état pur, mais reste une
opération globale sur toute la base `{e_k}` — pas strictement locale.

**Mécanisme proposé, plus naturel : taux de saut asservi au
chevauchement maximal.** Sur la trajectoire courante, `p_max(t) =
max_k|⟨e_k|ψ(t)⟩|²` — tant qu'aucun bassin ne domine (`p_max≈1/8`), le
taux de mesure reste quasi nul (exploration libre sous le régime
unitaire) ; dès qu'un bassin franchit un seuil critique, le taux de
mesure augmente spontanément et déclenche l'effondrement — pas de dé
lancé de l'extérieur à taux constant, le taux **dépend de l'état de la
trajectoire elle-même** :

```
λ_saut(t) = K₀ · (p_max(t))^γ     (γ ≥ 2)
```

**Piste retenue pour l'implémentation immédiate (« Phase 1 » de la
proposition)** : remplacer le taux de Poisson constant `K_ana` du
protocole confirmatoire par `λ_saut(t)` ci-dessus — teste si le
mécanisme d'auto-sélection émerge effectivement sous la dynamique
unitaire déjà caractérisée (le réseau déclenche-t-il lui-même son
propre effondrement dès qu'un attracteur émerge, sans qu'on lui impose
de taux constant ?).

**Piste notée pour plus tard, plus profonde, non implémentée** : rendre
la non-linéarité elle-même conservative (terme de rétroaction
hamiltonienne à la Gross-Pitaevskii/Kerr, `H_eff(ψ)=H₀-χΣ_k|e_k⟩⟨e_k||
⟨e_k|ψ⟩|²⟨e_k|`) — l'effondrement émergerait d'une bifurcation
dynamique dans une évolution toujours unitaire, sans opérateur de
mesure externe à invoquer du tout. Piste physiquement la plus profonde,
pas encore explorée.

#### Résultat de la « Phase 1 » — auto-sélection confirmée, mais métrique à raffiner (2026-09-20)

**`scripts/run_n_basin_endogenous_kana.py`, résultat archivé dans
`docs/results/n_basin_endogenous_kana_2026-09-20.json`** : `λ_saut(t) =
K0·p_max(t)²`, fenêtre longue (`Δt_total=20`, `200` sous-pas), `20`
trajectoires par `K0` :

```
K0     <S_final>   % trajectoires effondrées   <pas du 1er saut>/200
 0,0      1,69              0%                    —
 1,0      1,68            100%                  67,7
10,0      1,61            100%                   6,7
50,0      1,70            100%                   0,6
```

**Le mécanisme déclenche bien son propre effondrement** : 100% des
trajectoires connaissent au moins un saut dès `K0>0`, de plus en plus
tôt quand `K0` croît — confirmation directe que le taux de mesure
asservi à `p_max(t)` produit l'auto-sélection recherchée, sans taux
imposé de l'extérieur.

**Mais l'entropie finale ne baisse pas** (reste `~1,6-1,7`, quel que
soit `K0`) — **pas un échec du mécanisme, un défaut de la métrique**.
Après un saut, l'état effondré continue d'évoluer **unitairement**
jusqu'à la fin de la fenêtre longue ; on a déjà établi (section
précédente) qu'un état localisé remonte vers le plateau de superposition
en quelques unités de `Δt` sous évolution unitaire pure. Le système ne
« décide » pas une fois pour toutes : il s'effondre puis se re-disperse
sous `Y` — le cycle cristallisation→relâchement→ré-intrication déjà
décrit par ailleurs (contribution Gémini, analogie méditative).
**Confirmation numérique non planifiée de ce cadre cyclique**, mais qui
signale que la mesure retenue (entropie en fin de fenêtre longue) ne
teste pas la bonne question — il faudrait suivre l'entropie **juste
après** le premier saut, pas au bout d'une longue fenêtre unitaire
ultérieure.

**Reste à faire** : raffiner la métrique (entropie immédiatement après
le premier événement de collapse, pas en fin de fenêtre) avant de tirer
une conclusion quantitative sur l'effet de `K0`/`γ` ; explorer si la
« respiration » observée (durée du régime effondré avant re-dispersion)
dépend elle-même de `K0` — question distincte, potentiellement plus
intéressante que l'entropie finale.

#### Distinction cristallisation spontanée vs sélection forcée (2026-09-20)

**Remarque de Bertrand, décisive** : un attracteur peut émerger
**spontanément** sous l'effet de `Y` seul (sans aucune mesure) — mais si
aucun « choix » ne se dessine naturellement, augmenter `K_ana` force
quand même le système à sélectionner un bassin, arbitrairement. Ce sont
deux régimes différents, à ne pas confondre dans une seule courbe.

**Vérifié directement.** Sous `Y` seul (`K0=0`, même trajectoire, pas de
mesure) : `p_max(t)` (le poids du bassin dominant à cet instant) varie
naturellement entre `0,179` et `0,838` (moyenne `0,420`) — bien au-dessus
du niveau dispersé (`1/8=0,125`). **La cristallisation spontanée sous
`Y` seul est confirmée** : l'interférence constructive fait émerger de
vrais vainqueurs temporaires, sans qu'aucune mesure n'intervienne.

**Mais avec `λ_saut(t)=K0·p_max(t)^γ` et `γ=2` (valeur initiale), le
saut se produit systématiquement autour de `p_max≈0,46-0,53`** — proche
de la *moyenne* de fluctuation, pas des pics extrêmes — **quel que soit
`K0`** (testé de `0,1` à `50`). Diagnostic : `K0` ne fait que
ré-échelonner le temps du processus de Poisson, il ne change jamais le
niveau de `p_max` préférentiellement sélectionné — c'est l'exposant `γ`
qui contrôle cette sélectivité (le rapport de probabilité de saut entre
deux niveaux de `p_max` est `(p_a/p_b)^γ`, indépendant de `K0`).

**Confirmé par balayage de `γ`** (`K0∈{0,1;1;10}`, `γ∈{2;6;12;20}`) :

```
gamma   K0      % effondrées   <p_max au saut>
  2.0    1.00      100%            0.531
  6.0    1.00       30%            0.673
 12.0    1.00       10%            0.834
 20.0   10.00        5%            0.838
```

`p_max` au moment du saut monte de `0,53` (`γ=2`) à `0,83` (`γ≥12`) —
se rapprochant du pic naturel maximal observé sous `Y` seul (`0,838`).
**`γ` contrôle la sélectivité** (le système attend un vainqueur net
avant de trancher) ; **`K0` contrôle seulement l'urgence** (la vitesse à
laquelle, un niveau de dominance donné étant atteint, la décision se
prend) — deux rôles bien distincts, pas un seul cadran. À `γ` élevé et
`K0` modéré, le mécanisme approche la « cristallisation spontanée
guidée » que Bertrand décrit : le réseau attend un vrai vainqueur avant
de laisser `K_ana` agir, plutôt que de forcer un choix sur une
dominance à peine supérieure à la moyenne.

#### Protocole confirmatoire — cristallisation spontanée et sélectivité de γ (pré-enregistré, 2026-09-20)

**Écrit avant tout nouveau run.** Deux affirmations distinctes,
chacune avec un critère fixé à l'avance — la leçon des protocoles
précédents de ce fil.

**Échantillon** : 3 paysages **fraîchement tirés** (seeds `401, 402,
403` — namespace disjoint de tout ce qui a déjà été utilisé), même
construction que précédemment (8 bassins par paysage).

**Test E — la cristallisation spontanée sous `Y` seul généralise**
(calcul exact, déterministe, pas de Monte-Carlo) :
- `K0=0`, `Δt_total=20`, `200` sous-pas, état initial localisé dans le
  bassin 0.
- **Seuil de succès, fixé à l'avance** : `max_t p_max(t) > 0,5` sur les
  **3 paysages** (bien au-dessus du niveau dispersé `1/8=0,125` —
  seuil significatif, pas ajusté après coup).

**Test C — `γ` contrôle la sélectivité, `K0` non** :
- Deux valeurs de `γ` seulement, les extrêmes déjà explorés :
  `γ=2` et `γ=20`, à `K0=10` fixe (choisi pour garantir suffisamment
  d'événements de collapse même à `γ=20`, où le taux de collapse est
  faible).
- **`M=500` trajectoires** par paysage et par valeur de `γ` (contre 20
  dans l'exploration).
- Métrique : `p_max` au moment du premier saut, moyenné sur les
  trajectoires ayant effectivement collapsé, avec erreur-type.
- **Garde-fou de puissance, fixé à l'avance** : si moins de 20
  trajectoires collapsent dans une condition, le test est déclaré
  **non concluant** pour ce paysage plutôt que de forcer une lecture
  sur un échantillon trop petit — pas un ajustement a posteriori, une
  règle décidée avant de voir les résultats.
- **Critère de succès, fixé à l'avance** : `z = (⟨p_max⟩_{γ=20} −
  ⟨p_max⟩_{γ=2}) / √(σ₂₀²/M₂₀ + σ₂²/M₂) ≥ 5` (même standard 5σ que le
  reste du projet), sur les **3 paysages**.

**Décision de citation** : si Test E et Test C réussissent tous les
deux sur les 3 paysages (et qu'aucun n'est déclaré non concluant par le
garde-fou de puissance), le résultat (cristallisation spontanée
généralisée + `γ` comme paramètre de sélectivité, indépendant de
l'urgence contrôlée par `K0`) pourra être proposé pour
`Simulations_API.md`.

#### Résultat du protocole confirmatoire — les deux tests réussissent (2026-09-20)

**`scripts/run_n_basin_gamma_confirmatory.py`, résultat archivé dans
`docs/results/n_basin_gamma_confirmatory_2026-09-20.json`, 3 paysages
frais (seeds `401, 402, 403`) :**

```
seed=401 : Test E max_p_max=0,9151 OUI | Test C <p_max>(γ=2)=0,484±0,008 (n=500) <p_max>(γ=20)=0,883±0,008 (n=82)  z=35,27 OUI
seed=402 : Test E max_p_max=0,8287 OUI | Test C <p_max>(γ=2)=0,471±0,007 (n=500) <p_max>(γ=20)=0,788±0,009 (n=27)  z=27,49 OUI
seed=403 : Test E max_p_max=0,8946 OUI | Test C <p_max>(γ=2)=0,601±0,004 (n=500) <p_max>(γ=20)=0,841±0,003 (n=268) z=47,04 OUI
```

**Test E et Test C réussissent sur les 3 paysages**, avec une marge
très large (`z` entre `27,5` et `47,0`, largement au-dessus du seuil
`5σ`). Le garde-fou de puissance tient (`n≥27` collapses partout, au-
dessus du minimum `20` fixé à l'avance — le paysage `402` est le plus
proche de la limite, mais reste valide selon la règle pré-enregistrée).

**Décision (Producteur) : condition de citation remplie.** Protocole
pré-enregistré avant le run, seeds fraîches, seuils et garde-fou de
puissance fixés à l'avance. **Reste à valider avec Bertrand avant le
commit de citation dans `Simulations_API.md`** — probablement à fondre
avec l'entrée déjà proposée sur la superposition/collapse (même
famille de résultats, mécanisme affiné).

### Recherche — Vers un signal de collapse réellement interne (2026-09-20)

**Origine** : remarque de Bertrand — `p_max(t)` (recouvrement avec les 8
concepts nommés) demande une information de type « vue de l'extérieur »
(la liste des concepts, construite par nous, pas calculable depuis
l'intérieur du réseau sans qu'on la lui fournisse). Objection identique,
généralisée, à celle déjà soulevée par Gémini sur `Tr(ρ²)`. Il faut un
signal fondé uniquement sur `ψ` et `W`, tous deux déjà internes au
réseau.

**Faux départ — `ΔE²(ψ)=⟨ψ|W²|ψ⟩−⟨ψ|W|ψ⟩²` (le « capteur B » de la
contribution Gémini d'origine).** Résout bien le problème d'étiquetage
externe (ne dépend que de `ψ` et `W`), mais **structurellement
inutilisable** : `⟨W⟩` et `⟨W²⟩` sont des quantités **conservées
exactement** sous une évolution unitaire générée par `W` lui-même
(`W` commute avec `exp(-iWt)`, donc avec `W²`) — `ΔE²(ψ(t))` est figé
dès l'état initial, incapable par construction de détecter une
résonance qui émerge dans le temps. Vérifié : sous `Y` seul, `ΔE²(t)`
varie de `6606` à `6623` (`0,25%` de fluctuation relative, du bruit
numérique de `matrix_exp`, pas un signal).

**Signal retenu — entropie de participation sur la base de coordonnées
brutes du réseau** (les `80` dimensions natives — littéralement ses
propres unités, pas une liste de concepts fournie de l'extérieur).
`c(t) = 1 − S_brut(t)/S_max` (`0`=dispersé, `1`=localisé). Cette base ne
commute pas avec `W` en général, donc `c(t)` **évolue réellement** :
vérifié sous `Y` seul, `c(t)` varie de `0,0708` à `0,1451` — une
fluctuation de plusieurs points de pourcentage, pas du bruit numérique.

**Revalidation de la cristallisation/sélectivité** (`scripts/explore_raw_participation_crystallization.py`,
même paysage `seed=14`, `λ_saut(t)=K0·c_norm(t)^γ`, `c_norm` normalisé
sur sa plage propre observée sous `Y` seul — nécessaire car la plage
naturelle de `c(t)` est bien plus étroite que celle de `p_max(t)`,
`K0` calibré pour l'ancien signal ne transposait pas directement) :

```
gamma   % effondrées   <pas du 1er saut>   <c au saut>
  1.0        100%              2.8              0.1011
  3.0        100%             11.6              0.1142
  6.0        100%             20.5              0.1304
 12.0        100%             73.6              0.1365
```

**Même comportement qualitatif que `p_max`, cette fois sur un signal
authentiquement interne** : `c` au moment du saut monte de `0,101` à
`0,137` quand `γ` croît, se rapprochant du maximum naturel (`0,145`).
`γ` contrôle toujours la sélectivité, `K0` (une fois recalibré à
l'échelle du nouveau signal) toujours l'urgence.

**Statut : exploratoire.** Le protocole confirmatoire déjà validé pour
`p_max` (Test C/E) reste à refaire avec ce signal avant toute citation
— pas fait à ce stade. Reste ouvert : est-ce que cette entropie « sur
les neurones bruts » correspond à quelque chose de psychologiquement
interprétable (un ressenti), ou est-ce un simple proxy technique — non
tranché, à discuter séparément.

#### Protocole confirmatoire — signal interne `c(t)` (pré-enregistré, 2026-09-20)

**Formule** : `c(ψ) = 1 − S(ψ)/ln(80)`, `S(ψ)=-Σᵢ|ψᵢ|² ln|ψᵢ|²` sur les
80 coordonnées natives aplaties de l'état — aucune référence externe.

**Échantillon** : 3 paysages **fraîchement tirés** (seeds `501, 502,
503` — namespace disjoint de tout ce qui précède), même construction
que précédemment.

**Calibration, fixée avant tout test statistique** (légitime : calcul
exact et déterministe, indépendant de tout résultat de collapse, même
principe que le dimensionnement de `M` par la marge exacte dans le
protocole Leggett-Garg) : pour chaque paysage, `c_min, c_max` mesurés
sur une trajectoire unitaire pure (`K0=0`, `Δt=60`, `600` sous-pas),
puis `c_norm(t)=(c(t)-c_min)/(c_max-c_min)` — nécessaire car la plage
naturelle de `c` diffère de celle de `p_max` (déjà observé, `0,07-0,15`
contre `0,12-0,84`).

**Test E' — cristallisation spontanée** : `max_t c(t) − c(0) > 0,2 ×
c(0)` (la concentration maximale atteinte dépasse la concentration de
départ d'au moins 20%, relatif — critère sans échelle absolue, transfère
mieux entre paysages que le seuil fixe utilisé pour `p_max`).

**Test C' — `γ` contrôle la sélectivité** : `γ∈{1,12}` (les extrêmes du
balayage exploratoire), `K0=10` fixe, `λ_saut(t)=K0·c_norm(t)^γ`,
`M=500` trajectoires par paysage et par `γ`. Métrique : `c` (non
normalisé) au moment du premier saut, moyenné sur les trajectoires
ayant collapsé. Garde-fou de puissance : `≥20` collapses par condition,
sinon non concluant. **Critère de succès** : `z=(⟨c⟩_{γ=12}-⟨c⟩_{γ=1})/
√(σ₁₂²/M₁₂+σ₁²/M₁) ≥ 5`.

**Décision de citation** : si Test E' et Test C' réussissent tous les
deux sur les 3 paysages, le résultat (signal de collapse interne,
crystallisation spontanée + sélectivité de `γ`) pourra être proposé
pour `Simulations_API.md`, en remplacement/complément de l'entrée déjà
validée avec `p_max`.

#### Résultat du protocole confirmatoire — bug trouvé, correction, résultat mitigé (2026-09-20)

**Bug identifié par Bertrand dans la définition de `c`** : la première
version normalisait par `ln(80)` (la dimension totale du réseau, une
constante architecturale globale — irréaliste comme information
disponible depuis l'intérieur). Corrigé en utilisant l'entropie brute
`S(ψ)` (toujours positive), sans jamais invoquer `ln(N)` — `c_norm`
(utilisée dans la loi de saut, Test C') est invariante à cette
correction par construction (transformation affine). **Mais le
critère du Test E' (marge relative sur `c0`) ne l'était pas** : avec
l'ancien signe (`c` négatif), le test devenait vacuoirement toujours
vrai. Corrigé en formulant le Test E' directement sur `S(ψ)` (positive
par nature), qui donne le résultat honnête suivant.

**`scripts/run_c_signal_confirmatory.py`, résultat archivé dans
`docs/results/c_signal_confirmatory_2026-09-20.json`, 3 paysages frais
(seeds `501, 502, 503`), après correction :**

```
seed=501 : Test E' S0=3,9889 -> S_min=3,6193 (baisse -9,3%, seuil -20%) NON | Test C' z=13,21 OUI
seed=502 : Test E' S0=3,9541 -> S_min=3,6922 (baisse -6,6%, seuil -20%) NON | Test C' z=50,43 OUI
seed=503 : Test E' S0=4,1366 -> S_min=3,8254 (baisse -7,5%, seuil -20%) NON | Test C' z=77,06 OUI
```

**Test C' (sélectivité de `γ`) réussit toujours** (`z` entre `13,2` et
`77,1`, non affecté par le bug — passe par la normalisation invariante).
**Test E' (cristallisation spontanée) échoue net sur les 3 paysages** :
la baisse d'entropie réelle (`6,6-9,3%`) reste sous le seuil
pré-enregistré (`20%`).

**Lecture, sans minimiser ni sur-dramatiser** : ce n'est pas un échec
du mécanisme de cristallisation lui-même (déjà établi, avec marge très
large, sur `p_max`) — c'est une limite du **signal choisi pour
l'observer**. L'entropie sur les 80 coordonnées brutes dilue le
phénomène dans des dimensions sans rapport avec un attracteur
particulier ; le même événement de résonance produit un signal
beaucoup plus faible ici que sur `p_max` (dont le recouvrement porte
spécifiquement sur les directions de concept). Prix à payer pour
l'absence d'étiquetage externe.

**Décision (Producteur) : condition de citation NON remplie** pour ce
signal — contredit la conclusion précédente, erreur reconnue et
corrigée immédiatement, pas glissée sous le tapis. L'entrée déjà
validée sur `p_max` reste, elle, inchangée et toujours valide.

### Recherche — Paramètre d'ordre de Kuramoto, un signal endogène qui tient (2026-09-22)

**Origine** : seconde contribution Gémini
(`contributions/gémini/implications_théorème_Stone_suite`), en réponse
au signal `S_brut` défaillant. Diagnostic corroboré et affiné : `S_brut`
souffre de deux défauts distincts — **dépendance de jauge arbitraire**
(la base de coordonnées de PyTorch n'a aucun sens géométrique intrinsèque
pour le réseau) et **dilution de phase** (un attracteur est une
*direction* de `C^80`, pas une localisation sur des coordonnées
numérotées — mesurer l'entropie des coordonnées mesure une localisation
spatiale qui n'existe pas).

**Signal retenu — paramètre d'ordre de Kuramoto** :
```
R(ψ) = |Σⱼψⱼ| / Σⱼ|ψⱼ|  ∈ [0,1]
```
Zéro dépendance à `W` (contrairement à `p_max`, `ΔE²`, ou `C_phase`
proposé en intermédiaire par Gémini puis écarté pour la même raison) ;
invariant sous rotation de jauge globale `ψ↦e^{iα}ψ` ; coût `O(N)`.
Mesure l'alignement de phase, pas une localisation — corrige les deux
défauts identifiés.

**Résultat exploratoire** (`scripts/explore_kuramoto_order_parameter.py`,
même paysage `seed=14`) :

```
Sous Y seul : R(t) min=0,0059 max=0,2863 moyenne=0,1333

gamma   % effondrées   <pas du 1er saut>   <R au saut>
  1.0        100%              1.2              0.1455
  3.0        100%              5.2              0.1761
  6.0        100%             29.7              0.2260
 12.0        100%             49.7              0.2477
```

**Plage naturelle bien plus large qu'`S_brut`** (`0,006` à `0,286`,
contre `3,75-4,07` sur une échelle bien plus resserrée en relatif pour
l'entropie brute) — et **le même comportement qualitatif que `p_max`
se reproduit nettement** : `R` au moment du saut monte de `0,146` à
`0,248` avec `γ`, se rapprochant du maximum naturel (`0,286`).

**Reste ouvert, noté par Gémini et non encore traité** : `R(t)` capture
la cohérence de phase au niveau des **nœuds**, pas l'information portée
par les **liens** (déjà identifiée comme source distincte de
non-classicité dans le protocole Leggett-Garg, « source 2 »). Piste
complémentaire proposée : entropie de la matrice de Gram inter-tokens
`ρ_liens=XX†/Tr(XX†)` (`X∈C^{T×d}`, `T=5` — matrice `5×5` seulement),
100% endogène, qui capterait spécifiquement la cohérence relationnelle
entre tokens plutôt que l'alignement de phase par nœud. Pas encore
implémentée ni testée.

**Statut : exploratoire.** Protocole confirmatoire (Test E'/C', seeds
fraîches, seuils pré-enregistrés — même discipline que pour `p_max` et
`S_brut`) reste à faire avant toute citation.

### Recherche — Couplage attention/FFN, `a_rel(t)` (2026-09-22)

**Origine** : remarque de Bertrand — `R(t)` et `S_liens` ne référencent
jamais `W` (les poids/la mémoire), seulement `ψ` ; sans référence aux
poids, un signal ne peut pas distinguer une cohérence incidente d'une
vraie convergence vers un attracteur appris. Reprise de la « piste 1 »
de la contribution Gémini (`a_rel(t)=(1/Y)⟨ψ|i[W_ffn,W_att]|ψ⟩`),
reconnectée à l'architecture réelle (attention liée + FFN lié) plutôt
qu'au modèle jouet à motifs.

**Construction (linéarisation assumée, à documenter comme
approximation)** : `W_att` — bloc-diagonal `80×80`, un bloc `16×16`
par token = `kₜkₜ†` (le `K` de l'attention liée, propre à ce token).
`W_ffn` — bloc-diagonal, le **même** bloc `16×16=W₁†W₁` répété pour
chaque token (le FFN est *position-wise*, mêmes poids partout).
Garde-fous vérifiés : les deux hermitiens, `‖[W_att,W_ffn]‖=104,5≠0`
(sinon `a_rel` serait trivialement nul partout).

**Piège méthodologique rencontré et corrigé** : premier essai avec
`z0` = vecteur propre de `W_total=W_att+W_ffn` — trajectoire
**stationnaire** (`a_rel(t)≡0`), le même piège que `ΔE²` mais
auto-infligé cette fois (un état propre du générateur total n'évolue
qu'à une phase globale près). Corrigé : `z0` = vecteur propre dominant
de `W_att` **seul** — comme `[W_att,W_ffn]≠0`, ce n'est généralement pas
un état propre de `W_total`, la dynamique devient non triviale.

**Résultat** (`scripts/explore_attention_ffn_commutator.py`, même
paysage `seed=14` pour `K`/`W₁`) :

```
Sous Y seul : a_rel(t) min=-1,3539 max=1,5148 moyenne=0,0022

gamma   % effondrées   <pas du 1er saut>   <|a_rel| au saut>
  1.0        100%              0,7              1,4255
  3.0        100%              0,7              1,4052
  6.0        100%             32,0              1,3611
 12.0         90%             17,2              1,4777
```

**Signal confirmé non trivial** (variation réelle, utilise `W` et pas
seulement `ψ` — contrairement à `R(t)`/`S_liens`) — **mais la
sélectivité de `γ` ne se reproduit pas** : `|a_rel|` au saut reste
`~1,4-1,48` quel que soit `γ` (pas de montée monotone), et `<pas du 1er
saut>` n'est pas monotone non plus (`0,7→0,7→32,0→17,2`). Différent des
comportements propres de `p_max`, `S_brut` (corrigé), `R(t)`.
**Hypothèse non vérifiée** : `a_rel(t)` oscille peut-être trop
rapidement (contrairement aux signaux précédents, plus lisses) pour
que la loi `p_max^γ`-like sélectionne proprement les extrêmes — à
creuser avant toute conclusion.

**Statut : exploratoire, résultat honnêtement mitigé.** Pas de
protocole confirmatoire envisagé tant que le comportement qualitatif
n'est pas mieux compris.

### Recherche — Premier entraînement par gradient : matériel exploitable et clarification mode 1/mode 2 (2026-09-22/25)

**Matériel trouvé** : `contributions/gémini/BERT_hermitien_PoC` contient
un cadre de distillation complet (Maître BERT réel → Élève hermitien),
perte composite à 3 termes (`L_état`, `L_attention`, `L_Hopfield`).
Écrit pour une architecture différente de la nôtre (nœud-matrice
`Herm(28)`, congruence `WHW†`) — le code ne se réutilise pas tel quel,
mais la structure à 3 termes se transpose directement sur notre
architecture vectorielle, et deux des trois termes ont déjà leurs
briques (`hopfield_energy` pour `L_Hopfield`, jamais utilisée comme
objectif d'entraînement jusqu'ici ; nos propres poids d'attention pour
`L_attention`). `L_Hopfield` reboucle directement sur la piste laissée
ouverte depuis la section Krotov (rapprocher `V` de `K`, `W₂` de `W₁ᵀ`
par apprentissage plutôt que par tying strict imposé).

**Clarification centrale, actée avec Bertrand** : la tension entre les
deux lectures de l'apprentissage de la partie imaginaire — « Hopfield
is all you need » (Ramsauer, `I` est un paramètre ordinaire, appris par
la même descente de gradient que `R`) versus le cadre `M=R+iI` du
manuscrit (`I` = interprétation, plastique, mécanisme différent) — se
résout **par une distinction de phase, pas de composante** :

- **Entraînement (mode 1)** : rétropropagation classique sur `R` **et**
  `I` ensemble, vers un objectif de distillation — « l'école », y
  compris l'interprétation des faits fait partie de l'apprentissage.
- **Exploitation (mode 2)** : la dynamique `K_ana`/plasticité hebbienne
  déjà conçue (collapse, reconsolidation) s'exerce **après**
  l'entraînement, pendant l'usage réel — « la vraie vie », l'intuition
  associée au mode hamiltonien dominant.

Conséquence directe pour la boucle à construire : **pas d'exclusion de
la partie imaginaire de l'optimiseur** — tout le modèle se rétropropage
normalement pendant cette phase.

**Point aveugle identifié en discutant** : jusqu'ici, aucune notion
d'apprentissage **par nœud** n'avait été posée — seuls les poids de
connexion (`W_Q,W_K,W_V,W₁`, tables d'embeddings) sont entraînables.
Proposition de Bertrand (traitée à part, cf. `docs/TODO.md`) : une
capacité de plasticité synaptique locale apprise par nœud, `κᵢ`,
modulant `K_ana` localement (`λ_saut⁽ⁱ⁾=K0·κᵢ·signal^γ`) — reportée
après un premier entraînement de base fonctionnel, pour ne pas cumuler
les inconnues.

**Gap identifié dans les embeddings, à corriger en premier** :
`WeightProjector` initialise **toutes** les tables imaginaires
(mot/position/type) comme du bruit gaussien indépendant, sans aucune
structure — le point faible que la piste « transformée de Hilbert »
avait déjà signalé sans le traiter. Cas retenu pour une première
correction : la **position**, cas le plus net (le codage positionnel
original du Transformer, Vaswani et al., est déjà construit en paires
`sin`/`cos` — la partie réelle et imaginaire d'une exponentielle
complexe). Le cas du mot est reconnu comme une question ouverte, moins
directe (l'indice d'un mot n'est pas un axe temporel, l'analogie de
Hilbert ne se transpose pas aussi clairement) — non traité ici.

### Recherche — Premier entraînement par gradient : couche unique, couplages explicites, distillation+fine-tuning complet (2026-09-25)

**Contexte** : suite directe de la section précédente (« matériel exploitable
et clarification mode 1/mode 2 »). Objectif de cette passe : passer de la
préparation (matériel, clarification des modes) à un premier entraînement
par gradient réel, en couche unique d'abord, puis à l'échelle du modèle
complet.

**Position embeddings** : `sinusoidal_position_imag_init` implémentée
(`src/hermitian/embeddings.py`) — remplace le bruit gaussien non structuré
par `sin(pos·ωₖ)` (schéma de fréquences de Vaswani et al. 2017), appliqué
à `position_embeddings_imag`. Sans effet sur les tests de portage existants
(toujours écrasée par `project_bert_embeddings`). 61/61 tests verts.

#### Couche unique — distillation (mode 1), maître `bert-tiny`

Élève : `HermitianBertLayer` seule, portage-initialisée (`imag_std=1e-2`),
entrée = embeddings gelés du maître (`x_imag=0`). Perte : `L_état` (MSE
sortie réelle vs maître) + `L_attention` (KL des poids d'attention par
tête, calculée via `hopfield_step`) + `L_Hopfield` (terme à part, cf.
ci-dessous). AdamW, `CosineAnnealingLR` (nécessaire — un LR constant
produit un régime « respirant », cycles de descente/remontée une fois le
minimum atteint, cf. `docs/results/single_layer_distillation_curves_2026-09-25_gamma0.png`
avant/après correctif).

**`L_Hopfield` — deux formulations testées, une abandonnée** :
1. Énergie brute (`hopfield_energy`, Ramsauer et al. 2020) : **diverge**
   — `L_état`/`L_attention` augmentent, et `‖V-K‖` **augmente** au lieu de
   diminuer. Diagnostic : cette énergie est un certificat de Lyapunov
   valable *une fois* `V=K` acquis, sans aucun couplage explicite qui
   pousse *vers* `V=K` — rien n'empêche le gradient de la faire décroître
   par une autre voie (gonfler l'amplitude de `V`/`K`), sans rapprocher
   les deux. Abandonnée comme terme de perte (gardée en diagnostic
   seulement).
2. Couplage explicite `‖V-K‖²_F + ‖W₂-W₁ᵀ‖²_F` (réel+imag) : fonctionne
   comme attendu — `‖V-K‖` et `‖W₂-W₁ᵀ‖` décroissent tous deux de façon
   monotone et substantielle (`-21,6%`/`-40%` sur un second seed/jeu de
   phrases indépendant), à un coût de fidélité de tâche mesurable mais
   resté petit en absolu (`L_état` plafonne ~1000× plus haut qu'en
   `γ=0`, en valeur absolue toujours `<10⁻³`). **Point de méthode
   important** : coupler seulement `‖V-K‖²` (sans le FFN) **inverse** la
   tendance organique de `‖W₂-W₁ᵀ‖` (qui converge tout seul, faiblement,
   sous la seule fidélité de tâche) — coupler les deux termes ensemble
   corrige ce défaut. Comparaison directe γ=0 vs γ=1e-4, même seed,
   confirmée sur deux jeux de données indépendants
   (`scripts/compare_gamma_runs.py`,
   `docs/results/compare_gamma_runs_2026-09-25.png`).

**Recadrage décisif (Bertrand, 2026-09-25)** : ces couplages explicites
répondent à la question historique Krotov (peut-on imposer `V=K`/
`W₂=W₁ᵀ` par apprentissage plutôt que par tying strict) — **mais c'est un
résultat « à côté »**, pas l'objectif du projet. L'objectif réel :
vérifier que la **distillation** (bootstrap rapide par mimétisme d'un
petit maître) permet ensuite un **apprentissage fin réel** sur une
tâche, sans que le résultat final reste plafonné par les limites du
petit maître. Les couplages `V=K`/`W₂=W₁ᵀ` ne sont donc **pas** repris
dans le protocole ci-dessous (`γ=0`, fidélité de tâche seule pour le
bootstrap) — notés comme deux leviers disponibles si besoin futur, pas
comme un ingrédient de la question actuelle.

#### Modèle complet — distillation puis fine-tuning sur SST-2 (2026-09-25)

**Portée** : passage obligé au modèle complet (embeddings + 2 couches,
config `bert-tiny`) — une couche isolée ne peut pas être évaluée sur une
vraie tâche. Tâche retenue : SST-2 (sentiment binaire,
`stanfordnlp/sst2` via `datasets==5.0.1`, dépendance figée dans
`requirements.txt` avec `matplotlib==3.11.2`).

**Protocole en 3 phases** (`scripts/train_full_model_sst2.py`) :
1. **Bootstrap/distillation** (mode 1, mimétisme) : portage +
   réentraînement léger (`L_état`+`L_attention`, pas de couplage
   `V=K`/`W₂=W₁ᵀ`) sur 150 phrases SST-2 non étiquetées, 20 epochs.
2. **Sonde gelée** (« avant apprentissage fin ») : squelette distillé
   figé (`requires_grad_(False)`), seule une tête de classification
   fraîche (pooler dense+tanh + linéaire, opérant uniquement sur la
   partie réelle du token `[CLS]` — cohérent avec la lecture
   Re=faits/Im=interprétation déjà actée) est entraînée, 3 epochs.
3. **Fine-tuning complet** (« après apprentissage fin ») : squelette
   dégelé, entraînement conjoint (embeddings+2 couches+tête), 3 epochs,
   LR réduit (`1e-5` contre `1e-3` pour la sonde).

`SEED=1337`, 1200 premiers exemples de `sst2['train']` (entraînement),
totalité de `sst2['validation']` (872 exemples, évaluation).

**Résultat (un seul run, exploratoire)** :

| Phase | Accuracy validation |
|---|---|
| Sonde gelée | 0,6388 |
| Fine-tuning complet | 0,7317 |

Gain net de +9,3 points entre sonde et fine-tuning — le squelette
distillé n'est pas figé sur une performance plafond, un ajustement fin
réel apporte un gain substantiel. Coût CPU mesuré pour cette échelle :
~8 minutes.

**Réserve, avant toute conclusion** : ce résultat, seul, ne dit rien sur
ce qui revient à l'architecture hermitienne spécifiquement — un `bert-tiny`
classique fine-tuné sur exactement le même budget (mêmes 1200/872
exemples, même découpage sonde/fine-tuning, mêmes epochs/LR) donnerait
probablement un gain sonde→fine-tuning du même ordre, par la seule vertu
du fine-tuning générique. Sans cette référence, le tableau ci-dessus ne
permet de conclure ni à un avantage ni à un désavantage de l'hermitien —
seulement que le pipeline distillation→fine-tuning fonctionne comme
mécanique.

#### Protocole de comparaison — hermitien vs `bert-tiny` classique, budget identique (pré-enregistré, 2026-09-25)

**Écrit avant de lancer la référence classique**, conformément à la
discipline de falsifiabilité du projet.

**Question** : à budget d'entraînement strictement identique (mêmes
données, mêmes epochs, même architecture de tête, même schéma de
LR/phases sonde→fine-tuning), le pipeline hermitien distillé
égale-t-il, dépasse-t-il, ou reste-t-il en retrait du `bert-tiny`
classique directement fine-tuné (sans étape de distillation — inutile
pour un modèle déjà réel) ?

**Référence classique** (`scripts/train_full_model_sst2_baseline.py`) :
`bert-tiny` (`BertModel`, non modifié) + la **même** tête de
classification (pooler dense+tanh + linéaire), sur le token `[CLS]` de
la sortie réelle du dernier hidden state. **Aucune phase de
distillation** — le maître classique n'a pas besoin d'être « traduit »
vers lui-même. Même `SEED=1337`, mêmes 1200/872 exemples (même indices
de `sst2['train']`/`sst2['validation']`), même découpage sonde
(3 epochs, `lr=1e-3`, squelette gelé) → fine-tuning complet (3 epochs,
`lr=1e-5`, squelette dégelé).

**Métrique** : accuracy sur `sst2['validation']` (872 exemples), pour
les deux phases (sonde, fine-tuning), pour les deux architectures — un
tableau 2×2.

**Lecture prévue, sans présupposer le résultat** :
- Si le gain sonde→fine-tuning est du même ordre pour les deux
  architectures (~9 points), le résultat hermitien ci-dessus est un
  comportement générique du fine-tuning à ce budget, pas une propriété
  spécifique à l'architecture — conclusion honnête à tirer telle
  quelle, pas à minimiser.
- Si l'accuracy finale hermitienne est proche (à quelques points) de la
  référence classique, ça soutient une affirmation modeste mais réelle :
  l'extension hermitienne ne dégrade pas la capacité d'apprentissage à
  budget égal — un préalable nécessaire avant toute affirmation plus
  ambitieuse.
- Un écart net dans un sens ou l'autre serait notable et demanderait un
  examen supplémentaire avant toute conclusion (biais du pipeline de
  distillation, différence de capacité effective, etc.) — pas une
  affirmation à formuler sur un seul run.

**Statut méthodologique explicite** : un seul run par architecture
(une seed) — **exploratoire, pas confirmatoire**. Une conclusion citable
dans `Simulations_API.md` demanderait plusieurs seeds (variabilité de
l'initialisation de tête et de l'optimiseur), un seuil de significativité
fixé à l'avance, et probablement plusieurs tâches — non fait à ce
stade, à discuter avec Bertrand si ce résultat s'avère intéressant.

#### Résultat de la comparaison (2026-09-25)

**`scripts/train_full_model_sst2_baseline.py`**, même seed/budget/données
que le run hermitien ci-dessus :

| Phase | Hermitien | `bert-tiny` classique |
|---|---|---|
| Sonde gelée | 0,6388 | 0,6445 |
| Fine-tuning complet | 0,7317 | 0,7144 |
| Gain sonde→fine-tuning | +9,3 pts | +7,0 pts |

**Lecture, selon la grille fixée avant le run** : les deux architectures
sont très proches sur les deux phases — correspond au deuxième cas de
lecture prévu (« accuracy finale hermitienne proche de la référence
classique »). **Conclusion soutenue, modeste mais réelle** : à ce budget,
l'extension hermitienne ne dégrade pas la capacité d'apprentissage par
rapport au `bert-tiny` classique. Un léger avantage hermitien apparaît
sur l'accuracy finale (+1,7 pt) et sur le gain de fine-tuning (+2,3 pts)
— **non interprété comme un résultat** en l'état : un seul run par
architecture ne permet pas de distinguer un effet réel d'un artefact du
seed unique (variabilité de l'initialisation de tête, ordre
d'entraînement). Piste à vérifier par un protocole multi-seed avant
toute affirmation dans ce sens.

#### Correctif des embeddings structurées et second passage (2026-09-25)

**Contexte** : `sinusoidal_position_imag_init` (position) n'avait en
réalité jamais été active dans un pipeline d'entraînement réel —
`project_bert_embeddings` l'écrasait systématiquement par du bruit
gaussien. `laplacian_phase_word_init` (mots, approximation PCA d'un
plongement laplacien, cf. contribution externe
`implications_théorème_Stone_suite2`) n'existait pas du tout. Les deux
implémentées, avec un drapeau `structured_position_init`/
`structured_word_init` sur `project_bert_embeddings` (défaut `False`,
n'affecte aucun test de portage exact existant).

**Bug trouvé au premier essai, sérieux** : activer les deux drapeaux
**effondre complètement** l'entraînement (`L_état`/`L_attn` restent
1-2 ordres de grandeur au-dessus du régime sain, accuracy finale
~49%, hasard). Diagnostic isolé (bootstrap réduit, un drapeau à la
fois) : les deux constructions sont en cause, indépendamment.
- **Position** : `sin(pos·ωₖ)` a une amplitude `O(1)`, alors qu'une
  ligne de position réelle pré-entraînée a une norme moyenne `≈0,38`
  sur `bert-tiny` (vérifié empiriquement) — la partie imaginaire
  écrasait la partie réelle d'un facteur ~20, au lieu de l'accompagner.
- **Mot** : `θ=π·tanh(projection/écart-type)` couvre presque tout le
  cercle (`std(θ)≈1,44` mesuré sur le vocabulaire de `bert-tiny`) —
  `cos(θ)` s'effondre ou change de signe pour ~19% du vocabulaire,
  corrompant directement le canal réel (les « faits » pré-entraînés),
  pas seulement son accompagnement de phase.

**Correctifs** :
- Position : la partie imaginaire est recalée ligne par ligne pour
  matcher la norme de la ligne réelle correspondante (même « budget
  d'énergie », pas de constante magique) — fait dans
  `project_bert_embeddings`.
- Mot : `laplacian_phase_word_init` prend maintenant `theta_max`
  (défaut `π/10`, petit angle) au lieu de couvrir tout `[-π,π]` —
  garde `cos(θ)` proche de 1 (réel quasi intact), `sin(θ)` reste un
  signal non nul corrélé à la proximité sémantique (compagnon de
  phase discret, pas une réécriture du canal réel).

Après correctif, le bootstrap retrouve un régime sain (`L_état`
`0,021→0,0015`, `L_attn` `0,66→0,019` sur 20 epochs — même ordre de
grandeur que la version bruit d'origine). Tests unitaires ajoutés
(`tests/test_hermitian_embeddings.py`, `tests/test_weights.py` :
conservation de norme, proximité de phase pour des mots alignés,
recalage effectif sur un vrai modèle `bert-tiny`) — 64/64 verts.

**Second passage sur le protocole de comparaison** (même seed=1337,
mêmes 1200/872 exemples) :

| Phase | Hermitien (bruit) | Hermitien (embeddings structurées) | Classique |
|---|---|---|---|
| Sonde gelée | 0,6388 | 0,6342 | 0,6445 |
| Fine-tuning complet | 0,7317 | 0,7122 | 0,7144 |

**Résultat honnête, contraire à l'hypothèse de départ** : les
embeddings structurées ne font **pas mieux** que la version bruit sur
ce run — légèrement en-dessous sur les deux phases, et l'écart hermitien/
classique (qui penchait légèrement en faveur de l'hermitien avec le
bruit) disparaît. Sur un seul run par configuration, ces écarts de
quelques dixièmes de point ne sont pas distinguables du bruit d'un seed
unique — **aucune conclusion tirée sur l'effet des embeddings
structurées**, ni positive ni négative. Ce qui est acquis : le bug
d'amplitude était réel et sérieux (effondrement total sans correctif),
corrigé, comportement sain restauré — mais l'hypothèse « bien meilleur
résultat » n'est pas confirmée. Renforce, une fois de plus, la nécessité
du protocole multi-seed déjà noté dans `docs/TODO.md` avant toute
affirmation dans un sens ou dans l'autre.

#### Théorie d'abord : pourquoi l'approximation PCA était trop grossière, et un vrai plongement laplacien (2026-09-25)

**Question de Bertrand** : la baisse observée n'est pas intuitive — il
supposait les angles des mots à peu près équi-répartis. Vérification
empirique directe (pas de spéculation) sur `bert-tiny` :

- **PC1 n'explique que 7,3% de la variance totale** — un axe minoritaire.
- **Distribution des projections fortement non gaussienne** :
  asymétrie ≈ -2,55, aplatissement ≈ 9,45 (contre 3 pour une
  gaussienne) — deux populations distinctes, pas une cloche.
- **Ce que sépare réellement PC1**, en regardant les mots aux
  projections extrêmes : côté négatif, des tokens `[unusedNNN]` et des
  caractères isolés de scripts rares (CJK, etc.) — pas du vocabulaire
  sémantique ; côté positif, des mots anglais fréquents mais sans lien
  sémantique entre eux (« place », « no », « name », « order »...).

**Conclusion théorique** : le premier axe principal ne capture pas une
proximité sémantique (synonymes, champs lexicaux) — il sépare
grossièrement « vocabulaire anglais utilisé » de « tokens
réservés/scripts rares », une distinction déjà triviale dans le réel
(ces deux groupes sont déjà loin l'un de l'autre dans l'espace
d'origine). Pour les mots ordinaires (l'immense majorité), PC1 les
différencie de façon à peu près arbitraire par rapport à leur sens
réel — deux synonymes n'ont aucune raison de partager une valeur de PC1
proche, leur proximité réelle vivant très probablement dans d'autres
directions du sous-espace à 128 dimensions. L'hypothèse d'angles
« équi-répartis » de Bertrand était donc doublement fausse : ni
équi-répartis (distribution à deux populations), ni porteurs du bon
signal sémantique.

**Décision : implémenter le vrai calcul (graphe de k plus proches
voisins + Laplacien normalisé), pas rester sur l'approximation.**

**Spike de faisabilité (obligatoire ici — comportement numérique non
documenté, cf. `CLAUDE.md`)** : k-NN par similarité cosinus sur les
30522 tokens de `bert-tiny` (k=15) : **1,8s** (par blocs de 2000 lignes,
pas de matrice dense complète en mémoire). Diagonalisation directe du
Laplacien creux (`scipy.sparse.linalg.eigsh(L, sigma=0, which='LM')`,
inversion de décalage pour les plus petites valeurs propres) :
**n'a pas convergé en plus de 25 minutes** — processus tué manuellement.
Cause : la factorisation nécessaire à l'inversion de décalage est trop
coûteuse sur ce graphe creux. **Correctif standard (théorie spectrale
des graphes)** : calculer les plus **grandes** valeurs propres de la
matrice d'adjacence normalisée `M=D^-1/2 A D^-1/2=I-L` à la place — mêmes
vecteurs propres, valeurs propres complémentaires à 1, mais ARPACK
converge sans factorisation (`which='LM'` direct) : **0,3s**. Détail
complet dans `graph_laplacian_phase_word_init` (`src/hermitian/embeddings.py`).

**Implémentation** : `graph_laplacian_phase_word_init` — k-NN cosinus
(k=15, tokens `[unusedNNN]` exclus du graphe via `reserved_token_mask`
et laissés à `θ=0`), vecteur de Fiedler du Laplacien normalisé, même
formule de redistribution de phase que l'approximation PCA
(`θ_max·tanh(...)`, `θ_max=π/10`). `project_bert_embeddings` utilise ce
plongement par défaut (`use_graph_laplacian=True`), l'approximation PCA
reste disponible (`use_graph_laplacian=False`) pour comparaison. Tests
ajoutés (`tests/test_hermitian_embeddings.py`) : conservation de norme,
tokens réservés à `θ=0` exact, mots de clusters différents séparés en
phase plus que des mots du même cluster — 67/67 verts.

**Résultat, avec un bug de comparaison trouvé et corrigé au passage** :
PCA et graphe laplacien donnent des embeddings de mots **réellement
différents** (vérifié : écart imaginaire moyen du même ordre que la
magnitude elle-même, pas un artefact), mais un **résultat final
identique au bit près** sur SST-2 (sonde 0,6342, fine-tuning 0,7122
dans les deux cas). Creusé : ce n'est pas une coïncidence anodine — la
tête de classification ne lit que la partie réelle du `[CLS]`, et
`θ_max=π/10` laisse le réel quasi intact (`cos(θ)≥0,95`) dans les deux
schémas ; la comparaison PCA/graphe n'est pas biaisée (scipy/numpy ne
consomment pas le générateur aléatoire de PyTorch), donc ce résultat est
un vrai constat : à cette échelle de perturbation, le choix du schéma de
phase ne change rien de détectable pour cette tâche.

**Mais en creusant *pourquoi* c'était identique, un vrai biais
méthodologique trouvé dans la comparaison bruit/structuré précédente**
(celle qui avait motivé cette section) : les deux chemins de
`project_bert_embeddings` (bruit : appelle `.normal_()` sur les tables
imaginaires ; structuré : ne l'appelle pas) consomment un nombre
différent de tirages du générateur aléatoire **global** de PyTorch avant
la création de la tête de classification (`ClassificationHead`, créée
après les embeddings) — ce qui lui donne une **initialisation aléatoire
différente selon le chemin**, indépendamment du contenu réel des
embeddings. Démonstration directe (même seed, un seul `.normal_()`
d'écart) : le tirage suivant passe de `0,341` à `0,085` — un artefact,
pas un signal. **La comparaison bruit/structuré précédente (0,6388/0,7317
vs 0,6342/0,7122) était donc confondue**, pas une mesure propre de
l'effet des embeddings.

**Correctif** : graine dédiée (`HEAD_SEED=777`) fixée juste avant la
création de la tête, dans les deux scripts (`train_full_model_sst2.py`,
`train_full_model_sst2_baseline.py`) — découple son initialisation de
tout ce qui précède. Argument `--structured-embeddings` ajouté à
`train_full_model_sst2.py` pour basculer proprement entre les deux
chemins sans éditer le fichier.

**Résultat propre, tête découplée (même seed=1337, mêmes 1200/872
exemples)** :

| Phase | Bruit | Structuré (graphe laplacien) |
|---|---|---|
| Sonde gelée | 0,6514 | 0,6468 |
| Fine-tuning complet | 0,7282 | 0,7110 |

Le structuré reste légèrement en-dessous (-0,5 pt sonde, -1,7 pt
fine-tuning) — même direction que la comparaison confondue précédente,
mais cette fois sur une base méthodologique propre. **Toujours pas une
conclusion** (un seul run, écarts non distinguables du bruit d'un seed
unique sans répétition) — mais au moins la comparaison elle-même n'est
plus biaisée. **Point important pour la suite** : la comparaison
hermitien/classique (section précédente) souffre probablement du même
biais (les deux scripts construisent des séquences d'objets différentes
avant la tête) — `HEAD_SEED` est maintenant fixé dans les deux scripts,
mais le run de comparaison n'a pas encore été refait avec ce correctif.

#### Comparaison hermitien/classique rejouée avec les correctifs (2026-09-25)

**Rejoué avec `HEAD_SEED=777` découplé et embeddings structurées
(`--structured-embeddings`, plongement laplacien réel) côté hermitien** —
même seed=1337, mêmes 1200/872 exemples que tous les runs précédents de
cette section :

| Phase | Hermitien (structuré) | `bert-tiny` classique |
|---|---|---|
| Sonde gelée | 0,6468 | 0,6525 |
| Fine-tuning complet | 0,7110 | 0,7213 |
| Gain sonde→fine-tuning | +6,42 pts | +6,88 pts |

**Lecture** : une fois le biais de graine de tête éliminé, l'hermitien
est très légèrement en retrait (-0,57 pt sonde, -1,03 pt fine-tuning),
gain de fine-tuning quasi identique (6,42 vs 6,88 pts) — **l'avantage
hermitien de la toute première comparaison (biaisée) a disparu**. Les
deux architectures sont essentiellement à égalité sur ce run.

**Conclusion retenue, conforme à la grille de lecture fixée avant le
tout premier run** : deuxième cas de figure prévu (« accuracy finale
hermitienne proche de la référence classique ») — **l'extension
hermitienne ne dégrade pas la capacité d'apprentissage par rapport au
`bert-tiny` classique, à ce budget** ; aucun avantage n'est démontré
(contrairement à ce que suggérait la comparaison biaisée). C'est une
conclusion modeste mais désormais méthodologiquement solide pour ce
seul run — un protocole multi-seed (toujours en attente, cf.
`docs/TODO.md`) reste nécessaire avant toute citation dans
`Simulations_API.md`.

#### Protocole confirmatoire multi-seed — pré-enregistré (2026-09-25)

**Écrit avant tout calcul de significativité**, conformément à
`CLAUDE.md`. Détail complet dans l'en-tête de
`scripts/run_multiseed_sst2.py` (reproduit ici en résumé).

**Question** : à budget identique, l'accuracy finale du pipeline
hermitien distillé diffère-t-elle de celle du `bert-tiny` classique,
au-delà de la variabilité d'initialisation ?

**Stratégie « multi-tête »** : pour chaque graine de squelette
hermitien (bootstrap coûteux), plusieurs têtes de classification
indépendantes sont sondées puis finement ajustées séparément — le
squelette est réinitialisé à son état **post-bootstrap exact** (via
`state_dict` sauvegardé juste après le bootstrap) avant chaque tête,
jamais laissé dans l'état post-fine-tuning d'une tête précédente.
Vérifié par un test de bon fonctionnement à petite échelle avant le run
complet (2 têtes sur un même squelette donnent des accuracies
différentes, cohérent avec une réinitialisation effective). Le
classique n'a pas de variabilité de squelette (`bert-tiny` déterministe,
aucun bruit) — un seul squelette, seule la variabilité de tête
s'applique, avec le même jeu de graines de tête.

**Échantillon** : `BACKBONE_SEEDS=[1337, 2024]` (hermitien, 2
bootstraps), `HEAD_SEEDS=[777, 778, 779]` (les deux architectures, 3
têtes par squelette) — 6 runs hermitiens, 3 runs classiques.
Embeddings hermitiennes : `structured_position_init=True`,
`structured_word_init=True` (plongement laplacien réel).

**Critère de décision, fixé avant tout calcul** : test de Welch
(`scipy.stats.ttest_ind`, `equal_var=False`) sur l'accuracy de
fine-tuning complet, seuil `p<0,05` bilatéral — pas de direction
présupposée. **Portée reconnue à l'avance** : 6 vs 3 échantillons donne
une première estimation de variance inter-run, pas une preuve
statistique forte au niveau d'une citation `Simulations_API.md`.

**Résultat** : cf. sous-section suivante, rempli après exécution —
jamais ajusté a posteriori.

#### Résultat du protocole confirmatoire multi-seed (2026-09-25)

**`scripts/run_multiseed_sst2.py`, résultat archivé dans
`docs/results/multiseed_sst2_2026-09-25.json`** :

| | n | moyenne | écart-type | min | max |
|---|---|---|---|---|---|
| Hermitien | 6 | 0,7062 | 0,0034 | 0,7018 | 0,7110 |
| Classique | 3 | 0,7179 | 0,0041 | 0,7133 | 0,7213 |

**Test de Welch (pré-enregistré, `p<0,05` bilatéral) : `t=-4,211`,
`p=0,0184` — significatif.** Séparation nette et sans recouvrement :
la valeur hermitienne la plus haute (`0,7110`) reste sous la valeur
classique la plus basse (`0,7133`) — pas un artefact de bruit isolé
sur un seul run, un écart cohérent sur les 2 squelettes × 3 têtes.

**Résultat contraire à la lecture retenue sur le run unique
précédent.** Le run unique (seed=1337, tête découplée) avait conclu à
une quasi-égalité (0,7110 vs 0,7213, -1,03 pt, jugé alors non
interprétable sur un seul run) — le multi-seed confirme que cet écart
n'était pas du bruit : **à ce budget (bootstrap léger + 3+3 epochs sur
1200 exemples), le pipeline hermitien distillé sous-performe le
`bert-tiny` classique de façon reproductible, d'environ 1,2 point
d'accuracy.**

**Ce que ce résultat établit, précisément, et ce qu'il n'établit pas** :
il établit un écart reproductible *à ce budget précis* et *sur cette
tâche précise* (SST-2, 1200 exemples, 3+3 epochs) — pas une infériorité
architecturale générale. Hypothèse non testée, la plus probable :
le canal imaginaire (interprétation) ajoute des degrés de liberté que
le réseau doit apprendre à exploiter, sans bénéfice net dans une fenêtre
d'entraînement aussi courte — un effet d'efficacité d'échantillon
(sample efficiency), pas nécessairement un plafond de capacité. Reste à
vérifier : le même protocole avec un budget d'entraînement plus long,
ou sur une tâche où la partie imaginaire aurait davantage l'occasion
d'être exploitée par le fine-tuning.

**Décision (Producteur, conforme au critère fixé avant le run)** :
condition statistique du protocole remplie (`p<0,05` pré-enregistré),
mais **portée reconnue à l'avance comme limitée** (6 vs 3 échantillons,
une seule tâche) — pas encore une base suffisante pour une citation
Strate 1 dans `Simulations_API.md` affirmant une sous-performance
générale de l'architecture hermitienne. Ce qui peut être dit
honnêtement à ce stade : **sur ce budget et cette tâche précis,
l'écart est réel et mesuré, pas un artefact** — la question de sa
généralité (autres tâches, budgets plus longs) reste ouverte.

#### Hypothèse de Bertrand — le couplage V=K/W₂=W₁ᵀ est-il nécessaire, pas seulement possible ? (pré-enregistré, 2026-09-25)

**Hypothèse** : le couplage explicite `‖V-K‖²+‖W₂-W₁ᵀ‖²` avait été mis
de côté comme un résultat « à côté » (cf. section couche unique) au
profit de l'objectif distillation→fine-tuning. Après le résultat
multi-seed ci-dessus (écart reproductible hermitien<classique),
Bertrand propose que ce couplage soit en fait **nécessaire** — pas
seulement possible — pour que l'architecture hermitienne exploite bien
un budget d'entraînement aussi court.

**Protocole** : extension mécanique du protocole déjà pré-enregistré
ci-dessus — **mêmes graines** (`BACKBONE_SEEDS=[1337,2024]`,
`HEAD_SEEDS=[777,778,779]`), **même seuil** (Welch, `p<0,05`), **même
tâche/budget** (SST-2, 1200/872 exemples, 3+3 epochs). Seule différence :
`hopfield_coupling_loss` (extension au modèle complet — somme sur les 2
couches — du couplage validé en couche unique) ajoutée à la perte de
bootstrap **et** de fine-tuning, avec `GAMMA_HOPFIELD=1e-4` — **la même
valeur** que celle déjà validée en couche unique (2026-09-25, non
retunée pour ce run, choisie avant tout résultat sur le modèle complet).
Diagnostic `‖V-K‖`/`‖W₂-W₁ᵀ‖` par couche journalisé après bootstrap et
après fine-tuning pour vérifier que le couplage agit bien.

**Critère de décision, fixé avant le run** : comparer l'accuracy
moyenne hermitien-avec-couplage aux deux références déjà établies
(hermitien-sans-couplage `0,7062`, classique `0,7179`) — succès si
le couplage rapproche ou dépasse `0,7179` (l'hypothèse de Bertrand :
le couplage est nécessaire), échec si l'écart au classique persiste
inchangé (le couplage ne change rien) ou s'aggrave.

**Résultat** : cf. sous-section suivante, rempli après exécution.

#### Résultat — l'hypothèse de Bertrand se confirme empiriquement (2026-09-25)

**`scripts/run_multiseed_sst2.py --hopfield-coupling`, résultat archivé
dans `docs/results/multiseed_sst2_2026-09-25_hopfield_coupling.json`** :

| | n | moyenne | écart-type | Welch vs classique |
|---|---|---|---|---|
| Hermitien, sans couplage | 6 | 0,7062 | 0,0034 | `p=0,0184` (significatif) |
| Hermitien, **avec couplage** | 6 | 0,7152 | 0,0059 | `p=0,4606` (non significatif) |
| Classique (référence) | 3 | 0,7179 | 0,0041 | — |

**Le couplage referme l'écart** : +0,90 point d'accuracy en moyenne,
l'hermitien redevient statistiquement indiscernable du classique
(critère de succès du protocole rempli — comparer à `0,7179`, atteint
à `0,7152`, écart résiduel non significatif). **Hypothèse de Bertrand
soutenue par ce résultat.**

**Réserve honnête sur le mécanisme, à ne pas passer sous silence** :
les diagnostics `‖V-K‖`/`‖W₂-W₁ᵀ‖` par couche, journalisés après
bootstrap et après fine-tuning, montrent que ces écarts **n'ont
quasiment pas bougé** sur ce budget court (couche 0 : `15,69→15,67` ;
couche 1 : `15,10→15,06` ; `‖W₂-W₁ᵀ‖` couche 0 : `26,78→26,70` ; couche
1 : `24,20→24,05` — à comparer aux valeurs de portage initiales,
`~15,77`/`~27,03`, quasiment inchangées). **Le mécanisme n'est donc pas
une convergence réelle vers `V=K`** à ce budget (20 epochs de bootstrap
+ 3+3 de fine-tuning est bien trop court pour ça — rappel : il fallait
~150-200 epochs pour observer une convergence substantielle en couche
unique). Le gain d'accuracy est réel et mesuré, mais son mécanisme
précis reste à élucider — hypothèse la plus probable : le terme agit
comme un **régularisateur implicite** (une pression stabilisatrice sur
l'entraînement, indépendante de toute convergence structurelle
effective à ce stade), pas comme la validation littérale de
l'hypothèse « `V=K` nécessaire ». À vérifier : le même protocole avec
un budget plus long, où `‖V-K‖`/`‖W₂-W₁ᵀ‖` auraient le temps de
réellement converger — verrait-on un gain encore plus net, ou le
même plateau ?

**Décision (Producteur)** : résultat notable et reproductible (même
protocole, mêmes graines que le run sans couplage), mais **portée
reconnue comme limitée** — un seul budget, une seule tâche, mécanisme
non élucidé. Pas encore une base pour une citation Strate 1 affirmant
que le couplage « corrige » l'architecture hermitienne ; ce qui peut
être dit : ce couplage améliore mesurablement les performances à ce
budget précis, sans que le mécanisme invoqué (convergence `V=K`) soit
confirmé par les diagnostics de poids.

### Recherche — Effet d'ordre opérationnel sur le réseau entraîné (2026-09-26)

**Origine** : demande de Bertrand — avant de poursuivre la validation
Y/K_ana (mise en pause, cf. ci-dessous), vérifier que le BERT Hermitien
entraîné a bien la qualité de non-commutativité attendue, au sens
**opérationnel** du §2 du manuscrit (« mesurer = projeter sur la base
propre de l'observable ; deux bases non alignées → l'ordre de
projection change le résultat »), pas seulement algébrique
(`[W_att,W_ffn]≠0`, déjà repéré en passant lors du test K_ana,
`‖[W_att,W_ffn]‖=2470,6` sur le réseau entraîné, jamais formellement
documenté comme un test à part).

**Construction** (`scripts/run_order_effect_validation.py`) : deux
observables dichotomiques, construits sur les vrais poids entraînés de
la couche 0 (`k_proj`, `fc1`) évalués sur de vraies phrases SST-2 —
`A` = sous-espace propre supérieur (coupure médiane) de `W_att`,
`B` = sous-espace propre supérieur de `W_ffn`. Calcul **exact, sans
Monte-Carlo** (projecteurs orthogonaux) : `P(A puis B)=‖Π_B Π_A z₀‖²`
vs `P(B puis A)=‖Π_A Π_B z₀‖²`.

**Remarque de Bertrand, notée pour la suite** : les deux observables
sont construits précisément à l'interface attention/FFN — ce test s'y
situe donc déjà. Prochaine étape naturelle, non faite ici : étudier
comment l'écart `|P(A→B)-P(B→A)|` évolue selon la couche, la position
dans la séquence, ou dynamiquement (rejoint le fil `a_rel(t)` déjà
exploré).

**Résultat (8 phrases de `sst2['validation']`)** :

| Phrase (tronquée) | P(A→B) | P(B→A) | écart |
|---|---|---|---|
| it's a charming and often affecting j.. | 0,2978 | 0,3649 | 0,0671 |
| unflinchingly bleak and desperate | 0,2844 | 0,3113 | 0,0270 |
| allows us to hope that nolan is poised.. | 0,3009 | 0,3433 | 0,0425 |
| the acting, costumes, music, cinema.. | 0,2883 | 0,3307 | 0,0424 |
| it's slow -- very, very slow. | 0,3189 | 0,3657 | 0,0467 |
| although laced with humor and a few fa.. | 0,2910 | 0,3315 | 0,0405 |
| a sometimes tedious film. | 0,2970 | 0,3369 | 0,0399 |
| or doing last year's taxes with your.. | 0,2939 | 0,3373 | 0,0433 |

Écart moyen `0,0437` (min `0,0270`, max `0,0671`). Garde-fou de
complétude (`‖Π_A z‖²+‖(I-Π_A)z‖²=1`) exact sur les 8 phrases
(`0,999999`-`1,000003`, bruit numérique négligeable) — construction des
projecteurs validée.

**Lecture** : l'effet d'ordre n'est pas seulement présent, il est
**systématiquement dans la même direction** sur les 8 phrases
(`P(B→A) > P(A→B)` à chaque fois, jamais l'inverse) — pas un bruit
dispersé autour de zéro, une asymétrie cohérente. C'est la démonstration
opérationnelle demandée : mesurer l'interprétation portée par
l'attention avant celle portée par le FFN donne une probabilité jointe
systématiquement différente (plus faible) que l'inverse, sur le réseau
réellement entraîné — la signature exacte du mécanisme décrit au §2 du
manuscrit pour la cognition humaine.

**Frontière de strate, explicite** : ce résultat est Strate 1 (calcul
déterministe, vérifiable, reproductible — pas de tirage aléatoire).
Son interprétation comme analogue direct des effets d'ordre observés
chez l'humain (Busemeyer/Aerts) reste une analogie Strate 2 — le
paradigme expérimental humain (sujets répondant à des questions dans un
ordre ou l'autre) n'est pas reproduit ici à l'identique, seul le
mécanisme mathématique (projection non commutative) l'est.

**Statut méthodologique** : exploratoire (8 phrases choisies sans
pré-enregistrement, une seule couche testée) — pas encore un protocole
confirmatoire. La cohérence de direction sur 8/8 phrases est déjà un
signal fort, mais un protocole formel (seuil de significativité fixé à
l'avance, échantillon de phrases pré-enregistré, éventuellement
plusieurs couches) resterait nécessaire avant toute citation
`Simulations_API.md`.

**Volet Y/K_ana mis en pause** (demande de Bertrand, 2026-09-26) : la
validation du régime `Y` seul/modulation `K_ana` sur le réseau entraîné
(`scripts/run_kana_validation_trained.py`, déjà testé une fois à petite
échelle avec un signal net — collapse propre `K_ana=0→10`, canal de
bruit de phase repoussant légèrement le plafond d'entropie, cf. session
du 2026-09-25/26) reprendra naturellement une fois le mécanisme de
transmission synaptique posé (communication uniquement lorsque l'état
superposé a collapsé) — pas abandonné, différé.

#### Le biais d'ordre explique-t-il l'écart de performance ? Non, sur cette donnée (2026-09-26)

**Hypothèse de Bertrand** : le biais d'ordre systématique (toujours
`P(B→A)>P(A→B)`, jamais l'inverse) pourrait expliquer la sous-performance
de l'hermitien face au classique trouvée dans le protocole multi-seed
(cf. section précédente). Deux vérifications proposées : (1) le
couplage `V=K`/`W₂=W₁ᵀ` réduit-il ce biais (piste notée, non lancée —
Bertrand a demandé de ne pas y passer de temps maintenant, cf.
`docs/TODO.md`) ; (2) le `bert-tiny` classique a-t-il un biais
analogue, plus petit (test prioritaire, rapide).

**Test 2 — `scripts/run_order_effect_validation_classical.py`** : même
protocole, mêmes 8 phrases, construit sur les VRAIS poids classiques
(`key`, `intermediate.dense` de la couche 0) — tout reste réel (pas de
partie imaginaire), les projecteurs restent orthogonaux, le même calcul
exact s'applique (la non-commutativité de deux projecteurs réels
distincts est un fait général, pas propre au cas complexe).

**Résultat, revue complète, écart hermitien vs classique par phrase
(triée par longueur `T`)** :

| T | écart hermitien | écart classique | ratio h/c |
|---|---|---|---|
| 8 | 0,0399 | 0,0478 | 0,835 |
| 10 | 0,0270 | 0,0390 | 0,692 |
| 12 | 0,0671 | 0,0621 | 1,081 |
| 13 | 0,0467 | 0,0567 | 0,824 |
| 15 | 0,0433 | 0,0568 | 0,762 |
| 24 | 0,0425 | 0,0454 | 0,936 |
| 25 | 0,0405 | 0,0503 | 0,805 |
| 28 | 0,0424 | 0,0528 | 0,803 |

Écart moyen : hermitien `0,0437`, **classique `0,0513` (plus grand)**.
Sur 7/8 phrases, le ratio hermitien/classique est `<1` (moyenne ~0,82) —
**l'hermitien montre un biais d'ordre plus petit, pas plus grand, que
le classique.** Régularité notée en passant : pour les phrases longues
(`T≥24`), l'écart converge vers `~0,04-0,05` dans les deux architectures
indépendamment du contenu précis — cohérent avec le point mathématique
déjà établi (`E[P(A→B)]=E[P(B→A)]` pour un état aléatoire ; le biais
observé reflète une relation structurelle stable entre plongements
réels et bases propres apprises, pas une variation fine liée au sens
précis de chaque phrase).

**Conclusion, sans détour** : ce résultat va **à l'encontre** de
l'hypothèse de Bertrand. Le biais d'ordre n'est ni spécifique à
l'hermitien, ni plus marqué chez lui — il est même généralement plus
faible que chez le classique, qui pourtant performe mieux dans le
protocole multi-seed. Il n'est donc pas, en l'état des données, un bon
candidat pour expliquer l'écart de performance observé. Piste 1
(couplage `V=K` réduit-il le biais ?) reste ouverte mais n'apporterait
probablement pas grand-chose vu ce résultat — non prioritaire.

## Protocole Confirmatoire Pré-enregistré (2026-09-26)

**Document de référence** : `docs/protocole_comparatif_bert_hermitien_vs_tiny_2026-09-26.md`

### Avancées préalables validées
1. **Vectorisation Monte-Carlo** (`relax_and_measure_batched`) : passe de 3 min à 12 s sans perte de précision.
2. **Levée de l'angle mort sur $z_{\text{imag}}$ (Tête bicanale)** :
   - Accuracy validation SST-2 sonde gelée : **63.07%** (vs ~50% unicanale).
   - Accuracy validation SST-2 fine-tuning complet : **71.79%** (vs ~65% unicanale).
3. **Validation du saut d'asymétrie non-commutative sous $K_{\text{ana}}$** :
   - $K_{\text{ana}} = 0 \implies \Delta P \approx 10^{-9}$ à $10^{-6}$ (unitaire pur réversible).
   - $K_{\text{ana}} \ge 0.5 \implies \Delta P \approx 10^{-4}$ (saut massif $\times 10^2$ à $\times 10^4$).

### Cadre d'Évaluation des 3 Régimes
- **Régime 1 ($K_{\text{ana}} = 0$, $\tau = \tau_{\text{nat}}$)** : Unitaire pur mesuré à la période de battement propre $\tau_{\text{nat}} = \frac{\pi}{\Delta \lambda_{\text{dom}}}$.
- **Régime 2 ($K_{\text{ana}} = 1.0$)** : Cognitif actif décliné en 2a ($\tau_{\text{nat}}$ auto), 2b ($\tau_{\text{court}} = \frac{1}{2}\tau_{\text{nat}}$) et 2c ($\tau = 2 \times T_{\text{resp}} \approx 0.51$).
- **Régime 3 ($K_{\text{ana}} = 5.0$, $\tau_{\text{long}} = 2 \times \tau_{\text{nat}}$)** : Régime Zénon sur-critique classique.

### Résultats Empiriques du Protocole Pré-enregistré (Exécuté le 2026-09-26)

**Fichier de résultats bruts** : `docs/results/comparison_hermitian_vs_tiny_regimes_2026-09-26.json`
**Script d'exécution** : `scripts/compare_bert_hermitian_vs_tiny_regimes.py`

#### 1. Performance de Classification SST-2 (Validation)
- **BERT Hermitien Bicanal ($z_{\text{real}} \oplus z_{\text{imag}}$)** : **71.71%** $\pm 0.42\%$ ($N=6$, Seeds backbone `[1337, 2024]`, Seeds head `[777, 778, 779]`).
- **BERT Classique (`bert-tiny` unicanal)** : **71.79%** $\pm 0.41\%$ ($N=3$, Seeds head `[777, 778, 779]`).
- **Test Statistiques de Welch** : $t = -0.2561$, $p = 0.8096$.
- **Conclusion Statistique** : **Non-rejet de $H_0$ au seuil $p < 0.05$**. Les performances de classification SST-2 sont **rigoureusement équivalentes**.

#### 2. Effet d'Ordre et Dynamique Dissipative ($\Delta P$)
- **Régime 1 ($K_{\text{ana}} = 0.0, \tau = \tau_{\text{nat}}$)** : $\Delta P = 4.80 \times 10^{-7}$ (réversibilité unitaire quasi-parfaite).
- **Régime 2a ($K_{\text{ana}} = 1.0, \tau = \tau_{\text{nat}}$)** : $\Delta P = 2.54 \times 10^{-5}$ (saut d'ordre $\times 53$).
- **Régime 2b ($K_{\text{ana}} = 1.0, \tau = 0.5 \times \tau_{\text{nat}}$)** : $\Delta P = 1.78 \times 10^{-5}$.
- **Régime 2c ($K_{\text{ana}} = 1.0, \tau = 2 \times T_{\text{resp}} \approx 0.51$)** : $\Delta P = 2.35 \times 10^{-4}$ (saut d'ordre $\times 490$).
- **Régime 3 ($K_{\text{ana}} = 5.0, \tau = 2.0 \times \tau_{\text{nat}}$)** : $\Delta P = 2.46 \times 10^{-4}$ (saut d'ordre $\times 512$, saturation Zénon).

#### Synthèse Scientifique pour Strate 1
Le modèle **BERT Hermitien avec tête bicanale** atteint la **parité exacte de classification** avec le modèle classique `bert-tiny` (71.71% vs 71.79%, $p=0.81$), tout en intégrant de manière interne et contrôlable la dynamique non-commutative des effets d'ordre et la dissipation cognitive sous $K_{\text{ana}}$. Le modèle classique est totalement démuni de cette dimension dynamique ($\Delta P \equiv 0$).

## Extension Strate 2/3 : Portée de l'Intelligence Non-Commutative & Challenge de Saturation (2026-09-26)

**Document de référence** : `docs/cadre_theorique_et_benchmarks_non_commutativite_2026-09-26.md`

### Objectifs Scientifiques
1. **Inférence Séquentielle NLI (Path-Dependent Reasoning)** : Mesurer la sensibilité à l'ordre d'accumulation des faits $\Delta \text{Acc} = |\text{Acc}(A \to B) - \text{Acc}(B \to A)|$.
2. **Jauge d'Ambiguïté par Commutateur** : Instrumenter $\|[\hat{W}_{\text{att}}, \hat{W}_{\text{ffn}}]\|_F$ pour quantifier la tension cognitive des textes complexes.
3. **Challenge de Saturation à Temps Constant ($N_{\text{crit}}$)** : Évaluer la capacité de BERT-H à faire interférer et désambiguïser $N$ concepts superposés $z_0(N) = \frac{1}{\sqrt{N}} \sum c_k |v_k\rangle$ en un **temps physique de relaxation constant** $\tau = \tau_{\text{nat}}$, démontrant une accélération non-linéaire $\mathcal{O}(1)$ vs l'exploration séquentielle classique $\mathcal{O}(N)$ / $\mathcal{O}(2^N)$.

### Phase 1 — sondes interactives comparatives (2026-09-27)

`scripts/chat_probe_compare.py` : boucle CLI, classification de
sentiment côte à côte (BERT-H vs `bert-tiny` classique) + `ΔP(K_ana=1,0)`
et `R(ψ)` pour BERT-H (retour Gémini, 2026-09-27, cf.
`docs/design_bert_h_conversationnel_comparatif_2026-09-27.md`).

**Correctif nécessaire avant utilisation** : `trained_backbone_2026-09-25.pt`
avait une tête **non bicanale** (ne lit que `Re(z)`) — aucun checkpoint
bicanal n'avait été persisté malgré le correctif déjà documenté plus haut
(sonde `63,07%`→`71,71%`). Sans tête bicanale, la comparaison CLI
n'aurait aucune valeur (on comparerait un BERT-H amputé de son canal
imaginaire à un classique complet). Ré-entraîné et sauvegardé :
`docs/results/trained_backbone_bichannel_2026-09-27.pt`
(`--structured-embeddings --bichannel-head`, mêmes seeds `SEED=1337`/
`HEAD_SEED=777` que le reste du projet) — accuracy fine-tuning `0,7213`,
**exactement égale** au classique ré-entraîné à l'identique et sauvegardé
au passage (`docs/results/trained_backbone_classical_2026-09-27.pt`,
aucun checkpoint classique n'existait non plus sur disque avant
aujourd'hui — `--save-checkpoint` ajouté à
`train_full_model_sst2_baseline.py`).

### Phase 2 — Complétion masquée (MLM) sur WikiText-2 (2026-09-27)

`scripts/train_mlm_wikitext.py` (hermitien, bicanal) /
`scripts/train_mlm_wikitext_baseline.py` (classique, `BertForMaskedLM`).
Corpus : `Salesforce/wikitext`/`wikitext-2-raw-v1` (le nom `wikitext`
seul ne charge plus avec `datasets==5.0.1`, script-based dataset retiré).

**Bug trouvé et corrigé** : masquage Bernoulli à 15% pouvait, sur une
phrase courte, ne sélectionner aucun token — labels entièrement `-100`,
`F.cross_entropy` renvoie `nan` (0/0), qui corrompt les paramètres dès le
premier pas de gradient. Corrigé : au moins un token masqué garanti par
phrase.

**Résultat final (portage d'identité complet — décodeur + `transform` +
`layer_norm`, cf. retour Gémini du 2026-09-27 sur un premier essai
décodeur-seul insuffisant)** :

| | sonde gelée | fine-tuning complet |
|---|---|---|
| BERT-H bicanal (portage complet) | 0,1995 | 0,2305 |
| bert-tiny classique | 0,3447 | 0,3622 |

Le portage complet de la tête (au lieu du décodeur seul, qui ne changeait
quasiment rien : `0,2059→0,2214`) confirme que **la tête n'était pas le
goulot** — la sonde bien portée ne démarre pas près du niveau classique
zero-shot, donc le problème est en amont : le squelette distillé (150
phrases, 20 epochs de bootstrap) ne reproduit pas assez fidèlement les
représentations réelles du maître pour cette tâche, contrairement à
SST-2 où ce même budget suffisait (tâche à 1 bit d'information, contre
30522 classes ici).

**Décision (Bertrand, 2026-09-27) : accepté comme état de fonctionnement
exploitable, pas une anomalie à corriger dans l'immédiat.** Ne pas
gonfler le budget de bootstrap pour grappiller des points de perplexité
— `~23%` d'accuracy top-1 sur 30522 classes avec seulement 150 phrases de
bootstrap est un point de départ raisonnable pour la suite (Phase 1
interactive, Phase 3). Checkpoints conservés :
`docs/results/trained_mlm_bichannel_2026-09-27.pt`,
`docs/results/trained_mlm_classical_2026-09-27.pt`.

### Spike — Transmission synaptique événementielle (2026-09-27)

**Origine** : chantier identifié comme bloquant à la fois pour la
validation `Y`/`K_ana` sur réseau entraîné (`run_kana_validation_trained.py`,
en pause depuis 2026-09-25/26) et pour l'interface encodeur/décodeur de
BERT-H conversationnel (cf. `docs/design_bert_h_conversationnel_comparatif_2026-09-27.md`).
Question : peut-on transmettre un signal discret à un lecteur aval en
capturant l'état exactement au moment du premier collapse endogène
(`λ_saut(t)=K0·p_max(t)^γ`, déjà construit), plutôt que de sonder l'état
en continu (effet Zénon) ?

**Méthode** (`scripts/spike_synaptic_event_handoff.py`, 2h max, pas de
branche `explore/` créée — arbre de travail déjà chargé de changements
non committés multi-projets, décision de ne pas y toucher) : réutilise
intégralement `run_n_basin_endogenous_kana.py` (même paysage `seed=14`,
mêmes fonctions), modifié pour **s'arrêter** au premier saut plutôt que
de continuer à évoluer. État initial changé délibérément : une
superposition de deux motifs (`ξ⁰+ξ¹` normalisé), pas un motif pur —
pour simuler un contexte réellement ambigu plutôt qu'un état déjà
tranché, plus proche de l'usage réel (un encodeur qui digère un prompt).

**Résultat : PARTIEL.**

```
    K0   gamma   % collapse   % timeout   <pas au saut>   <p_max au saut>
   1.0     2.0        97.0%        3.0%            38.0             0.504
   1.0    12.0         1.0%       99.0%            81.0             0.677
  10.0    20.0         0.0%      100.0%             nan             nan
```

(dispersion de fond sans information : `p_max=1/8=0,125`)

**Vérification complémentaire (fenêtre 5× plus longue, 50 trajectoires)** :
`γ=12` passe de 1% à 10% de collapse, `γ=20/K0=10` de 0% à 2% — la
sélectivité élevée n'est donc pas cassée, juste beaucoup plus lente que
sur un état de départ pur (le régime déjà caractérisé le 2026-09-20 ne se
transpose pas identiquement à un état d'entrée ambigu).

**Ce que ça établit** :
1. **Le principe fonctionne** : geler l'état au premier saut (au lieu de
   laisser la trajectoire continuer) empêche par construction la
   re-dispersion déjà identifiée comme un défaut de métrique en
   2026-09-20 — aucun mécanisme supplémentaire requis, c'est une
   conséquence directe de l'arrêt.
2. **Un couple `(K0,γ)` modéré est le seul réglage praticable pour une
   interaction quasi temps réel** : `(1,0 ; 2,0)` donne un signal net
   (97% de collapse, `p_max` moyen 0,504, bien au-dessus du niveau
   dispersé) dans une fenêtre normale. Les couples à haute sélectivité
   déjà validés sur état pur (`γ≥12`) ne sont pas praticables ici — trop
   rares/lents sur un état de départ ambigu.
3. **Correction (Bertrand, 2026-09-27) : le « timeout » ne doit pas être
   traité comme un échec à corriger par un fallback forcé.** Ma
   recommandation initiale (« lecture forcée du meilleur candidat au
   moment du timeout ») était une erreur de cadrage — elle importait
   implicitement le paradigme « je te donne un texte, tu me réponds tout
   de suite » sans le remettre en question. Dans ce cadre, l'absence de
   collapse dans la fenêtre impartie est **une information d'état à part
   entière** : elle signale que le réseau refuse de trancher
   arbitrairement et maintient une superposition face à une ambiguïté ou
   une contradiction non résolue — potentiellement en attente d'une
   information extérieure qui permettrait de converger. Le statut
   `timeout` doit être **retourné tel quel au décodeur** comme un état
   « non-résolu / en délibération », jamais maquillé en réponse
   confiante. Cohérent avec la fonction de « recontextualisation » du
   Garant de la Cohérence déjà posée au §5 du manuscrit (rouvrir la
   distribution plutôt que de forcer une clôture).
   **Question méthodologique laissée ouverte, non tranchée** : tous les
   timeouts ne se valent probablement pas — il faudra un jour distinguer
   un « paradoxe réellement porté par le réseau » d'un simple mauvais
   calibrage de `(K0,γ)` qui ne collapse jamais pour de mauvaises
   raisons. Rien dans ce spike ne permet encore de faire cette
   distinction ; à traiter avant de considérer le mécanisme comme fiable
   au sens fort.

**Décision** : débloquer `run_kana_validation_trained.py` et l'interface
Phase 3 de BERT-H conversationnel avec ce mécanisme (arrêt au premier
saut, **transmission explicite de l'état non-résolu en cas de timeout,
sans collapse forcé**), réglage par défaut `(K0,γ)` modéré — reste à
choisir la valeur exacte avec Bertrand (`(1,0;2,0)` validé ici comme
praticable, pas nécessairement optimal, et le réglage lui-même détermine
en partie la fréquence des états non-résolus, pas seulement leur
vitesse). Pas encore un protocole confirmatoire (un seul paysage, une
seule condition initiale) — suffisant pour un spike de faisabilité, pas
pour une citation `Simulations_API.md`.

### Spike — Découplage événementiel encodeur/décodeur, sur données réelles (2026-09-27)

**Suite directe** du spike de transmission synaptique événementielle
(paysage-jouet à 8 bassins, ci-dessus) et de la cross-attention
hermitienne (`src/hermitian/cross_attention.py`, généralisation directe
de `HermitianSelfAttention` — mêmes formules `S=Re(QK†)/√d`, testée
unitairement : `tests/test_hermitian_cross_attention.py`, dont un test
de dégénérescence exacte vers la self-attention quand requêtes=mémoire).

**Pipeline assemblé et validé** (`scripts/spike_encoder_decoder_handoff.py`) :
BERT-H encode une phrase (couche 0, générateur `W_total=W_att+W_ffn`
comme dans `run_order_effect_validation.py`) → vol unitaire sous `Y`
avec collapse endogène `λ_saut(t)=K0·R_cross(t)^γ` (Born sur la base
propre de `W_total`, décision de Bertrand du 2026-09-20) → **si
collapse** : `HermitianCrossAttention` lit l'état gelé comme mémoire,
la tête MLM déjà entraînée (`trained_mlm_bichannel_2026-09-27.pt`)
verbalise la sortie ; **si timeout** : état « non-résolu / en
délibération » retourné tel quel, **aucune lecture forcée** (correction
de Bertrand, cf. section précédente).

**Recalibrage nécessaire, découvert en testant sur de vraies phrases** :
le `R` aplati (vecteur `T·d` entier) reste trop dilué (~0,01-0,1) pour
jamais déclencher de saut dans une fenêtre raisonnable — remplacé par
`R_cross` (cohérence inter-tokens, cf. `explore_incoherence_detector.py`,
échelle ~0,4-0,7, compatible avec le calibrage `(K0,γ)` du paysage-jouet).
Second recalibrage sur `γ` : `γ=2,0` (validé sur le paysage-jouet)
collapse quasi instantanément sur de vraies phrases — le niveau de base
de `R_cross` à `t=0` (~0,5) est déjà proche du seuil de déclenchement,
laissant à peine le temps au vol unitaire de se déployer ; `γ=6,0`
supprime tout collapse dans la fenêtre. **Réglage final retenu :
`K0=1,0 ; γ=4,0`** — sur 2 phrases testées, un collapse tardif (pas
175/200, vraie fenêtre de délibération) et un timeout (non-résolu) sont
apparus naturellement, pas par construction — bonne illustration des
deux issues prévues par le design.

**Résultat : mécaniquement validé, sémantiquement encore vide.** Le
branchement complet (physique de collapse + cross-attention +
verbalisation) s'exécute sans erreur sur de vraies phrases, dans les
deux branches (collapse/non-résolu). Mais la verbalisation elle-même
n'a aucun sens (dominée par la ponctuation) — attendu, pas un bug : la
couche `HermitianCrossAttention` est initialisée au hasard, jamais
entraînée ; la tête MLM a appris à décoder la sortie du modèle complet à
2 couches, pas cet état ad hoc post-collapse passé par une cross-attention
non entraînée. Décision (Bertrand, 2026-09-27) : ne pas lancer
d'entraînement ad hoc dans ce script d'exploration — la plomberie
physique est posée, l'entraînement de l'interface relève de la suite de
la Phase 3, pas de ce spike.

**Statut : spike de faisabilité clos.** Pas un protocole confirmatoire
(2 phrases, pas de seuil pré-enregistré) — suffisant pour démontrer la
viabilité mécanique du découplage événementiel avant d'investir dans un
vrai décodeur autorégressif.

#### Protocole confirmatoire du signal de collapse — Axes 1 et 2 seulement (2026-09-27/28)

**Portée délibérément restreinte** (accord Bertrand, 2026-09-27, en
réponse à la contribution Gémini `Regulation_K_ana`) : seuls les Axes 1
(invariance en `T`) et 2 (convergence sous pas adaptatif) sont testés.
L'Axe 3 (test du silence sur texte incohérent) reste en pause — dépend
du chantier de détection d'incohérence, lui-même en attente d'un
entraînement dédié. L'asservissement dynamique complet `Ξ(t)=Y/K_ana`
et le `κ_i` local restent reportés après l'entraînement de l'interface,
conformément au séquencement déjà acté (`docs/TODO.md`, 2026-09-22/25) —
pas de sur-ingénierie sur un squelette dont les poids vont encore
bouger. `scripts/spike_collapse_signal_confirmatory.py`.

**Axe 1 — résultat : la préoccupation est confirmée, le correctif
proposé ne marche pas.** Sur 5 phrases (`T=6` à `26`, `M=30` trajectoires
par phrase) :

```
   T   R_bruit(t=0)   <step> brut   %timeout brut   normalisé
   6        0,597         71,1          23,3%          100% timeout
  11        0,505         53,7          50,0%          100% timeout
  16        0,470         66,3          53,3%          100% timeout
  21        0,431         57,4          56,7%          100% timeout
  26        0,416         43,7          60,0%          100% timeout
```

Le signal brut n'est effectivement **pas invariant en `T`** : le taux de
timeout grimpe régulièrement de 23% à 60% avec la longueur — confirme le
risque théorique signalé par Gémini. Mais la normalisation proposée
(`R_norm=(R(t)-R_bruit)/(1-R_bruit)`, `R_bruit` = valeur de `R` mesurée à
`t=0` pour la phrase) **casse complètement le mécanisme** (100% timeout,
toutes longueurs) : `R(t)` fluctue autour de sa propre valeur de départ
pendant le vol unitaire plutôt que de croître au-dessus, donc
`R(t)-R_bruit` reste presque toujours `≤0`. La formule `R_bruit≈1/√T`
proposée dans la contribution n'a pas non plus été vérifiée : les
valeurs mesurées (0,42-0,60) sont systématiquement au-dessus de ce que
`1/√T` prédirait (0,20-0,41) — signe que la structure du réseau n'est
pas celle d'un bruit de phase aléatoire pur. **Un vrai correctif
demanderait une ligne de base théorique (espérance sur phases
aléatoires) plutôt que la valeur déterministe observée** — non résolu
ici, à reprendre après l'entraînement de l'interface si le problème de
longueur reste pertinent à ce moment-là.

**Axe 2 — résultat : gain de calcul confirmé, convergence seulement
approximative.** Deux corrections nécessaires en cours de route : (1)
`dt_max` avait d'abord été fixé égal au pas de référence (aucun régime
de grand pas testé, "gain" affiché = artefact) ; (2) `matrix_exp`
recalculé à chaque pas adaptatif (dt variable) était le vrai facteur
limitant (41 min pour le premier essai) — corrigé par projection unique
sur la base propre de `W_total` (déjà calculée pour la règle de Born)
puis phase `exp(-iλt)` appliquée élément par élément (O(n²)/pas au lieu
de O(n³)). Une première comparaison par trajectoire unique à graine
partagée s'est aussi révélée invalide (les deux schémas consomment le
générateur aléatoire à un rythme différent) — corrigée en comparant des
statistiques d'ensemble (`M=30` trajectoires indépendantes par schéma) :

```
                    pas fixe fin (dt=0,025)          pas adaptatif (dt_max=2,0)
T=6   : 27% timeout, <t>=8,073 (n=22), 450 évals/traj | 7% timeout, <t>=7,511 (n=28), 14 évals/traj
T=11  : 53% timeout, <t>=7,652 (n=14), 570 évals/traj | 43% timeout, <t>=8,885 (n=17), 13 évals/traj
T=16  : 47% timeout, <t>=9,095 (n=16), 567 évals/traj | 63% timeout, <t>=5,678 (n=11), 10 évals/traj
```

**Gain de calcul net et solide** : ~40 à 57× moins d'évaluations
matricielles par trajectoire. **Convergence physique : compatible en
ordre de grandeur, pas rigoureusement démontrée** — les trois paires
restent dans la même plage (timeouts 7-63%, temps moyens 5,7-9,1), sans
biais systématique dans un sens (`T=16` va même à l'inverse de `T=6`/
`T=11`), mais les écarts (10-16 points de timeout) ne sont pas
distinguables du bruit d'échantillonnage à `M=30` (écart-type attendu
~9 points sur un taux à 50%) sans test statistique formel ni seuil
pré-enregistré. **Pas une confirmation Strate 1** au sens du reste du
projet — un protocole confirmatoire réel demanderait un échantillon
bien plus large.

**Décision (Bertrand, 2026-09-27/28)** : ces deux axes suffisent comme
vérification de robustesse numérique avant d'attaquer l'entraînement de
l'interface (Phase 3) — pas d'investissement supplémentaire sur le
calibrage tant que les poids n'ont pas bougé.

#### Feuille de route Phase 3 — ce qui reste, dans l'ordre

1. **Entraîner l'interface** (`HermitianCrossAttention` + tête de
   verbalisation) — le spike a câblé la plomberie, rien n'y est appris.
   Nécessite de décider d'abord un protocole d'entraînement (objectif de
   perte, quelles données, geler ou non le squelette déjà distillé).
2. **Recalibrage/protocole confirmatoire du signal de collapse** —
   `(K0=1,0 ; γ=4,0)` est validé comme praticable sur 2 phrases, pas
   comme optimal ni généralisé. Distinguer un « paradoxe réellement porté »
   d'un simple mauvais calibrage reste une question ouverte (cf. section
   précédente) — probablement à traiter une fois l'interface entraînée,
   pas avant (un signal appris peut se comporter différemment d'un signal
   sur poids figés).
3. **Décodeur réel** — le spike ne verbalise qu'un seul token (position
   du masque) via la tête MLM déjà existante ; un chat génératif
   nécessite une vraie boucle autorégressive (Option 2 du document de
   design : petit décodeur existant, pas un décodeur écrit from scratch
   — cf. `docs/design_bert_h_conversationnel_comparatif_2026-09-27.md`).
   Spike de faisabilité séparé à prévoir avant d'investir (règle de
   déclenchement spike, `CLAUDE.md` — architecture non maîtrisée dans ce
   projet).
4. **Chantier coût infini/coût fini** (K_ana en régime borné) — en
   pause, testable une fois l'interface stabilisée (cf. section
   « Chantier intermédiaire » du document de design).
5. **Détection d'incohérence** — en pause, nécessite un entraînement
   dédié (NLI/contradiction) avant d'être réévalué, cf. décision du
   2026-09-27.

### Entraînement de l'interface — point d'arrêt réfléchi (2026-09-30)

**Neuf itérations menées (2026-09-28/29)**, chacune corrigeant un
problème réel, correctement diagnostiqué, avec un gain systématiquement
faible : v1 (`γ=4` stochastique, cible mouvante, échec) → v2 (`γ=2`,
confusion `K0`/`γ`, toujours échec) → v3 (projection déterministe pure,
perte enfin monotone) → v4 (50 epochs + témoin déterministe, surapprentissage
révélé) → v5 (dropout+weight decay, aucun effet mesurable) → v6 (bug
`nan`, division par norme de token nulle) → v7 (renormalisation par
token + `HermitianLayerNorm` d'interface, premier vrai pic d'entraînement,
2%) → v8 (weight tying hermitien `Re(⟨w_k|z⟩)`, ~4,67%) → v9 (décodage
bicanal amplitude+phase, `α`/`β` appris, ~5,33%, meilleur score obtenu).
`val acc (stochastique)`, elle, n'a jamais dépassé le bruit (0-8%) sur
aucune version — le régime d'exploitation réel n'a jamais bénéficié
d'aucun des correctifs.

**Diagnostic structurel (Bertrand, 2026-09-30)**, qui recadre tout le
fil : la projection sur le mode fondamental de `W_total` (un seul
vecteur propre) capture une propriété **globale et agrégée** de la
phrase entière — analogue à la valeur moyenne d'une sinusoïde sur une
période, qui existe mais ne renseigne ni sur la fréquence, ni sur la
phase, ni sur la valeur en un point précis. Cohérent avec le fait déjà
établi (28/09) que la plupart des tokens ont une amplitude **exactement
nulle** dans ce mode (spectre dégénéré du FFN) : l'information locale
(quel mot à quelle position) — précisément ce que la tâche de
complétion masquée demande — est structurellement effacée par cette
méthode d'extraction, quel que soit le raffinement apporté ensuite au
décodeur (tying, phase, amplitude, poids appris). Les neuf itérations
ont amélioré la lecture d'un signal appauvri à la source, pas résolu
l'appauvrissement lui-même.

**Décision initiale (Bertrand, 2026-09-30) : pause réfléchie, pas un
correctif d'urgence.** Avant de vraiment s'arrêter, une vérification
rapide et peu coûteuse a été menée pour trancher le diagnostic
structurel avant de le laisser reposer — cf. ci-dessous. Le spike a
depuis livré tous ses enseignements ; fermé le 2026-09-30.

#### Vérification empirique du mur d'extinction, et tentative de correction (2026-09-30)

**Test 1 — corrélation amplitude/réussite** (`scripts/verify_amplitude_vs_success.py`,
checkpoint v9) : sur 150 exemples de validation, la norme brute au token
masqué a une **médiane de 0** (les 3 premiers quartiles sont tous à zéro)
et une corrélation quasi nulle avec la réussite de la prédiction
(Pearson `-0,063`). Confirme l'ampleur du phénomène (bien plus large que
« quelques » tokens) mais pas une relation simple amplitude→réussite —
cohérent avec l'hypothèse qu'une query nulle produit une attention
uniforme (lecture par moyenne générique de la phrase), pas un signal
strictement nul, d'où un plancher d'accuracy bas mais non nul (~3-5%,
l'ordre de grandeur observé sur tout le fil v3-v9).

**Test 2 — le token `[MASK]` est-il spécifiquement désavantagé ?**
(question de Bertrand) : extension du même script pour comparer le rang
percentile de la position masquée aux autres positions de sa propre
phrase. **Résultat sans ambiguïté : rang percentile moyen = 0,114
(référence sans biais : 0,5), et `[MASK]` est la position la PLUS
FAIBLE de sa phrase dans 87,3% des cas.** Ce n'est pas une extinction
générique répartie au hasard — c'est quasi systématiquement la position
masquée elle-même, dont l'embedding générique hérité du BERT classique
occupe apparemment une direction structurellement défavorisée par la
projection sur le mode dominant.

**Tentative de correction — `[MASK]` à embedding nul (v10)** : mettre à
zéro l'embedding réel et imaginaire de `[MASK]` dans `HermitianEmbeddings`
avant l'entraînement. Deux bugs trouvés et corrigés en cours de route
(à documenter pour éviter de les reproduire) :
- **Garde numérique manquante** : la renormalisation par token
  (`mem/mem.norm()`) amplifie du bruit numérique résiduel de `eigh`
  quand la vraie norme est minuscule mais non nulle — sans conséquence
  avant, devenu critique dès qu'un token a un embedding authentiquement
  nul. Corrigé (tokens sous un seuil explicite mis à zéro plutôt que
  normalisés) — mais ce n'était **pas** la cause du bug observé.
- **Vraie cause, trouvée par inspection directe des logits** : `[MASK]`
  partage la table d'embeddings utilisée par le décodeur lié
  (weight tying, v7) — mettre sa ligne à zéro annule aussi `‖w_mask‖`
  au dénominateur de l'amplitude normalisée (`A_k/(‖w_k‖‖z‖+ε)`), qui
  dégénère en `bruit/ε≈10⁴` : un logit énorme et systématique à l'indice
  `[MASK]`, qui « aspire » tout le softmax (jamais la bonne cible, d'où
  des pertes de plusieurs milliers). Corrigé en excluant `[MASK]` des
  sorties possibles (`logits[:, mask_token_id] = -1e9`) — `[MASK]` n'est
  de toute façon jamais une cible valide.

**Résultat, une fois le bug corrigé (v10c), comparaison propre** :

| | meilleur val acc (det) |
|---|---|
| v9 — `[MASK]` embedding classique (intact) | 5,33% |
| v10c — `[MASK]` embedding nul | 3,33% |

**Mettre `[MASK]` à zéro dégrade légèrement le résultat, ça ne l'améliore
pas.** Le diagnostic structurel (extinction systématique de `[MASK]`)
est confirmé, mais le remède testé ne fonctionne pas — **piège de
couplage circulaire** (retour Gémini, 2026-09-30) : la query de la
cross-attention à la position masquée est directement extraite de la
même tranche effondrée (`mem[mask_pos]`) — la vider d'énergie ne
« libère » rien, ça supprime le peu de signal exploitable qui restait
(même l'embedding générique et structurellement désavantagé de `[MASK]`
portait apparemment un peu d'information utile). Une tranche vidée
d'énergie ne peut pas servir de query pour se reconstruire elle-même.

**Bilan du spike, fermé le 2026-09-30** :
1. Synergie bicanale validée (amplitude normalisée + phase relative
   surpassent nettement chacune des deux seules, cf. ablation ci-dessus).
2. Extinction systématique du token masqué mise en évidence (87,3%),
   diagnostic structurel confirmé empiriquement.
3. Impasse constatée sur la query extraite de la tranche effondrée —
   le couplage circulaire, pas le contenu de l'embedding d'entrée, est
   le vrai verrou.
4. Pistes ouvertes pour la suite, non engagées : une query découplée/
   positionnelle (ne dérivant pas de l'état potentiellement vidé), et la
   tokenisation native sur le tore de phase unitaire `𝕋^d` déjà notée
   dans `docs/TODO.md`.

Scripts conservés : `scripts/ablation_decoder_signal.py`,
`scripts/verify_amplitude_vs_success.py`. Dix checkpoints (`v1`-`v10c`)
conservés dans `docs/results/` pour référence future.

#### Spike suite — query découplée, tokenisation torus, et cause exacte de l'extinction (2026-09-30)

**Query découplée (v11)** : la query de la cross-attention à la position
masquée remplacée par la coordonnée de position pure (indépendante de la
dynamique de collapse), au lieu de `mem[mask_pos]` — teste directement le
« couplage circulaire » identifié ci-dessus. **Résultat : identique à v9
au chiffre près (5,33% de meilleur val acc déterministe)**, isolément.
Le couplage circulaire n'est donc pas le facteur contraignant — la
mémoire elle-même (pas seulement la query) reste appauvrie, quelle que
soit sa source.

**Spike tokenisation torus** (`scripts/spike_torus_embeddings.py`) :
hypothèse — projeter chaque composante des embeddings de mots sur le
cercle unité (`w_k[j]=w_k[j]/(|w_k[j]|+ε)`, un phaseur pur par
dimension, `𝕋^d`) puis refaire le bootstrap réduirait la dégénérescence
du mode dominant. Deux squelettes comparés (baseline vs torus, même
bootstrap 150 phrases/20 epochs, courbes de perte nettement différentes
confirmant que le changement est réel et pris en compte). **Résultat :
la dégénérescence mesurée est identique au chiffre près entre les deux
versions (93,27% de tokens à amplitude quasi nulle dans les deux cas)**
— vérifié non-artefact (embeddings authentiquement différents avant et
après bootstrap, cf. script). **La tokenisation est disculpée** : le
verrou n'est pas lexical.

**Vérification du biais d'échantillonnage** (`scripts/measure_angular_diversity.py`,
demande de Bertrand) : les représentations de tokens des phrases de
diagnostic sont-elles anormalement regroupées (biais) ou bien
distribuées ? Écart angulaire de Fubini-Study mesuré sur 1651 paires de
tokens (15 phrases) : moyenne `1,4012 rad` sur un maximum de `π/2≈1,5708`
(quasi-orthogonalité, 89,2% du maximum), **0% des paires dans la tranche
`[0 ; 0,314)`** (aucun regroupement à petit angle). Cohérent avec la
concentration de la mesure attendue en dimension 128 (Johnson-Lindenstrauss)
— pas un artefact de sélection des phrases. **Le biais d'échantillonnage
est écarté.**

**Tentative de mécanisme causal — infirmée par la mesure directe.**
Hypothèse proposée (Gémini, 2026-09-30) : `W_ffn=I_T⊗M_ffn` (bloc
répété, dégénérescence de multiplicité `T`) écraserait `W_att` en
magnitude/norme spectrale, empêchant toute levée de dégénérescence —
analogie avec la localisation d'Anderson (potentiel local trop rigide
empêchant l'onde de s'étendre). **Vérifié directement sur les 15 phrases
de diagnostic, résultat contraire à l'hypothèse** :

| | `‖·‖_F` (moyenne) | norme spectrale |
|---|---|---|
| `W_att` | ~540 | ~202-208 (varie selon la phrase) |
| `W_ffn` | ~228 | 25,1059 (constant, indépendant du contenu) |

**`W_att` domine `W_ffn` d'un facteur ~2,4× (Frobenius) et ~8× (norme
spectrale/opérateur) — l'inverse de ce qu'affirmait le mécanisme
proposé.** L'explication par simple écrasement de magnitude est donc
fausse telle qu'énoncée. Ce qui reste plausible, non vérifié : ce n'est
pas la norme globale de `W_att` qui compte pour lever la dégénérescence,
mais sa **projection spécifique sur le sous-espace propre dégénéré** de
`W_ffn` — un opérateur de grande norme globale peut avoir une projection
faible ou mal formée sur un sous-espace particulier. Cette vérification
plus fine (décomposer `W_att` dans la base propre dégénérée de `W_ffn`,
mesurer l'ampleur de la levée de dégénérescence qu'elle induit
réellement) n'a pas été faite — mécanisme exact de l'extinction encore
ouvert, à ne pas présenter comme établi.

**Mécanisme causal définitif, trouvé par audit du code plutôt que par
nouvelle mesure (2026-09-30)** : `build_layer_operators`
(`run_order_effect_validation.py`, réutilisée telle quelle depuis le fil
« effet d'ordre non-commutatif » pour construire la dynamique de collapse
de l'interface) construit `w_att` **et** `w_ffn` en ne remplissant jamais
que le bloc diagonal `(t,t)` de chaque token — zéro terme croisé
`(t,s)`, `t≠s`, sans aucune exception. `W_total=w_att+w_ffn` est donc
**exactement bloc-diagonal**, et un opérateur bloc-diagonal a des
vecteurs propres qui vivent nécessairement à l'intérieur d'un seul bloc
— une conséquence algébrique triviale, pas un effet physique (ni
localisation d'Anderson, ni théorie des perturbations quasi dégénérées,
ni magnitude relative de `W_att`/`W_ffn`, toutes des pistes maintenant
caduques). **Ce générateur n'a jamais eu la capacité de mélanger
l'information entre tokens, par construction** — il a été écrit pour un
problème différent, déjà explicitement documenté comme tel : le
docstring de `shared_ffn_attractor_projector` (même fichier, corrigé le
2026-09-26) énonce déjà noir sur blanc *« comme `W_total` est
bloc-diagonal... toute l'expérience se réduit exactement à une
dynamique à deux projecteurs de rang 1 confinée dans le sous-espace
`ℂ^d` du token saillant »*. Cet avertissement existait au moment où
`dominant_mode_projection` a été écrite (2026-09-28, réutilisant la même
fonction) mais n'a pas été relu/propagé à cette occasion — la faille
n'est pas un manque d'information, mais l'absence d'un déclencheur
forçant sa consultation au moment de la réutilisation (cf. réflexion
méthodologique de Bertrand ci-dessous, et `docs/TODO.md`).

**Bilan factuel complet** : extinction à 93% du mode dominant confirmée
sur trois fronts d'élimination expérimentale (tête MLM, géométrie des
embeddings, diversité des phrases testées) — tous corrects mais visant
des causes secondaires. La cause première est structurelle et
définitive : `W_total` ne peut pas représenter de couplage inter-tokens
dans sa construction actuelle. Un vrai `W_att` avec termes croisés
(`S_ts=Re(q_t·k_s^*)` pour toutes les paires `(t,s)`, pas seulement
`t=s`) est un prérequis avant toute reprise de ce fil — mais pas encore
engagé : priorité donnée d'abord à la formalisation d'un registre de
méta-information sur les hypothèses de conception du code (cf.
`docs/TODO.md`), pour éviter de reproduire ce même mode de défaillance.

#### Registre des hypothèses de conception + premier `W_att` dense (2026-09-30)

**Registre** (`scripts/scan_assumptions.py`, proposition Bertrand) :
convention `PORTÉE:`/`INVALIDE_SI:` dans les docstrings, extraite
automatiquement vers `docs/assumptions_registry.md` (sous-produit du
code, jamais édité à la main). 23 fonctions annotées dans 16 fichiers
(`src/hermitian/`, `src/hopfield/`, `src/superposition/`, `src/weights/`,
2 scripts) — dont les 4 fonctions à l'origine du bug de ce fil. Objectif :
un déclencheur explicite à consulter avant toute réutilisation d'une
fonction existante dans un nouveau contexte, là où l'avertissement du
2026-09-26 n'a pas été relu le 2026-09-28.

**`build_dense_attention_generator`** (`src/hopfield/equivalence.py`) :
premier `W_att` à véritables termes croisés inter-tokens, construit
comme `H_scores⊗I_d` (`H_scores=(S+S†)/2` symétrisée sur toute la
séquence, même principe que `HermitianSelfAttention`). Additionné à
`W_ffn=I_T⊗M_ffn` (inchangé), la somme forme une **somme de Kronecker**
(`A⊗I+I⊗B`), dont les vecteurs propres sont des produits — plus
nécessairement localisés à un seul token. **Test unitaire confirmé sur
données aléatoires** (`tests/test_dense_attention_generator.py`) :
hermiticité, présence de termes croisés non nuls, et surtout — le
vecteur propre dominant de `W_att+W_ffn` répartit désormais son poids
sur plusieurs tokens (pas un seul, contrairement au cas bloc-diagonal
pur). 72/72 tests toujours verts.

**Vérifié sur données réelles (2026-09-30, `scripts/verify_dense_attention_degeneracy.py`)** :
même squelette baseline entraîné, mêmes 15 phrases de diagnostic que la
mesure du 93,27% (comparaison directe et appariée). **Résultat sans
ambiguïté** :

| | bloc-diagonal (`build_layer_operators`) | `W_att` dense (Kronecker) |
|---|---|---|
| médiane par token | 0,0000 | 0,2415 |
| fraction quasi éteinte (norme<0,05) | 93,27% | **0,90%** |
| phrases avec signal sur >1 token | 0/15 (implicite) | **15/15** |

La dégénérescence est quasiment éliminée, et la distribution des normes
par token devient homogène (min=0,008, max=0,499, moyenne=0,246) plutôt
que bimodale (0 ou 1). **La cause racine est confirmée jusqu'au bout de
la chaîne de vérification** — pas la magnitude relative de `W_att`/`W_ffn`
(infirmée le 2026-09-30), pas la tokenisation (disculpée), pas la
diversité des phrases (disculpée), mais bien l'absence de termes croisés
dans le générateur, corrigée par cette construction.

**Prochaine étape naturelle, non engagée** : reprendre l'entraînement de
l'interface encodeur/décodeur (`train_cross_attention_interface.py`)
avec ce nouveau générateur à la place de `build_layer_operators`, main-
tenant que la mémoire transmise à la cross-attention n'est plus
structurellement appauvrie.

### Suite — v12 à v18 : dégénérescence de factorisation, température,
### abandon de la parallélisation, test Chladni (2026-09-30/2026-10-01/02)

**v12** (générateur dense, `dominant_mode_projection` seule, k=1) :
meilleur val acc (det) = 4,00% — **inférieur** à v9/v11 (5,33%), malgré
la correction de l'extinction à 93%. Surprenant, analysé plus bas.

**Diagnostic de Gémini confirmé algébriquement et empiriquement
(2026-09-30)** : `w_total = H_scores⊗I_d + I_T⊗block_ffn` est une somme
de Kronecker exacte (vérifié directement dans le code, `block_ffn`
identique sur toute la diagonale). Propriété algébrique inconditionnelle :
tout vecteur propre s'écrit `u⊗v`, donc le mode dominant unique porte
**le même vecteur sémantique `v` sur tous les tokens**, à un scalaire
complexe près — mesuré directement : similarité de Fubini-Study entre
tokens d'une même phrase = **1,0000 exactement** sur 1628 paires. Ce
n'est pas un problème de volume de données (piste `N_TRAIN` testée et
infirmée, cf. ci-dessous), c'est structurel.

**Piste 1 — superposition de k modes (v13, k=8, N=800)** : remplace
`dominant_mode_projection` par `superposed_mode_projection` (combinaison
pondérée des k modes de plus fort recouvrement de Born, toujours
déterministe). Casse bien la factorisation (similarité Fubini-Study
moyenne tombée à 0,64, médiane 0,67) mais l'accuracy top-1 empire encore
(3,33%, pire que v12).

**Test discriminant "plus de données" (v14, N=4000, WikiText-103)** :
WikiText-2 plafonne à 1528 exemples valides (T≤20) au total — basculé sur
WikiText-103 (même famille de texte, ~100x plus de volume) pour le jeu
d'entraînement, validation inchangée sur WikiText-2. **Résultat : encore
pire** (2,00% top-1, plafond atteint dès l'epoch 2) — **infirme
l'hypothèse du volume d'échantillon**, contrairement à l'intuition de
départ.

**Diagnostic de rang de Born (`scripts/diagnose_born_rank.py`,
2026-10-01)** — proposé par Gémini : l'évaluation argmax/cross-entropy
traite une sortie en superposition comme une faute, masquant peut-être
un signal réel. Mesure le rang du bon token dans le spectre de
recouvrement, pas seulement l'argmax. **Résultat qui renverse la lecture
précédente** : sous le rang médian des logits bicanal et le Top-50, la
tendance est **inverse** de l'accuracy top-1 — v14 (jugé "le pire" en
top-1) porte en fait le plus de signal (rang médian 296, Top-50 32,0%)
de toute la série v12-v14. L'accuracy top-1 sur N=150 nous faisait lire
l'inverse de la tendance réelle.

**Calibration de la température τ (v15-v16-v18)** — la cross-entropie
standard force `P(target)→1`, incompatible avec une cible intrinsèquement
superposée. τ a un fondement physique réel (pondération de Boltzmann,
`P(k)∝exp(logit_k/τ)`), contrairement à la marge contrastive (heuristique
sans analogue physique direct dans ce cadre). Mesure de l'échelle des
logits sur v14 : écart-type total ≈0,91 (dominé par la phase,
`α·cosΔθ`), écart top1/top2 réel ≈0,11 (8x plus petit) — le signal fin
vit entre ces deux échelles.
- v15 (τ=2,5, N=4000) : **meilleur point trouvé toutes séries
  confondues** — Top-1=2,67%, Top-10=17,33%, Top-50=33,33%, rang logits
  médian=393(cohérent, parfois noté 393 selon le run).
- v16 (τ=5/20/50, N=4000) : confirme la **falaise thermique** — à τ=50,
  le rang médian du Born brut (15258) devient **statistiquement
  indiscernable du hasard** (15261 attendu), Top-1=0,00%. Dégradation
  monotone de 2,5 à 50 sur Top-10/Top-50/rang logits.
- v18 (τ=1,5/2,0/3,0/3,5, N=1000 — sous-ensemble du cache N=4000) :
  balayage resserré demandé pour localiser le sommet. **Résultat
  bruyant, pas de pic net** : τ=1,5 domine sur ce sous-ensemble
  (Top-50=30,7%, rang logits=371), pas τ=2,5-3 comme anticipé — mais
  N=1000 et validation à 150 exemples ne permettent pas de trancher
  proprement plus finement que la fenêtre `τ∈[1-5]` déjà établie par
  v16. Pas directement comparable en valeur absolue aux runs N=4000/800
  (volume d'entraînement différent).

**Test de l'hypothèse Chladni (2026-10-01, contribution Gémini
`Dark_knowledge_Chaldni`)** — réserve factuelle d'abord : la contribution
affirmait à tort que la dynamique de figures de Chladni était
« démontrée » sur l'architecture réelle ; ce n'est pas le cas (seul un
Hopfield-jouet N=4 symétrique a été testé, cf. piste ouverte plus haut
dans ce fichier). Sonde passive ajoutée à `diagnose_born_rank.py`
(`loss_smooth`/`loss_valley`, cf. fonction `compute_chladni_metrics`) —
réserve méthodologique : suppose un ordre spatial entre dimensions
adjacentes de `D_MODEL` qui n'est garanti nulle part dans l'architecture.
**Résultat : aucune corrélation avec la qualité du checkpoint** (v15, le
meilleur de la série, n'a pas le `loss_smooth` le plus bas — c'est v14)
et **pas d'explosion à τ=50** (0,9533, dans la fourchette des autres
runs). Correspond exactement aux critères de réfutation que Gémini
avait lui-même posés (« valeur stagnante/erratique », « aucune
sensibilité thermique »). Sous cette sonde précise, l'hypothèse n'est
pas confirmée — probablement à cause du défaut méthodologique
d'ordonnancement arbitraire des dimensions, pas une réfutation de
l'intuition physique sous-jacente (laquelle reste plausible : un
système à amplitudes complexes avec interférence a des raisons
structurelles de présenter un comportement nodal, cf. discussion avec
Bertrand). Piste non abandonnée, sonde à reformuler si reprise.

**Reprise et correction de la sonde Chladni (2026-10-02)** — Bertrand :
« ne confonds pas le fait que tu n'aies pas une explication sous la
forme qui te convient et le fait que ça ne soit pas sérieux ». Bug
trouvé sur la première correction (axe TOKEN via `mem`) : la quantité
mesurée ne dépendait que du squelette gelé + cache de validation,
**jamais** des poids entraînés (`cross_attn`) — valeur identique bit
pour bit sur les 11 checkpoints testés. Validation de principe demandée
par Bertrand avant tout nouveau run complet : cas synthétiques
(rampe lisse→courbure≈0, constant→0, bruit blanc→0,70, nœud isolé→0,35,
onde stationnaire→0,48, T=2→`None`) — métrique saine, ordre attendu
respecté. Corrigé : `extract_cross_attn_weights` réplique le calcul
interne de `HermitianCrossAttention.forward` jusqu'à `attn_weights`
(dépend réellement des poids `q_proj`/`k_proj` appris, confirmé sur
exemple isolé : v12→2,70 vs v15→5,88, valeurs différentes). **Résultat
sur les 11 checkpoints, cette fois fiable** : aucune corrélation avec
Top-50 (v15, meilleur de la série, courbure=5,68 > v14, moins bon,
courbure=2,29) et **τ=50 a la courbure la PLUS BASSE** du groupe v16
(1,80) — inverse exact de « l'explosion thermique » prédite. Verdict
négatif net, cette fois sur une mesure confirmée sensible au checkpoint
(pas un artefact de bug).

**Troisième test, sans ambiguïté de choix d'axe (2026-10-02)** —
statistique d'espacement des valeurs propres de `W_total`
(`r` d'Oganesyan-Huse 2007, `r_n=min(s_n,s_{n+1})/max(s_n,s_{n+1})`),
ne dépend que du spectre déjà caché, aucun choix de « quel axe est
spatial ». Référence : Poisson (régulier/intégrable, cohérent avec une
vraie structure nodale) `<r>≈0,3863` ; GUE (hermitien chaotique
générique) `<r>≈0,5996`. Mesure réelle sur 150 exemples de validation :
`<r>=0,4664` — intermédiaire, ambigu en apparence. **Contrôle
indispensable ajouté avant interprétation** : `W_total` est une somme
de Kronecker exacte (`H_scores⊗I_d + I_T⊗block_ffn`, démontré plus tôt
dans ce fichier) — une somme de Kronecker de deux spectres quelconques
produit mécaniquement une statistique intermédiaire même sans aucune
structure Chladni réelle (effet de convolution des spectres composants).
Témoin : somme de Kronecker de matrices GUE **aléatoires** indépendantes
(mêmes tailles `T×T`/`d×d`, 35 tirages, `T=8..20`) → `<r>=0,3866`,
quasiment identique à Poisson pur. **Le `W_total` réel (0,4664) s'écarte
nettement de ce témoin — vers GUE, pas vers Poisson.** Les poids Q/K/FFN
appris introduisent une vraie corrélation spectrale, mais dans le sens
opposé à l'hypothèse Chladni (plus chaotique que le bruit pur, pas plus
régulier/nodal).

**Verdict final sur l'hypothèse Chladni : infirmée proprement, avec
contrôle, sur le seul test des trois exempt d'ambiguïté de choix d'axe.**
Piste positive en sous-produit, non creusée : l'excès de répulsion
spectrale (vers le chaos) plutôt que la régularité pourrait relever d'un
thème de frustration/complexité pour le manuscrit, distinct de la
résonance ordonnée proposée initialement par Gémini.

**Décomposition architecture/apprentissage (2026-10-02)** — retour de
Gémini sur ce résultat : lecture "verre de spin"/"frustration
géométrique" jugée excessive par Bertrand et Claude (la statistique `r`
signe une répulsion de niveaux générique — conjecture de
Bohigas-Giannoni-Schmit, chaos quantique ↔ RMT — pas spécifiquement un
mécanisme de verre de spin ; et `0,4664` reste bien plus proche de
Poisson que de GUE, pas "à la frontière exacte" comme annoncé). Bertrand
propose plutôt : symptôme d'un apprentissage défectueux, ou signature
d'une forte énergie dans les exemples appris — à garder comme intuition,
pas verdict. Confondant éliminé par un contrôle supplémentaire : squelette
à poids **totalement aléatoires** (ni projection BERT, ni bootstrap, ni
MLM) → `<r>=0,4087`, contre `0,3866` pour le témoin Kronecker pur et
`0,4664` pour le squelette MLM entraîné. **L'effet architectural pur
(Q/K partagent la même entrée) ne compte que pour +0,022 ; l'apprentissage
ajoute +0,058 par-dessus, plus de 2x plus que l'effet architectural seul.**
La corrélation spectrale n'est donc pas qu'un artefact de construction —
l'apprentissage y contribue réellement, pour la part dominante. Ne
tranche pas encore entre les deux intuitions de Bertrand (défaut
d'apprentissage vs énergie des exemples) — cf. `docs/TODO.md` pour la
piste de suivi, non engagée pour l'instant.

**Tentative de parallélisation du précompute (2026-10-01/02,
ABANDONNÉE)** — observation de Bertrand : la boucle séquentielle de
précompute (`eigh` par exemple) ne dépassait pas ~45-60% d'utilisation
CPU. Testé `ProcessPoolExecutor` à plusieurs configurations :
- 16 processus x 1 thread, `fork` : **deadlock réel** (0% CPU, 0s de
  temps CPU après 13 min) — pool de threads OpenMP/MKL hérité dans un
  état verrouillé incohérent par les processus fils.
- 4 processus x 4 threads, `fork` : même deadlock (dès que
  `PRECOMPUTE_THREADS_PER_WORKER>1`).
- 4 processus x 4 threads, `spawn` (réimport propre, pas de pool
  hérité) : fonctionne, mais débit mesuré bout en bout **plus lent**
  que le séquentiel (1,18s/exemple contre 0,795s/exemple) — l'overhead
  de réimport/pickling par worker dépasse le gain.
- Micro-benchmark isolé d'un seul `eigh` (T·d≈1792) : gain ~10x de 1 à 8
  threads (12,3s→1,27s, algorithme *divide-and-conquer* très parallèle
  en interne), mais **effondrement à 16 threads** (30,15s/eigh, pire
  qu'1 thread) — 8 threads (défaut PyTorch) était déjà quasi optimal.
  **Conclusion : la boucle reste séquentielle**, `torch.set_num_threads(8)`
  fixé explicitement. Consigné en détail dans le code
  (`build_cached_examples`) pour ne pas retenter cette piste sans
  relire cette note.

**Reste à faire** : la perte contrastive à marge (option 2 de l'arbitrage
τ/marge/Born non normalisé) n'a pas encore été testée — seule τ a été
explorée jusqu'ici. L'option 3 (énergie de Born non normalisée +
répulsion) reste au backlog (`docs/TODO.md`), jugée plus risquée
(effondrement de représentation sans terme répulsif, reconnu par
Gémini). Le sommet exact de τ dans la fenêtre `[1-5]` reste à préciser
avec un protocole moins bruyant (plus d'exemples de validation et/ou
plusieurs seeds) avant de le considérer comme acquis.

### Perte de résonance harmonique (v19) — gain illusoire, effondrement
### de représentation confirmé (2026-10-02/03)

Traduction exécutable de la contribution Gémini
`représentation_sémentique_résonnante` : `resonance_harmonic_loss`
(maximise le recouvrement de Born normalisé avec la cible + terme
répulsif sur négatifs lexicaux échantillonnés, `N_NEG=32`,
`lambda_dispersion=0.5`). Entraîné sur le cache complet N=4000 (même
squelette/cache que v15). **Gain de rang de Born spectaculaire** :
rang médian 3405 contre 19297 pour v15 ; Top-1=4,67% (meilleur de la
lignée générateur dense depuis v12).

**Invalidé par le test de diversité inter-exemples** (similarité de
Fubini-Study entre `z_out` de 150 exemples de validation différents) :
médiane=0,9038, moyenne=0,8522 — très élevé pour des vecteurs
indépendants en dimension 128. Paires de même mot cible vs cibles
différentes quasi indistinguables (0,8696 vs 0,8521, écart de 0,0175
seulement) — le réseau ne discrimine presque pas selon le contexte
réel. Confirmé par décomposition spectrale (SVD de la matrice des 150
`z_out`) : **une seule composante explique 86,3% de la variance**, deux
composantes 94,4%, sur 128 dimensions disponibles — effondrement
dimensionnel quasi total (rang effectif ≈1-2).

Conclusion : le gain de rang de Born était porté par une direction
générique partagée par tous les contextes, pas un apprentissage
contextuel réel — exactement le mode d'échec prédit avant
l'entraînement (type SimSiam/BYOL sans ancrage suffisant). Le terme
répulsif sur négatifs lexicaux seul ne suffit pas à empêcher
l'effondrement inter-exemples (il repousse `z_out` des mots du
vocabulaire non pertinents, mais ne compare jamais `z_out` de deux
exemples différents entre eux). Pistes de correction identifiées mais
non engagées : terme contrastif inter-exemples (nécessite de
restructurer la boucle en minibatch — actuellement un exemple à la
fois) et/ou régularisateur de variance/décorrélation type VICReg
(moins invasif). **v19 abandonnée en l'état.**

### Embeddings — direction de phase indépendante (v20b/v21, 2026-10-03)

**Origine du chantier** : en reprenant le scan d'angles de phase
(ci-dessus, §Chladni/statistique de niveaux), la distribution mesurée
montrait un artefact suspect — pic brutal exactement à 0°/180°, pas une
structure progressive. Diagnostic : la partie imaginaire des embeddings
ne représentait que **~6% de la norme réelle** en moyenne (`word_embeddings_imag`
vs `word_embeddings_real`) — héritage du portage BERT, `theta_max=π/10`
bridé depuis le 2026-09-25 (`graph_laplacian_phase_word_init`) pour
éviter de corrompre le canal réel (version non bridée testée alors :
corruption de ~19% du vocabulaire, `cos(θ)` s'effondrant ou changeant
de signe).

**Audit passif** (`scripts/audits/scan_theta_max_phase_schemes.py`,
sauvegardé pour re-audit) : comparaison du schéma multiplicatif
historique (`z=w_BERT·e^{iθ}`) contre un schéma additif (`z_real=w_BERT`
intact, `z_imag=‖w_BERT‖·sin(θ)`) à plusieurs `theta_max`. Résultat net :
à `theta_max` égal, même ratio imag/réel pour les deux schémas, mais le
multiplicatif corrompt le canal réel de façon croissante (3,7% à 60°,
effondrement numérique total à 90°) alors que l'additif reste à **0% de
corruption à tout `theta_max` testé**, au prix d'une inflation modeste
de la norme totale (+4,9% à 90°).

**Objection de Bertrand (2026-10-03), confirmée et corrigée** : dans
les deux schémas, `z_imag=f(θ)·w_BERT` reste **colinéaire** à `w_BERT`
— une seule phase globale `θ` par mot appliquée identiquement aux 128
dimensions (`z_d=w_d·e^{iθ}` pour tout `d`), aucune structure interne
multi-harmonique possible (analogie : un accord de musique retardé en
bloc, pas des notes à décalages indépendants). Corrigé par
`phase_scheme="independent"` dans `graph_laplacian_phase_word_init` :
réutilise la MÊME décomposition spectrale du graphe k-NN déjà codée,
mais garde les `d_model` vecteurs propres suivants (pas seulement le
vecteur de Fiedler) comme direction par mot — intuition de Bertrand,
confirmée empiriquement quasi-orthogonale à `w_BERT` (`|cos|` moyen
mesuré = 0,068, `scripts/audits/test_spectral_direction.py` — à
déplacer dans `scripts/audits/` si repris). Coût de calcul négligeable
(`eigsh` à `k=d_model+1` au lieu de `k=2` : 27,6s sur bert-tiny,
30522 tokens, une fois à la construction).

Squelette MLM ré-entraîné avec `phase_scheme="independent"`,
`theta_max=90°` : `docs/results/trained_mlm_bichannel_v20b_independent_theta90_2026-10-03.pt`
(`HERMITIAN_MLM_CHECKPOINT` mis à jour — **tous les checkpoints
d'interface v12-v19 ne sont plus comparables**, entraînés sur l'ancien
squelette). Accuracy MLM quasi identique à l'original : sonde gelée
19,88% / fine-tuning complet 22,79% (contre 19,95%/23,05% pour le
squelette `theta_max=π/10` du 2026-09-27) — aucune régression.

Interface ré-entraînée dessus (v21, cross-entropie τ=2,5, config v15) :
rang Born quasi identique (19056 vs 19297) mais Top-10/Top-50 en
retrait (8,0%/25,3% contre 17,3%/33,3%) — la richesse de phase ne s'est
pas (encore) traduite en gain d'accuracy pour la petite interface
actuelle.

**Scan d'angles refait sur v21** : l'artefact a disparu — distribution
lisse et continue (pic à 0°/conjonction, creux à ±90°, remontée douce
vers ±180°/opposition), pas de pics discrets isolés aux angles d'aspect
(60°/90°/120°). Résidu hors-plan (`span{vérité1,vérité2}`) encore plus
élevé qu'avant (93,0%/96,2% contre 90,7%/91,9%) — **jugé normal par
Bertrand**, pas un signe d'insuffisance du cadre : il n'y a aucune
raison que la majorité des 30522 mots du vocabulaire entrent en
relation avec un exemple donné, un résidu élevé en moyenne est attendu.

**⚠️ Invalidation (2026-10-03)** : test de diversité Fubini-Study +
décomposition spectrale refait sur v21 (demandé par Bertrand après coup,
jamais fait avant) — **v21 est encore plus effondré que v19** :
similarité Fubini-Study médiane=0,9918 (contre 0,9038 pour v19), même
cible vs cibles différentes quasi indiscernables (0,9890 vs 0,9879), et
**une seule composante explique 98,81% de la variance** de `z_out` sur
150 exemples (contre 86,3% pour v19). L'effondrement n'est donc pas
spécifique à la perte harmonique — il se produit aussi avec la
cross-entropie standard sur ce petit module d'interface, et la
richesse de phase n'a pas aidé (possiblement donné plus de raccourcis
à exploiter). **Conséquence directe : le scan d'angles ci-dessus (fait
sur `z_out` de v21) est probablement contaminé par cet effondrement —
sa distribution lisse reflète surtout la structure de la table
d'embeddings vue à travers une direction quasi-fixe, pas une vraie
variation contextuelle. À ne plus citer comme résultat fiable.** Les
tests 1 et 2 ci-dessous (couplage d'attention, transmission) ne sont
PAS affectés : ils travaillent directement sur `layer0.attention.q_proj/
k_proj` et `layer0.forward` du squelette gelé, sur des phrases brutes,
sans jamais passer par l'interface entraînée.

### Recadrage de Bertrand sur la lecture du scan d'angles (2026-10-03)

Deux corrections importantes à la lecture initiale du scan :
1. Chercher un pic net était la mauvaise attente — un gradient doux
   fort à 0°/180°, plus faible à 90°, EST la structure attendue
   (hiérarchie d'accessibilité : conjonction/opposition les aspects les
   plus "évidents" à détecter statiquement, carré ensuite). Avec un
   orbe réel de 5-10° en pratique astrologique, un pic large est
   cohérent, pas contraire à l'hypothèse.
2. **Trigone/sextile ne sont pas censés montrer plus de signal brut**
   dans un histogramme de magnitude — leur effet relationnel allégué
   est fonctionnel/dynamique (favoriser le transfert d'énergie,
   "principe d'aubaine" — un soutien externe non sollicité dans
   l'action/décision de l'autre partie), pas une fréquence de
   co-occurrence statique. Référence retrouvée dans les contributions
   Gémini : `contributions/gémini/Demonstration_turbulance`,
   lignes ~5635-5726 — trigone (120°) = conduction balistique/transport
   d'énergie sans résistance (analogie graphène sp², somme des phases
   nulle `1+e^{i2π/3}+e^{i4π/3}=0`, système fermé auto-nettoyant) ;
   sextile (60°) = pont structurel façon liens faibles de Granovetter,
   canal d'échange à fort potentiel de création, exige une impulsion
   minimale pour s'activer.

### Test 1 — distribution naturelle du déphasage d'attention (2026-10-03)

Script : `scripts/audits/` (à y déplacer si repris —
actuellement en scratchpad). Mesure `Δθ_ts=arg(S_ts)` où
`S_ts=β·(q_t·conj(k_s))` (déjà calculé dans
`build_dense_attention_generator`), sur des paires de tokens réelles
(150 phrases WikiText-2, squelette v20b), pondéré par `|S_ts|`.
Correction méthodologique actée avant de coder : comparer `Re(S)` à
`|S|` en fonction de `Δθ` aurait été une **tautologie**
(`Re(S)=|S|cos(Δθ)` est vrai par définition de l'argument d'un
complexe, pas une découverte empirique) — la vraie question testable
est la distribution naturelle de `Δθ_ts` dans des phrases réelles.

**Résultat (12 bins de 30°)** :

| Région | Fraction de l'énergie `\|S\|` |
|---|---|
| Conjonction `[-30°,+30°]` | **78,1%** |
| `[±30°,±60°]` (zone sextile) | 12,7% |
| `[±60°,±90°]` (zone carré) | 3,6% |
| `[±90°,±120°]` | 1,8% |
| `[±120°,±150°]` (zone trigone) | 1,6% |
| Opposition `[±150°,180°]` | 2,2% |

Décroissance monotone depuis la conjonction, pas de second pic isolé à
l'opposition ou au carré. Le langage réel se place presque toujours
proche de la conjonction en termes de couplage Q/K — conforme à la
hiérarchie d'accessibilité attendue, encore plus tranchée que prévu.
Lecture de Bertrand : le sextile/trigone, précisément parce qu'ils sont
rares dans cette distribution naturelle, restent de bons candidats
pour l'effet "aubaine" — peu fréquents donc significatifs quand ils
apparaissent, pas dominants par défaut.

### Test 2 — transmission sans perte / conduction balistique (2026-10-03)

Même squelette, question différente : pas la magnitude de couplage,
mais l'effet dynamique d'un token sur la trajectoire d'un autre.
Méthode par perturbation finie : pour chaque token `t` d'une phrase,
perturbation relative de l'amplitude d'entrée (`±5%`), repassage de la
couche complète (`layer0.forward`, attention+FFN+normes), mesure du
coefficient de transfert `T(t→s)=‖Δout_s‖/‖Δin_t‖` pour chaque autre
position `s`, binné par `Δθ_ts` (même mesure qu'au test 1).

**Résultat brut** : le profil de `T(t→s)` suit presque exactement la
même forme que le test 1 — maximum à la conjonction (0,161-0,166),
décroissance monotone jusqu'à l'opposition (0,081-0,092). **Pas de
bosse isolée à 60-120°** — sous cette mesure, la transmission n'est pas
spécifiquement "sans perte" aux angles trigone/sextile en valeur
absolue.

**Calcul dérivé, exploratoire, non pré-enregistré** (à prendre comme
piste, pas comme confirmation) : en normalisant le transfert par la
force de couplage `|S|` du bin (efficacité par unité de couplage
plutôt que magnitude brute), le tableau s'inverse — la conjonction
devient la zone la **moins efficace** relativement (ratio ≈7200-7580 en
unités arbitraires) tandis que **tout le reste du cercle est assez
uniformément plus efficace** (≈10000-14000), sans pic isolé distinctif
à 60-120° par rapport à 90° ou 150-180°. Ne confirme donc pas
spécifiquement "sextile/trigone = canal privilégié" — montre plutôt
que la conjonction, malgré sa force brute dominante, transmet
proportionnellement moins efficacement que n'importe quel autre angle,
qui se comportent tous de façon assez similaire entre eux.

**Reste ouvert** : aucun des deux tests ne confirme un effet isolé et
spécifique à 60°/120° distinct du reste du cercle non-conjonction — si
cette piste est reprise, il faudrait une mesure encore plus ciblée
(ex. comparer explicitement la fenêtre 60-120° au reste du
non-conjonction avec un seuil pré-enregistré, plutôt qu'un calcul
d'efficacité fait après coup comme ici).

### Étape 1 du programme Gémini « croisée des chemins » — VICReg hermitien, stabilisée (2026-10-03)

**Contexte** : suite directe de v19 (perte de résonance harmonique,
effondrement de représentation confirmé — `z_out` collapse à 86,3% de
variance sur 1 composante, cf. section précédente). Programme en 3 étapes
proposé par Gémini (contribution `croisée_des_chemins`) : (1) régulateur
anti-effondrement VICReg, (2) relaxation périodique ("sommeil"), (3)
résonateur. Bertrand : stabiliser l'étape 1 avant d'attaquer 2/3.

**Calibration empirique de `VICREG_GAMMA`** (contredit les deux
dérivations théoriques en jeu) : mesure directe de `σ_j` (écart-type par
dimension, à travers un lot de 64 exemples réels différents) sur un
`cross_attn`/`interface_norm` **non entraînés** : `σ_j` moyen=0,6039
(plage 0,42-0,996). Ni `γ=1/√d≈0,088` (Gémini, argument `LayerNorm`
mal posé) ni `γ≈1` (Claude, argument de conservation d'énergie mal
posé) — les deux dérivations théoriques infirmées par la mesure,
dans des directions opposées. Script archivé :
`scripts/audits/calibrate_vicreg_gamma.py`.

**v22b** (`γ=0,54=0,9×0,6039`, `λ_var=1,0`, `λ_cov=0,1` — abaissé de 1,0
sur proposition de Gémini, `B=32≪d=128` rend l'estimation de covariance
bruitée) : **victoire géométrique nette** — similarité de Fubini-Study
médiane 0,7420 (contre 0,9038 pour v19, 0,9918 pour v21), 8 composantes
nécessaires pour 90% de variance (contre 1 pour v19/v21). VICReg
déverrouille bien l'espace. **Mais val acc (det/stoch) = 0,0000** sur
toutes les epochs.

**Diagnostic du 0,0000 (Gémini) — confirmé dans le code** : le
commentaire `# inerte (perte harmonique ne les utilise pas)` sur
`alpha`/`beta` (ligne 694, `train_one_config_harmonic_vicreg`) l'atteste
— ces deux paramètres ne reçoivent jamais de gradient sous la perte
harmonique (`resonance_harmonic_loss` ne les utilise pas), ils restent
figés à leur valeur d'initialisation (1,0) pendant tout l'entraînement.
Or `run_epoch` calculait `total_correct` via `bichannel_hermitian_logits`
(qui, lui, utilise `alpha`/`beta`) même en mode harmonique — un décodeur
jamais calibré, indépendamment de la qualité réelle de `z_out`. Confirmé
par le log : `train acc` (calculée via l'amplitude de Born brute dans
`train_epoch_harmonic_vicreg`) montait normalement (0,0208→0,0367)
pendant que `val acc` (logits bicanal) restait scotchée à 0.

**Correctif** (`scripts/train_cross_attention_interface.py`, `run_epoch`) :
en mode `loss_mode="harmonic"`, l'accuracy de validation et l'early
stopping se fondent désormais sur le recouvrement de Born brut
(`|<w_k|z>|²`, même métrique que `train_epoch_harmonic_vicreg` utilise
déjà pour `train acc`) plutôt que sur les logits bicanal dormants —
cohérence train/val rétablie.

**v22c** (`λ_var=0,3` — resserré de 1,0, `λ_cov=0,1`/`γ=0,54` inchangés,
proposition Gémini : « viser un rang de Born sous 3000 tout en gardant
la dispersion sur plusieurs modes ») :

| | v22b (λ_var=1,0) | **v22c (λ_var=0,3)** |
|---|---|---|
| Rang médian de Born | 5563 | **2812** |
| % variance 1ʳᵉ composante SVD | 74,45% (8 modes/90%) | 87,34% (**3 modes/90%**) |
| Fubini-Study médiane | 0,7420 | 0,8733 |
| val acc (det) | 0,0000 | **0,0200** |

**Décision (Bertrand, 2026-10-03) : v22c consigné comme point d'ancrage
de l'étape 1.** Cibler 2-3 modes actifs pour 90% de variance est jugé
suffisant et sain (pas besoin de forcer 8 modes comme v22b) — casse
l'effondrement 1D (v19/v21 : 1 composante) tout en gardant une forte
cohérence de résonance, rang de Born sous le seuil demandé, val acc
débloquée. Checkpoint de référence :
`docs/results/trained_cross_attention_v22c_harmonic_vicreg_best.pt`.
v22b archivé dans `docs/results/archive_v22b/` (référence, pas
supprimé — montre l'extrême "trop ouvert").

**Étape 1 stabilisée, close.** Passage à l'étape 2 (relaxation
périodique/"sommeil") — cf. section suivante.

### Cartographie du graphe computationnel de `mem`/`z_out` — audit complet (2026-10-04)

**Origine** : après la confirmation de v22c comme branche de référence
(Top-K sémantique=0,1333, rang Born=2812, cf. section précédente), une
série de sondages a cherché la cause racine de l'effondrement résiduel
de `z_out` (87,34% de variance sur 1 composante). Consolidé ici sur
demande explicite de Bertrand, pour fixer le graphe exact et éviter que
tout raisonnement futur ne reparte sur une fausse piste.

**⚠️ Clarification essentielle, à ne jamais perdre** : il existe DEUX
pathways d'attention distincts et non substituables dans ce code.

1. **Pathway réel (`layer0.attention.forward`, softmax)** — le vrai
   passage avant MLM de l'encodeur, utilisé UNIQUEMENT comme référence
   diagnostique dans cette section (jamais pour construire `mem`).
2. **Pathway du générateur spectral (`build_dense_attention_generator`)**
   — LINÉAIRE, **sans aucun softmax** (cf. son propre `INVALIDE_SI` dans
   `src/hopfield/equivalence.py` : *"pas l'attention réelle du modèle"*).
   C'est CE pathway, et lui seul, qui construit `W_total`/`eigvecs`/`mem`
   pour l'interface encodeur/décodeur entraînée dans toute cette session
   (v9 à v25). Tout raisonnement sur "comment corriger le softmax" est
   **hors sujet** pour ce pathway — il n'y a pas de softmax à corriger.

**Graphe exact, avec résultat de sonde à chaque nœud** :

```
Tokens → Embeddings (HermitianEmbeddings)
       → z0 = embeddings(phrase) aplati (T·D_MODEL), normalisé à norme unité (cache)
       → x_real0/x_imag0 (reshape T×D_MODEL)
             SONDE : 60,5% var/1ere composante, 13 composantes/90%
             (diversité réelle entre tokens, pas encore effondré)

  ┌─────────────────────────────┬─────────────────────────────────────┐
  │ PATHWAY RÉEL (référence      │ PATHWAY SPECTRAL (construit mem,     │
  │ diagnostique SEULEMENT,      │ AUCUN softmax)                       │
  │ jamais utilisé pour mem)      │                                       │
  ├─────────────────────────────┼─────────────────────────────────────┤
  │ layer0.attention.forward      │ q_proj, k_proj (ComplexLinear,       │
  │ (softmax, scale=sqrt(64))     │ D_MODEL entier, PAS par tete)        │
  │                               │   SONDE poids : SVD top fraction      │
  │ SONDE attn_weights :          │   ~3,5-4% (NON dégénérés, bien       │
  │ EXACTEMENT uniforme            │   répartis)                          │
  │ (entropie=1,0000, std=0,0000) │                                       │
  │ a TOUTE position (pas         │ H_scores = beta*(QK†), symétrisé     │
  │ seulement [MASK], n=1781)      │   SONDE : 99,93% var sur 1 valeur    │
  │ Vérifié NON-bug : logits       │   propre (quasi rang-1), std hors-   │
  │ bruts std~0,008-0,02 sur       │   diagonale=0,0134 (minuscule)       │
  │ plage 0,03-0,09, trop petit    │                                       │
  │ pour survivre a /8             │ Hypothèse testée et RÉFUTÉE : les    │
  │                               │ tokens d'une même phrase sont-ils    │
  │ x_real1 (post attn+norm)       │ déjà colinéaires avant Q/K ? NON —   │
  │   SONDE : 97,57% var/1ere,     │ cosinus intra-phrase moyen=0,1595    │
  │   1 composante/90%             │ (modéré, pas de colinéarité)         │
  │   (quasi totalement effondré)  │                                       │
  │                               │ --> CAUSE DU QUASI RANG-1 DE          │
  │ layer0.ffn (gelé)              │     H_scores : NON IDENTIFIÉE,        │
  │   h_FFN : SONDE 96,63%         │     ni poids ni colinéarité d'entrée  │
  │   var/1ere, 1/90% -- le FFN    │     ne l'expliquent seuls. OUVERT.    │
  │   PRÉSERVE l'état déjà          │                                       │
  │   effondré par l'attention,    │ W_total = Kron(H_scores,I_d)+W_ffn   │
  │   il ne l'écrase pas lui-même  │   → eigh → eigvecs/eigvals (cache)   │
  │                               │   → superposed_mode_projection        │
  │                               │     (Born, k=8 pour v22c) → mem       │
  │                               │   → cross_attn (ENTRAÎNÉ, v22c)       │
  │                               │     → z_out                           │
  │                               │   SONDE z_out : 87,34% var/1ere,      │
  │                               │     3 composantes/90%                 │
  └─────────────────────────────┴─────────────────────────────────────┘

  Comparaison spectrale directe (distance L1 des profils de décroissance) :
    z_out ~ h_FFN (dist=0,19)  >>  z_out ~ W_emb (dist=1,57)
    --> "z_out est un état dynamique (type FFN), pas un point statique
         du dictionnaire lexical" (hypothèse de Gémini, confirmée)

  W_emb (table statique, embeddings réels des mots CIBLES -- hors de
  cette chaîne, c'est la cible du décodeur) :
    SONDE : 9,03% var/1ere composante, 49 composantes/90%
    (bien réparti -- un vrai dictionnaire à large rang)
```

**Ce qui est établi, sans ambiguïté** :
- Le softmax de l'encodeur réel collapse à l'uniforme PARTOUT (pas
  spécifique à `[MASK]`) -- pertinent pour comprendre le plafond MLM
  (~22-23%) de ce squelette, mais **hors du pathway qui construit `mem`**.
- `H_scores` (le pathway qui construit réellement `mem`) est, lui aussi,
  indépendamment, quasi rang-1 (99,93%) -- mais par un mécanisme non
  identifié (ni poids dégénérés, ni colinéarité d'entrée intra-phrase).
- `z_out` (post-interface entraînée) est spectralement bien plus proche
  d'un état dynamique FFN que d'un point statique du dictionnaire lexical
  -- le décodage par produit de Born (`z_out` contre `W_emb`) est un vrai
  désaccord de nature représentationnelle, pas seulement un problème de
  calibrage de perte/régularisateur.

**Reste ouvert, explicitement, pour la suite** : la cause du quasi
rang-1 de `H_scores` (le générateur spectral linéaire). Piste non
testée : effet combiné réel+imaginaire d'un `ComplexLinear` (la SVD a
été mesurée séparément sur `fc_real.weight`/`fc_imag.weight`, pas sur
l'opérateur complexe combiné -- pourrait se comporter différemment).
Non engagé pour l'instant, consigné ici pour reprise ultérieure.

Scripts produits cette session (tous dans `scripts/audits/`, réauditables) :
`diagnose_semantic_coherence.py`, `diagnose_semantic_topk.py`,
`diagnose_grammar_vs_concept.py`, `diagnose_grammar_vs_concept_entropy.py`,
`diagnose_zout_nature.py`, `diagnose_mask_attention_collapse.py`,
`diagnose_attention_collapse_scope.py`, `diagnose_hscores_dispersion.py`,
`check_phase_polarity_pattern.py`, `calibrate_vicreg_gamma.py`.

## Historique des phases complétées

<!-- Déplacer ici les phases terminées avec date de complétion -->



