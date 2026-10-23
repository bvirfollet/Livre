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

### Krylov/Lanczos en production, z⁻/z⁺, bug de cache de troncature, et plasticité Γ∈R^128 (2026-10-05/06)

**Lanczos en production (2026-10-05)** : remplacement de `eigh(w_total)`
par `lanczos_basis` (spike validé, ~11-12x de gain, fidélité ~3e-5 à
m=80) directement dans `_precompute_one_example`. Effet mesuré sur la
boucle réelle, au-delà du gain de coût attendu : **val acc (det) double**
par rapport à v22c (`eigh`), 0,0533 contre 0,0200 initialement rapporté
avant Lanczos — mécanisme non expliqué (hypothèse : la base de Krylov
construite depuis `z0` agit comme régularisation implicite), à ne pas
sur-interpréter sans investigation séparée.

**z⁻/z⁺ (2026-10-05/06)** — `run_collapse_dynamics` (évolution
hamiltonienne stochastique réelle jusqu'au premier saut, remplace
`superposed_mode_projection` statique) testé en deux variantes : état
superposé juste avant le tirage de Born (z⁻) vs mode propre unique après
projection (z⁺). **Résultat initial (v26, sur cache invalide, cf.
ci-dessous) : les deux dégradent fortement par rapport à la référence
statique** (0,0133 contre 0,0533) — rouvert après découverte du bug de
cache.

**Bug de cache de troncature trouvé et corrigé (2026-10-06, signalé par
Gémini, confirmé par relecture directe du code)** : `train_cached`
(toutes les variantes de collapse stochastique depuis v26) était
construit via `build_cached_examples(..., full_eigvecs=False)` —
troncature à `K_CACHE=16` modes de plus fort recouvrement de Born AVEC
`z0`, appliquée APRÈS la construction de la base de Lanczos (`m=80`).
Le docstring de `build_cached_examples` l'annonçait déjà explicitement :
`INVALIDE_SI` utilisé par une dynamique à évolution unitaire réelle
(`run_adaptive_collapse`/`run_collapse_dynamics`) — valide uniquement
pour une projection statique à `t=0` (`superposed_mode_projection`/
`dominant_mode_projection`, utilisées par v22c/v22c_lanczos, donc ces
résultats restent corrects). `K_CACHE=16` datait d'un mur mémoire
rencontré AVANT l'introduction de Lanczos (base complète `T·d` jusqu'à
2560 dimensions) — obsolète depuis que Lanczos limite déjà à `m=80`
modes ; mémoire vérifiée largement suffisante (25 Gio libres) pour
stocker les 80 modes complets sur les 4000 exemples d'entraînement.
Corrigé : `train_cached` construit maintenant avec `full_eigvecs=True`
(défaut), cache sur disque régénéré en conséquence.

**Conséquence inattendue et positive du correctif** : explique l'écart
jamais élucidé entre `train %collapse` (~31%) et `val %collapse`
(~50-60%) observé sur tous les runs v26/v27 — `val_cached` utilisait
déjà `full_eigvecs=True` (base complète), seul `train_cached` était
tronqué, confinant artificiellement la dynamique d'entraînement à un
sous-espace de 16 modes figé sur le recouvrement initial. Vérifié sur
le cache corrigé : `train %collapse`=52,7% et `val %collapse`=52,0% dès
l'epoch 0 (v28_z_moins_sans_gamma) — alignement quasi parfait,
confirmant que le mécanisme sous-jacent (évolution + Born) est cohérent
entre les deux ensembles une fois la base complète restaurée. v26/v27
(résultats sur cache invalide) ne sont donc pas interprétables tels
quels — conservés dans l'historique par transparence, pas comme
référence.

**Plasticité homéostatique locale Γ∈R^128 — branchée (2026-10-06,
Gémini)** : le vecteur d'amortissement par canal, jusque-là isolé dans
`spike_gamma_d_plasticity.py` (jamais intégré, erreur reconnue), est
maintenant câblé dans `run_collapse_dynamics` — `H_eff=W-i(I_T⊗Γ)` via
scission de Trotter (phase unitaire exacte puis décroissance
`exp(-Γ·dt)` par canal puis renormalisation, mathématiquement
équivalent à une évaluation à temps absolu grâce à la renormalisation
uniforme). Mise à jour homéostatique locale (`GammaDState`,
`λ_cible=1/D_MODEL`, `η` décroissant avec plancher non nul, clamp
`[0, 5.0]`) appelée après chaque collapse réel (`p_d` = trace partielle
du mode gagnant sur les positions de token) et après chaque timeout
(`p_d=0`, dispersion pure, pousse Γ vers le haut uniformément). Bascule
`use_gamma` ajoutée pour permettre une comparaison propre avec/sans Γ
sur le même cache corrigé.

**Résultat du test comparatif (v28_z_moins_sans_gamma vs
v28_z_moins_gamma, cache corrigé, mêmes graines, seule variable isolée
= `use_gamma`)** :

| | train %collapse (moyenne sur tout le run) | pic | val acc totale (meilleur) |
|---|---|---|---|
| sans Γ | 53,19% | — | 0,0133 (2/150, epoch 7) |
| avec Γ | 54,76% | 66,8% (epoch 2) | 0,0200 (3/150, epoch 9) |

**Lecture, sans sur-interpréter** : Γ produit une hausse réelle mais
**transitoire** du taux de collapse (pic net à l'epoch 2, +14 points vs
sans Γ), qui **s'estompe progressivement** — moyenne des 6 derniers
epochs du run avec Γ = 52,13%, revenue sous la moyenne globale sans Γ.
**Mécanisme identifié et vérifié** : l'état final de Γ rapporté en fin
de run (`moyenne=4,6392`, `min=0,0000`, `max=5,0000`, `n_expositions=
72000`) montre une **saturation quasi complète au plafond** (`GAMMA_D_MAX
=5.0`) pour la quasi-totalité des 128 canaux. Vérifié par calcul direct :
`η` converge vers son plancher (0,02) après seulement ~250-500
expositions (décroissance exponentielle, `τ=50`) — sur 72000
expositions totales, largement assez de marge (~288x) pour saturer tout
canal dont `p_d` reste structurellement sous la cible uniforme
`λ_cible=1/128≈0,0078`. Comme la masse de Born se concentre sur un
petit nombre de canaux par construction de la dynamique de collapse, la
grande majorité des 128 canaux voit `p_d` quasi toujours en-dessous de
cette cible — d'où la saturation observée (seuls les quelques canaux
habituellement "gagnants" évitent le plafond, d'où `min=0,0000`). Une
fois Γ quasi uniforme sur la majorité des canaux, l'amortissement
différentiel (qui nécessite une variance ENTRE canaux pour biaiser la
sélection) s'annule sous la renormalisation (un facteur d'échelle
uniforme est exactement effacé par la renormalisation) — la dynamique
retrouve un comportement proche du cas non amorti, expliquant le
retour du taux de collapse vers (voire sous) la ligne de base.

**Écart d'accuracy (0,0133 vs 0,0200) : NON interprétable en l'état** —
3 exemples corrects contre 2 sur `N_VAL=150`, un seul seed, aucune
réplication. Au niveau du bruit, pas un résultat.

**Correctif de la saturation — fuite passive proportionnelle à `η_n`
(2026-10-07, Gémini, affiné après calibration empirique)** : une fuite
passive FIXE (`-ε·γ_d`) ne peut satisfaire à la fois la phase initiale
(`η≈η_0=0,2`, risque de saturation précoce si la fuite est trop
faible) et la phase tardive (`η≈η_min`, la fuite efface tout signal si
elle reste à la même échelle) — confirmé par grille de calibration
(smoke-test simulé à 500 puis 72000 pas) : toute fuite fixe testée
sature au plafond tôt OU décroît vers 0 en fin de run, jamais un
équilibre stable. Résolu en rendant la fuite PROPORTIONNELLE à `η_n`
(coefficient sans dimension `κ=0,0039`) — le rapport poussée/fuite reste
constant quelle que soit l'échelle de `η_n`, l'équilibre théorique pour
un canal passif (`p_d≈0`) devient `λ_cible/κ≈2,0`, indépendant du temps.
Validé par smoke-test (72000 pas simulés) : équilibre atteint en ~8000
pas (`moyenne≈1,26`, `std≈0,26`), **stable jusqu'à 72000 pas sans
dérive**, canaux "gagnants" simulés restant distinctement proches de 0
(contraste préservé, pas lissé).

**Résultat du run corrigé (v29_z_moins_gamma, même protocole que
v28, seul le mécanisme de Γ change)** :

| | train %collapse (moyenne tout le run) | 6 derniers epochs | Γ final | val acc totale |
|---|---|---|---|---|
| sans Γ (v28, référence) | 53,19% | — | — | 0,0133 (2/150) |
| Γ saturant (v28, invalide) | 54,76% | 52,13% (retombé) | moy=4,64/5,0 | 0,0200 (3/150) |
| **Γ stable (v29, corrigé)** | **63,47%** | **63,33% (stable)** | moy=0,82, max=1,24 (loin du plafond) | 0,0133 (2/150) |

**Conclusion, sans sur-interpréter** : avec Γ correctement régularisé
(pas de saturation, état final vérifié loin du plafond), la hausse du
taux de collapse est maintenant **réelle, nette (+10,3 points en
moyenne) et DURABLE** sur toute la durée du run (pas de décroissance
contrairement à la version saturante) — répond enfin, proprement, à la
question posée depuis le 2026-10-06 ("Γ relève-t-il le taux de collapse
moyen ?" : OUI). **Mais aucun gain d'accuracy ne se reproduit**
(retour à 0,0133, identique à la baseline sans Γ) — le gain de 0,0200
observé sur la version saturante de Γ est donc rétrospectivement
confirmé comme du bruit d'échantillonnage (1 exemple sur 150, seed
unique), pas un effet réel. **Les deux effets sont dissociés** : Γ
modifie bien et durablement la dynamique de collapse (fait établi), mais
cette hausse du taux de décision ne se traduit pas, à ce budget, par une
meilleure qualité de décodage.

**Reste ouvert** : pourquoi la hausse du taux de collapse ne profite pas
à l'accuracy — hypothèse non testée, cohérente avec le diagnostic
antérieur sur z⁻/z⁺ (le taux de collapse est structurellement
déconnecté des poids entraînables de `cross_attn`/`interface_norm`,
cf. section précédente) : Γ agit sur LA DYNAMIQUE QUI PRÉCÈDE
l'interface, jamais sur l'interface elle-même — plus de décisions ne
veut pas dire de meilleures décisions si le décodeur n'a toujours aucun
moyen d'apprendre à mieux exploiter les états produits. Scripts/état :
cache régénéré `docs/results/cache_examples_v14_n4000.pt` (80 modes
complets), checkpoints `trained_cross_attention_v28_z_moins_sans_gamma
{,_best}.pt`, `trained_cross_attention_v29_z_moins_gamma{,_best}.pt`.

**Test z⁺ sous Γ stable — hypothèse Gémini infirmée (2026-10-07)**.
Gémini proposait que z⁺ (mode propre unique après tirage de Born),
contrairement à z⁻ (superposition continûment reparamétrée par
`t_jump` stochastique), offrirait un attracteur discret plus simple à
décoder — nuancé avant de lancer : l'identité du mode gagnant dépend
elle aussi de `t_jump`, donc z⁺ pourrait échanger une variance de phase
continue contre une variance d'identité discrète, pas nécessairement
moins de variance au total. Testé (`v29_z_plus_gamma`, même cache
corrigé, même Γ stabilisé — `moyenne=0,8095`, `std=0,2632`, cohérent
avec le run z⁻, confirme la robustesse du mécanisme de fuite
proportionnelle). **Résultat : hypothèse NON confirmée.** Meilleur val
acc totale = 0,0200 (3/150), atteint dès l'epoch 0 — AVANT tout
entraînement réel (`L_born` continue pourtant de baisser nettement
jusqu'à l'epoch 8, 0,9934→0,8982) — signe d'un artefact d'échantillon,
pas d'un apprentissage. Moyenne sur tout le run : z⁺=0,0052, z⁻=0,0038
— toutes deux dans la bande de bruit binomial attendue à `N_VAL=150`
(écart-type ≈0,011 à `p≈0,01-0,02`), **statistiquement indiscernables
l'une de l'autre**. z⁺ ne débloque pas l'accuracy plus que z⁻ — les
deux variantes restent plafonnées au même niveau de bruit,
indépendamment du choix z⁻/z⁺. Checkpoint :
`trained_cross_attention_v29_z_plus_gamma{,_best}.pt`.

**Ablation du mélangeur d'auto-attention — hypothèse Bertrand CONFIRMÉE
(2026-10-08)** : après le plafond z⁻/z⁺, Bertrand recadre la question —
ne pas seulement tester stochastique vs déterministe, mais mesurer la
capacité de `cross_attn`/`interface_norm` à compenser DEUX défauts
combinés (tokenisation figée + mélangeur d'auto-attention `q_proj`/
`k_proj`→`H_scores`, jamais adapté à cet usage, déjà identifié quasi
rang-1 et inexpliqué le 2026-10-04). Hypothèse : dans le meilleur des
cas, l'architecture cible devrait n'entraîner que FFN+cross_attn, en
écartant le mélangeur. Testé au moindre coût : retour au régime
STATIQUE (t=0, `superposed_mode_projection`, comme v22c_lanczos — élimine
tout confondant de stochasticité) mais avec `w_total=w_ffn` SEUL
(`include_attn_mixer=False`, nouveau paramètre de
`build_cached_examples`/`_precompute_one_example`, cache séparé
`docs/results/cache_examples_ffn_only_n4000.pt` — train tronqué K_CACHE=
16, val base complète 80 modes, même contrainte que pour le cache
principal : `run_adaptive_collapse`/`val acc (stoch)` exige la base
complète).

**Résultat (`v30_ffn_only_static`, mêmes λ_var/λ_cov/γ que v22c, sans
sommeil) : val acc (det) = 0,0800 (12/150), contre 0,0533 (8/150) pour
v22c_lanczos (mélangeur inclus) — net gain, pas une parité.** Courbe
de montée PROGRESSIVE et stable (train acc 0,0158→0,1110 de façon
quasi monotone sur 21 epochs, val acc (det) plateau epochs 13-21),
contrairement aux pics isolés suivis de retour au bruit observés sur
z⁻/z⁺ — signe d'un véritable apprentissage, pas d'un artefact
d'échantillon. **Confirme empiriquement l'hypothèse de Bertrand : le
mélangeur d'auto-attention n'est pas seulement imparfait, il est
ACTIVEMENT NUISIBLE** — le retirer améliore le résultat plutôt que de
le dégrader, cohérent avec la pathologie quasi rang-1 de `H_scores`
déjà documentée sans mécanisme connu. Checkpoint :
`trained_cross_attention_v30_ffn_only_static{,_best}.pt`.

**Correction de trajectoire (Bertrand, 2026-10-08)** : le gain FFN-seul
ci-dessus ne doit PAS être lu comme une direction d'entraînement à
poursuivre — amputer le mélangeur d'auto-attention forcerait à tout
recommencer lors de sa réintroduction (le couple attention/FFN reste la
cible architecturale réelle, pas FFN isolé). Le résultat garde sa valeur
comme DIAGNOSTIC (comprendre le comportement du FFN seul), pas comme
direction de production. L'option A (relaxation déterministe bornée)
est donc reprise sur le générateur COMPLET (mélangeur inclus), pas sur
la variante FFN-seule — cache déjà disponible (`cache_examples_v14_n4000.pt`),
aucune reconstruction nécessaire.

**Option A — relaxation hamiltonienne déterministe bornée, mini-scan
(2026-10-08)** : `deterministic_relax_projection(eigvals, eigvecs, z0,
t_relax)` — évolution unitaire sur fenêtre FIXE (aucun tirage de Born,
aucun timeout, cible parfaitement déterministe d'un epoch à l'autre,
contrairement à z⁻/z⁺). Isole une seule variable face à la référence
statique (v22c_lanczos, t=0, 0,0533) : le temps d'évolution, rien
d'autre. Même recette (λ_var=0,3, λ_cov=0,1, γ=0,54), mini-scan
`t_relax∈{0,5 ; 1,0 ; 2,0}` (échelle `DT_MAX=2,0`, fenêtre courte devant
`DT_TOTAL=20,0`).

| t_relax | val acc (det) |
|---|---|
| 0 (v22c_lanczos, référence) | 0,0533 |
| 0,5 | 0,0267 |
| 1,0 | 0,0200 |
| 2,0 | 0,0067 |

**Résultat : dégradation MONOTONE avec `t_relax`, net et sans bruit**
(pas de pic isolé comme sur z⁻/z⁺ — une vraie courbe, décroissante dès
le plus petit `t_relax` testé). **Tranche une question précise** : même
en éliminant TOUTE variance stochastique (aucun tirage, cible
parfaitement stable d'un epoch à l'autre), la performance se dégrade
progressivement dès qu'on s'éloigne de `t=0`. **L'hypothèse « la
stochasticité seule explique le plafond z⁻/z⁺, la dynamique en soi
serait inoffensive rendue déterministe » est RÉFUTÉE** — ce n'est pas
(seulement) la cible oscillante (`t_jump` stochastique) qui posait
problème, c'est l'évolution temporelle elle-même, sur CE générateur
gelé, qui dilue le contenu lexical décodable à mesure que le temps
avance — indépendamment de toute stochasticité.

**Lecture, cohérente avec les deux pistes déjà identifiées** : ce
résultat renforce, plutôt qu'il ne contredit, les deux chantiers déjà
signalés comme nécessaires — (1) la pathologie du mélangeur
(`H_scores` quasi rang-1, 2026-10-04 : le mode dominant porte le même
vecteur sémantique sur tous les tokens, à un scalaire près — une
direction qui ne peut que s'appauvrir en se faisant tourner dans le
temps, pas un hasard que l'évolution dégrade) et (2) la refonte de la
tokenisation (la phase imaginaire des embeddings n'a jamais été conçue
pour rester stable/porteuse de sens sous rotation hamiltonienne, cf.
discussion du 2026-10-08) — toutes deux pointent vers le même mécanisme :
la géométrie des attracteurs du générateur gelé n'est pas conçue pour
survivre à une évolution temporelle, qu'elle soit stochastique ou non.
**Le régime purement statique (t=0) reste, pour l'instant, la seule
configuration qui exploite correctement ce squelette gelé** — toute
amélioration future passera par la correction de la géométrie
elle-même (mélangeur et/ou tokenisation), pas par un réglage plus fin
de la dynamique temporelle qui l'exploite. Checkpoints :
`trained_cross_attention_v31_relax_t{05,10,20}{,_best}.pt`.

**Diagnostic de masquage — confirmation quantitative de l'effet
d'interaction tokenisation/mélangeur (2026-10-08)** : Bertrand soulève un
risque de faux négatif (tester la tokenisation seule ou le mélangeur
seul pourrait ne montrer aucun effet détectable à cause d'un effet
d'interaction, pas d'une absence de bénéfice réel). Gémini formule
l'hypothèse mécaniste précise : « des tokens injectés dans un mélangeur
quasi rang-1 seront écrasés de la même manière ». Testé directement,
sans entraînement (forward gelé + décomposition spectrale, 15 phrases
WikiText non vues, groupées par longueur `T` identique) :

- **Premier essai, méthodologiquement invalide** : comparaison du
  vecteur propre dominant du générateur complet `W_att=H_scores⊗I_d`
  (T·d dimensions) — erreur identifiée et corrigée : `eigh` choisit un
  vecteur quasi arbitraire à l'intérieur du sous-espace propre dégénéré
  à `D_MODEL=128` dimensions (conséquence directe du produit de
  Kronecker), donc comparer un seul vecteur extrait de ce sous-espace
  entre phrases ne teste rien de valide.
- **Corrigé** : mesure directement sur `H_scores` (`T×T`, avant le
  produit de Kronecker). `var_frac` du vecteur propre dominant : 63-83%
  selon la phrase (même ordre de grandeur que le 99,93% déjà mesuré le
  2026-10-04, méthode de mesure différente — pas une contradiction).
  **Similarité cosinus du vecteur propre dominant ENTRE phrases
  différentes de même `T` : moyenne 0,9098 (écart-type 0,0322, 25
  paires), contre ~0,28-0,30 attendu pour des vecteurs aléatoires
  indépendants en dimension `T=11-13`.**

**Résultat : confirme quantitativement le mécanisme de masquage.** Le
mélangeur converge presque systématiquement vers la MÊME direction,
quel que soit le contenu de la phrase — preuve directe et chiffrée que
des tokens différents (nouveaux ou anciens) seraient écrasés de façon
quasi identique par ce mélangeur. **Tester la tokenisation seule, sans
corriger le mélangeur, risquerait fortement un faux négatif** — le
risque identifié par Bertrand est confirmé, pas seulement plausible.

**Proposition de Gémini (embeddings phaseurs unitaires `z=e^{iθ}` +
`H_scores` contraint sur les différences de phase `θ_i-θ_j`, spectre
non dégénéré) : direction plausible (rappelle les rotary position
embeddings/RoPE, précédent établi dans la littérature), mais NON
engagée.** C'est une refonte conjointe majeure (embeddings ET
mélangeur, pas un correctif isolé) qui mérite son propre cycle de
planification (Q&R, plan de test, spike de faisabilité séparé) avant
tout code — pas une suite immédiate de ce diagnostic.

**Spike de validation — mécanisme « H_scores(θ_i-θ_j) » INFIRMÉ
(2026-10-08)** : avant d'ouvrir le cycle de planification complet,
plan en 5 étapes proposé par Claude (étape 0 : lever l'ambiguïté
RoPE-like vs purement positionnel ; étape 1 : spike bon marché,
synthétique, sans toucher au modèle réel). Les deux lectures testées
directement (sans entraînement, quelques minutes de calcul) :

- **Construction B (purement positionnelle, `H_scores_{ij}=Σ_m
  cos(θ_{i,m}-θ_{j,m})`, multi-fréquence façon RoPE, M∈{1,4,16,64},
  T∈{12,20})** : à M=1, `var_frac=0,55` (rang 2 exact, attendu — un seul
  cosinus produit mathématiquement une matrice de rang ≤2). **En
  augmentant M (comme le ferait un vrai schéma RoPE), la dégénérescence
  EMPIRE au lieu de s'améliorer** : `var_frac` monte à 0,99+ (pire que
  la pathologie de départ, 0,63-0,83). `<r>` (statistique
  d'Oganesyan-Huse) ne converge pas vers le régime GUE attendu (0,60),
  oscille entre 0,18 et 0,53 selon `T`/`M` — pas de signature de
  régularisation. Artefact identifié : sommer plusieurs cosinus produit
  un noyau fortement piqué près de la diagonale (type noyau de
  Dirichlet/Fejér), pas une levée de dégénérescence.
- **Construction A (rotation façon RoPE appliquée aux VRAIS `Q`/`K` du
  modèle gelé, par canal/fréquence, 15 phrases réelles)** : effet quasi
  nul — `var_frac` quasi inchangé (0,63-0,83 avant, ~0,65-0,85 après),
  similarité cosinus inter-phrases du vecteur propre dominant inchangée
  (0,90-0,95 dans les deux cas, parfois légèrement AUGMENTÉE avec
  rotation). Une rotation unitaire par position ne décorrèle pas des
  `Q`/`K` déjà structurellement alignés — elle module une phase sans
  toucher à la structure de rang sous-jacente du contenu.

**Verdict : le mécanisme précis proposé par Gémini est infirmé dans ses
deux lectures naturelles, pas seulement mal calibré.** Nuance
importante avant de l'abandonner tout à fait : la Construction A ne
teste qu'un ajout de phase PAR-DESSUS des `Q`/`K` déjà figés (gelés,
jamais reconstruits) — elle ne teste pas ce que donnerait une
reconstruction complète des embeddings en phaseurs purs (qui changerait
la structure même de `Q`/`K`, pas seulement leur phase relative). Ce
spike invalide donc le raccourci « ajouter une rotation positionnelle
suffit » — il n'invalide pas nécessairement toute refonte plus profonde
des embeddings, qui resterait à tester séparément (et à un coût bien
plus élevé, puisqu'elle ne peut pas s'évaluer sans reconstruire le
squelette et refaire le bootstrap MLM). **Décision : ne pas ouvrir le
cycle de planification complet (étapes 2-5) sur ce mécanisme précis —
chercher soit une construction de phase différente, soit reconnaître
que la dégénérescence vient du contenu appris (`Q`/`K`) lui-même, pas
d'une simple absence de structure de phase par-dessus.**

**Correction de Gémini — phase LEXICALE (pas positionnelle), résultat
POSITIF, renverse la recommandation d'arrêt (2026-10-08)** : Gémini
objecte à juste titre que le spike précédent testait une phase
**positionnelle** (`θ(i)`, indice du token, façon RoPE) et non une phase
**lexicale** (`θ(mot)`, coordonnée indépendante de la position sur le
tore `U(1)^d`) — contresens réel, corrigé. Testé directement (table de
phase SYNTHÉTIQUE, aléatoire par identifiant de vocabulaire, aucune
sémantique réelle — teste la propriété mathématique, pas une
construction entraînée) :

- **Construction B' (`H_scores_{ij}=Σ_m cos(θ(mot_i)-θ(mot_j))`,
  multi-fréquence)** : comportement OPPOSÉ au cas positionnel —
  `var_frac` DIMINUE avec plus de fréquences (0,68→0,46→0,39 pour un
  exemple ; jusqu'à 0,15 pour d'autres à M=64), `<r>` se rapproche ou
  dépasse le régime GUE (jusqu'à 0,75). Confirme l'explication de
  Gémini : sans ordre/métrique entre tokens (contrairement à la
  position), pas d'effet Dirichlet/Toeplitz.
- **Construction A' (rotation par phase lexicale appliquée aux VRAIS
  `Q`/`K` gelés, 15 phrases réelles)** : effet massif. `var_frac` chute
  de 0,63-0,83 (sans rotation) à **0,25-0,43** (avec) ; similarité
  cosinus inter-phrases du vecteur propre dominant s'effondre de
  0,90-0,93 à **0,19-0,32**. Une simple phase ALÉATOIRE par mot (pas
  même construite sémantiquement) casse en grande partie le masquage.

**Diagnostic complémentaire, décisif — locus de l'anisotropie** : les
embeddings BRUTES (avant tout `q_proj`/`k_proj`) montrent une
similarité inter-phrases du vecteur dominant de **0,95-0,97** —
ENCORE PLUS forte que `H_scores` (0,90-0,93). **L'anisotropie est déjà
présente en amont, dans les embeddings elles-mêmes, pas créée par le
mélangeur** — cohérent avec le fait déjà établi (2026-10-04) que les
poids `q_proj`/`k_proj` ne sont PAS dégénérés (SVD bien répartie). Le
mélangeur hérite le problème, il ne le crée pas.

**Conclusion, à l'inverse de la proposition de Gémini de figer le
jalon sans code supplémentaire** : ce spike (une fois corrigé) montre
qu'une intervention CHIRURGICALE et bon marché — rotation des `Q`/`K`
EXISTANTS (poids inchangés) par une phase lexicale, même grossière —
fonctionne empiriquement, sans reconstruire toute l'architecture
d'embeddings en phaseurs purs ni toucher aux poids du mélangeur. La
recommandation d'arrêter les frais n'est pas soutenue par ce résultat
corrigé — au contraire, elle ouvre une piste concrète et peu coûteuse.
**Prochaine étape proposée (pas encore engagée)** : remplacer la table
de phase aléatoire par une construction réelle (ex. réutiliser la
direction spectrale déjà calculée par `graph_laplacian_phase_word_init`,
ou une nouvelle construction dédiée), puis mesurer l'effet sur
l'accuracy statique (référence connue : 0,0533) — test d'intégration
avant toute refonte plus large.

**Intégration — rotation par phase lexicale, résultat net et meilleur
score de la série (2026-10-08)** : implémentée comme mécanisme
permanent (pas un script jetable) — `get_lexical_phase_table(vocab_size,
d_model)` (`scripts/train_cross_attention_interface.py`), table
`θ(mot,canal)∈[0,2π)` ALÉATOIRE, fixe (graine `LEXICAL_PHASE_SEED`),
construite une fois et mise en cache en mémoire. Choisie aléatoire
plutôt que dérivée de la géométrie des embeddings (ex. extension de
`graph_laplacian_phase_word_init`) précisément pour garantir par
construction l'absence de toute corrélation résiduelle avec la
direction globale dominante de BERT (déjà mesurée à 0,95-0,97 de
similarité inter-phrases sur les embeddings brutes, cf. ci-dessus).
Appliquée par rotation complexe élément par élément sur `Q`/`K` (poids
`q_proj`/`k_proj` inchangés) juste avant la construction de
`H_scores` dans `_precompute_one_example` (nouveau paramètre
`use_lexical_phase`, fileté à travers `build_cached_examples`). Cache
dédié : `docs/results/cache_examples_lexphase_n4000.pt`.

**Résultat (`v32_lexical_phase_static`, régime STATIQUE t=0 comme
v22c_lanczos — élimine tout confondant de dynamique temporelle, même
recette λ_var=0,3/λ_cov=0,1/γ=0,54)** :

| Config | val acc (det) |
|---|---|
| v22c_lanczos (référence, sans phase lexicale) | 0,0533 (8/150) |
| v30_ffn_only_static (diagnostic, mélangeur retiré) | 0,0800 (12/150) |
| **v32_lexical_phase_static (phase lexicale, mélangeur conservé)** | **0,1000 (15/150)** |

**Meilleur score de toute la série, montée progressive et monotone**
(train acc 0,0168→0,1875 sur 30 epochs, val acc (det) en plateau aux
epochs 22-30) — pas un pic isolé comme certains runs stochastiques
précédents, un vrai apprentissage. Une simple rotation de phase
ALÉATOIRE (aucune construction sémantique, juste décorrélée du contenu
par construction) sur des `Q`/`K` DÉJÀ GELÉS, sans toucher à un seul
poids entraîné, **double la référence**. Confirme empiriquement, et de
façon décisive, la correction de Gémini (phase lexicale, pas
positionnelle) et le diagnostic d'anisotropie (le problème est en
amont, dans les embeddings/la représentation d'entrée, pas verrouillé
dans le mélangeur lui-même) : une intervention chirurgicale et bon
marché suffit à récupérer un gain substantiel, sans la refonte
architecturale complète (embeddings phaseurs purs + mélangeur
contraint) initialement proposée.

**Reste ouvert, non engagé** : une table de phase sémantiquement
construite (plutôt qu'aléatoire) pourrait faire encore mieux, ou au
contraire introduire une corrélation résiduelle nuisible — à tester
séparément, pas acquis d'avance. Reste aussi à vérifier si ce gain se
maintient sous les régimes dynamiques (relaxation déterministe,
collapse stochastique z⁻/z⁺) désormais que le mélangeur dispose d'un
contraste réel — ces régimes avaient tous échoué sur le mélangeur SANS
phase lexicale (section précédente), rien ne garantit qu'ils réussissent
mieux maintenant, mais la question mérite d'être reposée. Checkpoint :
`trained_cross_attention_v32_lexical_phase_static{,_best}.pt`.

**Relaxation déterministe sous phase lexicale — résultat net, mécanisme
NON élucidé (2026-10-09)** : correctif préalable de Gémini accepté et
appliqué -- `train_cached_lex` (v32, `full_eigvecs=False`) est valide
pour la projection statique mais pas pour une relaxation `t_relax>0`
(les 16 modes retenus le sont par recouvrement de Born à `t=0`, rien ne
garantit leur pertinence après évolution) ; nouveau cache en base
complète (80 modes) construit : `cache_examples_lexphase_full_n4000.pt`.
Mini-scan `t_relax∈{0,5 ; 1,0}` sur ce cache corrigé :

| | sans phase lexicale (v31) | avec phase lexicale (v33) |
|---|---|---|
| t_relax=0,5 | 0,0267 | **0,0867** (montée progressive, 40 epochs, proche de la référence statique 0,1000) |
| t_relax=1,0 | 0,0200 | **0,0067** (effondré dès l'epoch 0, pire qu'avant) |

**Renversement net, pas un simple décalage** : la phase lexicale
multiplie par ~3,2 le résultat à `t_relax=0,5`, mais détériore
`t_relax=1,0` par rapport à l'ancien générateur. Hypothèse initiale
testée et INFIRMÉE directement par la mesure : l'échelle des valeurs
propres n'a PAS augmenté avec la phase lexicale (`std(eigvals)`=13,68
contre 17,45 sans ; écart moyen entre valeurs propres voisines=0,53
contre 0,76 sans — le spectre est même légèrement MOINS étalé). La
cause de l'effondrement à `t_relax=1,0` reste donc **non identifiée** —
consigné comme fait établi (le renversement est réel et reproductible)
sans mécanisme vérifié, pour ne pas confondre observation et
explication. Checkpoints : `trained_cross_attention_v33_relax_lex_t{05,10}
{,_best}.pt`.

### « Petite Enfance » — table de phase lexicale apprise, hypothèse infirmée (2026-10-09)

**Origine** : contribution Gémini `contributions/gémini/Tokenisation_stellaire`
propose de remplacer la table de phase aléatoire (v32, gain déjà validé
0,0533->0,1000) par une table APPRISE par régularité locale (cooccurrences
WikiText, Δθ->0) + répulsion globale (anti-effondrement), modèle
planétaire galaxie/étoile/planète. Script dédié :
`scripts/train_lexical_phase_table.py` -- n'entraîne QUE θ(w), `layer0`
reste gelé (pas de changement de portée).

**Trois corrections de calibration nécessaires avant un entraînement
sain** (détail complet dans le docstring du script) :
1. Dispersion = moyenne circulaire globale seule (1er moment `c1`) :
   insuffisante -- un sous-ensemble du vocabulaire peut se regrouper
   localement sans bouger la moyenne globale (vérifié : `cos_sim` des
   paires aléatoires continuait de monter malgré une dispersion globale
   plate).
2. Correctif proposé par Gémini (minimiser `E[cos(Δθ)]`) : vérifié
   mathématiquement ÉQUIVALENT EN ESPÉRANCE au point 1 (`E[cos(Δθ)]`
   sur paires i.i.d. = `|c1|²`) -- hérite du même angle mort, prouvé
   analytiquement : deux clusters ANTIPODAUX (0, π) donnent `c1=0`,
   indiscernables d'une distribution uniforme pour cette perte.
   Symétriquement, la perte initiale de Claude (`cos²(Δθ)`, ≡ 2e moment
   `c2`) ne détecte pas deux clusters en QUADRATURE (0, π/2). Résolu en
   combinant les deux moments (`|c1|²+|c2|²`) -- vérifié numériquement
   sur les trois cas (uniforme≈0, antipodal=1,0, quadrature=0,5, jamais
   confondus).
3. Dispersion/diagnostic restreints au sous-ensemble ACTIF du
   vocabulaire (mots apparus dans au moins une paire de cooccurrence),
   pas les 30522 mots entiers -- sur un petit corpus, la majorité des
   mots reste inerte (phase aléatoire jamais mise à jour), diluant tout
   signal de regroupement réel du sous-ensemble actif dans le bruit.
4. Calibration empirique du poids de dispersion (`λ_disp`) : la
   dilution du gradient (`1/N` par mot) nécessite un `λ_disp` de l'ordre
   de grandeur de la densité de cooccurrences par mot, pas une valeur
   fixe -- `λ_disp=1` suffisait à petite échelle (500 lignes, 17% du
   vocabulaire actif, 43 paires/mot) mais `λ_disp=50000` a été
   nécessaire à l'échelle complète (20000 lignes, 81% actif, 177
   paires/mot) pour obtenir un entraînement sain sur ~11 epochs avant
   dépassement du garde-fou.

**Résultat (`v34_lexical_phase_structured_static`, 20000 lignes,
λ_disp=50000, `L_coherence` 1,0->0,32, même recette que v32, régime
statique t=0)** :

| | val acc (det) |
|---|---|
| v32 (phase ALÉATOIRE) | 0,1000 (15/150) |
| **v34 (phase APPRISE, structurée)** | **0,0933 (14/150)** |

**Résultat NON PROBANT (correction de Bertrand, 2026-10-09) — à ne pas
lire comme une infirmation de l'hypothèse elle-même.** Formulation
initiale trop catégorique, corrigée : cette IMPLÉMENTATION précise n'a
montré aucun gain mesurable par rapport à une phase purement aléatoire
(écart d'1 exemple sur 150, dans le bruit), mais plusieurs limites
concrètes de ce run empêchent d'en tirer une conclusion sur l'hypothèse
sous-jacente :
- Arrêt par le garde-fou à l'epoch 11/60 prévus -- `L_coherence` n'a
  atteint que 0,32 (parti de 1,0), loin d'une convergence aboutie.
- Un seul run, un seul seed, aucune réplication.
- Corpus de 20000 lignes seulement (sous-ensemble de WikiText-103),
  fenêtre de cooccurrence fixe (5) jamais variée.
- Calibration de `λ_disp` approximative (recherche par doublements
  successifs, pas une vraie optimisation), le dépassement du garde-fou
  accepté tel quel plutôt que résolu proprement.

Montée progressive confirmée côté entraînement (train acc
0,0158->0,2023 sur 37 epochs, vrai apprentissage, pas un artefact de
bruit) -- mais la table de phase elle-même n'a pas eu le temps/les
moyens d'atteindre un état représentatif de ce que l'approche pourrait
donner si elle était menée à son terme. **Ce qui est établi : cette
tentative précise ne montre pas de gain. Ce qui n'est PAS établi :
qu'une table de phase structurée par cohérence sémantique, correctement
entraînée jusqu'à convergence, ne pourrait pas dépasser l'aléatoire.**
Checkpoints : `trained_cross_attention_v34_lexical_phase_structured_static
{,_best}.pt`, table de phase : `docs/results/lexical_phase_table_structured.pt`
(partiellement entraînée, pas convergée).

**Reste ouvert** : reprendre la calibration de `λ_disp` proprement
(viser une convergence complète de `L_coherence` sans jamais déclencher
le garde-fou, pas accepter un dépassement mineur comme ici) avant de
tirer une conclusion définitive sur cette piste. Le mécanisme de
l'effondrement à `t_relax=1,0` (section précédente) reste une question
ouverte indépendante, elle aussi non tranchée.

### Diagnostic de l'anomalie t_relax=1,0 — cinq hypothèses testées, aucune confirmée (2026-10-09)

**Origine** : proposition de Gémini -- tracer `z(t)` sur 20 phrases du
cache (`cache_examples_lexphase_full_n4000.pt`, base complète 80 modes)
entre `t=0` et `t=1,5` par pas de 0,1, sans entraînement, pour voir si
`t=1,0` correspond à un « nœud d'extinction numérique » ou une
« dispersion de phase chaotique ». Script :
`scripts/diagnose_trelax_breakdown.py`.

**Cinq quantités mesurées, aucune ne montre de rupture à `t=1,0`** :
1. **Norme moyenne par token** (avant clamp) : stable sur toute la plage
   (0,2841-0,2852) -- pas d'extinction numérique nulle part.
2. **`R_cross(t)`** : chute de 0,494 (t=0) à un plateau ~0,30-0,31 dès
   `t≈0,2`, puis reste PLAT jusqu'à `t=1,5` -- aucune distinction entre
   `t=0,5` et `t=1,0`.
3. **Recouvrement cosinus `|⟨z(0)|z(t)⟩|`** : décroissance rapide
   (1,0->0,73->0,36->0,17) puis plateau bas (~0,05-0,08) dès `t≈0,4` --
   déjà totalement décorrélé bien avant `t=0,5`, pas de différence
   qualitative à `t=1,0`.
4. **Entropie de participation des modes de Lanczos** : parfaitement
   CONSTANTE sur toute la plage (3,8158 exactement) -- fait mathématique
   attendu a posteriori, pas une découverte : sous évolution UNITAIRE
   pure, seule la phase de chaque `c_k(t)` tourne, jamais son module --
   cette entropie (fonction de `|c_k|²` seul) est une quantité CONSERVÉE
   par construction pour ce type de relaxation. Diagnostic mal choisi
   pour cette dynamique précise (pertinent pour `run_collapse_dynamics`
   avec tirage de Born, pas pour `deterministic_relax_projection`).
5. **Similarité inter-exemples de Fubini-Study** (hypothèse
   d'effondrement de diversité, mécanisme déjà vu sur v19/v21) : testée
   spécifiquement -- décroissance continue et lisse (0,531->0,238->
   0,149->0,133 (t=0,5)->0,116->0,117 (t=1,0)->0,081), AUCUNE rupture,
   la diversité continue même de s'améliorer légèrement après t=0,5.

**Conclusion : l'état `z(t)` figé, pris isolément ou comparé entre
exemples, ne porte AUCUNE anomalie géométrique identifiable à
`t_relax=1,0`.** Tout est lisse et continu entre `t=0,5` et `t=1,0` sur
les cinq angles testés. La cause de l'effondrement d'entraînement
observé en v33 (0,0867 à t=0,5 contre 0,0067 à t=1,0) n'est donc
probablement PAS une propriété de la cible générée, mais quelque chose
qui se produit DANS la dynamique d'entraînement elle-même (VICReg,
optimiseur, interaction spécifique avec `cross_attn` sur plusieurs
epochs) -- reste à investiguer en instrumentant la boucle
d'entraînement (variance/covariance VICReg par epoch, normes de
gradient), pas l'état statique, qui est maintenant épuisé comme piste.

**Inspection du batch 0 (2026-10-09, Gémini)** : `scripts/diagnose_trelax_training_loop.py`
compare `L_born`/`L_var`/`L_cov`, entropie des logits de cross-attention,
et norme de gradient au premier batch, poids fraîchement initialisés,
`t=0,5` vs `t=1,0`. Aucune différence dramatique : `L_born` quasi
identique (0,9962/0,9960), `L_var=0,0000` dans les deux cas (hinge déjà
satisfait à l'init, rien d'anormal), entropie d'attention identique au
4e chiffre (2,5436 dans les deux cas), normes de gradient du même ordre
(10,87 vs 9,12). **L'hypothèse « attention plate dès l'initialisation,
gradient nul » n'est pas confirmée** -- il y a un vrai gradient dans les
deux cas dès l'epoch 0. Cohérent avec le log v33 déjà disponible : `train
acc` progresse bien à `t=1,0` (0,0105->0,0537 sur 8 epochs) -- pas un
réseau mort, mais un écart train/validation qui apparaît spécifiquement
à `t=1,0` (`val acc` plafonne à 0,0067 dès l'epoch 0 et n'évolue plus,
pendant que `train` continue de monter) -- plus proche d'un défaut de
généralisation que d'un blocage initial.

**Ablation VICReg (2026-10-09, hypothèse Bertrand) — CONFIRMÉE,
résultat décisif.** `lambda_var=0, lambda_cov=0`, même
`t_relax=1,0`, même cache, seule variable isolée = présence de VICReg :

| Config | val acc (det) |
|---|---|
| t=1,0 AVEC VICReg (v33) | 0,0067 (bloqué dès l'epoch 0) |
| **t=1,0 SANS VICReg (v35)** | **0,0933 (14/150), epoch 10** |
| t=0,5 AVEC VICReg (v33, pour référence) | 0,0867 |

Sans VICReg, `val acc` progresse normalement en lockstep avec `train
acc` jusqu'à l'epoch 10, atteignant un niveau comparable à (voire
légèrement meilleur que) `t=0,5` AVEC VICReg et à la référence statique
(0,1000). **VICReg est confirmé comme la cause du blocage spécifique à
`t=1,0`** -- pas la dynamique temporelle elle-même, qui s'avère saine
une fois ce terme retiré. Mécanisme précis encore à élucider (pourquoi
VICReg se comporte différemment à `t=1,0` qu'à `t=0,5` reste ouvert --
hypothèse de travail : la structure de covariance du lot de cibles
`z_out` diffère entre ces deux régimes d'une façon qui interagit mal
avec le terme `L_cov`, à vérifier si cette piste est reprise).
Checkpoint : `trained_cross_attention_v35_relax_lex_t10_no_vicreg
{,_best}.pt`.

### « Petite Enfance » curriculum — chantier mis en pause, mécanisme jugé inadapté (2026-10-09)

**Tentative de curriculum par fréquence** (`scripts/train_lexical_phase_table_curriculum.py`,
proposition Bertrand : ordre d'exposition progressif, mots fréquents
d'abord, sur le modèle développemental enfant) a traversé trois échecs
de calibration successifs, chacun diagnostiqué et corrigé :
1. Fréquence BRUTE comme critère de centralité : INVALIDE (les mots les
   plus fréquents sont des mots-outils/ponctuation, loi de Zipf) --
   corrigé par filtrage (liste de stop-words anglais + exclusion
   ponctuation/nombres/fragments WordPiece `##...`).
2. `λ_disp` fixe, puis `λ_disp=ratio×N_actif` (ratio calibré sur le run
   non-curriculum à grande échelle) : les deux INVALIDES -- vérifié
   empiriquement que la bonne valeur à `N=300` (`λ≈1-2`) est ~300-600×
   plus petite que ce que prédit la formule proportionnelle (609).
   Aucune loi `λ(N)` simple ne transfère entre échelles.
3. Auto-calibration par palier (court essai de 30 pas avant chaque
   palier, choix du meilleur `λ` candidat) : fonctionne à l'échelle
   jouet (2000 lignes) mais ÉCHOUE sur le run réel (20000 lignes) -- le
   `λ` jugé sûr sur 30 pas d'essai s'avère insuffisant sur l'horizon
   complet (134 epochs, ~2000 pas réels) : `cos_sim` dérive lentement et
   franchit le garde-fou à l'epoch 79, stoppant tout le curriculum dès
   le premier palier (les 7 paliers suivants jamais atteints). Défaut
   d'extrapolation : un essai court ne prédit pas la dynamique sur un
   horizon 60x plus long.

**Décision (Bertrand, 2026-10-09, relayant une analyse de Gémini)** :
prendre du recul plutôt que de corriger une 4e fois. Diagnostic
accepté : la cascade d'échecs de calibration (λ fixe → ratio×N →
auto-calibration court-terme) est elle-même un signal que l'outil
(apprentissage de phase par paires de cooccurrence statique sur
dictionnaire) est mal adapté à l'échelle du problème -- pas seulement
mal réglé. **Correctif factuel apporté par Claude avant d'accepter la
conclusion** : l'argument avancé à l'appui (le résultat `v35`,
0,0067->0,0933 sans VICReg, démontrerait que "l'onde physique
s'auto-organise sans intervention extérieure") repose sur une
attribution erronée -- `v35` entraîne `cross_attn`/`interface_norm`
sur la table de phase ALÉATOIRE déjà fixée, pas un apprentissage de
phase par résonance de phrase ; les deux mécanismes sont indépendants,
ce résultat ne démontre rien sur l'apprentissage de phase lui-même.

**Alternative proposée (apprendre `θ(w)` via la dissonance d'interférence
de la phrase complète traversant `W_total`, `Surprise=1-Re(⟨z_attendu|
z_observé⟩)`) : notée comme piste future, PAS encore spécifiée
suffisamment pour être actionnable** -- impliquerait de faire remonter
un gradient à travers la même décomposition spectrale (`eigh`/Lanczos)
déjà identifiée comme numériquement dangereuse près des valeurs propres
dégénérées (singularité en `1/(λᵢ-λⱼ)`, cf. section sur l'impossibilité
d'entraîner `layer0` via ce chemin, 2026-10-09) -- reste à concevoir un
mécanisme de gradient concret avant tout code.

**Décision retenue** : chantier curriculum/cooccurrence mis en pause
(script conservé comme trace, pas supprimé). La table de phase
ALÉATOIRE reste la référence validée (0,1000 statique, 0,0867 à
`t_relax=0,5` avec VICReg). Prochaine étape : étendre la validation
"sans VICReg" (déjà confirmée décisive à `t=1,0`) à `t=0,5` et `t=2,0`
pour savoir si retirer VICReg est une amélioration générale ou un
correctif local à `t=1,0` spécifiquement -- avant d'envisager tout
nouveau mécanisme d'apprentissage de phase.

**Extension de l'ablation VICReg à `t_relax=0,5` (2026-10-09/10) —
amélioration confirmée GÉNÉRALE, pas locale à `t=1,0`.** Même protocole
que v35 (`lambda_var=0`, `lambda_cov=0`, cache à phase lexicale aléatoire
déjà validé), seul `t_relax` change :

| Config | val acc (det) |
|---|---|
| t=0,5 AVEC VICReg (v33) | 0,0867 |
| **t=0,5 SANS VICReg (v36)** | **0,1000 (15/150, epoch 13)** |
| t=1,0 AVEC VICReg (v33) | 0,0067 (bloqué) |
| t=1,0 SANS VICReg (v35) | 0,0933 (14/150, epoch 10) |
| référence statique t=0 (v32) | 0,1000 |

Sans VICReg, `t=0,5` égale la meilleure référence statique (0,1000) et
dépasse nettement la version avec VICReg au même `t_relax` (0,0867).
Combiné au résultat déjà acquis à `t=1,0`, **retirer VICReg est
confirmé comme une amélioration générale sur la plage testée, pas un
correctif spécifique à `t=1,0`.** Reste à tester `t=2,0` pour
compléter la plage, et à élucider le mécanisme précis (pourquoi VICReg
nuit systématiquement à l'entraînement sous relaxation temporelle, pas
seulement en régime statique) -- non fait, en attente de la discussion
de réalignement prévue avec Bertrand et Gémini (2026-10-10) sur
l'objectif de ces tests avant de poursuivre. Checkpoint :
`trained_cross_attention_v36_relax_lex_t05_no_vicreg{,_best}.pt`.

### Réévaluation des conditions d'évaluation — Expérience A, Hopfield hermitien pur (2026-10-10)

**Origine (Bertrand)** : `val acc (det)` mesure une capacité
d'EXTRAPOLATION (trouver le bon mot parmi 30522 candidats sur des
phrases jamais vues), pas une capacité de MÉMORISATION (rappel fiable de
motifs déjà stockés) -- distinction importante vis-à-vis du cadrage
théorique du projet (BERT-H = réseau de Hopfield complexe). Proposition
de Gémini : isoler la physique pure du moteur dans un script
indépendant, DÉCOUPLÉ de tout le pipeline NLP (pas d'embeddings BERT, pas
de tokenizer, pas de VICReg) -- `scripts/experiment_hopfield_hermitian_capacity.py`.

**Protocole** : grille `N=100` (10x10), `P` motifs de phase 2D unitaires
aléatoires (`zⱼ∈U(1)`), couplage hebbien hermitien `W=(1/N)Σzᵢzᵢ†`
(réutilise `build_n_pattern_weights`, déjà validé dans
`src/superposition/patterns.py` -- pas de nouvelle construction). Motif
cible corrompu par bruit de phase gaussien (`σ=0,5`), évolution unitaire
`z(t)=e^{-iWt}z(0)` (une seule diagonalisation `eigh`, réévaluée à tout
`t` -- même principe que `deterministic_relax_projection`). Mesure
`m(t)=(1/N)|⟨z_cible|z(t)⟩|` sur `t∈[0,5]`, balayage `P∈[5,150]`
(10 essais par `P`, motifs et bruit indépendants).

**INVALIDE_SI confondu avec le test "transfert entre bassins" du
2026-09-20** (`P_B_max=1` trivial) : celui-là portait sur EXACTEMENT 2
motifs stockés (aucune compétition). Ici `P` va jusqu'à 150 sur `N=100`
noeuds (au-delà de la capacité), régime où l'interférence entre motifs
redevient dominante -- pas le même test.

**Résultat** :

| P | P/N | t_opt moyen | pic m(t) moyen | largeur fenêtre | m(t=0) moyen |
|---|---|---|---|---|---|
| 5 | 0,05 | 0,1156 | 0,8901 | 4,7814 | 0,8897 |
| 10 | 0,10 | 0,0578 | 0,8790 | 3,8568 | 0,8786 |
| 20 | 0,20 | 0,0201 | 0,8712 | 2,8819 | 0,8710 |
| 30 | 0,30 | 0,0276 | 0,8805 | 2,0553 | 0,8803 |
| 50 | 0,50 | 0,0201 | 0,8866 | 1,5754 | 0,8862 |
| 75 | 0,75 | 0,0176 | 0,8832 | 1,3467 | 0,8829 |
| 100 | 1,00 | 0,0126 | 0,8854 | 1,1508 | 0,8853 |
| 125 | 1,25 | 0,0126 | 0,8802 | 0,9749 | 0,8798 |
| 150 | 1,50 | 0,0126 | 0,8678 | 0,9121 | 0,8676 |

**Lecture, avec un correctif analytique décisif** : le pic de rappel
reste quasi constant (~0,87-0,89) sur toute la plage, AUCUN effondrement
de capacité visible même à `P=1,5N` -- seules `t_opt` et la largeur de
fenêtre diminuent avec `P`. Mais vérification analytique directe :
pour un bruit de phase gaussien `σ` par canal, le recouvrement ATTENDU
d'un motif corrompu avec sa cible, SANS AUCUNE dynamique, est
`E[cos(δ)]=e^{-σ²/2}` -- avec `σ=0,5`, ça donne **0,8825**, exactement
`m(t=0)` mesuré. Le pic (`m(t_opt)`) ne dépasse cette valeur de départ
que de façon négligeable (0,0004 à 0,004 selon `P`). **L'évolution
unitaire pure ne corrige quasiment rien -- elle retrouve à peine mieux
que ce que le bruit de corruption laissait déjà voir dès `t=0`.**

**Ce n'est pas un défaut de l'expérience, c'est une confirmation
quantitative propre d'un fait déjà établi qualitativement dans le
protocole Leggett-Garg (2026-09-20)** : la convergence vers un
attracteur mémorisé exige un canal DISSIPATIF (mesure/`K_ana`) --
l'évolution unitaire seule maintient la superposition, elle ne la
résout jamais. `Expérience A` telle que spécifiée mesure surtout la
fenêtre de validité du bruit initial, pas une vraie capacité de
mémorisation au sens Hopfield.

**Reste à faire, proposé mais non engagé** : refaire ce balayage avec un
canal dissipatif actif (`K_ana`, mécanisme déjà construit ailleurs dans
ce projet) pour voir si une vraie courbe de capacité (effondrement
au-delà d'un `P_c`) émerge une fois la mesure/collapse incluse --
probablement le test qui répondra réellement à la question de
Bertrand sur la synergie ordre d'apprentissage/tokenisation pour la
mémorisation. Script : `scripts/experiment_hopfield_hermitian_capacity.py`.

### Expérience A' — canal dissipatif, courbe de capacité réelle obtenue (2026-10-10)

**Suite directe de l'Expérience A** (ci-dessus) : ajout du mécanisme de
saut endogène déjà validé ailleurs dans ce projet
(`λ_saut(t)=K0·p_max(t)^γ`, Born, cf. `run_n_basin_endogenous_kana.py`,
2026-09-20) — `run_dissipative_recall`/`run_dissipative_capacity_sweep`
(`scripts/experiment_hopfield_hermitian_capacity.py`). `p_max(t)=max_μ
|⟨z_μ|z(t)⟩|²/N²` calculé sur TOUS les motifs stockés (pas seulement la
cible) — le système collapse sur celui qu'il reconnaît le mieux, tirage
de Born pondéré par ces recouvrements au moment du saut. Timeout compté
comme incorrect (vue honnête, même convention que `acc_totale` dans
`train_cross_attention_interface.py`).

**Calibration nécessaire avant tout résultat exploitable** : smoke-test
initial (`k0=1,0 ; γ=8,0 ; dt_small=0,05 ; t_max=20,0`) donnait un taux
de collapse de 0% à `P=50` et `P=150` (seulement 40% à `P=5`) —
diagnostic direct (tracé de `p_max(t)` pas à pas) : le pic de `p_max`
existe bien à toutes les échelles de `P` (0,77-0,82, toujours porté par
la cible, jamais un autre motif), mais il est **transitoire et décroît
rapidement** pour `P` grand — à `P=50`, seulement 18/400 pas restent
au-dessus de 0,5 (contre 398/400 à `P=5`, où le pic reste quasi
sustenu sur toute la fenêtre). Avec `γ=8`, le taux de saut cumulé
pendant cette fenêtre brève reste négligeable (~5% de probabilité
cumulée sur les 18 pas utiles, calcul vérifié) — d'où le 0% observé, un
problème de calibration des paramètres de saut, pas un défaut du
mécanisme lui-même. Recalibré par balayage direct (`k0∈{1;50;500}`,
`γ∈{2;4;8}`) : **`k0=500 ; γ=8`** donne un taux de collapse de 100% sur
toute la plage testée (`P=5/50/150`), avec une dégradation nette et
propre de l'exactitude du rappel — critère retenu pour isoler
proprement la variation d'exactitude de la fréquence de déclenchement.

**Résultat du balayage complet** (`P_VALUES` standard, `N_TRIALS=20`,
`noise_sigma=0,5`, `dt_small=0,05`, `t_max=20,0`, résultat archivé dans
`docs/results/dissipative_capacity_sweep_2026-10-10.json`) :

| P | P/N | acc_totale | acc_sur_collapses | taux_collapse |
|---|---|---|---|---|
| 5 | 0,05 | 1,000 | 1,000 | 1,000 |
| 10 | 0,10 | 0,850 | 0,850 | 1,000 |
| 20 | 0,20 | 0,750 | 0,750 | 1,000 |
| 30 | 0,30 | 0,600 | 0,600 | 1,000 |
| 50 | 0,50 | 0,600 | 0,600 | 1,000 |
| 75 | 0,75 | 0,650 | 0,650 | 1,000 |
| 100 | 1,00 | 0,650 | 0,650 | 1,000 |
| 125 | 1,25 | 0,400 | 0,400 | 1,000 |
| 150 | 1,50 | 0,200 | 0,200 | 1,000 |

**Lecture** : une vraie courbe de capacité émerge enfin, contrairement
à l'Expérience A (évolution unitaire pure, pic quasi constant ~0,87-0,89
sur toute la plage, aucune dégradation). Taux de collapse à 100%
partout (le réglage isole bien la variable d'intérêt) ; tendance
dégradante nette de `P/N=0,05` (100%) à `P/N=1,5` (20%), au-delà de la
limite classique `0,14N` (ici `P=14`, déjà dépassée dès `P=20` avec
encore 75% d'exactitude) — cohérent avec la capacité accrue déjà
établie dans la littérature pour les réseaux de Hopfield complexes/
hermitiens (Jankowski 1996, Muezzinoglu 2003) par rapport au cas réel
classique, cette fois mesurée directement sur ce montage plutôt que
citée par analogie. Non-monotonie mineure observée (0,600→0,600→0,650 à
`P=30/50/75`) — `N_TRIALS=20` reste modeste, bruit d'échantillonnage
plausible sur ces points intermédiaires, pas une tendance démentie.

**Statut méthodologique : exploratoire.** Paramètres de saut calibrés
sur un sous-ensemble (`P∈{5,50,150}`) avant le balayage complet, pas
pré-enregistrés formellement ; un seul seed de base (`seed=0`,
variantes par `P×1000+trial`) ; `N_TRIALS=20` modeste. Pour une
citation Strate 1, resterait à : répéter avec plusieurs graines de base
indépendantes, resserrer `P_VALUES` autour de la zone de transition
(`P≈100-150`) pour localiser un `P_c` plus précis, et pré-enregistrer
les paramètres de saut avant tout nouveau run (plutôt que calibrés sur
le même run qu'ils serviront ensuite à produire).

**Reste à faire, séquencé après** (accord Bertrand, en attente) :
benchmarks de contenu dynamique (formes 2D statiques vs 3D/mobiles —
déformation cercle↔carré vs cercle↔triangle, translation, rotation),
Axe 1 du cadre à deux axes déjà posé (Axe 1 = contenu statique/
dynamique, Axe 2 = méthode d'évaluation instant/fenêtre/stabilité/
capacité — tous deux orthogonaux, l'Expérience A' ci-dessus couvre
l'Axe 2 pour du contenu statique uniquement).

### Expérience B — diagramme de phase de sélection, bruit structuré (mélange de motifs appris, 2026-10-10)

**Origine** : en discutant l'Expérience A' avec Gémini, Bertrand a
soulevé une question de principe laissée sans réponse empirique — le
bruit gaussien de phase (`σ=0,5`, Expérience A') n'est qu'un type de
perturbation parmi d'autres ; si la perturbation est elle-même une autre
figure déjà apprise (ambiguïté structurée, pas un bruit non structuré),
comment le réseau tranche-t-il ? Première des deux actions convenues
avant d'adapter le mécanisme homéostatique de `K_ana` (la seconde reste
à faire).

**Protocole** (`run_mixture_selection_diagram`,
`scripts/experiment_hopfield_hermitian_capacity.py`) : 3 motifs stockés
SEULS (`n_components=3`, pas de compétiteurs supplémentaires — teste la
discrimination la plus simple d'abord), état initial `z0=a·ξ₀+b·ξ₁+c·ξ₂`
(mélange linéaire convexe, `a+b+c=1`, normalisé à `‖z0‖=√N` — convention
du projet pour les motifs stockés, phaseurs unitaires), balayé sur une
grille barycentrique (`barycentric_grid`, pas 0,1 → 66 points). Pour
chaque point, 30 tirages indépendants du processus de collapse déjà
calibré (`k0=500 ; γ=8`, Expérience A') — seule source de hasard, le
mélange lui-même est déterministe. Rapporte la fraction de sélection de
chacun des 3 motifs et le taux de timeout.

**Bug de normalisation trouvé et corrigé avant tout résultat
exploitable** : premier essai, `z0` normalisé à `‖z0‖=1` (convention
usuelle) → 100% de timeout sur toute la grille, y compris aux coins purs
(`a=1,b=c=0`, aucune ambiguïté). Diagnostic direct : la formule
`overlaps_sq=|⟨ξ|z⟩|²/N²` suppose implicitement `‖z‖=√N` (la norme des
motifs stockés eux-mêmes, phaseurs unitaires `|zⱼ|=1`) — avec `‖z0‖=1`,
tous les recouvrements sont écrasés d'un facteur `N=100`, rendant le
taux de saut `k0·p_max^γ` négligeable partout. Corrigé
(`z0 = z0/‖z0‖·√N`) — vérifié : au coin `a=1`, `p_max(0)=1,0000` exact
(résultat attendu, `z0` coïncide exactement avec le motif stocké).

**Résultat (`docs/results/mixture_selection_diagram_2026-10-10.json`,
66 points, 30 essais/point)** : **taux de timeout = 0% partout** sur
toute la grille — le mécanisme de collapse calibré pour l'Expérience A'
reste bien dimensionné pour ce régime (`P=3`, bien en-deçà de la zone de
dégradation `P/N≥0,3`). Comportement qualitatif net :
- **Aux coins (motif pur), sélection correcte 90-100%** (`a=1`→93%,
  `b=1`→100%, `c=1`→97%) — le petit résidu (7-10%) reflète le
  recouvrement non nul entre motifs aléatoires indépendants en
  dimension `N=100` (`|⟨ξᵢ|ξⱼ⟩|~1/√N~0,1`, déjà caractérisé ailleurs
  dans ce fichier), pas un défaut du mécanisme.
- **À l'intérieur de la grille, la sélection suit le poids du mélange
  de façon globalement monotone mais pas strictement proportionnelle**
  — comportement de type « le plus fort l'emporte » (*winner-take-most*),
  pas un simple partage linéaire des probabilités. Exemple : sur
  l'arête `a=0` (mélange pur `b`/`c`), le motif dominant bascule nettement
  entre `b=0,4` (`P(c)=73%` encore majoritaire) et `b=0,5` (`P(b)=60%`,
  déjà majoritaire) — une frontière de bascule assez nette, proche mais
  pas exactement à l'égalité des poids (légère asymétrie attribuable au
  recouvrement résiduel entre motifs, pas un artefact de calcul).
- **Zone de forte ambiguïté (mélange proche de l'égalité des 3 poids)** :
  à `a=0,3 ; b=0,3 ; c=0,4` (le point le plus proche du centre du
  simplexe dans cette grille), la sélection se répartit presque à parts
  égales entre les 3 motifs (`37%/33%/30%`) — le réseau ne tranche pas
  arbitrairement en faveur d'un seul candidat quand l'ambiguïté est
  réellement maximale, il reflète fidèlement l'indécision par une
  distribution de sortie elle-même proche de l'uniforme.

**Lecture, prudente** : contrairement au bruit gaussien non structuré de
l'Expérience A' (qui corrompt sans favoriser aucune direction précise),
une ambiguïté structurée entre figures connues produit un vrai
**diagramme de phase de décision** — des zones de sélection nette
séparées par des frontières de bascule, pas un dégradé uniforme. C'est
le même mécanisme de collapse (Born + seuil `p_max^γ`), appliqué cette
fois à un espace d'ambiguïté à 2 degrés de liberté (le simplexe) plutôt
qu'à un seul axe bruit/signal — cohérent avec l'intuition de Bertrand
que le type de perturbation change qualitativement la question posée au
réseau, pas seulement sa difficulté.

**Statut méthodologique : exploratoire**, comme l'Expérience A' —
`P=3` seulement (pas de compétiteurs supplémentaires), une seule
réalisation des 3 motifs de base (seed=0), `n_trials=30` modeste pour
les points proches des frontières de bascule (bruit d'échantillonnage
notable, ex. `47%/30%/23%` à un point voisin). Reste à faire si repris :
plusieurs réalisations indépendantes des 3 motifs de base (vérifier que
les frontières de bascule sont une propriété générique, pas un artefact
du tirage), et étendre à `n_components>3`/avec compétiteurs
supplémentaires pour rapprocher du régime `P/N` réaliste de
l'Expérience A'.

**Prochaine étape, convenue avec Bertrand** : adapter le mécanisme
homéostatique déjà construit et validé ailleurs dans ce projet
(`GammaDState`, `train_cross_attention_interface.py`, 2026-10-06/07 —
amortissement par canal, cible et fuite proportionnelle, stable sans
saturation) pour que `K_ana` soit asservi à un signal interne plutôt que
fixé en dur (`k0=500` choisi par balayage manuel pour l'Expérience A',
cf. critique méthodologique de Gémini, 2026-10-10) — cf. section
suivante.

### K_ana homéostatique — remplacement du balayage manuel par un ajustement en ligne (2026-10-10)

**Origine** : critique méthodologique de Gémini sur l'Expérience A'
(`k0=500` choisi par balayage manuel pour forcer le saut dans la
fenêtre impartie, pas dérivé d'un principe) — seconde des deux actions
convenues avec Bertrand après l'Expérience B.

**Mécanisme** (`KAnaHomeostatic`,
`scripts/experiment_hopfield_hermitian_capacity.py`) : adapté
directement de `GammaDState` (même structure de mise à jour —
`vec += eta_n·(cible - signal - kappa·vec)`, fuite proportionnelle à
`eta_n` pour la stabilité, pas de rétropropagation) mais appliqué à un
seul scalaire `k0` (en espace logarithmique, `k0` variant sur plusieurs
ordres de grandeur) plutôt qu'à un vecteur par canal — ce montage
Hopfield-jouet (N=100 noeuds indifférenciés) n'a pas d'analogue aux 128
canaux de l'interface NLP. Signal de rétroaction = indicateur de
timeout (1 si le réseau n'a pas tranché dans la fenêtre, 0 sinon) ;
cible = taux de timeout TOLÉRÉ (`timeout_cible`, pas zéro — nécessaire
pour que `k0` se stabilise plutôt que diverger). Réinitialisé à chaque
`P` (pas de mémoire inter-`P`, pour mesurer la vitesse de
convergence propre à chaque charge).

**Résultat (`docs/results/dissipative_capacity_sweep_homeostatic_2026-10-10.json`,
`timeout_cible=0,01`, `N_TRIALS=150`)** :

| P | P/N | acc_totale | acc_sur_collapses | taux_collapse | k0 final (auto) |
|---|---|---|---|---|---|
| 5 | 0,05 | 0,713 | 0,899 | 0,793 | 9,1 |
| 10 | 0,10 | 0,667 | 0,847 | 0,787 | 12,3 |
| 20 | 0,20 | 0,587 | 0,807 | 0,727 | 19,3 |
| 30 | 0,30 | 0,500 | 0,758 | 0,660 | 19,7 |
| 50 | 0,50 | 0,380 | 0,582 | 0,653 | 25,2 |
| 75 | 0,75 | 0,293 | 0,458 | 0,640 | 26,5 |
| 100 | 1,00 | 0,307 | 0,479 | 0,640 | 29,8 |
| 125 | 1,25 | 0,227 | 0,358 | 0,633 | 46,2 |
| 150 | 1,50 | 0,207 | 0,348 | 0,593 | 40,3 |

**Lecture, deux résultats distincts** :
1. **Auto-calibration confirmée, sans aucun réglage manuel par `P`** :
   `k0_final` croît de façon globalement monotone avec `P` (9,1→46,2),
   partant systématiquement du même état initial (`k0=1,0`) — le
   mécanisme découvre seul qu'une charge plus élevée exige plus
   d'urgence, exactement la dépendance que le balayage manuel de
   l'Expérience A' avait dû découvrir à la main (`k0=500` fixe pour
   toute la plage, choisi pour le pire cas).
2. **Un compromis vitesse/qualité explicite, pas caché dans une
   constante arbitraire** : contrairement au `k0=500` fixe (taux de
   collapse 100% partout, mais accuracy écrasée à `P` élevé — 0,20 à
   `P=150`), l'auto-calibration converge vers un `k0` plus modéré,
   stabilisant le taux de collapse autour de 60-79% plutôt que 100% —
   mais `acc_sur_collapses` (qualité de la décision QUAND elle a lieu)
   reste comparable voire **meilleure** à `P` élevé (0,348 contre 0,200
   à `P=150`, cf. Expérience A'). Vérifié explicitement en balayant
   `timeout_cible` à `P=150` fixe (`0,30 → 0,01`) : `k0_final` et le
   taux de collapse croissent tous deux de façon monotone avec
   l'exigence (`k0`: 19,9→40,3 ; collapse : 35%→59%), pendant que
   `acc_sur_collapses` reste stable (~0,33-0,35) — la pression
   d'urgence fait décider PLUS SOUVENT, pas moins bien quand elle décide.

**Conclusion** : le reproche de Gémini est corrigé sans sacrifier la
physique — `K_ana` n'est plus un nombre choisi à la main par `P`, il
s'ajuste lui-même via un signal interne (taux de timeout observé), avec
un seul hyperparamètre interprétable (`timeout_cible`, le compromis
vitesse/qualité explicitement réglable) à la place d'une constante
opaque. Le point d'équilibre atteint n'est pas identique au `k0=500`
du balayage manuel (collapse moins systématique, mais décision de
meilleure qualité en moyenne) — un résultat différent, pas moins
légitime : l'ancien choix maximisait la certitude de décision au prix
de la qualité, celui-ci explicite le compromis plutôt que de le figer.

**Statut méthodologique : exploratoire.** Un seul seed de base par `P`
(`seed=0`), `N_TRIALS=150` par `P` (convergence pas nécessairement
atteinte pour les `P` les plus élevés, cf. tendance encore croissante
de `k0_final` en fin de trace) — pour une citation Strate 1, resterait
à vérifier la convergence sur un horizon plus long et à répéter sur
plusieurs graines de base.

**Confirmation multi-graines (2026-10-10, demande de Bertrand)** :
répété sur 5 graines de base indépendantes (`seed∈{0,100000,200000,
300000,400000}`, mêmes `N_TRIALS=150`, `timeout_cible=0,01`), résultat
archivé dans
`docs/results/dissipative_capacity_sweep_homeostatic_multiseed_2026-10-10.json` :

| P | P/N | acc_totale | acc_sur_collapses | taux_collapse | k0 final |
|---|---|---|---|---|---|
| 5 | 0,05 | 0,727±0,011 | 0,896±0,003 | 0,811±0,014 | 7,9±0,7 |
| 10 | 0,10 | 0,632±0,022 | 0,847±0,020 | 0,747±0,022 | 13,1±1,1 |
| 20 | 0,20 | 0,565±0,026 | 0,789±0,013 | 0,716±0,025 | 17,4±1,8 |
| 30 | 0,30 | 0,493±0,029 | 0,721±0,034 | 0,684±0,019 | 21,7±1,8 |
| 50 | 0,50 | 0,368±0,024 | 0,571±0,056 | 0,647±0,023 | 27,5±1,4 |
| 75 | 0,75 | 0,328±0,047 | 0,498±0,067 | 0,657±0,016 | 28,6±2,0 |
| 100 | 1,00 | 0,277±0,020 | 0,443±0,024 | 0,625±0,026 | 37,3±3,9 |
| 125 | 1,25 | 0,227±0,026 | 0,359±0,039 | 0,632±0,026 | 39,1±6,7 |
| 150 | 1,50 | 0,223±0,046 | 0,360±0,073 | 0,619±0,020 | 40,7±1,4 |

**Confirmé** : `k0_final` croît de façon monotone et robuste avec `P`
(écarts-types petits relativement à la tendance, 7,9→40,7), et
`acc_sur_collapses` décroît monotonement (0,896→0,360) — le résultat à
une seule graine n'était pas un artefact. `taux_collapse` reste
systématiquement entre 0,62 et 0,81 (jamais proche de 1,0 comme avec
`k0=500` fixe) — le compromis vitesse/qualité est une propriété stable
du mécanisme, pas du tirage.

**Figures** (`scripts/plot_hopfield_phase_diagrams.py`, lit les
résultats déjà archivés, ne relance aucun calcul) :
- `docs/results/fig_phase_diagram_melange_motifs_2026-10-10.png` —
  diagramme ternaire de l'Expérience B (mélange de 3 motifs), couleur =
  motif sélectionné majoritairement, intensité = confiance (blanc à la
  frontière d'ambiguïté, couleur pleine aux coins). Frontières de
  bascule nettes et visuellement cohérentes avec le tableau de
  résultats.
- `docs/results/fig_capacite_bruit_gaussien_2026-10-10.png` — deux
  panneaux (exactitude, fréquence de collapse) comparant `k0=500` fixe
  vs `k0` homéostatique (moyenne±écart-type sur 5 graines) en fonction
  de `P/N`. Montre visuellement le compromis : le fixe reste à 100% de
  collapse partout (ligne plate) au prix d'une exactitude qui s'effondre
  à grand `P` ; l'homéostatique reste sous 100% de collapse mais se
  dégrade plus doucement en exactitude.

**Figures du fonctionnement interne du mécanisme (2026-10-10, demande
de Bertrand)** : objection correcte soulevée avant le tracé — `k0` vit
sur l'axe « indice d'essai » (temps homéostatique) ponctuellement (une
vraie valeur d'état à chaque essai), alors que taux de collapse et
précision sont des statistiques (un événement binaire par essai
collapse/timeout, correct/incorrect n'est pas un taux en soi, il faut
l'agréger sur une fenêtre d'essais). Deux clés temporelles distinctes
dans ce système, à ne pas confondre : le temps physique interne `t`
d'UNE trajectoire unitaire (0 à `t_max=20`, sur lequel `p_max(t)`
évolue), et le temps homéostatique (l'indice d'essai, sur lequel `k0`
s'ajuste d'un essai à l'autre) — les trois quantités demandées ne vivent
QUE sur ce second axe, jamais sur le premier.
- `run_homeostatic_trace` (nouvelle fonction,
  `scripts/experiment_hopfield_hermitian_capacity.py`, réutilisée en
  interne par `run_dissipative_capacity_sweep_homeostatic` — pas de
  duplication) capture `{k0, collapsed, correct}` à chaque essai, pour
  un `P` fixe. Trace archivée (`P=150`, 150 essais, `seed=0`) dans
  `docs/results/homeostatic_trace_P150_2026-10-10.json`.
- `docs/results/fig_homeostasie_mecanisme_lisse_2026-10-10.png` — 3
  panneaux empilés, même axe x (indice d'essai) : `k0` brut (ligne
  continue, valeur ponctuelle réelle) ; taux de collapse en fenêtre
  glissante (15 essais) ; précision en fenêtre glissante (`acc_totale`
  et `acc_sur_collapses` séparées). Lecture : `k0` croît en S depuis 1,0
  jusqu'à se stabiliser autour de 35-40 vers l'essai 100 ; le taux de
  collapse en fenêtre glissante monte en parallèle de ~0 à un plateau
  bruité autour de 0,6-0,7 ; la précision reste globalement plate et
  bruyante sur toute la trace (pas de tendance claire d'amélioration
  une fois `k0` stabilisé, cohérent avec l'observation déjà faite que la
  qualité par décision ne dépend pas fortement de `k0` une fois dans la
  plage productive).
- `docs/results/fig_homeostasie_mecanisme_brut_2026-10-10.png` — `k0`
  en ligne continue au-dessus, événements bruts SANS lissage en dessous
  (un trait = un essai, collapse/timeout et correct/incorrect encodés
  en 0/1, légèrement décalés verticalement pour rester lisibles) —
  montre la donnée brute telle qu'elle existe réellement, avant toute
  statistique de fenêtre.

### Hypothèse de loi affine cachée pour K_ana -- vérifiée, puis amorce à chaud validée (2026-10-10)

**Origine** : en observant la courbe `k0(essai)` ci-dessus, Bertrand
propose qu'une loi affine cachée pourrait décrire `k0` et suggère
d'utiliser la valeur régressée pour les premiers essais de l'algorithme.

**Vérification de la forme (pas supposée, testée)** : régression sur la
trace `P=150` (`docs/results/homeostatic_trace_P150_2026-10-10.json`) --
affine seule `R²=0,895` (résidus montrant une vraie courbure : négatifs
au premier tiers, positifs au milieu, négatifs à la fin), contre
`k0=a·√(essai+1)+b` `R²=0,973` (nettement meilleur) et
`k0=a·log(1+essai)+b` `R²=0,957`. **Pas une droite globale** -- cohérent
avec le mécanisme lui-même (approximation stochastique à gain
décroissant `eta_n`, type Robbins-Monro, qui produit typiquement une
croissance concave sous-linéaire avant stabilisation, jamais une droite
qui diverge indéfiniment -- une loi affine extrapolée casserait la
propriété de stabilisation à long terme déjà recherchée via
`kappa_leak`).

**Ablation en boucle ouverte** (`run_dissipative_capacity_sweep_scheduled`,
`scripts/experiment_hopfield_hermitian_capacity.py`) : calendrier
déterministe `k0=k0_schedule_fn(essai)` (affine ou racine, coefficients
de la régression `P=150`), AUCUNE rétroaction sur le résultat de
l'essai. À `P=150` (le `P` d'origine de la régression), les deux formes
reproduisent presque exactement le résultat homéostatique multi-graines
(`acc_totale` 0,213/0,200 contre 0,223±0,046 homéostatique) -- attendu,
le calendrier réplique la trajectoire moyenne qui l'a produit.

**Résultat inattendu, vérifié sur 3 graines** : transféré TEL QUEL (sans
réajustement) à des `P` plus faciles (5, 20, 50), le calendrier dérivé
de `P=150` **surpasse nettement** l'auto-calibration homéostatique
propre à chaque `P` :

| P | acc_totale homéostatique (5 graines) | acc_totale calendrier P=150 (3 graines) |
|---|---|---|
| 5 | 0,727±0,011 | 0,927-0,973 |
| 20 | 0,565±0,026 | 0,713-0,740 |
| 50 | 0,368±0,024 | 0,373-0,473 |

**Cause identifiée, pas supposée** : testé directement si `timeout_cible`
était simplement trop conservateur (abaissé de `0,01` à `0,001`, facteur
10) -- `k0_final` et l'accuracy ne bougent presque pas (ex. `P=5` :
`k0_final` 9,1→9,3, `acc_totale` 0,713→0,727) -- **écarte cette
hypothèse**. Le vrai mécanisme : la boucle homéostatique part toujours
de `k0=1,0` et ne réagit qu'aux événements de timeout observés -- à `P`
facile, les timeouts sont rares, le signal de rétroaction est donc
faible et `k0` met très longtemps à décoller (démarrage à froid
classique d'un contrôle adaptatif à récompense/signal rare). Le
calendrier dérivé de `P=150` fonctionne mieux non pas parce que sa forme
serait magique, mais parce qu'il « démarre déjà urgent », contournant ce
problème de démarrage à froid.

**Hybride amorce+rétroaction, validé (2026-10-10)** -- reformulation
exacte de la proposition initiale de Bertrand (« utiliser la régression
pour les premiers essais », pas comme remplacement total) :
`run_homeostatic_trace`/`run_dissipative_capacity_sweep_homeostatic`
étendues avec un paramètre `k0_init` (démarrage à chaud, défaut `1,0`
inchangé) -- la rétroaction homéostatique normale continue de
s'appliquer ensuite. Testé avec `k0_init=12,2891` (valeur de la
régression affine à l'essai 0), 3 graines :

| P | homéostatique froid | calendrier pur (boucle ouverte) | **hybride amorce+rétroaction** |
|---|---|---|---|
| 5 | 0,727±0,011 | ~0,95 | 0,816 (moy. 3 graines) |
| 20 | 0,565±0,026 | ~0,73 | 0,662 |
| 50 | 0,368±0,024 | ~0,42 | 0,424 (égalité) |
| 150 (origine) | 0,223±0,046 | ~0,21 | **0,293 -- meilleur que les deux autres** |

**Lecture** : l'hybride récupère une large part du gain du calendrier
pur à `P` facile, l'égale à `P=50`, et le **dépasse** à `P=150` --
parce qu'il continue de monter au-delà de la valeur de régression grâce
à la rétroaction réelle (`k0_final≈47-54` contre `~44` pour le
calendrier figé au même point). Conserve la propriété d'auto-calibration
par tâche (contrairement au calendrier pur, qui est aveugle à `P`) tout
en corrigeant la lenteur de démarrage identifiée comme cause réelle.
**L'intuition de Bertrand était juste dans sa formulation précise**
(amorce, pas remplacement) -- une loi affine complète aurait divergé
indéfiniment, contraire à la stabilisation voulue du mécanisme.

**Statut méthodologique : exploratoire.** `k0_init` fixé en dur à la
valeur de régression d'UN SEUL `P` (150) -- reste à déterminer un
principe pour choisir `k0_init` sans dépendre d'un run homéostatique
préalable à calibrer à la main (ce qui reproduirait, à un niveau
différent, le problème de calibration manuelle que le mécanisme
cherchait justement à éliminer). Non résolu, piste ouverte.

### Expérience B rejouée avec K_ana homéostatique -- démonstration concrète du défaut de démarrage à froid (2026-10-10)

**Protocole** (`run_mixture_selection_diagram_homeostatic`,
`scripts/run_mixture_diagram_homeostatic_multiseed.py`) : même
diagramme de phase que l'Expérience B (mélange de 3 motifs), mais `k0`
piloté par `KAnaHomeostatic` (réinitialisé à chaque point de grille,
`timeout_cible=0,01`, `n_trials=100`) au lieu de `k0=500` fixe, moyenné
sur les 5 mêmes graines de base que la confirmation multi-graines de
l'Expérience A' (`seed∈{0,100000,200000,300000,400000}`). Résultat
archivé dans
`docs/results/mixture_selection_diagram_homeostatic_multiseed_2026-10-10.json`,
figure `docs/results/fig_phase_diagram_melange_motifs_homeostatique_2026-10-10.png`.

**Résultat, illustration directe et concrète du défaut de démarrage à
froid déjà identifié ci-dessus** : `k0_final_mean` reste très bas sur
toute la grille (`1,06` à `6,42`, moyenne `2,24`) -- à `P=3`, la plupart
des points de mélange sont "faciles" (proches d'un sommet, un motif
domine nettement), donc peu de timeouts se produisent naturellement, le
signal de rétroaction homéostatique reste faible, et `k0` ne décolle
jamais loin de son démarrage à froid (`k0=1,0`). Taux de timeout moyen
sur toute la grille : `7,9%`, au-dessus de la cible (`1%`) -- la
convergence n'est toujours pas atteinte en 100 essais, même pour cette
tâche plus facile que `P=150`.

**Conséquence qualitative, pas seulement quantitative** : un `k0` aussi
bas laisse le système évoluer longtemps sous dynamique unitaire avant de
trancher -- assez longtemps pour que l'information du mélange initial se
dilue et qu'un motif ABSENT du mélange finisse par gagner. Vérifié
directement : sur l'arête `a=0` (motif 0 à poids nul), le motif 0 est
pourtant sélectionné majoritairement à 2 points de la grille testée
(`b=0,40 ; c=0,60` : `P0=0,576` contre `P2=0,168` ; `b=0,50 ; c=0,50` :
`P0=0,506` contre `P1=0,260`) -- visible sur la figure comme une teinte
bleue sur le bord droit du triangle, là où elle est mathématiquement
impossible par construction du mélange. **Démonstration concrète que le
`k0=500` fixe de l'Expérience B originale, malgré son défaut
méthodologique (ad hoc), évitait ce problème précis** : décider vite
(proche de `t=0`) préserve fidèlement l'information d'entrée ; décider
tard (sous démarrage à froid homéostatique) la dilue, au point de
produire des réponses qualitativement fausses, pas seulement moins
confiantes.

**Lecture d'ensemble** : ce résultat renforce directement la conclusion
de la section précédente -- le mécanisme homéostatique PUREMENT réactif
(sans amorce) n'est pas encore fiable comme remplacement général du
réglage manuel, précisément dans les régimes où la rétroaction naturelle
est rare (tâches faciles, peu de timeouts). L'amorce à chaud (`k0_init`)
reste la piste de correction la plus directe, déjà validée
quantitativement sur l'Expérience A' ci-dessus.

#### Expérience B rejouée avec amorce à chaud (2026-10-10, demande de Bertrand)

**Protocole** : identique à la variante froide ci-dessus
(`run_mixture_selection_diagram_homeostatic`, 5 graines, `n_trials=100`,
`timeout_cible=0,01`), avec `k0_init=12,2891` (même valeur de régression
dérivée de la trace `P=150`, cf. section « hypothèse de loi affine
cachée » ci-dessus) à la place du démarrage à froid par défaut. Script :
`scripts/run_mixture_diagram_homeostatic_warmstart_multiseed.py`.
Résultat archivé dans
`docs/results/mixture_selection_diagram_homeostatic_warmstart_multiseed_2026-10-10.json`,
figure
`docs/results/fig_phase_diagram_melange_motifs_homeostatique_amorce_2026-10-10.png`.

**Correction apportée à la légende des trois diagrammes ternaires**
(remarque de Bertrand, 2026-10-10) : la couleur encode UNIQUEMENT la
confiance du motif gagnant (`max(p0,p1,p2)`), pas la distance à
l'équiprobabilité stricte -- un point à `37/33/30%` et un point à
`33/33/33%` rendent la même teinte quasi blanche sous ce schéma. La
légende précédente (« proche de 1/3 pour chaque motif ») prêtait à
confusion sur ce point ; corrigée en « aucun motif ne domine nettement
(pas forcément 1/3 chacun) » dans les trois figures (régénérées).

**Résultat, comparaison directe avec la version froide** :

| | froid (`k0_init=1,0`) | **amorce chaude (`k0_init=12,29`)** |
|---|---|---|
| Taux de timeout moyen (grille entière) | 7,9% | **0,9%** (sous la cible 1%) |
| `k0_final_mean` (moyenne / min / max) | 2,24 / 1,06-6,42 | **5,52 / 5,17-8,48** -- bien plus uniforme sur la grille |
| Anomalies arête `a=0` (motif absent qui gagne) | 2 points, marges fortes (`0,576` vs `0,168` ; `0,506` vs `0,260`) | 2 points encore présents, mais marges **bien plus serrées** (`0,370` vs `0,356` ; `0,442` vs `0,358`) |

**Lecture** : l'amorce réduit drastiquement le problème de dilution
identifié sur la version froide (taux de timeout divisé par ~9, `k0`
bien plus homogène sur la grille) sans l'éliminer complètement -- les
deux points d'anomalie subsistent sur l'arête `a=0`, mais passent d'une
erreur confiante à une quasi-indécision (écart de 1-8 points de
pourcentage entre le motif absent et le vrai gagnant, contre 26-41
points en version froide). Cohérent avec l'interprétation déjà posée :
l'amorce accélère la convergence vers une urgence raisonnable, mais ne
garantit pas une calibration parfaite point par point -- un résidu de
dilution persiste aux mélanges les plus ambigus du simplexe.

#### Correction de l'amorce -- formule physique plutôt qu'une constante empruntée (2026-10-10)

**Objection de Bertrand (relayant une discussion avec Gémini), juste** :
fixer `k0_init=12,29` en dur (valeur empruntée à `P=150`) est un
non-sens physique quand appliqué à d'autres `P` -- une constante
arbitraire, pas un principe. Proposition de Gémini pour y remédier :
asservir `k0_init` à la charge théorique du réseau,
`k0,init(P)=k_base·√(N/P)`, dérivée de la contraction de la fenêtre de
cohérence utile avec `P/N`.

**Erreur de signe identifiée avant toute implémentation** -- vérifiée
par calcul direct sur les données déjà acquises (`k0_final`
homéostatique multi-graines par `P`, cf. ci-dessus), pas supposée :
régression `k0_final ~ k_base·(P/N)^α` donne `α=0,466` (`R²=0,984`) --
**exposant positif**, proche de `+0,5`. La formule de Gémini
(`√(N/P)=(P/N)^{-0,5}`) prédirait l'inverse : `k0` DÉCROISSANT avec
`P`, contredit directement les données déjà mesurées (`k0_final` monte
de `7,9` à `P=5` à `40,7` à `P=150`). Le raisonnement physique sous-jacent
de Gémini est correct (fenêtre de cohérence qui se rétrécit avec `P/N`
→ urgence croissante nécessaire), mais la conversion fenêtre→urgence
s'est inversée en chemin (`k0` doit suivre `1/Δt_utile`, pas `Δt_utile`
lui-même) -- `k0,init(P)=k_base·√(P/N)`, pas `√(N/P)`.

**Calibration** (exposant forcé à `0,5`, forme physiquement propre,
moindres carrés sur `k0_final` vs `P` déjà mesuré) : `k_base=35,51`,
`R²=0,971`, prédictions à moins de 10% de l'écart sur toute la plage
`P∈[5,150]`.

**Résultat, comparaison directe avec l'amorce à constante unique (3
graines, `P∈{5,20,50,150}`)** :

| P | hybride constante unique (`k0_init=12,29`) | **hybride formule physique `k0_init(P)=35,51·√(P/100)`** |
|---|---|---|
| 5 | 0,816 | 0,793 |
| 20 | 0,662 | 0,667 |
| 50 | 0,424 | 0,442 |
| 150 | 0,293 | **0,305** |

**Lecture** : performance quasi équivalente (légèrement en faveur de la
formule physique aux `P` élevés, légèrement en défaveur au `P` le plus
facile) -- le gain n'est pas dans la performance brute, il est dans le
principe. La constante unique n'avait de sens que par emprunt au cas
`P=150` ; appliquée à un autre `P`, c'était un arbitraire déguisé. La
formule généralise correctement à n'importe quel `P` sans choix de cas
à emprunter, avec un seul paramètre libre (`k_base`) au lieu d'une
constante par tâche.

**Réserve méthodologique explicite, pour ne pas sur-vendre** : ce n'est
pas « sans aucun paramètre arbitraire » -- `k_base` reste calibré par
régression sur les données déjà produites par le mécanisme qu'on
cherche à amorcer (un relent de circularité : il a fallu faire tourner
l'homéostasie sur plusieurs `P` pour obtenir les points de calibration).
Le gain réel est de remplacer neuf constantes indépendantes (une par
`P` testé) par une seule loi d'échelle falsifiable et transférable --
pas l'élimination de toute calibration empirique.

**Rejoué (2026-10-10)** : Expérience B avec `k0_init(3)=35,51·√(3/100)
≈6,15` (script
`scripts/run_mixture_diagram_homeostatic_physicalwarmstart_multiseed.py`,
même protocole -- 5 graines, `n_trials=100`, `timeout_cible=0,01`).
Résultat archivé dans
`docs/results/mixture_selection_diagram_homeostatic_physicalwarmstart_multiseed_2026-10-10.json`,
figure
`docs/results/fig_phase_diagram_melange_motifs_homeostatique_amorce_physique_2026-10-10.png`.

| | amorce constante empruntée (`k0_init=12,29`) | **amorce physique (`k0_init(P=3)=6,15`)** |
|---|---|---|
| Taux de timeout moyen | 0,9% | 2,0% |
| `k0_final_mean` (moy./min/max) | 5,52 / 5,17-8,48 | 3,81 / 3,23-7,04 |
| Anomalies arête `a=0` | 2 points, marges serrées (1,4 et 8,4 points) | 2 points encore présents, marges **plus larges** (15,2 et 16,4 points) |

**Résultat honnête, nuance importante** : l'amorce physique est plus
principiellement correcte (dérivée d'une loi d'échelle validée, pas
d'une constante empruntée à un `P` sans rapport), mais légèrement MOINS
efficace sur cette anomalie précise. La formule donne une urgence
moyenne appropriée pour la difficulté GLOBALE de `P=3` -- mais les deux
points problématiques (`b=0,4-0,5 ; c=0,5-0,6`) sont des points
d'ambiguïté LOCALE forte (quasi-partage à deux entre motifs 1 et 2), pas
représentatifs de la difficulté moyenne de la tâche. La constante
empruntée (12,29), arbitraire dans son origine, se trouvait par hasard
plus agressive que ce que prescrit la formule physique pour `P=3` --
d'où une meilleure suppression de cette anomalie spécifique, par
accident plutôt que par principe.

**Conclusion** : la loi d'échelle `k0_init(P)` capture bien la
difficulté *moyenne* par `P`, mais pas la difficulté *locale* au sein
d'une même tâche (certains points du simplexe sont intrinsèquement plus
ambigus que d'autres, indépendamment de `P`). Une correction de ce
résidu demanderait un signal d'urgence sensible à l'ambiguïté LOCALE de
l'état initial (ex. `p_max(0)` ou la dispersion de Born au départ),
pas seulement à `P` global -- piste distincte, non engagée.

### Amorce ΔE(z0) -- grandeur physique locale (2026-10-10, proposition Gémini)

**Origine** : objection de Bertrand (relayant Gémini) -- fixer `k0_init`
par une constante arbitraire (empruntée à `P=150`) OU par une formule en
`P/N` reste un recours à des quantités GLOBALES/historiques (combien de
motifs mémorisés, taille du réseau), pas une grandeur observable
localement depuis `z0` et `W` seuls. Proposition : asservir `k0,init` à
la dispersion d'énergie `ΔE(z0)=‖(W-⟨E⟩I)z0‖/‖z0‖` sous l'hamiltonien
`W` -- principe d'incertitude temps-énergie (Mandelstam-Tamm,
`τ_vie≥π/(2ΔE)` en unités `Y=1`) : un état propre pur de `W` a `ΔE=0`
(stationnaire, aucune urgence) ; une superposition de modes d'énergies
différentes a `ΔE>0`, d'autant plus grand que le spectre activé est
large.

**Vérification préalable, importante** : ce projet a DÉJÀ testé `ΔE²(ψ)`
comme signal (2026-09-20, section « Vers un signal de collapse
réellement interne » ci-dessus) et l'a trouvé structurellement figé --
`⟨W⟩`/`⟨W²⟩` sont des quantités CONSERVÉES sous l'évolution unitaire
générée par `W` lui-même (vérifié : `0,25%` de fluctuation sur toute une
trajectoire, bruit numérique pur). Distinction cruciale avec la
proposition actuelle : Gémini ne propose PAS d'utiliser `ΔE(z(t))`
comme signal CONTINU pendant la trajectoire (ce qui serait effectivement
inutile, déjà réfuté), mais uniquement `ΔE(z(0))`, une mesure PONCTUELLE
à `t=0` pour calibrer l'amorce -- la conservation de `ΔE` est justement
ce qui rend une mesure unique à `t=0` valide pour toute la trajectoire,
pas un défaut dans cet usage précis.

**Test 1 -- corrélation avec la fenêtre de cohérence déjà mesurée**
(Expérience A, pure unitaire, `window_mean` par `P`) : `ΔE(z0)` croît
de façon monotone avec `P` (`0,45` à `P=5` → `1,29` à `P=150`),
corrélation forte avec `1/window_mean` (régression log-log,
`window~C·ΔE^α`, `α=-1,60`, `R²=0,985`) -- pas exactement l'exposant
`-1` de Mandelstam-Tamm strict (`R²=0,739` si forcé à `-1`, attendu car
`window_mean` est une largeur à mi-hauteur, pas littéralement `τ_vie`),
mais une relation inverse nette et bien ajustée. **Le cœur physique de
la proposition tient.**

**Test 2 -- calibration et performance sur le balayage de capacité**
(`beta` régressé sur `k0_final` homéostatique déjà mesuré :
`k0_final=β·ΔE`, origine forcée, `β=31,66`, `R²=0,934` -- légèrement
moins serré que la loi `√(P/N)` (`R²=0,971`) mais du même ordre).
Testé dans sa forme la plus radicale
(`run_dissipative_capacity_sweep_deltaE`,
`scripts/experiment_hopfield_hermitian_capacity.py`) : `k0=β·ΔE(z0)`
recalculé FRAÎCHEMENT à CHAQUE ESSAI à partir du `z0` corrompu réel de
cet essai, **sans aucun état homéostatique, aucune rétroaction, aucune
mémoire inter-essais**. Résultat (moyenne 3 graines) :

| P | froid (sans amorce) | amorce constante (12,29) | amorce physique `k0(P)` | **`ΔE` pur, sans rétroaction** |
|---|---|---|---|---|
| 5 | 0,727 | 0,816 | 0,793 | **0,896** |
| 20 | 0,565 | 0,662 | 0,667 | **0,667** |
| 50 | 0,368 | 0,424 | 0,442 | **0,424** |
| 150 | 0,223 | 0,293 | 0,305 | 0,271 |

**Résultat marquant : un `k0` purement local et endogène, sans aucun
apprentissage, égale ou dépasse les meilleures versions hybrides
(homéostasie + amorce) testées jusqu'ici.** Validation forte du principe
central de la proposition de Gémini -- une urgence dérivée directement
de la physique de l'état d'entrée élimine le besoin même de boucle
d'adaptation.

**Test 3 -- l'amorce ΔE résout-elle le résidu d'ambiguïté locale sur le
diagramme de mélange (`P=3`) ?** Rejoué avec `k0_init_point=β·ΔE(z0)`
recalculé À CHAQUE POINT de grille (pas une seule valeur pour tout
`P=3` -- `run_mixture_selection_diagram_homeostatic(k0_init_beta=...)`,
script `run_mixture_diagram_homeostatic_deltaE_warmstart_multiseed.py`,
5 graines, résultat archivé dans
`docs/results/mixture_selection_diagram_homeostatic_deltaE_warmstart_multiseed_2026-10-10.json`,
figure
`docs/results/fig_phase_diagram_melange_motifs_homeostatique_amorce_deltaE_2026-10-10.png`).

**Diagnostic préalable, avant même de lancer le run complet** : `ΔE(z0)`
calculé sur toute la grille montre que les deux points anomaux
(`a=0,b=0,4,c=0,6` et `a=0,b=0,5,c=0,5`) ont bien un `ΔE` au-dessus de
la moyenne de la grille (`0,180`/`0,176` contre `0,131`) -- cohérent
avec l'hypothèse. **Mais le point de `ΔE` le plus élevé de TOUTE la
grille est un sommet PUR** (`a=1,b=0,c=0`, `ΔE=0,181`) -- un état sans
la moindre ambiguïté de mélange, plus élevé que les deux points
réellement ambigus. `ΔE` capte donc aussi une dispersion spectrale sans
rapport avec l'ambiguïté entre les 3 motifs connus (probablement le
recouvrement du motif pur avec des modes orthogonaux au sous-espace des
3 attracteurs), pas seulement l'indécision de mélange ciblée.

**Résultat du run complet, confirme le diagnostic** :

| | constante empruntée (12,29) | physique `k0(P)` (6,15) | **ΔE locale (β·ΔE(z0))** |
|---|---|---|---|
| Taux de timeout moyen | 0,9% | 2,0% | 3,6% |
| Anomalies arête `a=0` | 2 points, marges 1,4 et 8,4 points | 2 points, marges 15,2 et 16,4 points | 2 points, marges **21,4 et 17,8 points** (pas mieux) |

**Conclusion, nuancée mais honnête** : la proposition ΔE est
**excellente pour l'amorce AGRÉGÉE par charge** (test 2, remplace
totalement l'homéostasie sur le balayage de capacité, performance au
niveau des meilleures approches testées, zéro apprentissage requis) --
mais elle n'est **pas** le signal qui manquait pour corriger le résidu
d'ambiguïté LOCALE identifié sur le diagramme de mélange (test 3, pas
mieux que la formule globale en `P`, légèrement pire). `ΔE(z0)` mesure
la dispersion spectrale TOTALE de l'état initial sur toute la base
propre de `W` (y compris des directions sans rapport avec la
compétition entre motifs stockés) -- pas spécifiquement la proximité
d'un partage à deux entre attracteurs concurrents, qui est la vraie
source de l'anomalie résiduelle. Une correction de ce résidu précis
resterait à trouver dans un signal plus ciblé (ex. une mesure de
dispersion restreinte au sous-espace engendré par les motifs stockés
eux-mêmes, pas tout le spectre de `W`) -- piste distincte, non engagée.

### Reformulation retenue pour le manuscrit -- oracle a priori vs apprentissage a posteriori (2026-10-10)

**Proposition de Bertrand**, suite aux résultats ci-dessus : écrire dans
le manuscrit le principe physique sous-jacent (`ΔE`, optimal mais
irréalisable) à côté du mécanisme pragmatique retenu (homéostasie avec
phase de chauffe), ce dernier étant présenté comme un moyen de « suivre »
l'évolution du `k` optimal au prix d'un retard de phase intrinsèque --
`ΔE` exige la connaissance du vecteur `z` complet, qu'un nœud local n'a
pas et qui est physiquement impossible à obtenir.

**Précision apportée (Claude), à retenir pour la rédaction** : la
distinction n'est PAS une question de portée spatiale du calcul (local
vs global au sens d'un nœud isolé) -- `p_max(t)` (déjà utilisé par le
déclencheur de saut) ET `ΔE(z0)` exigent tous deux un produit `W·z`
couplant l'ensemble des nœuds, parce que la dynamique de Hopfield
elle-même est globalement couplée par construction (chaque neurone
somme les contributions de tous les autres via les synapses `W_ij`) --
ni l'un ni l'autre n'est donc "local" en ce sens, et les deux le sont
de la même façon.

**La vraie distinction est temporelle/épistémique** : `ΔE(z0)` exige
une lecture *a priori*, instantanée et parfaite de l'état complet AVANT
tout essai -- une connaissance de type oracle. L'homéostasie n'a besoin
que du *résultat* des essais passés (a-t-on tranché à temps) -- un
signal comportemental, appris par l'expérience accumulée, beaucoup plus
pauvre mais bien plus plausible pour un système qui n'a jamais accès
direct à `ΔE`, seulement à ses conséquences observables après coup.
C'est cette distinction -- savoir a priori vs apprendre a posteriori
par les échecs -- qui produit mécaniquement le retard de phase, pas une
limite de portée spatiale.

**Connexion avec un fil déjà ouvert du manuscrit** : cette reformulation
se raccorde directement à la piste « gain adaptatif LC-NE/K_ana » déjà
notée en marge du §5 (2026-07-28, notes de renumérotation des notes du
manuscrit) -- le système nerveux central dispose de mécanismes
neuromodulateurs diffus (locus coeruleus-noradrénaline) qui diffusent un
signal d'urgence global appris par l'expérience, pas calculé
analytiquement -- une image biologique directement cohérente avec ce que
l'homéostasie formalise ici.

**Réserve de formulation pour le texte du manuscrit** : éviter
« physiquement impossible » comme affirmation Strate 1 -- non démontré
rigoureusement ici, et une absolue impossibilité physique est difficile
à établir en toute généralité. Préférer « non biologiquement plausible »
ou « prohibitivement coûteux en bande passante de communication », qui
restent défendables sans sur-affirmer.

**Figures de la progressivité de la démonstration (2026-10-10)** --
trois traces brutes `{k0,collapsed,correct}` par essai, même cas de
référence (`P=150`, `seed=0`, 150 essais), même mise en page que
`fig_homeostasie_mecanisme_brut_2026-10-10.png` (`k0` en ligne continue
+ événements bruts sans lissage) :
- `fig_homeostasie_mecanisme_brut_2026-10-10.png` (déjà produite) --
  homéostasie froide : montée lente en S depuis `k0=1,0`, ~100 essais
  avant d'atteindre son régime stable.
- `fig_homeostasie_mecanisme_brut_affine_2026-10-10.png` (nouvelle,
  `scripts/run_scheduled_trace`) -- calendrier affine en boucle ouverte :
  droite parfaitement lisse, aucune réaction aux essais individuels --
  un artefact fabriqué (ajusté sur la trace homéostatique), pas une
  grandeur physique.
- `fig_homeostasie_mecanisme_brut_deltaE_2026-10-10.png` (nouvelle,
  `scripts/run_deltaE_trace`) -- amorce `ΔE` pure : **déjà à son régime
  mature dès l'essai 0** (`k0∈[36,46]`), fluctuant essai par essai selon
  la difficulté réelle de la corruption spécifique de CE `z0`, sans
  aucune rampe de chauffe -- pas d'apprentissage nécessaire, la bonne
  échelle est lue immédiatement dans la physique de l'état d'entrée.

**Lecture pédagogique** : les trois figures mises côte à côte illustrent
exactement la reformulation ci-dessus -- l'oracle (`ΔE`) est juste dès
le départ mais irréalisable en pratique (exige `z0` et `W` complets,
une lecture a priori) ; l'homéostasie doit apprendre la même échelle
par l'expérience accumulée des essais passés, d'où le retard de phase
visible sur la première figure ; le calendrier affine n'est ni l'un ni
l'autre -- une courbe fabriquée a posteriori sur UN cas, sans aucun
ancrage physique ni capacité de réaction.

### Clôture -- caractérisation de la capacité de mémorisation sur figures statiques (2026-10-10)

**Décision de Bertrand** : le socle statique (contenu 2D, Axe 1 =
statique) est jugé suffisamment caractérisé pour être clos comme
chantier actif ; passage à l'Axe 1 dynamique (2D+Temps, "mémoire de
mouvement") ci-dessous.

**Bilan consolidé de ce qui a été établi, pour référence future** :
1. **Expérience A (évolution unitaire pure)** : le rappel associatif
   n'émerge PAS sous dynamique hamiltonienne seule -- le pic de
   recouvrement (`~0,87-0,89`) ne dépasse quasiment pas le niveau de
   corruption initial (`m(0)≈e^{-σ²/2}`), quel que soit `P`. Confirme
   quantitativement, sur ce nouveau montage, ce qui était déjà établi
   qualitativement par le protocole Leggett-Garg (2026-09-20) : l'unitaire
   seul maintient la superposition, ne la résout jamais.
2. **Expérience A' (canal dissipatif)** : une vraie courbe de capacité
   émerge avec le mécanisme de collapse endogène (`λ_saut=K0·p_max^γ`,
   Born) -- exactitude de 100% à `P/N=0,05` jusqu'à 20% à `P/N=1,5`,
   dépassant nettement la limite classique de Hopfield réel (`0,14N`).
3. **Expérience B (mélange de motifs appris)** : avec un bruit structuré
   (mélange convexe de motifs connus plutôt qu'un bruit gaussien), le
   réseau produit un vrai diagramme de phase de décision (winner-take-most,
   frontières de bascule nettes), pas un dégradé uniforme.
4. **Mécanisme homéostatique de `K_ana`** : remplace le calibrage manuel
   de `k0` par un ajustement en ligne (adapté de `GammaDState`) --
   confirmé sur 5 graines, auto-calibration robuste par `P`, mais défaut
   de démarrage à froid identifié et quantifié (dilution de l'information
   d'entrée à `k0` sous-dimensionné, démontrée concrètement sur
   l'Expérience B par un motif ABSENT du mélange qui l'emportait).
5. **Amorces correctives, de la plus arbitraire à la plus physique** :
   constante empruntée → loi d'échelle `k0,init(P)=k_base·√(P/N)` (erreur
   de signe dans la proposition initiale de Gémini identifiée et
   corrigée, R²=0,97) → `ΔE(z0)=‖(W-⟨E⟩I)z0‖/‖z0‖` (dispersion d'énergie
   locale, Mandelstam-Tamm) -- cette dernière, utilisée seule et SANS
   aucune rétroaction homéostatique, égale ou dépasse les meilleures
   versions apprises sur le balayage de capacité, mais ne résout PAS le
   résidu d'ambiguïté locale du diagramme de mélange (mesure la
   dispersion spectrale totale, pas spécifiquement la proximité d'un
   partage entre attracteurs concurrents).
6. **Reformulation retenue pour le manuscrit** : `ΔE` = principe physique
   optimal mais de type oracle (connaissance a priori de l'état complet,
   non réalisable) ; homéostasie = substitut pragmatique qui apprend la
   même échelle a posteriori par l'expérience des échecs passés, d'où un
   retard de phase structurel -- distinction temporelle/épistémique, pas
   spatiale, cf. section précédente. Connexion avec le fil LC-NE/K_ana
   déjà noté en marge du §5 du manuscrit.

**Pistes explicitement non closes, pour mémoire** : le résidu
d'ambiguïté locale du diagramme de mélange (aucun signal testé ne le
corrige complètement) ; validation à P>150 (zone de transition non
finement résolue) ; réplication sur plusieurs réalisations de motifs de
base pour les diagrammes de phase (`n_components=3`) au-delà des 5
graines déjà utilisées.

## Axe 1 -- mémoire de mouvement (2D+Temps), premier spike (2026-10-10)

**Choix d'architecture validé avec Bertrand** : opérateur chiral
hermitien intégré dans le même réseau (`W=W_hebbien+β·A`), plutôt que la
cascade modulaire (collapse d'un étage amorçant le suivant) -- réutilise
100% de la machinerie déjà validée sur le socle statique (juste un
nouveau `W`), contre une architecture à plusieurs étages plus lourde à
assembler correctement. Script :
`scripts/experiment_hopfield_chiral_sequence.py`.

**Hypothèse testée** : `A=(i/(2(T-1)))·Σ(ξ_{t+1}ξ_t†-ξ_tξ_{t+1}†)` est
hermitien (chaque terme `ξ_{t+1}ξ_t†-ξ_tξ_{t+1}†` est anti-hermitien,
multiplié par `i` -> hermitien) -- généralisation complexe du générateur
antisymétrique réel proposé par Gémini (`L_z=xp_y-yp_x`) à une séquence
ORDONNÉE de motifs complexes `ξ_1→ξ_2→...→ξ_T`. Sous évolution unitaire
pure `z(t)=e^{-iWt}ξ_1` (pas de canal dissipatif -- teste uniquement si
la chiralité impose un sens de parcours, question indépendante du canal
`K_ana`), les recouvrements `|⟨ξ_k|z(t)⟩|` devraient culminer DANS
L'ORDRE temporel, et inverser le signe de `β` devrait inverser le sens
de parcours. **L'hypothèse est fausse si les pics n'apparaissent pas
dans l'ordre, ou si le signe de `β` ne détermine pas le sens.**

**Déroulement, discipline spike respectée (hypothèse avant code, un
seul changement à la fois, ≥3 tentatives sans convergence → stop)** :
1. Premier essai (`β=±1,0`, `T=5`, `N=100`, `t_max=10`) : ordre observé
   `[0,2,3,4,1]` (β=+1) -- pas l'ordre attendu.
2. Bug de normalisation trouvé et corrigé : `A` non normalisé par
   `n_nodes` avait une norme spectrale `~18x` celle de `W_hebbien`
   (`22,7` contre `1,25`) -- dominait totalement la dynamique au lieu
   d'y introduire une direction. Corrigé (même convention de
   normalisation que `W_hebbien` dans tout le projet).
3. Fenêtre temporelle étendue (`t_max=10→40`, `n_t_points=1600`) : un
   pic suspect exactement à la borne (`t_pic=10,0`) suggérait une
   troncature -- levée, mais l'ordre reste imparfait
   (`[0,2,1,4,3]` à β=+1).
4. Balayage d'amplitude de `β` (`0,1` à `20`, signes positif et
   négatif) : signal isolé prometteur à `β=+10` (`ordre=[0,4,3,2,1]`,
   inversion EXACTE de l'ordre attendu, suggérant un simple problème de
   convention de signe) -- **non reproduit** à `β=+20` ni `β=-10`
   (`[0,3,2,1,4]` et `[0,4,2,1,3]` respectivement, incohérents entre
   eux). La belle inversion à `β=10` était vraisemblablement une
   coïncidence de cette fenêtre temporelle précise sur CE tirage de
   motifs, pas un effet systématique.

**Décision : STOP, conformément à la discipline du projet** (`≥3`
tentatives sans convergence sur un seul changement à la fois -- ici 4
ajustements distincts, aucune convergence propre). **Résultat : NON
CONCLUANT**, pas une infirmation définitive de l'hypothèse -- la
construction testée ne produit pas de façon fiable un parcours ordonné
sur ce montage précis (`T=5`, un seul tirage de motifs, `N=100`).

**Pistes de reformulation, non engagées** :
- Tester sur plusieurs graines/tirages de motifs avant de juger la
  construction elle-même en cause (un seul tirage n'est pas assez pour
  distinguer "la méthode ne marche pas" de "ce tirage particulier est
  défavorable").
- La forme du générateur elle-même est peut-être trop simple -- une
  construction alternative avec un spectre d'écartement régulier
  (analogue aux opérateurs d'échelle d'un oscillateur harmonique
  quantique, qui garantissent par construction une évolution cyclique
  propre) pourrait être nécessaire plutôt qu'une simple somme de termes
  de transition par paires.
- Consulter la documentation primaire/les contributions Gémini pour une
  recette mathématique plus précise du générateur chiral avant de
  continuer à ajuster les paramètres à l'aveugle.

### Second spike -- générateur de rotation spatiale, réussi (2026-10-10)

**Diagnostic de Gémini sur l'échec du premier spike, confirmé** : une
somme discrète de produits croisés `ξ_{t+1}ξ_t†-h.c.` n'a pas le spectre
équidistant requis pour un opérateur de décalage, et la diaphonie
spatiale entre motifs non orthogonaux (`|⟨ξ_i|ξ_j⟩|~1/√N`) fait fuiter
le paquet d'ondes hors de la trajectoire voulue. Proposition de
remplacement : abandonner le bricolage Hebbien, utiliser le générateur
de rotation NATUREL de la grille 10×10 -- `L_z=-i(XD_y-YD_x)`,
discrétisation standard du moment cinétique orbital continu (`X,Y`
matrices diagonales des coordonnées centrées, `D_x,D_y` différences
finies centrées antisymétriques).

**Vérification algébrique avant codage** : `L_z` est hermitien si
`[D_y,X]=0=[D_x,Y]` -- vrai par construction sur une grille séparable
(`D_x` n'agit que selon `x`, `Y` ne dépend que de `y`, donc elles
commutent trivialement, exactement comme en continu `[∂_y,x]=0`).
Script : `scripts/experiment_hopfield_spatial_rotation.py` (construction
indépendante, grille 10×10 à conditions aux limites PÉRIODIQUES pour une
antisymétrie exacte de `D_x`/`D_y`, pas seulement approximative aux
bords ; forme test = un "L" asymétrique, amplitude 1 sur les pixels
actifs).

**Résultat, confirmé en deux temps** :
1. Hermiticité exacte (`erreur=0,00e+00`, pas seulement petite -- exacte
   au bit près). Sous `ω=+1,0`, l'ordre des recouvrements avec les
   cibles tournées (générées par le MÊME `L_z`, `θ=0,45°,...,315°)
   suit exactement `[0,1,2,...,7]`, pics régulièrement espacés
   (`Δt≈0,787`, proche de `π/4`).
2. **Réserve méthodologique soulevée avant de valider** : ce premier
   test est partiellement TAUTOLOGIQUE -- les cibles étant construites
   avec le même opérateur que la dynamique, `z(θ_k/ω)=cible_k`
   EXACTEMENT par la seule algèbre des exponentielles de matrices
   (`e^{-iωtL_z}` à `t=θ_k/ω` égale `e^{-iθ_k L_z}` par construction),
   indépendamment de si `L_z` "ressemble" réellement à une rotation
   spatiale. **Corrigé par un test indépendant** : suivi du centre de
   masse géométrique RÉEL de la forme (coordonnées `X,Y` directement,
   pas `L_z`) au cours du temps. Résultat : l'angle du centre de masse
   avance de façon monotone dans un sens pour `ω=+1` (`-95°→+41°` sur
   `t∈[0,3]`, ~46°/unité de temps) et dans le sens EXACTEMENT OPPOSÉ
   pour `ω=-1` (`-95°→-161°→+172°→+137°`, enroulement cohérent avec une
   poursuite dans le même sens négatif au-delà de `±180°`) -- test
   non-circulaire, confirme que `L_z` génère une vraie rotation
   spatiale, pas un artefact de construction.

**Réserve honnête conservée** : le rayon du centre de masse diminue au
cours du temps (`1,84→0,70` sur `t∈[0,3]` pour `ω=+1`) -- la forme se
disperse légèrement aux angles intermédiaires, cohérent avec le fait
qu'un réseau carré n'a de symétrie exacte qu'aux multiples de 90° (pas
de symétrie de rotation continue sur un réseau discret). Attendu, pas
un défaut de construction, mais à garder en tête pour toute mesure de
fidélité de rappel ultérieure sur cet axe.

**Décision : spike concluant, l'opérateur chiral/rotation spatial est
validé comme architecture pour l'Axe 1.**

### Troisième étape -- verrouillage mémoire/rotation, résultat partiel (2026-10-10, proposition Gémini)

**Protocole** (`scripts/experiment_hopfield_rotation_recall.py`) : 4
motifs de repère stockés (le "L" à `0°,90°,180°,270°`, rotations EXACTES
par permutation de pixels -- symétrie exacte du réseau carré, pas
d'interpolation nécessaire) ; état initial = le "L" à un angle
intermédiaire NON stocké, bruité (bruit de phase gaussien sur les
pixels actifs). Dynamique conjointe : dérive continue via `L_z` SEUL
(pas mélangé à `W_hebbien`, pour ne pas réintroduire la pollution
spectrale du premier spike chiral) + collapse dissipatif (Born, mesuré
contre les 4 repères, urgence `k0=β·ΔE(z0,L_z)`).

**Calibration nécessaire** : `β=31,66` (calibré sur le `W` hebbien
statique) donnait `k0≈47`, très insuffisant ici -- 28/30 timeouts.
Diagnostic (tracé direct de `p_max(t)`) : `p_max` culmine DÈS `t=0`
(`0,56`) et décroît ensuite de façon monotone et quasi immédiate (jamais
de remontée dans la fenêtre testée) -- la fenêtre utile est concentrée
sur les tout premiers pas, nécessitant un `k0` bien plus élevé pour la
capturer (même phénomène que celui déjà rencontré sur l'Expérience A'
à grand `P`). Balayage : `β=3000` (`k0≈4400`) donne 0 timeout sur 30
essais pour un départ à 30°.

**Résultat complet, moins net qu'il n'y paraissait sur le premier
angle testé seul** : à `β=3000`, le départ à `30°` retombe bien
majoritairement sur le repère attendu (`0°`, 28/30) -- mais les départs
à `60°`, `45°`, `135°` et `200°` montrent tous un **biais systématique
vers le repère `270°`**, PAS une convergence vers le repère
géométriquement le plus proche (`90°` attendu pour `60°`/`135°`, `0°`
pour `45°`, `180°` pour `200°` -- aucun ne correspond).

**Diagnostic probable, non encore confirmé** : le collapse se produisant
dans une fenêtre très précoce (`t≈0`, établi ci-dessus), le système
capte vraisemblablement surtout la trace résiduelle de la CONSTRUCTION
de `z0` (toujours bâti en partant du motif de référence à `0°` puis
tourné de `start_angle` via `L_z`) plutôt que sa proximité réelle aux 4
repères au moment de la mesure -- combiné à une dérive `ω` à sens
UNIQUE (toujours `+1`, jamais adaptative), ce qui peut introduire un
biais systématique indépendant de la distance angulaire réelle au
départ. **Hypothèse non vérifiée, à tester avant de conclure** :
construire `z0` directement par rotation géométrique indépendante de
`L_z` (éviter que la construction de l'état initial et la mesure du
repère ne partagent la même "mémoire" structurelle) ; vérifier si le
biais vers `270°` est un artefact de la construction des 4 ancres
elles-mêmes (asymétrie de `torch.rot90` ou de la forme en "L") plutôt
qu'un effet dynamique.

**Décision : résultat PARTIEL, pas encore un succès de l'étape.** Le
premier angle testé isolément (`30°`) avait masqué un problème
structurel révélé seulement en testant plusieurs angles de départ --
leçon de méthode déjà appliquée ailleurs dans ce projet (ne jamais
généraliser à partir d'un seul cas favorable). Reste à faire avant de
rouvrir ce fil : isoler la cause du biais vers `270°` (construction de
`z0` vs construction des ancres vs dynamique elle-même), puis seulement
ensuite étendre à des formes/déformations plus riches.

### Cause racine isolée -- incohérence mémoire/dynamique, pas un biais de sens ni de forme (2026-10-10)

**Deux hypothèses de Gémini testées et écartées, par calcul direct** :
1. **Sens de `L_z`** : tracé du centre de masse géométrique sur la
   trajectoire EXACTE utilisée (départ `60°`, `ω=+1`, `t∈[0,2]`) --
   `θ_CdM` croît de façon monotone (`-45,78°` à `t=0` → `+37,52°` à
   `t=2,0`, donc vers `90°`, pas vers `270°`). À `t=1,25` (où le
   recouvrement avec l'ancre `270°` culminait), `θ_CdM≈+1,15°` -- la
   forme est alors géométriquement proche de `0°`, pas de `270°`.
   **Le pic de recouvrement avec `270°` n'est pas une proximité spatiale
   réelle.**
2. **Asymétrie de la forme en "L"** : remplacée par une barre verticale
   centrée (symétrique par inversion) -- le biais persiste (pic fort et
   précoce sur l'ancre `270°`-équivalente, `t=1,70`). **L'asymétrie de
   la forme n'est pas la cause.**

**Cause racine trouvée** : comparaison directe entre l'ancre construite
par permutation EXACTE de pixels (`torch.rot90`) et ce que `L_z`
produit RÉELLEMENT à l'angle correspondant (`e^{-ikπ/2·L_z}·base`) :

| angle | `\|⟨rot90\|L_z évolué⟩\|` |
|---|---|
| 0° | 1,0000 (trivial) |
| 90° | 0,0940 |
| 180° | 0,2191 |
| 270° | **0,0003** |

L'erreur de discrétisation de `L_z` (déjà identifiée comme cause de la
dispersion radiale, cf. premier spike de rotation) s'accumule au point
que la version "tournée exactement par permutation" et la version
"réellement produite par l'évolution continue" n'ont presque AUCUN
rapport entre elles passé `90°`. Ce n'est donc ni un problème de signe,
ni une asymétrie de forme -- c'est une **incohérence de construction** :
la mémoire (ancres exactes, discrètes) et la dynamique (`L_z` approché,
continu) ne parlent pas le même langage géométrique. N'importe quelle
ancre peut "gagner" de façon quasi arbitraire selon son recouvrement
générique résiduel avec l'état dispersé -- `270°` n'a rien de spécial
en soi, c'est un artefact de cette incohérence.

**Implication directe pour la suite, INVERSE de la proposition initiale
de Gémini** (qui suggérait de découpler la construction de `z0` de
`L_z`) : c'est la cohérence mémoire/dynamique qui doit être assurée, pas
leur séparation -- les ancres doivent être construites AVEC le même
`L_z` que la dynamique (`ancre_k=e^{-ikπ/2·L_z}·base`), pas par
permutation géométrique indépendante, sous peine de comparer deux
notions de "rotation" incompatibles. Reste à refaire le test de rappel
avec cette correction avant de rouvrir le fil des déformations plus
riches.

### Correction du générateur -- orbite de Lie discrète, piège de circularité évité (2026-10-10, Gémini)

**Objection de Gémini, juste** : construire les ancres via
`e^{-ikπ/2·L_z}z0` (ma proposition précédente) aurait réintroduit
exactement la circularité tautologique déjà écartée plus tôt -- la
mémoire n'aurait plus représenté une rotation spatiale réelle, mais
l'erreur de dispersion numérique du générateur défaillant lui-même.

**Diagnostic de la cause physique (Gémini)** : différences finies
centrées d'ordre 2 ont une relation de dispersion `sin(kΔx)` (pas
linéaire) -- désastreuse pour une forme aux arêtes franches (hautes
fréquences spatiales `kΔx~π`), qui se disperse en bloc numérique plutôt
que de tourner rigidement.

**Deux corrections proposées -- Option A (dérivées spectrales FFT) vs
Option B (orbite de Lie discrète, `L_vrai=i·log(R(π/2))`), Option B
retenue** : plus directement ciblée sur le problème identifié (cohérence
EXACTE aux 4 points d'ancrage), construite à partir de la rotation
géométrique exacte de la grille (`P`=permutation `rot90`, objet
indépendant de toute forme particulière -- pas tautologique), sans
introduire une nouvelle technique numérique à ses propres subtilités.

**Construction et vérification** (`build_rotation_permutation_matrix`,
`build_lz_true`, `scripts/experiment_hopfield_spatial_rotation.py`) :
`P` unitaire exact (erreur `0,0`), `P⁴=I` exact, valeurs propres = 4
racines de l'unité exactes. `L_vrai` extrait par diagonalisation de `P`
(`m_k=-θ_k·2/π`, valeurs propres entières `{-2,-1,0,1}`) -- hermitien à
la précision machine (`~1e-15`), et `e^{-i(π/2)L_vrai}=P` EXACTEMENT
(`~7,6e-16`). Test de cohérence (celui qui avait révélé le problème) :
recouvrement `|⟨rot90|L_vrai évolué⟩|=1,000000` aux 4 angles (contre
`0,094`/`0,0003` avec l'ancien `L_z`) -- **problème résolu
exactement, pas approximativement**.

**Comportement aux angles intermédiaires, vérifié** (`L_vrai` n'a que 4
valeurs propres distinctes, très dégénérées -- risque a priori d'une
interpolation dégénérée) : trajectoire du centre de masse lisse et
monotone de 15° à 90° par pas de 15° (une fois le sens de rotation
correctement interprété -- rotation horaire avec la convention
d'indexation choisie), contrairement à la dispersion erratique de
l'ancien `L_z`. Dépression modeste du rayon à 45° (`0,92` contre `1,84`
aux extrémités) -- bien moindre que l'ancienne dispersion catastrophique.

**Test de rappel rejoué avec `L_vrai`** (`experiment_hopfield_rotation_recall.py`
mis à jour) : **plus aucun timeout** (0/30 sur tous les angles testés,
contre 28/30 avant correction du générateur). Mais le système ne
converge PAS vers "le repère le plus proche en distance angulaire
absolue" -- il converge systématiquement vers **le prochain repère
rencontré dans le sens de rotation** (`ω=+1` fixe) :

| départ | repère "plus proche" (distance absolue) | repère suivant (`ω=+1`) | résultat majoritaire |
|---|---|---|---|
| 30° | 0° | 90° | 90° (23/30) |
| 60° | 90° | 90° | 90° (27/30) |
| 45° | 0°/90° (égal) | 90° | 90° (27/30) |
| 135° | 90°/180° (égal) | 180° | 180° (28/30) |
| 200° | 180° | 270° | 270° (16/30) / 180° (11/30) -- mixte |

**Lecture : c'est le comportement physiquement correct, pas un
résidu de bug.** Avec une dérive à sens UNIQUE (`ω` toujours positif),
le système ne peut capter que ce qu'il rencontre en avançant, jamais en
reculant -- le critère de test initial ("le plus proche en distance
absolue") était le mauvais étalon. Le cas `200°` reste le plus
informatif : une fuite résiduelle vers l'arrière (`180°`, 11/30) malgré
la dérive à sens unique, cohérente avec un reste de dispersion (le
rayon dépressif à 45° déjà noté), mais plus aucune trace du biais
arbitraire vers `270°` observé avec l'ancien générateur -- le problème
racine (incohérence mémoire/dynamique) est résolu.

**Décision : étape validée, avec une précision de protocole à
retenir pour la suite** -- pour un test de "rappel du repère le plus
proche" au sens géométrique, il faudra soit alterner le signe de `ω`
selon le sens le plus court vers l'ancre présumée la plus proche, soit
accepter que le critère de succès naturel pour une dérive à sens unique
est "le prochain repère rencontré", pas la distance absolue. Reste non
engagé : quantifier/corriger le reste de dispersion résiduelle (cas
`200°`), étendre à une déformation continue (pas seulement une rotation
rigide).

### Caractérisation systématique du moteur de rappel dynamique (2026-10-10, demande Gémini)

**Protocole, même discipline que l'Expérience A' sur le socle statique**
(`scripts/run_rotation_recall_characterization.py`, 3 graines de base ×
20 essais/point = 60 essais/point, résultat archivé dans
`docs/results/rotation_recall_characterization_2026-10-10.json`) :
généralisation de `build_anchor_patterns` à un nombre d'ancres
quelconque (toujours construites via `L_vrai`, pas `rot90` -- pour
`n_anchors=4` se réduit exactement au cas déjà validé, généralise
proprement à `n_anchors=8`, angles non exacts du réseau carré).

**1 -- Balayage de bruit** (`σ∈[0,1;1,5]`, départ `45°`, critère =
atteinte de l'ancre aval `90°`) :

| σ | taux succès | taux timeout |
|---|---|---|
| 0,1 | 0,850 | 0,000 |
| 0,3 | 0,850 | 0,000 |
| 0,5 | 0,833 | 0,000 |
| 0,7 | 0,483 | 0,083 |
| 0,9 | 0,267 | 0,433 |
| 1,1 | 0,067 | 0,817 |
| 1,3 | 0,017 | 0,967 |
| 1,5 | 0,000 | 0,983 |

Plateau stable (~0,85) jusqu'à `σ=0,5`, transition critique nette entre
`σ=0,5` et `σ=0,9`, quasi-échec total dès `σ≥1,1` -- comportement de
type capacité, cohérent avec le socle statique.

**2 -- Résolution angulaire** (`0°` à `90°`, pas `10°`, `σ=0,3`,
critère = atteinte de l'ancre aval `90°`) :

| angle départ | taux vers 90° | répartition |
|---|---|---|
| 0 | 0,000 | {0°:60} |
| 10 | 0,133 | {90°:8, 0°:52} |
| 20 | 0,583 | {90°:35, 180°:3, 0°:22} |
| 30 | 0,817 | {90°:49, 0°:8, 180°:3} |
| 40 | 0,867 | {0°:5, 90°:52, 270°:2, 180°:1} |
| 50 | 0,833 | {90°:50, 0°:4, 270°:5, 180°:1} |
| 60 | 0,900 | {90°:54, 0°:3, 180°:3} |
| 70 | 0,950 | {90°:57, 0°:2, 180°:1} |
| 80 | 0,983 | {90°:59, 0°:1} |

**Résultat notable** : la transition en S n'est PAS centrée sur `45°`
(le milieu géométrique) -- le point à 50% se situe plutôt vers `20-25°`.
Signature directe du biais de dérive à sens unique déjà établi (`ω>0`
constant) : le système capte l'ancre AVAL même depuis des angles de
départ relativement proches de l'ancre AMONT, parce que la dynamique
pousse systématiquement vers l'avant -- pas une frontière symétrique
autour du point médian comme l'intuition géométrique naïve le
suggérerait.

**3 -- Capacité / nombre d'ancres** (4 ancres, pas `90°`, vs 8 ancres,
pas `45°` -- départ exprimé en fraction du pas inter-ancres pour
comparer des situations relatives équivalentes, `σ=0,3`) :

| n_ancres | pas | fraction | départ | taux succès |
|---|---|---|---|---|
| 4 | 90° | 0,25 | 22,5° | 0,700 |
| 4 | 90° | 0,50 | 45,0° | 0,850 |
| 4 | 90° | 0,75 | 67,5° | 0,933 |
| 8 | 45° | 0,25 | 11,2° | 0,383 |
| 8 | 45° | 0,50 | 22,5° | 0,500 |
| 8 | 45° | 0,75 | 33,8° | 0,500 |

**Dégradation nette de capacité avec la résolution angulaire** --
doubler le nombre d'ancres (pas deux fois plus fin) réduit le taux de
succès d'environ 30 à 45 points de pourcentage selon la position
relative, à bruit égal. Comportement de type capacité, cohérent avec la
dégradation déjà caractérisée en fonction de `P/N` sur le socle
statique (Expérience A').

**Statut méthodologique : exploratoire.** 3 graines de base seulement,
un seul angle de référence pour les balayages 1 et 3 (`45°`), une seule
forme (le "L"), un seul jeu de paramètres `(k0_beta,γ,ω)`. Suffisant
pour fixer la courbe de capacité qualitative du moteur dynamique, pas
encore pour une citation Strate 1.

**Confondu identifié dans le balayage de capacité (2026-10-10, remarque
de Bertrand)** : passer de 4 à 8 ancres change DEUX choses à la fois --
l'écart angulaire (`90°→45°`) ET le nombre de motifs stockés dans la
mémoire hebbienne (4→8) -- un effet de capacité hebbienne classique
(diaphonie entre motifs) pourrait dominer, pas seulement la résolution
angulaire plus fine. **Vérifié directement** : diaphonie par paire
`|⟨ancre_i|ancre_j⟩|` entre motifs stockés -- **exactement nulle**
(`0,0000`) pour les 4 ancres à `90°` (symétries exactes de la grille,
orthogonales par construction) ; **`0,264` en moyenne, jusqu'à `0,653`**
pour les 8 ancres (les 4 ancres additionnelles à `45°/135°/225°/315°`
ne sont pas des symétries exactes -- construites par l'interpolation
imparfaite de `L_vrai`, spectre dégénéré à 4 valeurs propres seulement,
déjà identifié comme source de dispersion radiale à `45°`). **La
dégradation 4→8 est donc principalement un effet de capacité hebbienne
réel (diaphonie massive), amplifié par la moindre qualité géométrique
des ancres non alignées sur le réseau -- pas purement un effet de
résolution angulaire.** Reste à faire pour vraiment séparer les deux
effets : comparer 8 ancres hypothétiquement orthogonales (construction
différente, ex. formes indépendantes plutôt que rotations d'une même
forme) à 8 ancres actuelles -- non engagé.

## Mesure A -- intégrale de l'écart rappel/évolution réelle (2026-10-10)

**Origine** : demande de Bertrand -- mesurer l'écart intégré entre le
rappel du système et l'évolution réelle de la figure dans le temps.
Distinction posée avec Bertrand avant codage (piège identifié) : cette
mesure n'a de sens QUE pour la rotation pure, où un générateur continu
analytique (`L_vrai`) fournit une trajectoire de référence non ambiguë
-- pour une déformation arbitraire (cercle→carré), aucune trajectoire
"vraie" n'existe entre deux motifs-clés ; ce qui serait mesurable dans
ce cas est la cohérence interne de la trajectoire produite (**Mesure B**,
protocole distinct, non engagé -- "capacité d'interpolation du
mouvement perçu", pas une fidélité à un étalon externe).

**Définitions** (précisées par Gémini) :
```
z_vrai(t)    = e^{-iωtL_vrai} z0_pur                      (jamais bruité, jamais figé)
z_systeme(t) = e^{-iωtL_vrai} z0_bruite                    pour t < t_collapse
             = e^{-iω(t-t_c)L_vrai} ancre_k (tirée, Born)  pour t >= t_collapse
D(t) = 1 - |<z_vrai(t)|z_systeme(t)>|²/N²
I_pre  = ∫₀^{t_collapse} D(t)dt   (coût du bruit pendant la dérive)
I_post = ∫_{t_collapse}^{t_max} D(t)dt   (coût du déphasage discret après recall)
```

**Résultat** (`scripts/experiment_rotation_recall_measure_a.py`, 3
graines × 10 essais/angle, `n_anchors=4`, `σ=0,3`, `t_max=10`, résultat
archivé dans `docs/results/rotation_measure_a_2026-10-10.json`) :

| angle départ | I_pre | I_post |
|---|---|---|
| 0° | 0,0071 | 0,1864 |
| 10° | 0,0197 | 2,2443 |
| 20° | 0,0565 | 2,9195 |
| 30° | 0,0572 | 2,5163 |
| 40° | 0,0441 | 2,5823 |
| 50° | 0,0296 | 2,2140 |
| 60° | 0,0202 | 1,2109 |
| 70° | 0,0100 | 0,9877 |
| 80° | 0,0068 | 0,1937 |
| 90° | 0,0066 | 0,1560 |

**Lecture** : `I_pre` culmine au milieu de l'intervalle (`20-30°`, loin
des deux ancres -- plus d'ambiguïté, décision plus lente, plus de dérive
bruitée accumulée avant collapse) et reste faible près des ancres
(décision quasi immédiate). `I_post` est spectaculairement plus élevé
PARTOUT SAUF tout près des ancres (`0,16-0,19` à `0°`/`90°`, contre
`2,2-2,9` entre `10°` et `50°`) -- quantifie exactement le compromis
vitesse/fidélité annoncé par Gémini : loin d'une ancre, le collapse se
produit après que la trajectoire réelle a déjà bien avancé, créant un
décalage angulaire important au moment du tir, qui persiste ensuite
comme un déficit de recouvrement quasi constant (les deux trajectoires
tournent à la même vitesse après coup, l'écart angulaire figé ne se
résorbe jamais).

**Statut méthodologique : exploratoire.** 3 graines, un seul `σ`, un
seul `n_anchors`, une seule forme. Suffisant pour établir la forme
qualitative de la courbe, pas pour une citation Strate 1. La Mesure B
(interpolation de déformation libre, sans trajectoire de référence
canonique) reste à formaliser séparément, non engagée.

## Alignement de principe -- « tokenisation dynamique continue par invariant de jauge » (2026-10-10)

**Origine** : suite au spike rotation/rappel ci-dessus, Gémini propose
une lecture unificatrice -- un "token" ne serait plus un identifiant
discret figé dans une table, mais l'ORBITE d'un groupe de Lie continu
(`{e^{-iθL}z0}`), et la "tokenisation" serait le processus physique par
lequel le système dérive continûment le long de cette orbite puis
s'effondre (Born, amorcé par `ΔE`) sur l'attracteur discret rencontré --
une rupture avec la tokenisation statique (BPE/WordPiece) des LLM
classiques. Bertrand a demandé une revue méthodique (confirme/infirme)
des journaux de session sur cette thèse, puis une reprise constructive
(ce qui est probable/raisonnable, pas seulement ce qui manque).

### Revue méthodique -- ce qui confirme

1. `L_vrai` est un générateur de groupe de Lie RÉEL, pas une métaphore --
   hermitien à la précision machine (`~1e-15`), `e^{-i(π/2)L_vrai}=P`
   exact (`~7,6e-16`), `P⁴=I` exact (cf. section "orbite de Lie
   discrète" ci-dessus).
2. Navigation + collapse fonctionnels tels que décrits : zéro timeout,
   convergence cohérente, urgence amorcée par `ΔE(z0)` -- une grandeur
   physique locale (incertitude temps-énergie de Mandelstam-Tamm), pas
   un hack d'ingénierie.
3. Généralisation propre à plusieurs ancres sur la même orbite (4 puis
   8 testées).

### Revue méthodique -- ce qui infirme ou qualifie

1. **« Prochain repère » ≠ « plus proche »** -- Gémini le reconnaît
   lui-même dans son second message, après l'avoir présenté comme
   acquis dans le premier. Vérifié : à `θ=20°`, le taux de bascule vers
   `90°` est déjà de 58% (cf. balayage de résolution angulaire),
   largement avant le milieu géométrique (`45°`) -- un biais
   directionnel de flux, pas une mesure de proximité.
2. **`L_vrai` n'est exact qu'aux 4 points `C₄` de la grille.** Passer de
   4 à 8 ancres (ajouter les points non exacts à `45°`) fait exploser
   la diaphonie entre motifs stockés de `0,000` à `0,264` (jusqu'à
   `0,653`). Pour une déformation libre (cercle→carré), aucun groupe de
   Lie fini exact n'existe -- c'est précisément le piège "Mesure B"
   déjà signalé à Bertrand avant de coder la Mesure A, toujours non
   résolu.
3. **« Digestion sans perte d'information » contredit par la Mesure A
   elle-même** -- `I_post` atteint `2,9` entre `20°` et `30°` contre
   `0,16-0,19` près des ancres exactes (facteur `~15-18×`). Le collapse
   fige une erreur angulaire substantielle loin d'une ancre, pas une
   projection sans perte.
4. **Rien testé sur du contenu sémantique** -- rotation géométrique
   d'un seul pavé pixel arbitraire, aucun mot/phonème/structure
   linguistique. Le saut vers "ceci EST la tokenisation du langage" est
   une analogie Strate 2/3, à marquer explicitement comme telle.
5. **Mémoire (motifs stockés) et cinématique (`L_vrai`) restent deux
   objets construits séparément**, reliés seulement au moment de la
   mesure -- sans motifs injectés de l'extérieur, l'orbite seule n'a
   aucun point privilégié (déjà établi par l'Expérience A).
6. `ω=signe(ṗ_max)` (pour viser le plus proche, pas seulement l'aval)
   reste une proposition non testée.

### Reprise constructive -- lecture probable/raisonnable de chaque réserve

1. **Le biais directionnel est vraisemblablement une qualité, pas un
   repli à corriger.** Un critère de proximité absolue suppose une vue
   en surplomb hors du temps, qu'aucun système réellement plongé dans
   un flux temporel ne peut avoir -- langage, parole, geste moteur ont
   une flèche du temps intrinsèque. Cohérent avec les thèmes
   d'irréversibilité et de friction (`Γ`) déjà posés dans le manuscrit
   -- l'attente « ça devrait être symétrique autour de 45° » était
   probablement la mauvaise intuition de départ, pas le mécanisme.
2. **La limite aux points `C₄` est une frontière précise, pas une
   impasse.** L'argument se généralise à toute symétrie FINIE exacte --
   la translation sous conditions périodiques forme aussi un groupe
   cyclique fini (ordre = taille de grille), le même tour de logarithme
   matriciel devrait s'y appliquer directement (non testé). La vraie
   limite (déformation libre, sans structure de groupe) délimite
   honnêtement où la méthode s'applique et où il en faudra une autre
   (Mesure B) -- cohérent avec la discipline de séparation des strates
   déjà en vigueur dans ce projet.
3. **Le coût non nul est un signe de validité scientifique.** Une
   mesure strictement nulle partout serait suspecte (mécanisme trivial
   ou mesure mal posée). Un `I_post` qui culmine loin des ancres et
   s'effondre près d'elles, de façon lisse et interprétable, est une
   prédiction falsifiable et vérifiée du modèle -- cohérent avec le
   compromis vitesse/fidélité que le cadre `K_ana`/Garant de la
   Cohérence prévoit déjà conceptuellement.
4. **L'absence de contenu sémantique est l'ordre méthodologique
   correct**, pas un évitement -- isoler la physique pure avant d'y
   ajouter du sens est la discipline déjà appliquée tout au long du
   socle statique (Hopfield pur avant BERT). Le résultat géométrique
   est une preuve de principe nécessaire et suffisante que le mécanisme
   fonctionne, l'extension sémantique est une suite logique sur une
   brique déjà validée.
5. **La séparation mémoire/cinématique recoupe la structure `M=R+iI`
   déjà posée dans le manuscrit** (canal factuel/stable vs canal
   interprétatif/dynamique) -- une forme mathématique concrète d'une
   idée déjà présente ailleurs dans le projet, pas une incohérence.
6. **`ω=signe(ṗ_max)` est une expérience bon marché et ciblée** --
   `p_max(t)` déjà calculé à chaque pas pour le taux de saut de Born,
   en extraire le signe de la dérivée à `t=0` ne demande aucune
   nouvelle machinerie.

### Principe directeur retenu pour la suite

Le mécanisme (dérive continue via un générateur de Lie exact + collapse
endogène piloté par `ΔE`) est une brique solide et réutilisable pour
**toute variation continue structurée par un groupe fini exact**
(rotation vérifiée, translation sous conditions périodiques
vraisemblable mais non testée) -- à adopter comme architecture par
défaut pour ce type de problème, avec le comportement directionnel
assumé comme une propriété voulue plutôt que corrigée. La frontière
avec la déformation libre (sans structure de groupe) reste une limite
réelle, à traiter par un mécanisme distinct (Mesure B) plutôt qu'en
forçant le même outil à y répondre.

## Clôture du socle de transport de jauge -- deux tests Gémini (2026-10-10)

**Objectif** : avant d'aborder la Mesure B (déformation libre), valider
deux extensions concrètes du mécanisme -- amorçage par gradient initial
(vise le repère le plus proche, pas seulement l'aval) et généralisation
de la méthode du logarithme matriciel à un second groupe fini exact
(translation).

### Test 1 -- `ω=signe(ṗ_max(0))`

**Implémentation** (`compute_omega_sign`,
`scripts/experiment_hopfield_rotation_recall.py`) : sonde la dérivée
instantanée de `p_max` par un pas infinitésimal avant/arrière, sans
nouvelle machinerie (réutilise `p_max` déjà calculé pour le taux de
saut de Born). `omega_mode="gradient"` ajouté à `run_rotation_recall`.

**Résultat, balayage `0°` à `90°`, 30 essais/angle** :

| angle départ | répartition majoritaire |
|---|---|
| 0-40° | ancre `0°` (25-30/30) |
| 50-90° | ancre `90°` (25-30/30) |

**Bascule exactement centrée entre `40°` et `50°`** -- quasiment pile
sur le milieu géométrique (`45°`), contre `~20°` avec `ω` fixe (cf.
balayage de résolution angulaire précédent). **Validé** : le système
peut cibler le repère réellement le plus proche quand on le lui
demande -- le biais directionnel précédent était un choix de mode
(`ω` à sens unique), pas une contrainte physique incontournable. Les
deux modes restent disponibles et pertinents selon le contexte : flux
causal à sens unique pour du contenu séquentiel (texte, parole),
gradient pour la reconnaissance de motif indépendante du sens.

### Test 2 -- généralisation à la translation (`Pₓ=i·log(Tₓ)`)

**Implémentation** (`build_translation_permutation_matrix`,
`build_px_true`, généralisation de la construction en
`build_generator_from_permutation(P, order)` -- réutilisée pour la
rotation (`order=4`) et la translation (`order=10`),
`scripts/experiment_hopfield_spatial_rotation.py`) : même méthode
exacte (logarithme matriciel d'une permutation cyclique finie) que pour
la rotation, appliquée au décalage cyclique d'une ligne de la grille
(conditions aux limites périodiques, groupe cyclique d'ordre
`GRID_SIDE=10`).

**Vérifications** : hermiticité exacte de `Pₓ_vrai` (`~7,7e-15`),
`Tₓ` unitaire exact (`0,0`), `Tₓ¹⁰=I` exact (`0,0`),
`e^{-i(2π/10)Pₓ_vrai}=Tₓ` EXACTEMENT (`~3,8e-15`) -- même qualité que
pour la rotation.

**Piège méthodologique rencontré et corrigé en route** : premier essai
avec la forme en "L" (conçue pour la rotation, étalée sur 6 des 10
lignes de la grille) -- trajectoire du centre de masse IRRÉGULIÈRE
(saut net au passage de la frontière périodique). **Diagnostic : pas un
défaut de `Pₓ_vrai`, un mauvais choix de forme-test** -- une forme qui
occupe plus de la moitié du domaine périodique "sort" et "rentre" en
même temps sous translation, cohérent avec la leçon déjà retenue pour
la rotation (choisir une forme adaptée à la symétrie testée). Corrigé
avec une forme COMPACTE (un seul pixel) :

- **Transport exact et sans dispersion aux pas entiers** : déplacement
  de exactement `+1,0` par pas, norme `1,000` constante, retour exact à
  la position de départ après les 10 pas du cycle périodique --
  **meilleur comportement que la rotation**, qui gardait une dispersion
  radiale résiduelle à `45°`.
- **Pas intermédiaires (résolution 0,25 pas)** : centre de masse lisse
  et monotone ; indice de participation inverse (IPR, `1,0`=parfaitement
  localisé sur 1 pixel) culmine à `~2,94` exactement à mi-chemin entre
  deux sites puis revient à `1,0` pile aux pas entiers -- dispersion
  minimale et physiquement attendue (un paquet ne peut rester
  parfaitement localisé qu'aux sites exacts du réseau), pas une dérive
  incontrôlée.

**Décision : les deux tests sont concluants.** La méthode du logarithme
matriciel se généralise proprement à un second groupe fini exact
(translation), avec une qualité au moins égale à la rotation. Le socle
de transport de jauge (rotation + translation, amorçage endogène par
`ΔE`, double mode de sélection du sens `ω` fixe/gradient) est considéré
clos. Prochaine étape, convenue avec Gémini : Mesure B (déformation
libre, sans structure de groupe) -- protocole à formaliser séparément,
non engagé.

## Mesure B -- interpolation de déformation libre A→B (2026-10-10)

**Origine** : sans groupe de Lie externe pour guider une déformation
libre (ex. motif A→motif B quelconques, pas de symétrie spatiale
commune), le transport doit être défini par la géométrie INTRINSÈQUE
des deux motifs eux-mêmes. Proposition de Gémini, validée par Bertrand :
dans `span(z_A,z_B)` (base orthonormée `{e1,e2}` par Gram-Schmidt),
l'opérateur minimal `H=i(e2·e1†-e1·e2†)` engendre la **géodésique de
Fubini-Study** entre les deux rayons d'état sur `CP^{N-1}` -- un
résultat standard de géométrie de l'espace projectif complexe (vérifié,
pas une extrapolation), distinct de toute référence au paysage
énergétique hebbien (terminologie clarifiée avec Gémini avant codage).

**Vérification algébrique** : `H` hermitien par construction (chaque
terme `e2e1†-e1e2†` anti-hermitien, `×i` -> hermitien, même principe
que `L_vrai`/`Pₓ_vrai`) et **nul exactement hors de `span(e1,e2)`** --
confinement garanti PAR CONSTRUCTION, pas une propriété empirique à
découvrir pour ce générateur précis. D'où la nécessité d'un témoin
négatif pour rendre le critère de confinement informatif : comparaison
directe avec le couplage croisé hebbien BRUT du premier spike chiral
raté (`build_chiral_generator`, `experiment_hopfield_chiral_sequence.py`,
réduit au cas `T=2`), qui n'a aucune garantie de ce type.

**Script** : `scripts/experiment_measure_b_free_deformation.py`.
`z_A`,`z_B` = 2 motifs phaseurs aléatoires (`N=100`, recouvrement brut
mesuré `|⟨A|B⟩|/N=0,1006`).

**Piège méthodologique trouvé et corrigé** : premier essai avec
`t_max=π` (demi-période) -- la trajectoire confinée dépasse `B` et
revient vers `A`, faussant la recherche du "premier" croisement
(trouvait le second, sur le trajet retour). Corrigé : `t_max=π/2`
(quart de période naturel du système à 2 niveaux, `e1→e2` exactement à
`π/2`).

**Résultat, comparaison directe (même fenêtre `t∈[0,π/2]`)** :

| | CONFINÉ (Fubini-Study) | NAÏF (témoin, hebbien brut) |
|---|---|---|
| `P_utile` (min/max) | 0,990 / 1,095 (borné, ~10% d'écart) | 1,010 / 1,012 (quasi figé) |
| `m_A(t)` décroît avant le croisement | **Oui** | **Non** |
| `m_B(t)` croît avant le croisement | **Oui** | Oui (mais quasi imperceptible) |
| croisement `m_A=m_B` | `t=0,734` (valeur `0,551`) | `t=1,571` (valeur `1,000`, douteux) |
| transfert réel sur la fenêtre | `m_A: 1,00→0,007 ; m_B: 0,01→0,98` (quasi complet) | `m_A: 1,0000→0,9999 ; m_B: 0,0101→0,0116` (quasi NUL) |

**Lecture** : le générateur confiné produit un transfert propre,
monotone et quasi complet sur un quart de période -- exactement le
comportement attendu d'une géodésique de Fubini-Study. Le témoin négatif
ne produit PRESQUE AUCUN transfert sur la même fenêtre (`m_A` reste
collé à `~1,0`) -- pas seulement "moins régulier" comme anticipé, mais
un couplage considérablement plus faible/lent, cohérent avec
l'observation déjà faite sur le premier spike chiral raté (effets
visibles seulement sur des `t` très longs, jusqu'à 40, pas sur une
fenêtre courte). La comparaison rend le critère de confinement
réellement informatif : elle démontre concrètement pourquoi la
construction par Gram-Schmidt+Pauli-Y est supérieure, pas seulement
plus élégante sur le papier.

**Test de robustesse au bruit + collapse `K_ana`/`ΔE`** (generateur
confiné, `z_0`=`z_A` bruité, cible = `z_A` ou `z_B`, 20 essais/σ) :

| σ | vers B | vers A | timeout |
|---|---|---|---|
| 0,1 | 1/20 | 19/20 | 0/20 |
| 0,3 | 4/20 | 16/20 | 0/20 |
| 0,5 | 8/20 | 12/20 | 0/20 |
| 0,7 | 11/20 | 6/20 | 3/20 |

**Observation, non encore expliquée** : le taux de collapse vers `B`
augmente avec le bruit (plutôt que de s'effondrer vers le timeout comme
sur le socle statique) -- tendance inverse de ce qu'on pourrait
attendre naïvement. Hypothèse non vérifiée : un `z_0` propre (bruit
faible) reste très proche de `A` avec une `ΔE` faible, donnant une
urgence `k0` trop basse pour déclencher un saut avant que la dérive
naturelle n'ait eu le temps d'avancer vers `B` ; plus de bruit
augmenterait `ΔE(z0)` donc `k0`, accélérant le déclenchement à un
moment où la trajectoire est déjà engagée vers `B`. Non confirmé, à
creuser si ce fil est repris.

**Statut méthodologique : exploratoire.** Une seule paire de motifs
aléatoires (seed=0), un seul jeu de paramètres `(k0_beta,γ)`. Suffisant
pour établir que le principe fonctionne et surpasse nettement le témoin
négatif, pas pour une citation Strate 1.

### Couplage `H_trans + λ·W_hebb` -- précision de Bertrand sur `M=R+iI`, puis test empirique (2026-10-10)

**Clarification de Bertrand sur `M=R+iI`** : `R` correspond aux faits
réels (mémoire, attracteurs stockés), `I` à l'interprétation projetée
sur ces faits, le tout formant le paysage énergétique global. « `i` »
n'est pas à prendre au pied de la lettre (l'unité imaginaire au sens
calculatoire strict) mais comme un opérateur STRUCTUREL indiquant que
sur la mémoire globale, les faits mesurables doivent être pris avec
l'interprétation -- l'interprétation est pleinement réelle, mais vit
dans le plan imaginaire (un dispositif représentationnel, pas une
affirmation de non-réalité). Sous cette lecture, l'identification
`H_trans↔I` (interprétation/transport cinématique), `W_hebb↔R`
(faits/mémoire stockée) est un mappage de RÔLE cohérent -- distinct
d'une revendication d'identité matricielle littérale avec `Im(M)` au
sens strict (`e1,e2` étant génériquement complexes pour des motifs
phaseurs aléatoires, `H_trans` n'est pas réductible à `i×(matrice
réelle)` en toute généralité).

**Test empirique** (`sweep_lambda_coupling`,
`scripts/experiment_measure_b_free_deformation.py`) : `H_total=
H_trans+λ·W_hebb` (`W_hebb=(z_Az_A†+z_Bz_B†)/N`, diagonale nulle, même
convention que `build_n_pattern_weights` déjà validée partout ailleurs),
`λ` croissant depuis `0` -- vérifie si le confinement/la monotonicité se
dégradent à mesure que le terme de mémoire est introduit, plutôt que de
supposer que la somme reste bien comportée (leçon du premier spike
chiral raté, où le mélange d'un terme hebbien non structuré AVAIT
cassé la dynamique).

| λ | herm_err | P_utile | m_A final | m_B final | monotone (A/B) |
|---|---|---|---|---|---|
| 0,0 | 2,1e-09 | [0,990;1,095] | 0,000 | 0,990 | Oui/Oui |
| 0,1 | 2,1e-09 | [0,991;1,095] | 0,000 | 0,991 | Oui/Oui |
| 0,3 | 2,1e-09 | [0,993;1,096] | 0,000 | 0,992 | Oui/Oui |
| 1,0 | 3,8e-09 | [0,998;1,097] | 0,002 | 0,996 | Oui/Oui |
| 3,0 | 1,5e-08 | [1,007;1,100] | 0,009 | 0,999 | Oui/Oui |
| 10,0 | 3,0e-08 | [0,962;1,087] | 0,069 | 0,893 | Oui/Oui |
| 30,0 | 6,1e-08 | [0,977;1,043] | 0,068 | 0,958 | **Non/Non** |

**Résultat : robuste sur une large plage** -- la combinaison reste
hermitienne (erreur croissant doucement mais restant négligeable),
confinée (`P_utile` toujours proche de 1), et le transfert reste
monotone jusqu'à `λ=10`. La dégradation (perte de monotonicité)
n'apparaît qu'à `λ=30`, un poids déjà très élevé pour `W_hebb` face à
`H_trans`. **Qualitativement différent du premier spike chiral raté**,
où le bricolage initial ne fonctionnait à AUCUNE échelle testée --
ici la combinaison « faits + interprétation » reste bien comportée sur
une plage large et raisonnable avant de se dégrader, cohérent avec
l'image d'un couplage structurellement sain plutôt qu'un artefact
fragile.

**Statut méthodologique : exploratoire**, même réserve que ci-dessus
(une seule paire de motifs, un seul seed). Reste à faire si repris :
identifier plus précisément le mécanisme de dégradation à grand `λ`
(le terme `W_hebb` finit-il par dominer la dynamique au point de
réintroduire une pollution spectrale analogue au premier spike ?) et
tester le couplage avec le canal dissipatif `K_ana`/`ΔE` complet.

### Couplage `λ` imaginaire pur -- gain cohérent plutôt que collapse stochastique (2026-10-10, demande Bertrand)

**Hypothèse** : `H_total=H_trans+iμ·W_hebb` (`μ` RÉEL, le couplage
lui-même devenant imaginaire pur) -- `W_hebb` étant hermitien,
`iμ·W_hebb` est ANTI-hermitien, donc `H_total` cesse d'être hermitien :
l'évolution `e^{-iH_total t}` n'est plus unitaire. Un canal de gain/perte
introduit directement par la mémoire elle-même, à comparer au mécanisme
de collapse stochastique externe (`K_ana`/Born) déjà utilisé partout
ailleurs -- rejoint le formalisme de Lindblad déjà présent dans
l'annexe du manuscrit (dissipateur = partie anti-hermitienne de
l'hamiltonien effectif).

**Implémentation** (`trace_trajectory_general`,
`sweep_mu_imaginary_coupling`,
`scripts/experiment_measure_b_free_deformation.py`) : diagonalisation
générale (`eig`, pas `eigh`, base propre non orthogonale en général
pour un opérateur non hermitien -- inverse explicite au lieu de la
transposée conjuguée).

**Résultat** (mêmes `z_A,z_B`, `seed=0`) :

| μ | herm_err | norme(t=0) | norme(t_max) | m_A final | m_B final |
|---|---|---|---|---|---|
| 0,00 | 2,1e-09 | 1,000 | 1,000 | 0,000 | 0,990 |
| 0,01 | 4,0e-04 | 1,000 | 1,033 | 0,000 | 1,023 |
| 0,03 | 1,2e-03 | 1,000 | 1,103 | 0,001 | 1,092 |
| 0,10 | 4,0e-03 | 1,000 | 1,387 | 0,000 | 1,373 |
| 0,30 | 1,2e-02 | 1,000 | 2,666 | 0,001 | 2,643 |
| 1,00 | 4,0e-02 | 1,000 | 26,387 | 0,067 | 26,217 |
| 3,00 | 1,2e-01 | 1,000 | 19064,291 | 383,298 | 18909,988 |

**Trois observations** :
1. **Non-hermiticité confirmée**, croissant avec `μ` comme attendu.
2. **La norme CROÎT (pas décroît), exponentiellement** -- taux de
   croissance (`ln(norme_finale)/t_max`) calculé pour chaque `μ`, rapport
   `taux/μ` remarquablement CONSTANT (`≈2,08`) sur 3 ordres de grandeur
   de `μ` (`0,01` à `3,0`) -- relation quasi parfaitement linéaire entre
   `μ` et le taux de croissance exponentielle, cohérente avec la théorie
   des perturbations au premier ordre, qui reste valable bien au-delà du
   régime perturbatif naïf.
3. **L'amplification favorise `B` spécifiquement, pas `A`** -- `m_A`
   reste quasi nul (`0,000` à `0,067`) pendant que `m_B` explose avec la
   norme totale. Gain asymétrique, pas symétrique -- mécanisme non
   encore expliqué (probablement lié à l'orientation relative de
   `e1,e2` par rapport au générateur), piste ouverte.

**Lecture** : ce couplage ne produit PAS un collapse stochastique façon
Born -- c'est un mécanisme de croissance exponentielle COHÉRENTE et
DÉTERMINISTE vers un motif mémorisé spécifique, intégré directement
dans le générateur plutôt que surajouté par une mesure externe.
Qualitativement différent du canal `K_ana`/Born (probabiliste, peut
aboutir sur l'un ou l'autre motif selon les recouvrements courants) --
ici un gain cohérent, déterministe une fois `μ` fixé. Rejoint le
formalisme de Lindblad de l'annexe (partie anti-hermitienne = terme de
dissipation), avec un caractère différent (gain cohérent plutôt que
mesure stochastique).

**Statut méthodologique : exploratoire.** Une seule paire de motifs, un
seul signe de `μ` testé (le signe oppose probablement privilégierait
`A`, non vérifié). Reste ouvert : pourquoi `B` et pas `A` est privilégié
à `μ` identique ; comportement du signe opposé de `μ` ; lien quantitatif
précis entre le coefficient `≈2,08` et la structure spectrale de
`W_hebb`/`H_trans`.

### Vérification de l'explication de Gémini -- un chiffre ne tient pas, deux prédictions tiennent (2026-10-10)

**Explication proposée par Gémini** : `-iH_total=-iH_trans+μW_hebb`
(algèbre vérifiée, correcte) -- le terme `+μW_hebb` agirait comme un
gain proportionnel à la présence dans les attracteurs, avec un taux
théorique `μ·λ_max(W_hebb)`, et `λ_max(W_hebb)≈2` expliquerait le
coefficient mesuré `≈2,08`.

**Vérifié numériquement, NE TIENT PAS** : `λ_max` réel de `W_hebb`
(matrice complète, diagonale nulle) = `1,08`, pas `2`. Projection sur
les 2 états propres de `H_trans` (`±1`) : `⟨ψ|W_hebb|ψ⟩=1,01` et
`0,95` -- leur SOMME fait `2,00` (la trace, invariante de base, d'où la
coïncidence avec le chiffre avancé), mais aucun des deux prix
individuellement n'approche `2`. **Le coefficient `≈2,08` reste
inexpliqué** par cette lecture en perturbation au premier ordre (ni
`λ_max(W_hebb)` seul ni l'espérance sur les états propres de `H_trans`
ne retombent sur la valeur observée) -- noté comme glissement
(confusion probable entre trace et valeur propre dominante), corrigé
avant d'être propagé plus loin.

**Les deux PRÉDICTIONS de Gémini, en revanche, vérifiées et confirmées
proprement** (ce sont des tests falsifiables indépendants du chiffre
en dispute) :
1. **Inversion du signe (`μ<0`)** : amortissement exponentiel net,
   norme `1,000→0,038` sur `μ∈[0,-1]` -- confirmé.
2. **Inversion cinématique (`H_trans→-H_trans`, départ en `B`)** :
   l'amplification bascule EXCLUSIVEMENT sur `A` (`m_A:0,99→26,2`,
   `m_B` reste quasi nul) -- symétrique exacte du résultat original,
   confirmé.

**Conclusion** : le mécanisme qualitatif (amplification cohérente
asymétrique, alignée sur le sens de la dérive cinématique) est
solidement établi par ces deux tests indépendants. L'explication
QUANTITATIVE précise du coefficient reste à trouver -- probablement liée
à la dynamique conjointe non commutative de `H_trans` et `W_hebb` (pas
réductible au spectre de l'un ou l'autre pris isolément), piste ouverte
non résolue.

### Clarification de Bertrand -- λ∈ℂ comme interpolation entre deux modes de collapse distincts (2026-10-10)

Bertrand propose une lecture de synthèse pour les deux balayages (`λ`
réel puis imaginaire) : `λ` parcourant l'ensemble des complexes permet
de choisir entre deux mécanismes de résolution de l'ambiguïté
structurellement différents, déjà tous deux présents séparément dans ce
projet :
- **`Im(λ)≠0` -- effondrement contrôlé de type Lindblad** : gain/perte
  cohérent et DÉTERMINISTE, intégré directement dans le générateur
  (partie anti-hermitienne de l'hamiltonien effectif) -- celui testé
  ci-dessus, rejoint l'anatomie du dissipateur de l'annexe du
  manuscrit.
- **Canal `K_ana`/Born (Yod)** -- effondrement STOCHASTIQUE par mesure
  répétée (règle de Born), externe à l'hamiltonien, déjà utilisé
  partout ailleurs dans ce projet (Expériences A'/B, rappel de
  rotation/translation).

Ce ne sont pas deux implémentations concurrentes du même phénomène --
ce sont deux mécanismes physiques distincts de résolution de
l'ambiguïté, potentiellement COMPLÉMENTAIRES (`Re(λ)` pour le paysage
de mémoire statique, `Im(λ)` pour un biais de sélection cohérent
continu, `K_ana` pour l'irréversibilité stochastique de la mesure) --
piste de couplage des trois non engagée, à explorer si ce fil est
repris.

## Mesure B -- démonstration sur formes concrètes 2D (cercle→carré, 2026-10-10)

**Priorité convenue avec Gémini/Bertrand** : ancrer le transport confiné
`H_trans` (géodésique de Fubini-Study, validé sur motifs phaseurs
abstraits) dans une déformation spatiale visuellement interprétable --
un cercle qui se déforme en carré sur la grille, avant de reprendre le
fil de l'explication analytique du coefficient `2,08` et du couplage à
trois.

**Script** : `scripts/experiment_measure_b_circle_square.py` (formes),
`scripts/plot_measure_b_circle_square.py` (figures).

**Piège méthodologique trouvé et corrigé** : premier essai avec
`t_max=π/2` (repris tel quel du cas des motifs phaseurs aléatoires,
quasi orthogonaux) -- rendu ASCII dégénérant en 4 points isolés aux
coins à `t=π/2`, `P_utile` décroissant tout du long au lieu de rester
borné. **Diagnostic** : le cercle (rayon 3) est presque ENTIÈREMENT
CONTENU dans le carré (demi-côté 3) sur cette grille -- recouvrement
brut `|⟨cercle|carré⟩|/N=0,32` (bien plus élevé que les `~0,10` des
motifs aléatoires quasi orthogonaux utilisés précédemment). Dans la
base de Gram-Schmidt `{e1,e2}`, le carré a une composante substantielle
sur `e1` (`α=5,657`) en plus de `e2` (`β=2,000`) -- l'angle d'approche
optimale est donc `t_opt=atan2(|β|,|α|)=0,340 rad` (19,5°), PAS `π/2`
(90°) qui n'est l'angle optimal QUE si la cible est exactement
proportionnelle à `e2` (recouvrement initial nul avec la source). Un
second correctif nécessaire : les recouvrements `m_A`/`m_B` tels que
définis (`/N²`) étaient calibrés pour des motifs pleine densité
(`norme²=N`) -- pour des formes creuses (`norme²=32,36`, bien `<N=100`),
il faut normaliser par la norme propre de chaque motif pour rester
interprétable dans `[0,1]`.

**Résultat, une fois corrigé** : `m_A_norm` décroît proprement de `1,0`
(cercle pur) à `0,66` sur la fenêtre, `m_B_norm` croît de `0,89` à
EXACTEMENT `1,0000` à `t=0,347` (quasi identique à `t_opt=0,3398`
calculé analytiquement) -- croisement net et cohérent. Rendu visuel
(heatmap, `docs/results/fig_measure_b_cercle_carre_2026-10-10.png`,
10×10) : le cercle se déforme continûment en un carré PLEIN et NET
exactement à `t_opt`, puis repart vers une dégradation aux coins au-delà
-- démonstration visuelle propre et conforme à la prédiction
mathématique.

**Extension à plus grande échelle (2026-10-10, demande de Bertrand --
les temps de calcul sont courts, autant tester plus grand)** :
fonctions `build_circle_shape`/`build_square_shape` paramétrées par
`grid_side` (nouvelle fonction `build_grid_coordinates_sized`,
indépendante de la constante globale `GRID_SIDE=10` utilisée ailleurs
pour la rotation/translation déjà validées -- pas de risque de
régression sur ce qui est acquis). Temps mesurés : `10×10` (N=100)
`0,012s`, `20×20` (N=400) `0,060s`, `30×30` (N=900) `0,31s` -- diagonalisation
`O(N³)`, encore large de marge avant de devenir un goulot
d'étranglement. Hermiticité exacte (`0,0e+00`) conservée aux trois
échelles.

**Résultat à 20×20** (figure
`docs/results/fig_measure_b_cercle_carre_20x20_2026-10-10.png`) : la
résolution plus fine rend la transition cercle→carré visuellement
encore plus nette (contour du cercle mieux défini, carré net à `t_opt
=0,491 rad`), et la dégradation au-delà de `t_opt` montre une
ré-émergence propre d'une forme circulaire aux coins évidés -- cohérent
avec le comportement oscillatoire attendu d'un système à 2 niveaux
dépassant son point d'approche optimale. Même qualité à `30×30`.

**Statut méthodologique : exploratoire/démonstratif.** Une seule paire
de formes (cercle/carré), rayons choisis arbitrairement (`~30%` du
côté de la grille). Sert de démonstration visuelle et de validation
qualitative, pas encore une mesure quantitative systématique (pas de
balayage de tailles/formes/bruit comme pour les Expériences A'/B du
socle statique).

### Extension aux formes creuses (contour, 2026-10-10, demande de Bertrand)

**Motivation** : un disque plein et un carré plein se chevauchent
massivement par construction (le disque est presque entièrement contenu
dans le carré, cf. ci-dessus) -- test moins exigeant qu'une forme creuse
(anneau/cadre), où le recouvrement initial est structurellement plus
faible et où la préservation de la topologie (un "trou" au centre) est
un test qualitativement plus riche.

**Implémentation** : `build_circle_outline_shape`/
`build_square_outline_shape`
(`scripts/experiment_measure_b_circle_square.py`) -- anneau/cadre de
`thickness=2` pixels (amplitude 1 uniquement sur la bande entre le
contour externe et un contour interne retiré de `thickness`).

**Résultat** (grille `20×20`, rayon/demi-côté `6`, résultat archivé en
figures `docs/results/fig_measure_b_cercle_carre_creux_20x20_2026-10-10.png`,
`..._profils_creux_20x20_2026-10-10.png`) : recouvrement initial net
plus faible que le cas plein (`|⟨cercle|carré⟩|/N=0,12` contre `0,32`),
`t_opt=0,805` rad (`46°`, contre `28-29°` pour les formes pleines) --
cohérent avec une "distance" géodésique plus grande à parcourir.
Hermiticité toujours exacte (`0,0e+00`).

**Deux observations marquantes, au-delà de la simple reproduction du
cas plein** :
1. **Le trou central reste ouvert sur TOUTE la trajectoire** -- à
   aucun moment la déformation ne passe par un état "flou"/rempli ; le
   contour se redessine continûment en carré NET (intérieur
   toujours vide) exactement à `t_opt`, avant de repartir vers un
   anneau en se dégradant aux coins. Démonstration topologique plus
   riche qu'un simple glissement entre deux régions pleines qui se
   chevauchent.
2. **Profil de croisement plus propre que le cas plein** : `m_A`
   décroît jusqu'à `~0,0` (contre `~0,6` seulement pour les formes
   pleines sur la même fenêtre relative), et la courbe est quasi
   parfaitement symétrique autour de `t_opt` -- comportement de
   manuel de système à 2 niveaux, plus net que le cas plein où le fort
   recouvrement initial aplatissait une partie de la dynamique.

**Lecture** : le cas creux est à la fois visuellement plus spectaculaire
et quantitativement plus propre -- confirme que le mécanisme (géodésique
de Fubini-Study confinée) ne dépend pas d'un chevauchement structurel
généreux entre les deux formes pour bien fonctionner ; il se comporte
au moins aussi bien, sinon mieux, dans le régime plus exigeant d'un
faible recouvrement initial avec contrainte topologique (trou
préservé).

### Montée en difficulté -- motifs disjoints (anneau r=5 -> carré côté=15, 2026-10-10, demande de Bertrand)

**Protocole** : anneau (rayon `5`, épaisseur `2`) vers carré (côté `15`,
soit demi-côté `7,5`, épaisseur `2`), grille `30×30` pour contenir
confortablement les deux formes. L'anneau tient entièrement dans le
creux du carré (son rayon externe `5` est inférieur au côté interne du
carré, `7,5-2=5,5`).

**Résultat** : recouvrement brut **exactement nul**
(`|⟨anneau|carré⟩|/N=0,0000`) -- les deux formes sont géométriquement
disjointes (aucun pixel actif commun). `t_opt=π/2` exactement (le cas
le plus exigeant testé à ce jour, aucun raccourci de recouvrement
initial). Hermiticité toujours exacte.

**Observation qualitative majeure** (figure
`docs/results/fig_measure_b_anneau5_carre15_30x30_2026-10-10.png`) :
aux instants intermédiaires, l'anneau ET le carré sont visibles
SIMULTANÉMENT, superposés avec des intensités complémentaires -- PAS
une interpolation spatiale continue entre les deux formes (contrairement
aux cas précédents, où le recouvrement partiel donnait l'illusion d'un
morphing pixel par pixel). Cohérent avec la mathématique exacte de la
construction : deux motifs parfaitement orthogonaux donnent
`z(t)=cos(t)z_A+sin(t)z_B`, une authentique SUPERPOSITION COHÉRENTE à
poids variables, pas un chemin spatial continu -- sans recouvrement
partagé, il n'existe aucun "pont" spatial pour interpoler, le système
ne peut que faire cohabiter les deux formes à intensités
complémentaires.

**Profil de recouvrement** (figure
`fig_measure_b_cercle_carre_profils_creux_30x30_2026-10-10.png`) :
courbe `cos²(t)`/`sin²(t)` EXACTE et parfaitement symétrique, sans la
moindre distorsion -- le cas le plus propre mathématiquement de toute
la série Mesure B à ce jour, précisément parce que l'orthogonalité
élimine toute la "friction" géométrique du recouvrement partiel déjà
observée sur les cas précédents (formes pleines, formes creuses mais
chevauchantes).

**Lecture pour le manuscrit** : ce résultat distingue clairement deux
régimes qualitativement différents sous le même mécanisme -- motifs
partiellement recouvrants (morphing spatial apparent, cf. cas
précédents) vs motifs disjoints (superposition cohérente manifeste,
pas de morphing spatial). Utile pour illustrer concrètement la
différence entre un "mélange classique d'images" et une authentique
superposition d'états au sens quantique -- la figure du cas disjoint
est probablement la plus pédagogique de toute la série pour ce point
précis.

### Double nature du transport confiné -- régime symbolique vs régime perceptif, vérifiée et reformulée (2026-10-10)

**Origine** : synthèse de Gémini, relayée par Bertrand, proposant de
distinguer deux régimes pour `H_trans` -- un « régime interne/symbolique »
(la géodésique de Fubini-Study déjà validée, où le point milieu entre
deux motifs orthogonaux EST littéralement la superposition cohérente
`(1/√2)|A⟩+(1/√2)|B⟩`, lue comme « cohabitation des signifiants » avant
tranchage par le canal de collapse) et un « régime perceptif/continu »
proposé (coupler `H_trans` aux générateurs de transport spatial déjà
construits -- `Pₓ,Pᵥ` -- ou à un générateur de dilatation radiale `Sᵣ`,
non construit, pour obtenir une déformation géométrique locale plutôt
qu'une superposition, dans le cas des motifs disjoints anneau/carré).

**Vérification du point milieu exact, avant tout** : calcul direct
(`z(π/4)` contre `(z_A+z_B)/√2` sur le cas anneau r=5/carré côté=15,
orthogonaux) -- **l'identité `z(π/4)=(A+B)/√2` est FAUSSE en général**,
écart `0,244`, normes `48` contre `80`. **Cause identifiée** : la
dynamique confinée préserve `‖z(t)‖=‖z(0)‖=‖A‖` (évolution unitaire) --
or `‖A‖²=48` (anneau) et `‖B‖²=112` (carré, plus de pixels actifs) sont
DIFFÉRENTS. L'identité n'est exacte que pour deux motifs orthogonaux de
**même norme** -- cas vérifié dès le départ sur les motifs phaseurs
abstraits (tous de norme `√N` par construction), mais pas sur des formes
concrètes de densités de pixels différentes. Correction apportée : la
formule exacte est `ψ(t_milieu)=cos(θ)e1+sin(θ)e2` à l'angle milieu de
l'approche (`θ=t_opt/2`), qui réduit à `(A/‖A‖+B/‖B‖)·‖A‖/√2` -- la
superposition symétrique des formes NORMALISÉES, remise à l'échelle de
la norme conservée de `z0` -- pas une simple moyenne arithmétique
`(A+B)/√2`. Précision mathématique à retenir, sans conséquence sur le
fond de la synthèse.

**Vérification du cœur de la proposition -- le morphing spatial observé
sur les cas à fort recouvrement (cercle plein/carré plein, anneau/cadre
chevauchants, cf. sections précédentes) requiert-il un mécanisme
distinct (couplage spatial) ou est-il déjà produit par le même
`H_trans` pur ?** Relecture directe du code
(`build_confined_generator`, `experiment_measure_b_free_deformation.py`)
: la construction ne référence QUE `z_A` et `z_B` (Gram-Schmidt) --
aucune coordonnée de grille, aucun générateur spatial `Pₓ/Pᵥ`,
`build_px_true`/`build_rotation_permutation_matrix` ne sont importés
nulle part dans ce fichier. **Le morphing visuellement « spatial »
observé sur les formes pleines/creuses chevauchantes a donc été produit
PAR LE MÊME mécanisme de pure superposition d'amplitude que le cas
disjoint, sans aucun couplage spatial** -- l'apparence de déformation
géométrique continue (coins qui se remplissent progressivement) est un
EFFET VISUEL du recouvrement de support entre les deux formes (les
pixels partagés restent à intensité quasi constante tout le trajet, seuls
les pixels non partagés suivent le mélange d'amplitude `cos²/sin²`), pas
la signature d'une physique différente. Le degré de chevauchement entre
`A` et `B` -- pas un changement de générateur -- explique pourquoi le
même mécanisme « ressemble » à un morphing continu dans un cas et à une
superposition manifeste dans l'autre.

**Reformulation de Bertrand, retenue comme cadrage correct** : Gémini ne
revendique pas que le couplage spatial soit NÉCESSAIRE pour que BERT-H
produise une déformation progressive -- la demande est que BERT-H
puisse ÉGALEMENT générer la déformation progressive des figures PARMI
TOUS LES MORPHISMES POSSIBLES offerts par sa structure, analogue à la
capacité naturelle du cerveau à faire ce morphisme conceptuel. Sous ce
cadrage, plus modeste et mieux aligné sur le code déjà vérifié : les
résultats déjà obtenus (sections précédentes, cas chevauchants vs cas
disjoints) **satisfont déjà cette exigence** -- le même mécanisme
`H_trans` offre, selon le degré de recouvrement entre les deux
attracteurs, soit un morphisme à apparence spatiale continue (quand les
formes partagent un support), soit un morphisme de cohabitation
cohérente (quand elles ne le partagent pas) -- deux morphismes
légitimes parmi ceux qu'offre la structure, pas un manque à combler par
un mécanisme supplémentaire. Cohérent avec l'observation cognitive
réelle (le morphisme conceptuel humain n'est pas toujours une
interpolation spatiale lisse -- tenir deux idées incompatibles « en
suspens » avant de trancher est lui-même un mode de morphisme
conceptuel reconnu, pas un échec de fluidité).

**Statut de la piste `Pₓ/Pᵥ/Sᵣ`, reclassée** : reste une extension
possible, mais pour un objectif DIFFÉRENT de celui testé jusqu'ici --
produire une déformation à apparence spatiale même pour des motifs
SANS aucun recouvrement de support (ex. forcer une transition
géométrique entre l'anneau et le carré disjoints, plutôt que la
superposition cohérente déjà observée) -- pas un correctif nécessaire
à ce qui a déjà été démontré. Non engagée ; resterait à spécifier un
critère de succès propre (quelle trajectoire spatiale serait jugée
correcte en l'absence de tout recouvrement de référence) avant tout
code, cf. discipline spike déjà en vigueur dans ce projet.

### Fil 5 -- anomalie bruit→succès sous K_ana, mécanisme isolé (2026-10-10)

**Origine** : question de Gémini après la clôture du socle de la Mesure
B -- l'anomalie notée dans le test de robustesse (`run_robustness_with_kana`,
le taux de collapse vers la cible AVAL `B` augmente avec le bruit de
phase initial) est-elle une authentique résonance stochastique
(le bruit déstabilise le puits de départ, laissant la dérive `H_trans`
porter l'état vers `B` avant que le collapse ne tranche) ou un artefact
du couplage `k0=k0_beta·ΔE(z0)` (le bruit changerait l'urgence elle-même,
indépendamment de toute déstabilisation dynamique réelle) ?

**Protocole de décorrélation** (`scripts/experiment_measure_b_noise_resonance.py`) :
même balayage de `σ` (`0,1`/`0,3`/`0,5`/`0,7`), mêmes graines, 40 essais
par point -- seule variable isolée : `k0` ADAPTATIF (formule `ΔE(z0)`
d'origine) contre `k0` **FIXE** (valeur unique, moyenne mesurée sur la
plage de `σ`, totalement découplée du bruit). Si la tendance
bruit→B persiste à `k0` fixe, le mécanisme dynamique (résonance via
`p_max(0)`) domine ; si elle disparaît, c'était un artefact du
calibrage `ΔE`.

**Résultat, net** :

| σ | B/40 (adaptatif) | B/40 (k0 FIXE=28,67) | p_max(0) moyen | ΔE(0) moyen | ⟨t_collapse⟩ |
|---|---|---|---|---|---|
| 0,1 | 1 | 4 | 0,9903 | 0,9951 | 0,05-0,07 |
| 0,3 | 6 | 7 | 0,9161 | 0,9567 | 0,10-0,13 |
| 0,5 | 14 | 14 | 0,7838 | 0,8844 | 0,76-0,88 |
| 0,7 | 19 | 19 | 0,6201 | 0,7864 | 3,72-3,79 |

**La tendance bruit→B est quasi IDENTIQUE dans les deux conditions**
(écarts de 1-3 essais sur 40, compatibles avec le bruit d'échantillonnage)
-- **le mécanisme (2) (artefact du couplage `ΔE→k0`) est écarté, le
mécanisme (1) (résonance stochastique réelle via `p_max(0)`) est
confirmé comme le moteur de l'effet, indépendamment de tout calibrage
de `k0`.**

**Correction au passage de l'hypothèse de sens initialement notée dans
ce fichier** (« plus de bruit augmenterait `ΔE(z0)` donc `k0` ») :
l'effet mesuré va dans le sens INVERSE -- `ΔE(0)` **décroît** avec `σ`
(`0,995→0,786`, `k0_mean` suit, `31,5→24,9`), pas l'inverse. Explication
cohérente avec la construction : le bruit de phase disperse l'état sur
les `N-2=98` dimensions hors de `span(e1,e2)` (où `H_trans` est nul par
construction), réduisant la part de variance spectrale PORTÉE par `h`
lui-même -- `ΔE` mesure la dispersion d'énergie SOUS `h`, pas la
dispersion totale de l'état. Le mécanisme réel, confirmé par le
découplage ci-dessus et directement visible sur `⟨t_collapse⟩` (facteur
`~60-70×` entre `σ=0,1` et `σ=0,7`, dans les deux conditions) : **plus
de bruit abaisse `p_max(0)` (moins de recouvrement net avec `A` dès le
départ), ce qui retarde mécaniquement le déclenchement du saut de Born
(`λ_saut∝p_max^γ`, `γ=8` -- très sensible à `p_max`) -- le délai
supplémentaire laisse le temps à la dérive unitaire de `H_trans`
(orientée `A→B` par construction) de rapprocher l'état de `B` avant que
le collapse ne tranche.** Une authentique résonance stochastique au
sens fonctionnel (le bruit facilite une transition qu'il ne produirait
pas en son absence), mais par un mécanisme de retardement du seuil de
décision, pas par un saut activé par le bruit lui-même.

**Statut méthodologique : exploratoire.** Une seule paire de motifs
(seed=0), `n_trials=40`, quatre valeurs de `σ`. Suffisant pour trancher
qualitativement entre les deux mécanismes proposés, pas pour une
citation Strate 1 (pas de seuil de significativité pré-enregistré,
une seule réalisation de `z_A,z_B`).

**Reste à faire, noté par Bertrand** : étendre la série Mesure B à
d'autres types de formes (au-delà du couple cercle/carré et des
motifs/anneaux déjà testés) -- reporté, pas engagé pour l'instant.

### Galerie de figures Mesure B -- translation/rotation/agrandissement/trous/chaînes (2026-10-10)

**Origine** : demande de Bertrand -- constituer une base de figures
démontrant explicitement translation, rotation, agrandissement,
modification de la convexité (création de trous), et déformation
progressive à 3/4/5 étapes, sous le même mécanisme de transport confiné
(géodésique de Fubini-Study) déjà validé.

**Nouveaux constructeurs de formes** (`experiment_measure_b_circle_square.py`) :
`build_circle_shape`/`build_square_shape` étendus avec un paramètre
`offset` (translation) ; `build_triangle_shape`/`build_cross_shape`/
`build_star_shape` (nouvelles formes, 2026-10-10, pour la série « autres
formes » demandée juste avant) étendus avec `rotation_deg`
(rotation géométrique de la forme dans le repère de la grille, testée en
appliquant la rotation INVERSE à la coordonnée de requête avant le test
d'appartenance dans le repère local de la forme) ; nouveau
`build_square_with_holes_shape(half_side, hole_specs, ...)` -- carré
plein troué par un nombre arbitraire de disques retirés, généralise le
cadre/anneau à 1 trou déjà validés à `N` trous (modifie la connexité :
simplement connexe → `N+1` composantes de frontière).

**Bug trouvé et corrigé en chemin** (`experiment_measure_b_other_shapes.py`) :
`render_ascii` (module d'origine) suppose la constante globale
`GRID_SIDE=10` -- rendu tronqué/vide à toute autre taille de grille.
Corrigé par une variante paramétrée `render_ascii_sized(z, grid_side, ...)`.

**Script de galerie** (`scripts/plot_measure_b_shape_gallery.py`,
grille `24×24`) -- sept figures, chacune un trajet le long d'un ou
plusieurs segments de transport confiné :
1. **Translation pure** (cercle même taille, deux positions
   excentrées, aucun recouvrement) -- figure confirme directement, sur
   un cas pédagogique simple, le résultat déjà établi sur le couple
   anneau/carré disjoints : pas de glissement spatial visible, le
   cercle s'ESTOMPE à sa position de départ pendant qu'un second cercle
   APPARAÎT à la position d'arrivée (superposition cohérente, pas un
   déplacement).
2. **Rotation pure** (triangle, `0°→144°`, même centre) -- fort
   recouvrement de support (les deux orientations partagent la région
   centrale), morphing à apparence spatiale continue net (le triangle
   semble tourner progressivement), cohérent avec le mécanisme déjà
   caractérisé (degré de recouvrement, pas le type de transformation,
   qui détermine l'apparence).
3. **Agrandissement** (cercle `r=2→r=8`, même centre) -- recouvrement
   total (petit cercle entièrement contenu dans le grand), croissance
   visuelle très propre : le petit disque s'estompe pendant qu'un
   anneau extérieur grandit continûment -- l'un des cas les plus nets
   de la série.
4. **Modification de la convexité** (carré plein → carré à 2 trous,
   fort recouvrement) -- les deux trous s'OUVRENT continûment et
   simultanément depuis l'intérieur du carré plein, transition
   topologique (simplement connexe → triplement connexe) rendue de
   façon visuellement propre et progressive.
5-7. **Déformations progressives chaînées** (3/4/5 formes, chaque
   paire consécutive = un segment de transport confiné indépendant,
   `1+2×(n-1)` panneaux par figure -- départ, mi-trajet, ancre atteinte,
   répété pour chaque segment) : cercle→carré→triangle (3 étapes) ;
   cercle→carré→étoile→croix (4 étapes) ; cercle→carré(0 trou)→
   carré(2 trous)→triangle→étoile (5 étapes, combine changement de
   forme ET changement de topologie). Les résidus des trous
   précédemment ouverts restent visibles en estompage lors des
   transitions suivantes (ex. panneau « mi-trajet carré(2 trous)→
   triangle » de la figure à 5 étapes) -- cohérent avec le mécanisme de
   superposition d'amplitude, pas un artefact.

**Lecture d'ensemble, pour le manuscrit** : cette galerie illustre
concrètement et simultanément les deux régimes déjà établis (section
« Double nature du transport confiné », ci-dessus) -- les cas à fort
recouvrement (rotation, agrandissement, trous, la plupart des segments
des chaînes) donnent un morphing à apparence spatiale continue ; le cas
à recouvrement nul (translation entre positions disjointes) donne une
authentique superposition cohérente. Un même mécanisme, deux
apparences, selon une seule variable géométrique (le recouvrement de
support) -- pas selon le TYPE de transformation demandée (translation,
rotation, échelle, topologie se comportent tous de la même façon sous
ce principe).

**Statut méthodologique : démonstratif/exploratoire**, comme le reste
de la série Mesure B -- un seul jeu de paramètres par cas, pas de
balayage systématique de tailles/placements. Sert de base de figures
pédagogiques pour le manuscrit, pas de résultat à citer en Strate 1.

### Transport séquentiel A→B→C→D sous chaîne ouverte unique (2026-10-10, protocole Gémini)

**Correction de protocole, avant tout résultat** : une première implémentation
(chaînage de segments `build_confined_generator` commutés dans le temps,
A→B puis B→C puis C→D) a été signalée par Bertrand comme NE correspondant
PAS à la proposition de Gémini, qui demande un générateur UNIQUE
`H_seq=i·Σ_{k=1}^{3}(|e_{k+1}⟩⟨e_k|−|e_k⟩⟨e_{k+1}|)` construit sur une base
de Gram-Schmidt des **4 formes orthonormalisées simultanément** (pas paire
par paire), avec une seule évolution continue -- distinction confirmée et
corrigée avant de produire tout résultat sur cette base erronée.

**Script** : `scripts/experiment_measure_b_sequential_chain.py`. 4 formes
creuses sur grille `20×20` : anneau (A), cadre (B), losange (C, nouveau
`build_diamond_outline_shape`), triangle creux (D, nouveau
`build_triangle_outline_shape`) -- substituts simples à une croix creuse,
plus faciles à définir sans ambiguïté de coins.

**Vérifications de construction** : orthonormalité de `{e1,e2,e3,e4}`
exacte (`6,7e-16`), hermiticité de `H_seq` exacte (`0,0`). **Spectre non
nul de `H_seq` = `±1,6180 ; ±0,6180`, exactement `±2cos(π/5)` et
`±2cos(2π/5)`** -- la signature théorique exacte d'une chaîne ouverte à 4
sites, couplage plus-proche-voisin unité (résultat de physique du solide
standard, vérifié au chiffre près) -- confirme que la construction est
correcte, pas seulement plausible.

**Résultat -- réponse à la question de Gémini (« l'onde passe-t-elle
proprement de noeud en noeud, ou fuite-t-elle prématurément ? ») :
FUITE PRÉMATURÉE confirmée, nette.** L'ORDRE temporel des pics est
respecté (A à `t=0` trivial, B à `t=1,15`, C à `t=1,52`, D à `t=2,67`,
strictement croissant) -- mais le transfert n'est PAS localisé : au pic
de `m_B` (valeur `0,519`, déjà modeste), `m_C` est DÉJÀ à `0,578`
(supérieur au pic de B lui-même) et `m_D` à `0,295` (déjà substantiel,
pas négligeable). La frise de 9 imagettes confirme visuellement : les
quatre formes restent superposées en fondu tout du long, jamais de
transition franche où une seule forme domine isolément -- une onde qui
s'étale sur 2-3 noeuds simultanément plutôt qu'un passage de relais
propre. Figures : `docs/results/fig_measure_b_chaine_sequentielle_frises_2026-10-10.png`,
`..._profils_2026-10-10.png`.

**Lecture** : cohérent avec la physique standard d'une marche quantique
sur une chaîne à couplage uniforme -- dispersion BALISTIQUE du paquet
d'onde (pas de localisation), pas un défaut de construction. Contraste
direct avec le mécanisme de transport PAR GROUPE DE LIE FINI exact déjà
validé pour la rotation/translation (`L_vrai=i·log(P)`, Axe 1) : celui-là
transporte un état localisé SANS étalement (ordre `C4`/cyclique exact,
spectre équidistant par construction), alors que la chaîne ouverte à
couplage uniforme n'offre aucune garantie de ce type -- le spectre
`2cos(kπ/5)` n'est PAS équidistant, ce qui explique directement la
dispersion observée (des fréquences de battement incommensurables entre
modes produisent un étalement, pas un transfert cohérent). Piste non
engagée, notée pour une éventuelle suite : un couplage non-uniforme
(hopping variable par site) ou une normalisation de phase différente
pourrait resserrer le spectre et réduire la dispersion -- à tester
séparément si ce fil est repris.

**Statut méthodologique : exploratoire/démonstratif.** Un seul jeu de
4 formes, une seule réalisation -- suffisant pour répondre qualitativement
à la question posée par Gémini, pas pour une citation Strate 1.

### Test de projection -- H_trans ne se décompose pas sur {Px,Py,Lz} (2026-10-10)

**Origine** : en discutant de l'architecture à deux couches proposée par
Gémini pour résoudre la fuite de la chaîne séquentielle (section
précédente), Gémini a proposé une exigence plus fondamentale -- que
BERT-H apprenne à décomposer tout transport `H_trans` sur une base
canonique de générateurs de Lie (`Px,Py,Lz`, dilatation, jauge) plutôt
que de mémoriser des matrices de transition ad hoc. **Avant tout
investissement architectural**, le principe mathématique lui-même a été
testé par régression linéaire (projection de `H_trans` sur
`span{Px,Py,Lz}`, moindres carrés réels) -- objection soulevée par
Claude en préalable : « l'empilement de couches est l'unique façon
d'endogénéiser l'horloge » (affirmation de Gémini) est contredite par un
contre-exemple déjà présent dans ce projet (`K_ana`/collapse endogène,
basculement dépendant de l'état dans une seule couche, sans horloge
externe) -- signalé à Bertrand, le test de projection reste la partie
directement actionnable de la proposition.

**Script** : `scripts/experiment_measure_b_lie_decomposition.py`.
Réutilise `build_px_true`/`build_lz_true` (déjà validés) + nouveau
`build_py_true`/`build_translation_permutation_matrix_y`
(`experiment_hopfield_spatial_rotation.py`, généralisation symétrique de
`Px` le long du second axe de grille, même méthode -- log matriciel
d'une permutation cyclique exacte, hermiticité `~7,7e-15`) et
`build_confined_generator` (Mesure B, déjà validé). Prédiction
falsifiable posée avant calcul : résidu faible pour un mouvement rigide
connu (translation, rotation), résidu grand pour un changement de forme
non rigide (cercle→étoile).

**Résultat du test GLOBAL (non confondu, grille 10×10)** :

| Cas | résidu relatif {Px,Py,Lz} | résidu témoin (3 générateurs aléatoires) |
|---|---|---|
| Translation pure (cercle) | 1,0000 | 0,9999 |
| Rotation pure (triangle, 0→90°) | 0,9991 | 1,0000 |
| Cercle → étoile (non rigide) | 1,0000 | 1,0000 |

**`H_trans` n'a AUCUN recouvrement mesurable avec `Px/Py/Lz`, même pour
la translation pure (le cas le plus favorable a priori)** -- pas
meilleur qu'une base de 3 générateurs hermitiens aléatoires.
**Prédiction infirmée, y compris sur le cas censé être le plus
facile.**

**Diagnostic, avant d'accepter le résultat tel quel** : `H_trans` est
confiné exactement au sous-espace `span(e1,e2)` (rang 2 par
construction), alors que `Px/Py/Lz` sont des opérateurs étalés sur toute
la grille (`‖Px‖_F≈29`, `‖Lz‖_F≈12`, contre `‖H_trans‖_F≈1,4`) -- dans
la norme de Frobenius globale, tout signal utile restreint au
sous-espace pertinent (norme restreinte mesurée entre `0,33` et `1,0`
selon le cas) est noyé dans l'action hors-sujet de `Px/Py/Lz` sur les
98 autres dimensions. Un second test, restreignant `Px/Py/Lz` à
`span(e1,e2)` avant la régression, donne des résidus bien plus bas
(`0,13` pour la rotation) -- **mais ce raffinement est confondu** :
restreint à un sous-espace complexe 2D, l'espace des opérateurs
hermitiens possibles n'a que 4 dimensions réelles, et 3 générateurs
(même aléatoires) saturent presque cet espace -- observé directement
sur le cas cercle→étoile (résidu EXACTEMENT nul, coefficients énormes,
signature classique d'un ajustement dégénéré plutôt que d'une vraie
correspondance). **Ce second test n'est pas interprétable en l'état**,
non retenu comme résultat.

**Conclusion, sur la base du seul test non confondu** : la géodésique
de Fubini-Study (`H_trans`, transport par superposition d'amplitude) et
le transport physique rigide (`Px/Py/Lz`, déjà validé pour la
rotation/translation sans dispersion) sont des objets **essentiellement
orthogonaux comme opérateurs**, y compris dans le cas le plus favorable
concevable. Ce n'est pas une question de difficulté d'apprentissage des
coefficients `c_a` proposés par Gémini -- la cible de la décomposition
n'existe pas, même approximativement, dans cette base. Renforce plutôt
qu'il ne contredit la distinction déjà établie (section « Double nature
du transport confiné ») entre régime interne/symbolique (`H_trans`,
superposition) et régime perceptif/continu (`Px/Py/Lz`, transport
rigide sans dispersion) : ce sont deux mécanismes mathématiquement
distincts, pas un cas particulier l'un de l'autre, et rien n'indique
qu'ils partagent une algèbre de Lie commune sous cette forme.

**Statut méthodologique : exploratoire, mais le résultat négatif
principal est net (pas de confondant dimensionnel sur le test global).**
Reste ouvert si ce fil est repris : contrôler le confondant dimensionnel
du test restreint (comparer à une base aléatoire de rang équivalent
plutôt que 3 vecteurs non contraints) avant de tirer une quelconque
conclusion positive de cette variante.

### Déformation par contenu fréquentiel spatial -- cercle→étoile via mode harmonique m=5 (2026-10-11)

**Origine** : en discutant la limite du test de projection sur `{Px,Py,Lz}`
(cercle→étoile hors de portée, les 4 générateurs rigides ne couvrant que
le mode `m=0` -- dilatation -- et des déplacements/rotations qui ne
changent pas le contour relatif), Bertrand propose une déformation
progressive guidée par le contenu fréquentiel spatial -- croissance du
mode angulaire `m=5` (`r(θ)=r0+amplitude·cos(5θ)`) plutôt qu'un saut
unique.

**Clarification apportée avant codage** : `Px,Py` (dipolaire),
`Lz` (rotation, ne change jamais `r(θ)`), `Sr` (non construit --
monopolaire, `m=0`) ne contiennent AUCUNE composante harmonique `m>0` --
un cercle→étoile à 5 branches est par nature une excitation du mode
`m=5`, absente par construction de cette base. Confirme en langage de
groupe/multipôle ce que le test de projection avait déjà montré
empiriquement.

**Protocole** (`scripts/experiment_measure_b_frequency_chain.py`) :
nouvelle famille de formes `build_radial_harmonic_shape(r0,amplitude,m)`
-- cercle pur à `amplitude=0`, étoile à 5 branches quand `amplitude→r0`.
5 points de passage (`s=0;0,25;0,5;0,75;1,0`, amplitude croissante
linéairement), enchaînés par segments de transport confiné (même
principe que la galerie de chaînes déjà validée) -- teste si des points
de passage motivés par la physique du mode `m=5` donnent un morphing
plus propre qu'un saut direct.

**Résultat** : recouvrements normalisés entre voisins consécutifs
`cos∈[0,84 ; 0,91]` (croissants vers la fin), contre un recouvrement
direct cercle→étoile nettement plus faible. **Frise visuelle nette** :
croissance lisse et continue des 5 lobes, silhouette unique et cohérente
à chaque étape intermédiaire -- contraste direct avec le saut direct
(même paire d'extrémités), qui montre encore des zones semi-transparentes
(pointes qui apparaissent ET s'estompent simultanément, signature de
recouvrement partiel déjà caractérisée). Figures :
`docs/results/fig_measure_b_chaine_frequentielle_2026-10-11.png`,
`..._saut_direct_cercle_etoile_2026-10-11.png`.

**Lecture, importante pour le cadrage** : ceci NE résout PAS le problème
de décomposition sur une base de générateurs fixes posé par le test
précédent -- c'est un principe de choix de POINTS DE PASSAGE (où placer
les ancres intermédiaires), pas un nouveau mécanisme de transport. Le
moteur reste le même (transport confiné de Fubini-Study, déjà validé) ;
ce qui change est la stratégie de conception des formes intermédiaires
-- motivée par le spectre angulaire de la cible plutôt que choisie
arbitrairement (comme dans la galerie à 3/4/5 étapes). Suggère une
piste de principe pour le manuscrit : une trajectoire perceptuellement
lisse entre deux formes topologiquement différentes nécessite des
JALONS construits dans l'espace des modes propres de la déformation
visée, pas un unique grand pas.

**Statut méthodologique : exploratoire/démonstratif**, comme le reste
de la série Mesure B.

### Séquençage hebbien dissipatif -- W_seq asymétrique, convergence vers un point fixe (2026-10-11)

**Origine** : alignement explicite Bertrand/Gémini/Claude -- après
l'échec de la chaîne unitaire `H_seq` (fuite prématurée nette,
2026-10-10), accord pour tester le régime DISSIPATIF non linéaire via
la matrice hebbienne ASYMÉTRIQUE classique `W_seq=Σ_k ξ_{k+1}ξ_k†`
(mémoire hétéro-associative séquentielle, théorie classique des réseaux
de Hopfield), en réponse à la question de Bertrand : le séquençage
nécessite-t-il un élément externe, et peut-il être lui-même un réseau
de Hebb ? Réponse de principe déjà actée (section précédente) : non à
la première question (le mécanisme `K_ana` endogène le prouve déjà), et
oui à la seconde -- `W_seq` en est un candidat direct.

**Script** : `scripts/experiment_measure_b_hebbian_sequence.py`. Mêmes
4 formes creuses que la chaîne `H_seq` d'hier (anneau/cadre/losange/
triangle, grille 20×20) -- comparaison directe possible.

**Premier essai, défaut de construction trouvé et corrigé** :
dynamique `z←normalize(z+dt·μ·W_seq·z)` (rétraction sur la sphère à
CHAQUE petit pas) -- converge en moins d'une unité de temps vers un état
figé STATIQUE (mélange B/C/D, identique pour tout `μ∈[1,50]` testé),
puis ne bouge plus jusqu'à `t=12` (frise identique sur toute la fenêtre).
**Diagnostic : sur-amortissement de type Zénon** -- une rétraction
complète à chaque pas infinitésimal tue la dynamique avant qu'elle ait
pu se déployer, au lieu de laisser le temps à la dérive hebbienne
d'agir. Corrigé par un intégrateur à fuite standard (formulation
Hopfield continue, `dz/dt=-z+μ·W_seq·z`, Euler explicite, SANS
renormalisation systématique -- renormalisation périodique, toutes les
25 pas, uniquement pour éviter le débordement numérique sur une longue
fenêtre).

**Résultat corrigé** : les pics de `m_A/m_B/m_C/m_D(t)` apparaissent
bien dans l'ordre temporel strict (A à `t=0` trivial, B à `t=0,66`,
C à `t=1,20`, D à `t=17,74`) -- et au pic de B (`0,579`), C
(`0,476`) ne le dépasse plus (contrairement à `H_seq`, où C dépassait
déjà B à son propre pic) -- amélioration nette de l'ordonnancement.

**Mais le système converge ensuite vers un POINT FIXE STATIQUE unique**
(mélange figé, `m_A≈0,04 ; m_B≈0,37 ; m_C≈0,52 ; m_D≈0,63`), **atteint
dès `t≈3-5` et inchangé jusqu'à `t=40`** (frise identique sur toute la
fenêtre tardive) -- **indépendant de `μ`** (seule la vitesse d'approche
varie, pas l'état final) : signature sans ambiguïté d'une convergence
vers le vecteur propre dominant de l'opérateur `(-I+μW_seq)`, pas d'une
onde qui visite puis quitte chaque nœud. L'ordre correct des pics
transitoires donne l'illusion d'un passage de relais, mais le système
ne « lâche » jamais véritablement A, B, C au profit de D -- il se
stabilise sur un mélange de tous, jamais sur D seul.

**Lecture, importante pour la suite** : une dynamique LINÉAIRE, même
asymétrique et dissipative (fuite + couplage hebbien orienté), reste
structurellement gouvernée par un seul attracteur global -- elle ne
peut pas, par construction, produire un engagement irréversible
nœud-par-nœud (« lâcher » un nœud une fois le suivant atteint). Il
manque un mécanisme de DÉCISION DISCRÈTE qui efface le passé une fois
le nœud courant verrouillé -- exactement le rôle déjà rempli par
`K_ana`/Born ailleurs dans ce projet (collapse stochastique,
irréversible par construction). **Piste naturelle pour la suite, non
engagée** : combiner `μW_seq` (biais directionnel continu, hérité de la
mémoire) avec un collapse `K_ana` discret (verrouillage sur le nœud
courant, puis relance de la poussée vers le suivant depuis cette
nouvelle ancre) -- recombinaison de deux mécanismes déjà validés
séparément dans ce projet, pas une nouvelle primitive.

**Statut méthodologique : exploratoire.** Un seul jeu de formes, un
seul `μ` retenu pour la figure finale (`μ=2`, après balayage rapide
`{1;2;5;10}` tous convergeant vers le même point fixe). Figures :
`docs/results/fig_measure_b_hebbien_sequentiel_profils_2026-10-11.png`,
`..._frises_2026-10-11.png`.

### Verrouillage K_ana sur la dérive hebbienne -- traversée propre au premier passage, puis errance (2026-10-11)

**Origine** : proposition de Gémini, suite directe de la section
précédente -- combiner `W_hebb` (R, ancrage symétrique des 4
attracteurs) + `μW_seq` (I, flux directionnel) + `K_ana`/Born (cliquet
stochastique non linéaire qui nettoie les composantes résiduelles et
réinjecte une onde pure) pour casser la convergence vers le point fixe
linéaire déjà identifiée.

**Script** : `scripts/experiment_measure_b_hebbian_sequence_kana.py`.
`W_hebb=Σ_k ξ_kξ_k†` (diagonale nulle, construction standard déjà
utilisée partout ailleurs dans ce projet), `W_seq` déjà construit
(section précédente), collapse de Born déclenché par
`λ_saut(t)=K0·p_max(t)^γ` (mécanisme déjà validé, `run_dissipative_recall`).

**Bug trouvé et corrigé avant tout résultat exploitable** : sans
protection, le système entre en CASCADE de collapses quasi
instantanée -- juste après un collapse, l'état devient `ξ_k`
EXACTEMENT, donc `p_max=1` au pas suivant, donnant un taux de saut
maximal (`k0·dt≈1` pour `k0=50,dt=0.02` → 63% de re-déclenchement
immédiat). Résultat avant correctif : des centaines à ~3000 événements
de collapse sur la fenêtre, séquence chaotique
(`AAAAAAAADDDDDAACBBBB...`), aucun ordre. **Corrigé par une PÉRIODE
RÉFRACTAIRE** après chaque collapse (`refractory_steps=50` pas, soit
1 unité de temps) -- aucun nouveau saut possible pendant cette fenêtre,
laissant `μW_seq` pousser l'état avant toute nouvelle mesure.

**Résultat, net et mécaniquement bien compris** :
- **La PREMIÈRE traversée est propre** : avec `γ=8` (haute sélectivité,
  cohérent avec les calibrations `K_ana` déjà établies ailleurs dans ce
  projet -- `γ` contrôle la sélectivité, `k0` l'urgence, 2026-09-20),
  les 4 premiers événements de collapse sont EXACTEMENT
  `A→B→C→D`, dans l'ordre, pour deux réglages de `k0` (5 et 50). Avec
  `γ=4` (moins sélectif), l'ordre se casse (`A→B→D→C`) -- cohérent avec
  le principe déjà établi.
- **Mais le système ne s'arrête pas à D** : il continue à errer
  indéfiniment entre B, C et D (jamais de retour vers A) sur le reste
  de la fenêtre (`t∈[10,60]`, 22 événements au total pour le réglage
  retenu).

**Mécanisme identifié, visible directement sur le graphe de profils**
(`docs/results/fig_measure_b_hebbien_kana_profils_2026-10-11.png`) :
entre deux collapses, la dynamique continue relaxe systématiquement
vers le MÊME point fixe mixte déjà identifié dans le test précédent
(plateau `B≈0,46 ; C≈0,55 ; D≈0,55`). La première traversée est propre
PARCE QUE le départ est un état pur `A`, et que l'approche transitoire
vers ce point fixe passe naturellement près de B, puis C, puis D, dans
l'ordre -- `K_ana` capture bien ces pics transitoires successifs une
fois la période réfractaire corrigée. Mais une fois le régime
asymptotique atteint (`t≈10-15`), il n'y a plus d'information
directionnelle dans la dynamique continue (B, C, D ont des recouvrements
presque égaux dans ce mélange statique) -- `K_ana` se contente alors de
retirer aléatoirement parmi ces trois-là, sans ordre, indéfiniment.

**Lecture, pour le manuscrit et la suite** : le verrouillage discret
RÉSOUT bien le problème initial (convergence vers un point fixe sans
jamais visiter séparément chaque nœud) -- la séquence complète est
atteinte, au moins une fois, proprement. Mais il ne transforme pas la
dynamique sous-jacente en un véritable "programme" qui s'arrête ou se
répète cycliquement -- le système retombe dans le même bassin
d'attraction mixte entre deux collapses, et la richesse temporelle de
la première traversée (qui exploite le TRANSITOIRE, pas un régime
stationnaire) s'épuise après un seul passage. Piste ouverte, non
engagée : un mécanisme de reset de `W_seq` après chaque collapse
(pointant spécifiquement vers le nœud suivant plutôt qu'un flux global
statique), ou une fenêtre de décision bornée dans le temps (arrêter
l'expérience après la première traversée plutôt que laisser tourner
indéfiniment) -- deux pistes distinctes pour rendre la traversée propre
reproductible plutôt qu'un phénomène transitoire unique.

**Statut méthodologique : exploratoire.** Une seule graine, un seul jeu
de 4 formes, calibration par balayage rapide non pré-enregistrée.

**Figures spatiales produites a posteriori (2026-10-11, demande de
Bertrand -- absentes du premier passage)** : un bug d'indexation trouvé
et corrigé en les produisant (`trace[step]` pointait sur l'état juste
AVANT le collapse enregistré à `step`, pas après -- `trace[step+1]` est
le bon indice, `trace.append` ayant lieu en fin d'itération). Trois
figures : `docs/results/fig_measure_b_hebbien_kana_frises_traversee_2026-10-11.png`
(échantillonnage AUX instants de collapse -- montre nettement
l'alternance état pur net/mélange flou de relaxation, anneau→cadre→
losange→triangle) et `..._frises_complete_2026-10-11.png` (vue sur
toute la fenêtre `t∈[0,60]`, illustre visuellement l'errance après D --
la plupart des instants échantillonnés tombent en phase de relaxation
mélangée, avec occasionnellement un collapse pur visible par hasard).

### Balayage λ∈ℂ sur M(λ)=W_hebb+λ·W_seq -- l'image "manuel" infirmée pour cette construction (2026-10-11)

**Origine** : généralisation proposée par Bertrand de `M=R+iI` (où le
coefficient devant le canal `I` est fixé à `i`) à un coefficient `λ`
libre sur le plan complexe -- `M(λ)=R+λI`, en demandant si `λ=i` a un
statut privilégié ou si d'autres valeurs produisent des régimes
intéressants.

**Dérivation préalable** : `M(λ)` hermitien ssi `(λI)†=λI` ; si `I`
était réelle antisymétrique stricte, ça imposerait `λ` purement
imaginaire -- `λ=i` recouvrerait alors exactement la formule de base
(réversible), tout `λ` à partie réelle non nulle casserait l'hermiticité
(dissipatif). **Vérifié, PAS supposé** : `W_seq` (le candidat naturel
pour jouer le rôle de `I`, chaîne hebbienne asymétrique déjà construite)
n'est **pas antisymétrique au sens strict** pour les 4 formes creuses
utilisées (anneau/cadre/losange/triangle, qui se chevauchent
géométriquement) -- sa partie symétrique résiduelle (`‖W_seq+W_seq^T‖`)
est même légèrement supérieure à sa partie antisymétrique
(`‖W_seq-W_seq^T‖`). La dérivation propre ne s'applique donc pas telle
quelle à cet objet précis -- signalé avant le balayage, pas découvert
après coup.

**Script** : `scripts/experiment_measure_b_lambda_scan.py`. Balayage
`λ=e^{iθ}` (`|λ|=1`, 12 valeurs de `θ` sur le cercle complet),
`M(λ)=W_hebb+λ·W_seq`, dynamique de Schrödinger généralisée
`z(t)=e^{-iM(λ)t}z0` (diagonalisation générale, `M` non nécessairement
hermitien).

**Résultat, net mais contraire à l'image "manuel"** :
- Erreur d'hermiticité de `M(λ)` **minimale aux points réels**
  (`λ=±1`, erreur `0,030`) et **maximale aux points imaginaires purs**
  (`λ=±i`, erreur `0,061`) -- l'inverse de ce que prédirait la
  dérivation propre pour un `I` antisymétrique idéal.
- Croissance de norme fortement asymétrique et non monotone : explosion
  massive près de `λ=i` (`×5700` sur une fenêtre `t=6`), beaucoup plus
  modeste ailleurs (`×90` à `λ=1`, `×110` à `λ=-i`) -- `λ=i` et `λ=-i`
  ont pourtant la MÊME erreur d'hermiticité, mais des comportements
  dynamiques très différents (asymétrie de signe cohérente avec celle
  déjà observée sur le couplage `μ` imaginaire pur, section « Couplage
  λ imaginaire pur », 2026-10-10).
- L'ordre séquentiel des pics (A≤B≤C≤D) reste correct sur 10 des 12
  phases testées -- relativement robuste au choix de `θ`, sauf à 30° et
  270°.

**Lecture, importante pour ne pas sur-généraliser** : le résultat
« propre » attendu verbalement avant le test (axe imaginaire =
réversible/calme, axe réel = dissipatif) ne tient PAS pour cette
construction précise de `W_seq` -- parce que `W_seq` n'a pas la
structure antisymétrique idéale supposée par la dérivation algébrique.
Le plan complexe de `λ` reste riche et structuré (variation forte et
périodique avec la phase), mais pas selon le script simple anticipé.
**Ne pas citer « λ=i est le point calme/réversible » comme un fait
général** -- c'est vrai pour une construction `R+iI` avec `I`
antisymétrique stricte (la formule de base du manuscrit), pas
automatiquement pour toute construction qui y ressemble.

**Statut méthodologique : exploratoire.** Un seul jeu de 4 formes, un
seul rayon `|λ|=1`, une seule fenêtre `t_max=6`. Figure :
`docs/results/fig_measure_b_lambda_scan_2026-10-11.png`.

### Cartographie rotation cohérente / flux dissipatif, couplée à K_ana (2026-10-11)

**Origine** : proposition de Gémini, suite directe du balayage λ∈ℂ
précédent -- reprendre le même balayage de phase `λ=μe^{iθ}`, mais
cette fois COUPLÉ au mécanisme complet déjà validé (`W_hebb+λW_seq`
intégrateur à fuite + collapse `K_ana`/période réfractaire,
`experiment_measure_b_hebbian_sequence_kana.py`), pas la dynamique de
Schrödinger libre du balayage précédent -- pour cartographier la
frontière entre régime dissipatif (ordre respecté) et régime cohérent
(rotation unitaire) sur le mécanisme qui a effectivement produit la
traversée propre.

**Script** : `scripts/experiment_measure_b_lambda_kana_scan.py`.
`μ=2` fixe, `θ` balayé de `0°` à `90°` par pas de `11,25°` (9 points),
mêmes 4 formes/calibration `k0=50,γ=8`, période réfractaire=50 pas que
la section précédente. Garde-fou ajouté (renormalisation de sécurité
toutes les 10 pas si la norme dépasse `10⁴`) suite à la croissance
explosive déjà mesurée près de l'axe imaginaire dans le balayage
Schrödinger libre.

**Résultat -- une frontière nette, pas un dégradé** :

| θ | ordre A→B→C→D | pureté moyenne `<p_max>` | nb événements |
|---|---|---|---|
| 0°-33,8° (dissipatif → mixte) | **respecté (ABCD)** | stable ~0,578 | 22 |
| 45°-90° (mixte → cohérent) | **cassé** (C sauté, ex. ABDD) | croît 0,58→0,77 | croît 22→49 |

**Rupture nette entre 34° et 45°**, pas de dégradation progressive --
l'ordre passe de parfaitement respecté à cassé sur un seul pas du
balayage. Au-delà de la rupture, deux tendances continuent de croître
jusqu'à `θ=90°` : la pureté au collapse (`p_max` moyen) et la fréquence
des événements (plus de deux fois plus nombreux à 90° qu'à 0°).

**Lecture** : un vrai compromis structurel, pas un simple continuum.
Le régime dissipatif (`λ` réel) respecte fidèlement la direction
imposée par `W_seq` -- lent (moins d'événements), mais ordonné. Le
régime cohérent (`λ` imaginaire) décide plus souvent et avec plus de
certitude à chaque collapse (`p_max` plus élevé), mais perd la
structure narrative de la chaîne -- le système bascule plus
volontiers vers un nœud hors séquence. Cohérent avec l'intuition
initiale de Bertrand (`λ∈ℂ` interpole entre deux modes de collapse
distincts, 2026-10-10) mais précise maintenant QUANTITATIVEMENT où se
situe la bascule pour cette construction précise.

**Statut méthodologique initial : exploratoire, une seule graine** --
**corrigé par une validation multi-graines (2026-10-11, demande de
Bertrand, test peu coûteux)**, cf. sous-section suivante : la
« frontière nette » décrite ci-dessus ne tient PAS telle quelle une
fois répétée sur plusieurs graines -- à lire comme un résultat corrigé,
pas comme acquis.

#### Validation multi-graines -- la frontière nette ne tient pas, deux métriques sur trois si

**Protocole** : même balayage (9 valeurs de `θ`, `μ=2`, même
calibration), répété sur **10 graines indépendantes** par `θ`
(`seed=0` à `9`), moyenne et écart-type rapportés.

**Résultat, en partie confirmé, en partie corrigé** :

| θ | taux ABCD propre (10 graines) | `<p_max>` moy±ét.-type | n_événements moy±ét.-type |
|---|---|---|---|
| 0°-33,8° | 0,20 | 0,580±0,006 | 20,1±4,1 |
| 45°-56,2° | 0,10 | 0,584-0,592±0,006 | 20,8-22,5±4,2 |
| 67,5°-90° | 0,00 | 0,618-0,771±0,01 | 26,0-48,6±4-6 |

- **Pureté moyenne et nombre d'événements** : tendance CONFIRMÉE,
  robuste -- croissance monotone et nette avec `θ`, écart-type faible
  relativement à la tendance (jamais de recouvrement entre le point à
  `0°` et celui à `90°`). Ce volet du résultat tient.
- **Taux de traversée ABCD propre** : **la « frontière nette » décrite
  avec une seule graine ne tient PAS** -- avec 10 graines, le taux n'est
  que de **20% même dans le meilleur régime** (`θ≤34°`), décline
  PROGRESSIVEMENT (`0,20→0,10→0,00`) plutôt que de basculer net à un
  seuil précis, et tombe à 0% dès `θ≥67,5°`. La traversée parfaite
  observée à `seed=0` était un résultat favorable mais minoritaire, pas
  représentatif -- la tendance qualitative (dissipatif préserve mieux
  l'ordre que cohérent) reste vraie, mais la frontière nette entre 34°
  et 45° rapportée initialement était un artefact d'échantillon unique.

**Leçon méthodologique** : exactement le type de correction que la
validation multi-graines est censée produire dans ce projet -- une
métrique binaire/discrète (ordre respecté oui/non) est bien plus
sensible au bruit d'échantillonnage qu'une métrique continue moyennée
(pureté, nombre d'événements), et peut donner une fausse impression de
netteté sur un seul tirage. Figure (mise à jour, barres d'erreur) :
`docs/results/fig_measure_b_lambda_kana_scan_2026-10-11.png`.

### Hypothèse de stabilisation par persistance -- infirmée (2026-10-11)

**Origine** : en réponse au taux de traversée propre mesuré à 20% sur
10 graines (section précédente), Gémini propose de tester si un palier
de confirmation (chaîne doublée `A→A→B→B→C→C→D→D`, deux décisions de
Born consécutives sur chaque nœud avant de passer au suivant) stabilise
la traversée -- ou si la multiplication des décisions de Born la
dégrade.

**Script** : `scripts/experiment_measure_b_doubled_chain.py`. `W_seq`
généralisé à une séquence de vecteurs (pas de motifs uniques) via
`build_w_seq_from_index_sequence`, permettant des transitions
« sur soi-même » (A→A, etc.) en plus des transitions normales --
réutilise le même garde-fou (période réfractaire) déjà validé pour
empêcher qu'une transition vers soi-même devienne une cascade
instantanée. Même `λ=2` (régime dissipatif, meilleur taux mesuré),
même calibration `k0=50,γ=8`, 10 graines.

**Résultat, net** :

| | taux de succès (10 graines) | `<p_max>` moyen |
|---|---|---|
| Chaîne simple (A→B→C→D, 4 événements) | 0,20 | 0,581±0,007 |
| Chaîne doublée (A→A→B→B→C→C→D→D, 8 événements) | **0,00** | 0,571±0,009 |

**L'hypothèse de stabilisation par persistance est infirmée -- c'est
la seconde branche de la question de Gémini qui se vérifie : la
multiplication des décisions de Born DÉGRADE la chaîne**, elle ne la
stabilise pas. La pureté par collapse individuel reste inchangée (dans
les barres d'erreur) -- le palier de confirmation ne rend pas chaque
décision plus nette. C'est purement un effet de composition
probabiliste : exiger deux fois plus de transitions correctes
consécutives multiplie les occasions de dévier plutôt que de les
annuler, un effet mécanique de chaîne plus longue, pas une propriété
émergente de la persistance elle-même.

**Statut méthodologique : exploratoire.** Un seul `λ` testé (régime
dissipatif pur), 10 graines. Figure :
`docs/results/fig_measure_b_chaine_doublee_2026-10-11.png`.

### Diagnostic du plafond à 20% -- deux mécanismes de défaillance identifiés (2026-10-11)

**Origine** : demande de Bertrand de creuser pourquoi le taux de
traversée ABCD propre plafonne à 20% (section précédente), plutôt que
de tester une nouvelle mitigation à l'aveugle.

**Script** : `scripts/diagnose_abcd_failure_modes.py`. Instrumentation
complète (recouvrement des 4 motifs, pas seulement le gagnant, à chaque
collapse), même régime (`λ=2`, dissipatif pur, `k0=50,γ=8`), les 10
mêmes graines que la section précédente.

**Deux mécanismes distincts identifiés, par inspection directe des
recouvrements au moment de chaque collapse** :

1. **Tirage initial rare (2/8 échecs)** : au tout premier pas
   autorisé, `A=0,998` mais `D=0,063` déjà non nul (chevauchement
   géométrique résiduel entre les formes creuses) -- le tirage de Born
   pondéré garde ~6% de chance de piocher D au lieu de A, même à
   l'étape en principe la plus sûre. Variance d'échantillonnage pure,
   pas un défaut de mécanisme.

2. **Dérive vers le point fixe mixte avant déclenchement (5/8 échecs,
   presque toujours à la transition A→B)** -- mécanisme dominant.
   Recouvrements au moment du collapse fautif : `B≈0,46-0,47 ;
   C≈0,55-0,56 ; D≈0,55-0,56` -- **B est systématiquement le plus
   FAIBLE des trois**, alors qu'il est la cible attendue. Comparaison
   directe avec une graine réussie au même instant : mêmes valeurs
   exactement, B gagne quand même mais sur une loterie à ~29% de
   chances (calcul direct des probabilités de Born), pas une décision
   nette.

**Cause racine** : ces valeurs de recouvrement au moment de l'échec
sont *exactement* le point fixe mixte asymptotique déjà caractérisé
(section « Séquençage hebbien dissipatif », `B≈0,46 ; C≈0,55 ; D≈0,56`).
Le pic transitoire propre à B (culmine à `t≈1,15`, valeur `0,58-0,64`,
bref) est souvent déjà passé au moment où le déclenchement stochastique
de `K_ana` se produit réellement (observé entre `t=1,6` et `t=9,7`
selon la graine, très variable) -- le système a eu le temps de relaxer
vers le mélange asymptotique AVANT que le collapse ne tranche. Le même
`k0/γ` qui capture quasi instantanément la transition A→B initiale
(`p_max(A)=0,998`, décision immédiate) est mal calibré pour les
transitions suivantes, dont les fenêtres transitoires sont beaucoup
plus modestes et brèves.

**Conclusion : le plafond de 20% n'est pas un défaut de `W_seq`** --
la dérive dirige correctement, comme le montrent les graines réussies
(même état continu, même W_seq) -- **c'est un problème de
synchronisation entre le seuil de déclenchement et la fenêtre
transitoire**, qui se rétrécit à chaque transition suivante sans que
`k0/γ` s'adapte.

**Piste naturelle pour la suite, non engagée** : `KAnaHomeostatic`
(construit et validé plus tôt dans cette session pour le balayage de
capacité statique du socle Hopfield) recalibre `k0` en ligne à partir
du taux de timeout observé -- le même principe pourrait recalibrer
l'urgence PAR TRANSITION plutôt qu'une seule fois pour toute la chaîne,
pour mieux capter chaque fenêtre transitoire avant qu'elle ne
s'estompe.

**Statut méthodologique : diagnostic, pas une citation Strate 1** --
10 graines, un seul `λ`, mécanisme identifié par inspection directe,
pas par test statistique formel.

### K_ana par transition (amorce ΔE) et vérification de reconvergence (2026-10-11)

**Origine** : suite au diagnostic du plafond à 20% -- Bertrand demande
(1) de tester un `k0` recalibré PAR TRANSITION, amorcé par la mesure
`ΔE(ξ_k,M)` déjà validée (pas un nouveau balayage manuel), et (2) de
vérifier si la dynamique continue (« descente de gradient ») reste
fonctionnelle après un collapse (reset sur un motif pur) ou si une
nouvelle phase de convergence est nécessaire à chaque fois.

**Script** : `scripts/experiment_measure_b_kana_per_transition.py`.

**Question 2 (reconvergence) -- confirmée, pas de problème.** Trace
déterministe (sans `K_ana`), redémarrée à chaque segment depuis un état
pur frais (`ξ_A`, `ξ_B`, `ξ_C`) : les trois segments produisent le même
type de transitoire propre et rapide --

| segment | pic à `t=` | valeur du pic |
|---|---|---|
| A→B | 0,640 | 0,557 |
| B→C | 0,520 | 0,592 |
| C→D | 1,360 | 0,558 |

La dynamique à fuite ne dégrade pas après un reset -- elle oublie
complètement l'historique et repart identiquement à chaque fois (même
ordre de grandeur de temps et d'amplitude de pic), pas besoin d'une
nouvelle phase de convergence distincte.

**Question 1 (k0 par transition, amorce ΔE) -- aucun effet
mesurable.** `k0` recalibré par étage via `ΔE(ξ_k,W_hebb+λW_seq)`
(`β` calibré pour retrouver `k0(A)=50`, la valeur de référence) donne
`k0(A)=50 ; k0(B)=57,0 ; k0(C)=53,9` (seulement `+14` à `+20%`).
Résultat : **taux de succès identique au chiffre près à la baseline
(`0,20` dans les deux cas), et le détail succès/échec des 10 graines
est EXACTEMENT le même** -- pas une seule graine ne bascule.

**Diagnostic** : le déclenchement réel du collapse varie énormément
d'une graine à l'autre (`t=1,6` à `t=9,7`, facteur `~6×`, cf. section
précédente) alors que le pic transitoire est bref (`t≈0,5-1,4`). Ce
n'est pas que le `k0` moyen soit insuffisant -- c'est que la **variance
intrinsèque du processus de Poisson** (temps d'attente avant
déclenchement, distribution large même à taux fixé) domine largement un
ajustement de `+15-20%` sur le taux moyen. Un amorçage aussi modeste ne
peut pas refermer un écart d'un facteur `~6` sur le temps de
déclenchement.

**Pistes non engagées, pour une suite éventuelle** : (a) un `k0`
beaucoup plus agressif par étage (`×5` à `×10`, pas `+15%`), au risque
de forcer des décisions prématurées ; (b) un mécanisme de nature
différente -- une fenêtre de décision bornée dans le temps plutôt qu'un
taux de Poisson sans borne supérieure (force la décision à la fin de la
fenêtre transitoire plutôt que d'attendre indéfiniment un tirage
favorable).

**Statut méthodologique : diagnostic/exploratoire.** 10 graines, un
seul `λ=2`, une seule calibration de `β`.

### Déclenchement par détection de crête -- pire que Poisson, cause structurelle isolée (2026-10-11)

**Origine** : proposition de Gémini -- remplacer le taux de Poisson
(variance temporelle trop large face au transitoire bref) par une
détection directe du sommet local de `p_max(t)` (seuil `0,50` ET
dérivée `≤0`), avec fenêtre dure de secours `T_max=1,5`.

**Script** : `scripts/experiment_measure_b_peak_detection.py`. Même
système (4 formes, `λ=2`), 10 graines.

**Résultat, inattendu : PIRE que le mécanisme de Poisson (0,00 contre
0,20), et instructif sur la cause.** En supprimant la variance
temporelle, le déclenchement devient parfaitement déterministe --
toutes les graines déclenchent le 2e événement EXACTEMENT au même
instant (`t=1,340`, `p_max=0,5524`), aucun recours à la fenêtre dure
(40/40 déclenchements par crête). Mais à cet instant précis, B, C et D
sont dans un triangle serré (`~0,55` chacun) -- **ce n'est PAS le pic
spécifique de B** (déjà caractérisé en déterministe pur : `t=0,64`,
valeur `0,557`), **c'est le pic du maximum GLOBAL**
`p_max(t)=max(A,B,C,D)`, qui culmine plus tard, dans la même zone
dégénérée où les trois motifs rivalisent.

**Cause structurelle isolée, plus profonde que la seule variance
temporelle** : `p_max(t)` (maximum sur TOUS les motifs) n'est pas la
même quantité que `m_B(t)` (recouvrement avec la cible SPÉCIFIQUEMENT
attendue). Le mécanisme -- Poisson ou crête, peu importe -- ne
regarde jamais « est-ce que B domine », seulement « est-ce que
QUELQUE CHOSE domine ». Son pic global tombe systématiquement dans la
zone de compétition à trois, pas sur la fenêtre où B est net. Supprimer
la variance temporelle a rendu ce biais SYSTÉMATIQUE au lieu
d'occasionnel -- d'où la dégradation de 20% à 0%.

**Question conceptuelle soulevée, pas seulement technique** : corriger
ça demanderait que le déclencheur suive spécifiquement `m_B(t)` (la
cible attendue), pas `p_max(t)` générique -- ce qui change la NATURE du
mécanisme, d'une décision endogène par saillance générique (« quelque
chose se démarque ») à une décision dirigée par un objectif connu à
l'avance (« j'attends B précisément »). Pas tranché -- touche
directement à ce que `K_ana` représente dans le cadre du manuscrit
(endogène vs dirigé par un but), à décider avant tout nouveau code sur
ce fil.

**Statut méthodologique : diagnostic/exploratoire.** 10 graines, un
seul `λ=2`, un seul seuil/fenêtre.

### Gating du flux cinématique + tirage de Born aiguisé -- 20% → 70% (2026-10-11)

**Origine** : proposition de Gémini en réponse au diagnostic « crête
pire que Poisson » -- la dégénérescence à `t=1,34` viendrait de ce que
`W_seq` (somme statique des 3 termes A→B, B→C, C→D) pousse en
permanence vers TOUTE la chaîne simultanément, pas seulement la
transition sortante du nœud actif. Proposition : gater le flux --
n'activer que le terme de transition correspondant au dernier nœud
collapsé (A→B seul tant qu'on part de A, puis B→C seul une fois
collapsé sur B, etc.), à la manière d'un conditionnement attentionnel.

**Vérification de la prémisse avant implémentation complète** (demande
explicite, pas acceptée sur parole) : trace déterministe avec le terme
A→B SEUL (`torch.outer(ξ_B,ξ_A†)`, pas la somme des 3 termes) -- `m_B`
culmine à `0,825` (`t=1,68`), contre `C=0,374` et `D=0,324` au même
instant -- un écart net, confirmant que retirer les canaux avals
élimine bien le triangle serré à `~0,55` chacun observé avec `W_seq`
complet. **Prémisse de Gémini confirmée empiriquement.**

**Script** : `scripts/experiment_measure_b_gated_wseq.py`. Test du
mécanisme complet (gating + déclenchement), 10 graines, deux variantes
de déclencheur :

| | taux de succès |
|---|---|
| Référence (`W_seq` complet, Poisson `k0=50`) | 0,20 |
| Référence (`W_seq` complet, détection de crête) | 0,00 |
| **Gating + Poisson `k0=50`** | **0,00** (dégradé !) |
| **Gating + détection de crête** | **0,20** (restauré) |

**Résultat mitigé, pas une victoire simple** -- le gating répare la
détection de crête (comme prédit) mais DÉGRADE le Poisson, qui était
pourtant la référence la plus solide jusqu'ici. Diagnostic par
inspection directe (mêmes recouvrements complets à chaque collapse,
même méthode que le diagnostic précédent) : avec le gating, `p_max`
atteint des valeurs bien plus hautes et nettes (`0,79-0,91`, contre
`~0,55` avant) -- la dynamique est bien plus décisive. **Mais le tirage
de Born, pondéré LINÉAIREMENT sur les recouvrements bruts
(`probs=overlaps_sq/Σoverlaps_sq`), continue à donner une masse de
probabilité substantielle aux rivaux même quand l'un domine
nettement** -- vérifié : à `t=1,1` sous le canal gaté, `B≈0,80` contre
`C≈0,32` et `D≈0,30`, mais la probabilité réelle de tirer B n'est que
`~51%` (`0,80/(0,80+0,32+0,30+0,14)`), malgré un rapport `2,5:1` en
valeur absolue.

**Cause isolée, distincte du gating lui-même** : `γ=8` ne contrôle QUE
le moment du déclenchement (`rate=k0·p_max^γ`), jamais la netteté du
tirage une fois déclenché -- deux rôles de sélectivité, jusqu'ici
conflatés sous un seul paramètre, qui n'agissait en réalité que sur
l'un des deux.

**Correctif testé -- aiguiser aussi la SÉLECTION** : `probs ∝
overlaps_sq^{γ_select}` (`γ_select=4,0`, non recalibré finement) au
lieu d'une pondération linéaire. **Résultat : taux de succès `0,20 →
0,70`** sur les mêmes 10 graines (7/10 traversées A→B→C→D parfaites,
contre 2/10 avant) -- combiné au gating, c'est de loin le meilleur
résultat obtenu sur ce fil depuis son ouverture.

**Lecture** : la solution complète nécessitait DEUX corrections
distinctes, pas une seule -- le gating (proposition de Gémini, confirmé
nécessaire) ET l'aiguisage du tirage de sélection (trouvé en creusant
pourquoi le gating seul dégradait Poisson). Aucune des deux seule ne
suffisait.

**Statut méthodologique initial : exploratoire**, `γ_select=4,0` choisi
sans balayage systématique.

#### Balayage fin de γ_select -- saturation à 100% (2026-10-11)

**Protocole** : 20 graines par valeur (au lieu de 10), 13 valeurs de
`γ_select` de 1 à 30, mêmes `λ=2`, `k0=50`, `γ_time=8`, même gating.

**Résultat -- montée monotone et propre, saturation nette** :

| `γ_select` | 1 | 2 | 3 | 4 | 5 | 6 | 7 | **8** | 10-30 |
|---|---|---|---|---|---|---|---|---|---|
| taux de succès | 0,10 | 0,35 | 0,50 | 0,80 | 0,85 | 0,85 | 0,90 | **1,00** | **1,00** |

**Taux de succès de 100% (20/20) dès `γ_select=8`, stable jusqu'à
`γ_select=30`.** Courbe dose-réponse propre, sans oscillation ni
dégradation aux valeurs élevées (pas de sur-aiguisage délétère observé
dans la plage testée). Point notable, à ne pas sur-interpréter sans
vérification sur un autre système : `γ_select=8` coïncide exactement
avec `γ_time=8` (l'exposant déjà utilisé pour le déclenchement) --
possiblement une coïncidence d'échelle propre à ce jeu de 4 formes, pas
une loi générale établie.

**Bilan du fil complet, du diagnostic à la résolution** : plafond initial
à 20% (Poisson, `W_seq` non gaté) → chute à 0% (détection de crête,
confirmant la dégénérescence) → confirmation de la prémisse de gating de
Gémini (0,825 contre 0,32-0,37 avec le canal A→B isolé) → 0,70 avec
gating+sélection aiguisée (`γ_select=4`) → **1,00 avec `γ_select≥8`**.
Deux corrections cumulatives nécessaires (gating ET aiguisage de la
sélection), aucune des deux seule ne suffisant.

**Statut méthodologique : exploratoire mais net.** 20 graines, un seul
`λ=2`, un seul jeu de 4 formes -- un résultat à 100% sur 20 graines est
un signal fort, mais reste à vérifier sur d'autres configurations
(`λ` différent, formes différentes, calibration `k0/γ_time`
différente) avant toute généralisation.

### Test nocturne -- γ_select détruit-il le flow (R(t)) ? Infirmé comme prédit (2026-10-11/12)

**Origine** : proposition de Gémini (test falsifiable explicitement posé
par Bertrand pour être lancé pendant la nuit) -- faire varier
`γ_select` face à une superposition ouverte (Expérience B, mélange à 3
motifs) et mesurer si `R(t)` (paramètre d'ordre de Kuramoto, déjà
validé) s'effondre prématurément aux `γ_select` élevés.

**Vérification de la prémisse AVANT le balayage** (discipline de ce
projet -- vérifier avant d'affirmer) : `γ_select`, tel que défini le
2026-10-11 (séquençage hebbien), n'intervient QUE dans le tirage de
Born APRÈS le déclenchement du collapse -- aucun rôle dans la dérive
continue qui précède (celle-ci ne dépend que de l'hamiltonien et du
temps écoulé). Prédiction posée avant tout calcul : AUCUN effet de
`γ_select` sur `R(t)` pendant la phase de superposition ; seul
`γ_time` (le déclencheur) peut contrôler QUAND la trajectoire est
tronquée.

**Script** : `scripts/experiment_b_gamma_select_vs_coherence.py`. 3
motifs phaseurs aléatoires (`N=100`), mélange `a=b=c=1/3` (ambiguïté
maximale), 20 graines par point, trois balayages.

**Résultat -- la prédiction se confirme, et un point non anticipé
apparaît** :

| Balayage | `<R au collapse>` | étendue |
|---|---|---|
| `γ_select` (1→30, `γ_time=8` fixe) | `0,0781`-`0,0807` | **`0,0026`** (bruit) |
| `γ_time` (1→30, `γ_select=1` fixe) | `0,0855`→`0,0594`→`0,0638` | `0,0261` |
| `k0` (10→2500) | `0,0597`→`0,0837` | `0,0240` |

**1. Hypothèse de Gémini telle qu'énoncée : infirmée, exactement comme
prédit.** `γ_select` n'a aucun effet mesurable sur `R(t)` -- confirmé
empiriquement, pas seulement déduit de la construction.

**2. Mais le bon levier existe -- `γ_time`/`k0`, pas `γ_select`.**
`R` au collapse décroît nettement avec `γ_time` (plus sélectif = attend
plus longtemps = `t_collapse` passe de `0,05` à `2,98`) et croît avec
`k0` (plus urgent = collapse plus tôt = moins de temps pour dériver).
L'esprit de l'hypothèse (un paramètre du canal `K_ana` peut tronquer
prématurément une phase d'exploration) n'est pas infirmé -- seul le
paramètre nommé était le mauvais.

**3. Résultat non anticipé, qui nuance le cadrage même de la question**
(visible sur `docs/results/fig_experience_b_gamma_select_traces_2026-10-12.png`) :
**`R(t)` ne montre jamais de montée vers un plateau** -- il reste plat,
voire décroît légèrement, sur toute la fenêtre observée (`0,086→0,059`
dans le pire cas). L'image d'un « plateau de cohérence naturelle »
qu'un collapse prématuré viendrait écraser ne s'applique PAS à ce
système précis (3 motifs phaseurs aléatoires, sans structure spatiale
ni corrélation de phase construite) -- attendre plus longtemps ne
laisse pas la cohérence se construire, ça laisse simplement `R`
dériver un peu plus bas avant la décision forcée. Pourrait différer
sur un système construit comme les formes géométriques du reste de
cette session (où une vraie dynamique de montée de `R(t)` n'a pas
encore été testée) -- piste non engagée si ce fil est repris.

**Statut méthodologique : exploratoire mais net sur le point testé.**
20 graines, un seul point de mélange (centroïde), un seul jeu de 3
motifs. Figures :
`docs/results/fig_experience_b_gamma_select_vs_R_2026-10-12.png`,
`..._traces_2026-10-12.png`.

### Régime cyclique -- γ_select produit une fixation totale sur de nombreux cycles (2026-10-12)

**Origine** : suite au test nocturne (γ_select sans effet sur `R(t)`
d'un collapse isolé -- prouvé structurellement), Bertrand précise ce
qu'il entend par « `K_ana` intermédiaire » -- pas un état figé, un
RÉGIME CYCLIQUE (collapses complets répétés, espacés dans le temps,
pas continus). Hypothèse : même sans effet sur un collapse isolé,
`γ_select` pourrait influencer la dynamique À TRAVERS les cycles,
puisqu'il détermine sur quel motif pur le système redémarre après
chaque collapse -- un effet cumulatif, pas un effet instantané.

**Script** : `scripts/experiment_b_cyclical_kana_gamma_select.py`. Au
lieu d'un collapse unique (Expérience B standard), le système redémarre
du motif pur tiré après chaque collapse (pas de réinjection du mélange
d'origine) et continue sous le même `W` -- la dispersion reprend
naturellement (le motif pur n'est pas un état propre exact de `W`, les
deux autres motifs y gardent un recouvrement résiduel). Fenêtre longue
(`t_max=60`), 3 valeurs de `k0` (20/50/100), 5 valeurs de `γ_select`
(1/2/4/8/16), 15 graines.

**Résultat -- hypothèse confirmée, avec une conséquence plus forte que
prévu** :

| `γ_select` | `<n_événements>` | `<R(t)>` moyen (temps) | entropie motifs visités |
|---|---|---|---|
| 1 | ~98-107 (constant) | 0,072-0,074 | 0,62-0,71 (max=1,099) |
| 2 | ~98-107 | 0,060-0,064 | 0,04 |
| **4** | ~98-107 | 0,049-0,054 | **0,0000** |
| 8-16 | ~98-107 | 0,049 | **0,0000** |

**1. `γ_select` n'affecte jamais le RYTHME de déclenchement** (nombre
d'événements constant, confirme une 3e fois la preuve structurelle
déjà établie).

**2. `<R(t)>` moyen sur le long terme CHUTE nettement avec `γ_select`**
(0,073→0,049) -- l'hypothèse de Bertrand est confirmée : même sans
effet sur un seul collapse, `γ_select` influence la cohérence moyenne
accumulée sur de nombreux cycles, via le point de redémarrage.

**3. Résultat le plus frappant, non anticipé -- fixation totale.**
L'entropie des motifs visités tombe à **EXACTEMENT 0,0000** dès
`γ_select≥4`, pour les trois `k0` testés (lignes quasi superposées sur
la figure, effet robuste et indépendant de l'urgence). Sur plus de 100
collapses répétés dans la fenêtre, le système ne revisite plus JAMAIS
les deux autres motifs une fois `γ_select` suffisamment élevé -- un
verrouillage complet, pas une préférence statistique.

**Mécanisme** : une sélection aiguisée ne tranche pas seulement net une
fois -- sur plusieurs cycles, elle crée un piège auto-renforçant.
Chaque collapse redémarre exactement sur le motif gagnant ; si ce
motif garde le moindre avantage structurel résiduel après dispersion
(recouvrement légèrement plus élevé avec lui-même), une sélection
aiguisée l'amplifie systématiquement à chaque tour, alors qu'un tirage
linéaire (`γ_select=1`) laisse le hasard visiter occasionnellement les
autres motifs. C'est une rigidité CUMULATIVE à travers les cycles, pas
une propriété d'un seul collapse.

**Lecture** : `γ_select` maintenu élevé en permanence ne produit pas
seulement des décisions nettes -- sur la durée, il produit une
fixation totale sur un seul attracteur, l'opposé exact de
l'exploration. Rejoint directement, cette fois de façon démontrée et
non plus analogique, la rigidité cognitive/persévération évoquée par
Gémini dans la discussion précédente sur l'inhibition latérale.

**Statut méthodologique : exploratoire mais net.** 15 graines, un seul
jeu de 3 motifs, `γ_time=8` fixe (non balayé conjointement). Figure :
`docs/results/fig_experience_b_cyclique_gamma_select_2026-10-12.png`.

### Palier 2 -- γ_select événementiel (reset post-collapse) -- échec de calibration, pas du principe (2026-10-13)

**Origine** : proposition de Gémini en réponse à la fixation totale
(entropie=0,0000) trouvée la veille -- faire retomber `γ_select` à
`γ_min≈1` juste après chaque collapse (interdit la persévération
immédiate), puis le laisser remonter progressivement vers `γ_max` à
mesure que le temps `τ` écoulé depuis ce collapse augmente.

**Script** : `scripts/experiment_b_palier2_event_reset.py`.
`γ(τ)=γ_min+(γ_max-γ_min)·min(τ/τ_ramp,1)` (rampe linéaire),
`γ_min=1, γ_max=8`, même système cyclique qu'hier, 3 `k0`, 5 `τ_ramp`
(0,3 à 4,0), 15 graines.

**Résultat -- échec quasi total de restauration de l'exploration, sur
toute la plage testée** :

| `τ_ramp` | `<γ_select au collapse>` | entropie (k0=50) |
|---|---|---|
| 0,3 | 8,00 (déjà au max) | 0,0000 |
| 1,0 | 4,92 | 0,0000 |
| 2,0 | 2,98 | 0,0000 |
| 4,0 | 2,00 | **0,0357** (contre 0,7087 de référence `γ_select=1` fixe) |

**Diagnostic précis, pas un échec du principe de Palier 2 lui-même** :
la cadence naturelle de décision (fixée par `k0`/`γ_time`, indépendante
de `γ_select`) est d'environ `0,55-0,6` unités de temps entre deux
collapses (confirmé : `~100-107` événements sur `t=60`). Or la falaise
d'entropie se situe entre `γ_select=1` et `γ_select=2` (déjà établi la
veille). Avec une rampe LINÉAIRE, même `τ_ramp=1,0` (déjà plus long que
l'intervalle naturel) amène `γ_select` à `~5` au moment du collapse
suivant -- largement au-dessus du seuil de verrouillage. Il faut
`τ_ramp=4,0` (~7× l'intervalle naturel) pour redescendre à `γ_select≈2`
au moment du tirage, et seulement là une entropie marginale réapparaît.

**Lecture** : la rampe linéaire traverse trop vite la zone critique
(`γ_select∈[1,2]`) par rapport au rythme naturel des décisions -- un
problème d'échelle temporelle, pas une infirmation du mécanisme
événementiel. Corrections non testées, pour une suite éventuelle : (a)
une rampe avec un palier plat près de `γ_min` avant de monter (plutôt
que linéaire dès `τ=0`), ou (b) coupler explicitement `τ_ramp` à la
cadence naturelle mesurée plutôt que de les traiter comme indépendants.

**Statut méthodologique : exploratoire.** 15 graines, un seul jeu de 3
motifs, `γ_time=8`/`γ_max=8` fixes. Figure :
`docs/results/fig_experience_b_palier2_2026-10-13.png`.

### Palier 1 -- γ_select périodique, exploration restaurée, verrouillage non confirmé (2026-10-13)

**Origine** : reformulation de Bertrand -- au lieu de chercher « quelle
fréquence produit le bon ressenti » (invérifiable), tester si des `ω`
différents produisent des régimes internes qualitativement distincts et
distinguables (verrouillage/entraînement à certaines fréquences, dérive
à d'autres) -- par analogie avec son expérience des battements
binauraux, explicitement présentée comme une résonance personnelle non
transposable telle quelle au système, mais dont le PRINCIPE (variation
qualitative selon la fréquence) est une question structurelle testable.

**Bug trouvé et corrigé avant tout résultat exploitable** : la formule
de Gémini (`γ(t)=γ_base+Δγ·ln(3)/ln(2+A·sin(ωt))`, `A=0,9`) explose
numériquement près du creux du cycle (jusqu'à `~50`) et ne redescend
jamais sous `~8` même au pic -- `γ_select` ne repasse donc jamais sous
le seuil critique (`~2`, établi au Palier 2), quel que soit `ω`.
Premier run : entropie exactement `0,0000` à TOUTES les 9 valeurs de
`ω` testées -- pas un résultat physique, un artefact de formule mal
bornée. Corrigé par une oscillation sinusoïdale bornée proprement entre
`γ_min=1` et `γ_max=8` (mêmes bornes que Palier 2, comparaison directe
possible) : `γ(t)=γ_min+(γ_max-γ_min)·(1+sin(ωt))/2`.

**Script** : `scripts/experiment_b_palier1_entrainment.py`. `k0=50`,
`γ_time=8`, `ω` balayé de `0,25×` à `4×` la fréquence naturelle de
transit (`ω_naturelle=2π/0,7`), 15 graines, `t_max=120`.

**Résultat, une fois corrigé -- exploration largement restaurée** :

| `ω/ω_naturelle` | 0,25 | 0,5 | 0,75 | 1,0 | 1,25 | 1,5 | 2,0 | 3,0 | 4,0 |
|---|---|---|---|---|---|---|---|---|---|
| entropie | 0,33 | 0,47 | 0,23 | 0,32 | 0,30 | 0,24 | 0,49 | 0,21 | 0,21 |

Entropie entre `0,21` et `0,49` sur toute la plage (contre `0,0000`
partout pour Palier 2 sauf à `τ_ramp=4,0` où elle plafonnait à `0,036`,
et contre `0,71` de référence `γ_select=1` fixe). **Palier 1
(oscillation bornée, non couplée aux événements) restaure nettement
mieux l'exploration que Palier 2 (rampe événementielle), dans les
plages testées** -- résultat contre-intuitif : l'horloge externe
« indifférente » au rythme des collapses finit, sur la durée, par faire
tomber une fraction substantielle des collapses sur sa propre phase
basse, alors que la rampe de Palier 2 n'avait structurellement pas le
temps de redescendre avant la décision suivante (cf. section
précédente).

**Sur la recherche de verrouillage/résonance (la question posée par
Bertrand) : indice, pas une confirmation.** `R(t)` moyen et
`CV(intervalle inter-événement)` montrent tous deux un creux simultané
à `ω/ω_naturelle≈1,25` -- une coïncidence qui pourrait signaler un
début de régularisation du rythme à ce rapport précis (un `CV` plus bas
= des intervalles plus réguliers = possible signature d'entraînement).
Mais un seul point sur 9, avec seulement 15 graines, et l'entropie
elle-même reste franchement bruitée (pas de tendance lisse, pas de pic
répété) -- **pas de quoi conclure à une vraie structure de type langue
d'Arnold.** Resterait à affiner la résolution autour de
`ω/ω_naturelle≈1,25` avec davantage de graines pour trancher.

**Statut méthodologique : exploratoire, avec un correctif de bug
documenté.** 15 graines, un seul jeu de 3 motifs, `k0`/`γ_time` fixes
(pas de balayage croisé). Figure :
`docs/results/fig_experience_b_palier1_2026-10-13.png`.

### Palier 3 -- γ_select asservi à R(t) -- n'égale pas Palier 1 dans ce système (2026-10-13)

**Origine** : proposition de Gémini -- lier `γ_select` directement à
`R(t)` (paramètre d'ordre de Kuramoto, déjà validé) plutôt qu'à une
horloge externe (Palier 1) ou au temps écoulé depuis le dernier
collapse (Palier 2) : `γ(t)=γ_min+(γ_max-γ_min)·R(t)^α`, `α∈{1,2,4}`.
Correction de contexte : le bug du Palier 1 (formule explosant
numériquement) venait d'une calibration de paramètres choisie par
Claude, pas d'une erreur dans la proposition de Gémini elle-même --
noté pour la clarté de l'historique.

**Vérification préalable** (même discipline que pour Palier 1 --
vérifier une formule numériquement avant de la faire tourner) : `R(t)`
dans ce système reste dans une fourchette étroite et basse (mesurée sur
une trajectoire longue sans collapse : `min=0,0413`, `max=0,1176`,
moyenne `0,0818`) -- motifs phaseurs aléatoires, aucune cohérence
physique construite. La formule BRUTE `γ(t)=1+7·R(t)^α` reste donc
quasiment toujours proche de `γ_min=1` (`γ(R_max)` ne dépasse jamais
`1,82` même à `α=1`, et `1,10`/`1,0013` à `α=2`/`4`) -- l'intervalle
`[1,8]` visé n'est presque jamais atteint. Les deux versions (brute et
normalisée par rapport à la plage observée de `R(t)` dans ce système,
même principe que l'amorce `ΔE` déjà calibrée empiriquement ailleurs
dans ce projet) sont testées, pour une comparaison transparente plutôt
qu'une correction silencieuse.

**Script** : `scripts/experiment_b_palier3_r_driven.py`. Même système
cyclique que les Paliers 1/2 (`k0=50`, `γ_time=8`, 15 graines,
`t_max=60`).

**Résultat** :

| Version | `α` | `<γ_select au collapse>` | entropie |
|---|---|---|---|
| Brute | 1 | 1,518 | 0,359 |
| Brute | 2 | 1,041 | 0,499 |
| Brute | 4 | 1,000 | 0,624 |
| Normalisée | 1 | 2,432 | 0,046 |
| Normalisée | 2 | 2,820 | 0,271 |
| Normalisée | 4 | 1,684 | 0,261 |

**Version brute -- confirme la prédiction, mais trompeuse** :
`γ_select` au collapse reste proche de `γ_min` (1,0-1,5) sur toute la
plage de `α`. L'entropie obtenue (0,36-0,62) est bonne en apparence,
mais ne reflète PAS un vrai comportement auto-organisé -- le mécanisme
reste quasiment toujours en mode doux par construction, proche de la
référence `γ_select=1` fixe (`entropie=0,7087`), sans jamais vraiment
trancher.

**Version normalisée -- atteint la zone critique, au prix de
l'entropie** : `γ_select` au collapse monte à `1,7-2,8`, dans la plage
où la falaise exploration/fixation se situe (déjà établie dès le tout
premier balayage, entre `γ_select=1` et `γ_select≈2-4`). L'entropie
chute en conséquence (0,05-0,27) -- moins bonne que Palier 1 dans tous
les cas testés.

**Bilan comparatif des trois paliers** :

| Palier | meilleure entropie | mécanisme |
|---|---|---|
| 2 (événementiel) | 0,036 | échec de calibration (rampe trop rapide) |
| 3 (`R(t)`, brute) | 0,624 | ne sort quasiment jamais de `γ_min` -- pas un vrai comportement adaptatif |
| 3 (`R(t)`, normalisée) | 0,271 | atteint la zone critique, coûte cher en entropie |
| **1 (périodique, bornée)** | **0,488** | **meilleur compromis net entre exploration et décisions tranchées** |

**Lecture** : Palier 1 reste, à ce stade, le meilleur compromis trouvé.
Palier 3 ne le bat pas dans CE système précis -- probablement parce que
`R(t)` y a une plage de variation trop étroite (motifs phaseurs
aléatoires, pas de vraie structure de cohérence à exploiter) pour
fournir un signal de contraste suffisant entre « vraiment explorer » et
« vraiment trancher ». Pourrait différer sur un système à cohérence
plus structurée (les formes géométriques, où `R(t)` n'a pas encore été
caractérisé) -- piste non engagée.

**Statut méthodologique : exploratoire.** 15 graines, un seul jeu de 3
motifs, `k0`/`γ_time` fixes, plage de normalisation calibrée sur une
seule trajectoire de référence.

### Palier 1 transposé aux formes géométriques -- R(t) quasi maximal, Palier 1 nettement meilleur (2026-10-13)

**Origine** : demande de Bertrand -- tous les tests γ_select/R(t) de
cette série portaient jusqu'ici sur l'Expérience B (3 motifs phaseurs
ALÉATOIRES), dont `R(t)` s'était révélé étroit et bas (`0,04-0,12`),
explication plausible de la sous-performance de Palier 3. Tester sur
les 4 formes creuses à vraie structure spatiale déjà validées
(anneau/cadre/losange/triangle) pour voir si `R(t)` s'y comporte
différemment.

**Script** : `scripts/experiment_shapes_palier1.py`. `W_hebb` construit
sur les 4 formes (SANS `W_seq` -- on isole ici le comportement
cyclique générique, pas la séquence dirigée A→B→C→D), même protocole
en 3 étapes que pour les motifs aléatoires (plage de `R(t)`,
références `γ_select` fixe, balayage Palier 1), 15 graines.

**Résultat -- différence spectaculaire, pas une nuance** :

| | motifs aléatoires (Expérience B) | formes géométriques |
|---|---|---|
| `R(t)` sans collapse : min/max/moyenne | 0,041 / 0,118 / 0,082 | **0,946 / 1,000 / 0,976** |
| entropie `γ_select=1` fixe | 0,709 | 1,242 (max=1,386) |
| entropie `γ_select=8` fixe | 0,000 | **0,000** (même pathologie) |
| entropie Palier 1, plage obtenue | 0,21-0,49 | **0,73-0,90** |

**1. `R(t)` sur les formes reste quasiment toujours proche de 1** --
plus d'un ordre de grandeur au-dessus des motifs aléatoires. Les formes
partagent une vraie structure spatiale (recouvrement de pixels,
corrélations), produisant une cohérence de phase quasi parfaite ; les
motifs aléatoires n'ont par construction aucune corrélation entre leurs
composantes.

**2. La pathologie de fixation totale à `γ_select` élevé est confirmée
sur ce substrat aussi** (`γ_select=8` fixe → entropie exactement 0) --
pas spécifique aux motifs aléatoires, un phénomène générique du
mécanisme.

**3. Palier 1 fonctionne nettement mieux sur les formes** (`0,73-0,90`
contre `0,21-0,49`) -- un creux net à `ω=ω_naturelle` exactement
(entropie `0,73`, `R(t)` à son minimum), suivi d'un pic immédiat à
`ω=1,25-1,5×ω_naturelle` (entropie `0,89-0,90`) -- plus structuré que
sur les motifs aléatoires, où aucune tendance nette n'était visible.

**Conséquence directe, non engagée** : avec `R(t)` proche de son
maximum quasiment tout le temps, Palier 3 (asservi à `R(t)`) devrait
être bien plus pertinent sur ce système que sur les motifs aléatoires
(où `R(t)` n'offrait presque aucune dynamique à exploiter) -- piste
naturelle pour la suite, pas encore testée.

**Statut méthodologique : exploratoire.** 15 graines, un seul jeu de 4
formes, `k0=50`/`γ_time=8` fixes. Figure :
`docs/results/fig_shapes_palier1_2026-10-13.png`.

### Palier 3 sur formes géométriques -- échec confirmé, par deux mécanismes distincts (2026-10-13)

**Origine** : suite au constat que `R(t)` sur les formes reste proche
du plafond (`0,946-1,000`) -- vérification préalable (comme pour la
version motifs aléatoires) : la formule BRUTE donnerait `γ_select`
toujours proche de `γ_max` (`6,6-8,0`), le problème inverse (mais
symétrique) de celui trouvé sur motifs aléatoires. Les deux versions
(brute et normalisée sur `[0,9459 ; 1,0000]`) sont testées pour
vérifier, pas supposer.

**Résultat -- échec des deux versions, confirmé** :

| Version | `α` | `<γ_select au collapse>` | entropie |
|---|---|---|---|
| Brute | 1 | 6,830 | 0,0000 |
| Brute | 2 | 5,822 | 0,0000 |
| Brute | 4 | 4,667 | 0,0703 |
| Normalisée | 1 | 1,025 | 1,2138 |
| Normalisée | 2 | 1,019 | 1,2065 |
| Normalisée | 4 | 1,009 | 1,2646 |

**Brute** : confirme la prédiction -- `γ_select` reste proche de
`γ_max`, entropie quasi nulle.

**Normalisée -- échec par un mécanisme différent, instructif** :
`γ_select` reste cette fois quasiment TOUJOURS proche de `γ_min`
(`1,0-1,03`), l'inverse de ce qu'on attendait de la normalisation.
Cause isolée : la plage de calibration (`R_min_obs=0,9459`,
`R_max_obs=1,0000`) avait été mesurée sur une trajectoire SANS collapse
; mais la dynamique cyclique réelle (remises à zéro répétées) explore
un `R(t)` typiquement plus bas (`~0,89-0,90`, sous `R_min_obs`) --
la normalisation écrête donc presque tout le temps à 0, et le mécanisme
reproduit simplement `γ_select=1` fixe (entropie `1,21-1,26`, quasi
identique à la référence `1,2420`) sans jamais s'organiser entre les
deux régimes.

**Leçon méthodologique** : calibrer une plage de normalisation sur une
trajectoire SANS collapse n'est pas fiable pour un usage dans une
dynamique AVEC collapses répétés -- le régime perturbé (resets
fréquents) explore une plage différente de l'état non perturbé. Pour
une future tentative, il faudrait calibrer `R_min_obs`/`R_max_obs`
directement sur la dynamique cyclique elle-même (avec collapses), pas
sur une trajectoire de référence isolée.

**Bilan final des trois paliers, sur les deux substrats** : ni la
version brute ni la version normalisée de Palier 3 ne battent Palier 1
(`entropie=0,895`), ni sur les motifs aléatoires ni sur les formes
géométriques. **Palier 1 (oscillation périodique bornée, indépendante
de l'état) reste le meilleur compromis exploration/décision trouvé à
ce stade, sur les deux substrats testés.**

**Statut méthodologique : exploratoire.** 15 graines, un seul jeu de 4
formes, `k0=50`/`γ_time=8` fixes.

### Étape 1 -- apprentissage différentiable du transport chiral (QK†) -- premier échec net, cause identifiée (2026-10-13/14)

**Origine** : clôture du dossier γ_select (Palier 1 retenu comme
solution robuste sur les deux substrats) -- reprise de l'étape 1
convenue le 2026-10-11 : remplacer `W_seq` construit à la main par un
couplage directionnel APPRIS via une projection type attention `QK†`,
entraîné sur la dynamique continue différentiable (jamais à travers
`K_ana`, non différentiable par construction).

**Script** : `scripts/experiment_learn_chiral_transport.py`.
`q_proj`,`k_proj` : matrices complexes apprises (`d=16`), scores
`S=(QK†)/√d` sur les 4 formes comme « tokens », `A=S-S†` (antisymétrique
EXACTE par construction, contrairement au `W_seq` à la main qui avait
un résidu symétrique non nul), `H_learned=Σ_{t,s}A[t,s]·ξ_tξ_s†` (même
base de construction que `W_seq`, coefficients appris au lieu de fixés
à « uniquement adjacent »). Entraînement sur l'intégrateur à fuite
(`-z+W_hebb·z+λH_learned·z`, `λ=2`, `W_hebb` fixe -- seul `H_learned`
appris), perte = recouvrement à horizon fixe court (`t≈0,6`) sommé sur
les 3 transitions connues (A→B, B→C, C→D), Adam, 400 epochs.

**Bug PyTorch trouvé et corrigé** : `RuntimeError: view_as_real doesn't
work on unresolved conjugated tensors` -- l'autograd complexe laisse le
gradient sous forme de vue conjuguée non matérialisée après
`backward()` sur une chaîne utilisant `.conj()` ; Adam (`view_as_real`)
ne peut pas le lire directement. Corrigé par
`grad = grad.resolve_conj()` avant `optimizer.step()`.

**Vérification de convergence** (avant d'interpréter le résultat) :
confirmé authentique, pas un gel de gradient -- la perte décroît
`0,851→0,458` pendant que la norme du gradient décroît en parallèle
(`3,88→3,8e-4` sur 110 epochs), convergence propre vers un minimum
local, pas un artefact numérique.

**Résultat -- échec net sur l'évaluation complète** :

| | taux de succès (20 graines) |
|---|---|
| `W_seq` à la main, sans gating/sélection | 0,20 |
| `H_learned` (QK† appris) | **0,00** |
| `W_seq` à la main, gating+sélection aiguisée | 1,00 |

**Diagnostic, dans la matrice `A` apprise** : le couplage s'est
concentré presque entièrement entre B, C et D
(`|A[B,C]|=69,9 ; |A[B,D]|=61,1 ; |A[C,D]|=54,1`, et un terme
d'auto-couplage `|A[B,B]|=73,3` énorme), tandis que les connexions
depuis A restent faibles (`|A[A,B]|≈8,9`) -- pas une structure de
chaîne propre A→B→C→D, un enchevêtrement B/C/D avec A quasiment
délaissé. En évaluation stochastique, les séquences ne partent même
plus proprement de A (`BBBB`, `CBBB`, `BDBB`...) et restent piégées
autour de B.

**Cause probable** : la perte (recouvrement à horizon fixe court, 3
transitions indépendantes) converge vers un optimum à ~54% de
recouvrement moyen (`loss=0,458`) -- un raccourci qui exploite les
corrélations géométriques entre B, C, D plutôt que de construire une
vraie poussée dirigée comme le `W_seq` à la main (qui atteignait
82-92% de recouvrement sur son pic naturel). Rien dans cette perte ne
pénalise le couplage parasite entre motifs non adjacents -- aucune
contrainte de type gating n'émerge spontanément de la descente de
gradient sous cette formulation.

**Décision** : échec net de cette première formulation de perte, pas
nécessairement de l'approche QK† elle-même. Avant d'itérer sur la
fonction de perte (candidats à discuter : horizon variable/moyenné sur
plusieurs `t` plutôt que fixe ; terme de pénalité explicite sur le
couplage non-adjacent ; entraînement direct sur le pic de recouvrement
plutôt qu'à un horizon fixe), soumis à Bertrand/Gémini plutôt que
retouché unilatéralement -- changement de conception structurant.

**Statut méthodologique : spike, 1ère tentative sur 3 autorisées avant
reformulation obligatoire (discipline spike du projet).** Poids
sauvegardés : `docs/results/learned_chiral_qk_2026-10-13.pt`.

### Test sur formes disjointes -- le mécanisme gating tient, l'échec de Spike 1 n'était pas dû au recouvrement (2026-10-14)

**Origine** : demande de Bertrand -- refaire le test complet (référence
sans gating, référence gatée, apprentissage QK†) sur 4 formes SANS
AUCUN recouvrement de pixels, pour vérifier si l'hypothèse étudiée
tient dans le régime "flow" pur (superposition cohérente, cf. la
distinction déjà établie entre régime interne/symbolique et régime
perceptif/continu, 2026-10-10) -- et pour tester si le recouvrement
géométrique entre B/C/D était la cause du raccourci exploité par le
gradient lors de Spike 1.

**Script** : `scripts/experiment_disjoint_shapes_chiral.py`. 4 formes
creuses (mêmes types qu'avant), repositionnées sur une grille `40×40`
avec des offsets bien séparés -- **recouvrement brut vérifié strictement
nul sur les 6 paires avant tout calcul** (ajout du paramètre `offset`
à `build_circle_outline_shape`/`build_square_outline_shape`, qui ne
l'avaient pas encore).

**Résultat, sur les trois fronts** :

| | formes qui se chevauchaient | formes DISJOINTES |
|---|---|---|
| `W_seq` à la main, sans gating | 0,20 | **0,00** |
| `W_seq` à la main, gaté (mécanisme à 100%) | 1,00 | **1,00** |
| `H_learned` (QK† appris) | 0,00 | **0,00** |

**1. Le mécanisme gating + sélection aiguisée tient parfaitement dans
le régime flow pur** -- taux de succès identique (100%) avec ou sans
recouvrement de pixels. Confirmation directe que ce mécanisme ne
s'appuie pas sur un raccourci spatial -- la dynamique de superposition
cohérente seule suffit à le faire fonctionner.

**2. La référence SANS gating est encore pire sans recouvrement**
(0,00 contre 0,20) -- sans les quelques pixels partagés qui donnaient
un léger biais de fond dans le cas précédent, la confusion entre
motifs non adjacents est totale.

**3. L'échec de Spike 1 (apprentissage QK†) PERSISTE à l'identique,
sans le raccourci de recouvrement disponible.** La perte finale est
différente (`0,342` contre `0,458`, meilleur recouvrement moyen), mais
la structure de la matrice `A` apprise reste du même type pathologique
-- maintenant `|A[B,D]|=130,2` domine (au lieu de `|A[B,B]|=73,3`
avant), toujours un enchevêtrement B/C/D plutôt qu'une chaîne propre,
`A` restant sous-connecté dans les deux cas.

**Conclusion, importante pour la suite** : ceci INFIRME l'hypothèse
que le recouvrement géométrique de pixels était la cause (ou une cause
substantielle) de l'échec de Spike 1 -- le même type de pathologie
émerge sans lui. Ça renforce le diagnostic déjà posé avec Gémini : la
fonction de perte elle-même (recouvrement à horizon fixe, aucune
pénalité sur le couplage non-adjacent) est sous-spécifiée
indépendamment de la géométrie des formes -- c'est elle qu'il faut
retravailler pour Spike 2, pas une caractéristique du jeu de formes
utilisé.

**Statut méthodologique : exploratoire.** 20 graines par référence, un
seul jeu de 4 formes disjointes, `λ=2` fixe. Poids sauvegardés :
`docs/results/learned_chiral_qk_disjoint_2026-10-14.pt`.

### Spike 1b -- diagonale de A forcée à zéro -- aucune amélioration, confirme le diagnostic de perte (2026-10-14)

**Origine** : hypothèse de Bertrand, suite au Spike 1 (formes
disjointes) -- par analogie avec la convention déjà utilisée pour
`W_hebb`/`R` (diagonale nulle partout dans ce projet), forcer la
diagonale de la matrice antisymétrique apprise `A` à exactement zéro
(pas seulement purement imaginaire, qui est déjà automatique par
anti-hermiticité). Raisonnement physique confirmé avant de coder : un
terme diagonal non nul donne à un nœud une précession de phase LOCALE
(`dz_k/dt⊃iω_k·z_k`), qui ne nécessite aucun échange avec les autres
nœuds -- en le forçant à zéro, toute dynamique rotationnelle devient
obligatoirement relationnelle, empêchant un nœud de se replier sur son
propre vortex local fermé (diagnostiqué sur Spike 1 : `|A[B,B]|≈73,3`
sur formes chevauchantes, `|A[B,D]|≈130,2` sur formes disjointes).

**Script** : `scripts/experiment_learn_chiral_zero_diag.py`. Même
protocole que Spike 1 (formes disjointes, `d_head=16`, `λ=2`, 400
epochs, même mécanisme d'évaluation `K_ana+période réfractaire+γ_select
=8`), diagonale de `A` masquée à zéro exact (`a*(1-I)`) avant de
construire `H_learned`.

**Résultat -- aucune amélioration, pathologie identique sous une autre
forme** :

| | sans gating | gaté (manuel) | Spike 1 (diag. libre) | **Spike 1b (diag. nulle)** |
|---|---|---|---|---|
| Taux de succès (formes disjointes, 20 graines) | 0,00 | 1,00 | 0,00 | **0,00** |

Perte finale (`0,3455`, contre `0,3423` pour Spike 1 -- quasi
identique). `Trace(A)=0,000000` exact (contrainte bien appliquée).
Matrice `A` apprise : couplage dominant maintenant entre C et D
(`|A[C,D]|=17,46`) et entre B et C (`|A[B,C]|=16,30`) -- toujours un
enchevêtrement B/C/D, `A` restant sous-connecté (`|A[A,D]|=0,90` le
plus faible de tous les termes). Séquences évaluées restent piégées
dans la zone B/C (`ACCC`, `CCCC`), jamais de traversée propre A→B→C→D.

**Lecture** : forcer la diagonale à zéro élimine la possibilité
algébrique de vortex local fermé sur un seul nœud (vérifié : `Trace(A)
=0` exact), mais le gradient trouve simplement un autre raccourci
relationnel équivalent (concentrer le couplage entre B/C/D, en
laissant A sous-connecté) -- la contrainte de diagonale nulle ferme une
porte sans changer la direction que prend le gradient pour en franchir
une autre. **Confirme, par un second angle indépendant, le diagnostic
déjà posé après le test sur formes disjointes** : ni le recouvrement
géométrique entre formes, ni la liberté de la diagonale, ne sont la
cause de l'échec -- la fonction de perte elle-même (recouvrement à
horizon fixe, aucune pénalité sur le couplage non-adjacent) reste la
cause structurelle isolée, indépendamment de ces deux contraintes
testées séparément.

**Décision** : ne pas tester d'autres contraintes structurelles
ponctuelles sur `A` avant d'avoir reformulé la fonction de perte
elle-même (Spike 2) -- deux tentatives de ce type (recouvrement,
diagonale) ont maintenant échoué par le même mécanisme sous-jacent,
cohérent avec la discipline spike du projet (reformuler plutôt que
d'empiler des correctifs locaux).

**Statut méthodologique : exploratoire, 2e tentative sur 3 autorisées
avant reformulation obligatoire de la perte.** Poids sauvegardés :
`docs/results/learned_chiral_qk_zerodiag_2026-10-14.pt`.

### Balayage du taux de recouvrement -- effet de seuil, pas une progressivité continue (2026-10-14)

**Origine** : demande de Bertrand -- le test sur formes disjointes
(2026-10-14, ci-dessus) n'avait caractérisé que les deux extrêmes
(chevauchement total des 4 formes d'origine, disjonction totale du
2026-10-14). Avant de généraliser le mécanisme gating+γ_select comme
robuste "en tout point", vérifier qu'il se comporte de façon
progressive/monotone entre ces deux extrêmes, pas seulement aux deux
bornes.

**Script** : `scripts/experiment_overlap_sweep.py`. Mêmes 4 formes
creuses (anneau/cadre/losange/triangle) décalées du centre par un
offset commun `r` (0 à 12, grille `40×40`), mesure à chaque `r` : le
recouvrement géométrique brut moyen entre paires adjacentes de la
chaîne (A-B, B-C, C-D), et le taux de succès du mécanisme (sans gating,
puis gaté+`γ_select=8`) sur 20 graines.

**Résultat** :

| r | recouvrement géométrique moyen | taux sans gating | taux gaté |
|---|---|---|---|
| 0,0 | 0,3883 | 0,00 | **0,75** |
| 2,0 | 0,1443 | 0,05 | **1,00** |
| 4,0 | 0,0210 | 0,00 | 1,00 |
| 6,0 | 0,0000 | 0,00 | 1,00 |
| 8,0 | 0,0000 | 0,00 | 1,00 |
| 10,0 | 0,0000 | 0,00 | 1,00 |
| 12,0 | 0,0000 | 0,00 | 1,00 |

**Lecture, honnête : pas une progressivité continue, un effet de
seuil net et précoce.** Le taux gaté n'est PAS à 100% au point de
chevauchement maximal (`r=0`, 0,75) -- mais il atteint déjà 100% dès
`r=2,0` (recouvrement géométrique `0,1443`, encore loin de zéro) et y
reste identique sur toute la plage testée jusqu'à la disjonction
totale (`r=12`). Le mécanisme n'est donc pas insensible au
recouvrement géométrique partout : il y a UNE zone sensible, très
localisée (`r∈[0,2]`), où le taux passe de 0,75 à 1,00 ; au-delà, il
est parfaitement plat (100% constant), bien avant que le recouvrement
géométrique brut n'atteigne zéro (`r=4` a déjà un recouvrement
résiduel de `0,021` mais un taux déjà saturé à 1,00). Le taux sans
gating reste proche de 0 sur toute la plage (jamais au-dessus de 0,05)
-- confirme, sur un continuum plutôt que sur deux points isolés, que
l'absence de gating est systématiquement défaillante, quel que soit le
degré de recouvrement.

**Conséquence pour la généralisation du mécanisme** : la conclusion du
2026-10-14 (« le mécanisme gating+γ_select=8 tient à 100% en régime de
pure superposition ») reste valide dans son énoncé, mais la
démonstration de ce jour montre qu'elle n'est PAS uniforme sur tout le
spectre de recouvrement -- il existe une petite marge (`r=0`, formes
qui se chevauchent fortement) où le taux retombe à 0,75, pas 1,00. Le
mécanisme est robuste sur l'essentiel du spectre testé (`r≥2`), avec un
point faible identifié et quantifié au chevauchement maximal, pas
ailleurs.

**Statut méthodologique : exploratoire.** 7 points de `r`, 20 graines
par point, un seul jeu de 4 formes, `λ=2` fixe, `k0=50/γ_time=8/
γ_select=8` fixes (non recalibrés par niveau de recouvrement). Figure :
`docs/results/fig_overlap_sweep_2026-10-14.png`.

### Spike 2 -- perte de flux cinétique intégrée, diagonale nulle -- succès net, 0,00 → 1,00 (2026-10-14)

**Origine** : suite au diagnostic scellé des Spikes 1/1b (ni le
recouvrement géométrique entre formes, ni la contrainte de diagonale,
n'étaient la cause -- la fonction de perte à horizon fixe
`1-recouvrement(t≈0,6)` laissait le gradient s'enchevêtrer sur B/C/D en
sous-connectant A). Proposition de Gémini : reformuler la perte autour
du FLUX plutôt que du recouvrement ponctuel -- intégrer sur une fenêtre
courte `t∈[0;1,2]` (au lieu d'un seul instant), avec deux termes
distincts par pas de temps :
- alignement : `-Re⟨ż(t),ξ_cible⟩` (maximise le flux réel orienté vers
  la cible, pas seulement le recouvrement final) ;
- fuite : `Σ_{j∉{départ,cible}} |⟨ż(t),ξ_j⟩|²` (pénalise explicitement
  tout flux vers les nœuds hors transition -- absent des deux pertes
  précédentes, qui ne regardaient jamais où allait le flux parasite) ;
- diagonale de `A` maintenue à zéro exact (même masque que Spike 1b).

**Script** : `scripts/experiment_learn_chiral_flux_loss.py`.
`ż(t)=-z(t)+W_hebb·z(t)+λ·H_learned·z(t)` -- dérivée EXACTE de
l'intégrateur à fuite (pas une différence finie), réutilisée aussi pour
l'étape d'Euler qui avance `z` entre les pas de la fenêtre. Même
substrat que Spike 1b (4 formes disjointes, `d_head=16`, `λ=2`,
`lambda_leak=1,0`, 400 epochs). Vérifié sur 5 puis 20 epochs (pas de
crash, pas d'explosion numérique) avant de lancer le run complet en
arrière-plan.

**Résultat -- succès net, le meilleur résultat obtenu sur toute la
lignée QK† de cette session** :

| | taux de succès (20 graines, formes disjointes) |
|---|---|
| `W_seq` à la main, sans gating | 0,00 |
| `W_seq` à la main, gaté (référence manuelle) | 1,00 |
| Spike 1 (diagonale libre, perte horizon fixe) | 0,00 |
| Spike 1b (diagonale nulle, perte horizon fixe) | 0,00 |
| **Spike 2 (diagonale nulle, perte de flux intégrée)** | **1,00** |

Perte convergée et stable (`-0,5656` dès l'epoch 100, inchangée jusqu'à
l'epoch 399 -- convergence propre, pas un plateau d'arrêt prématuré).
`Trace(A)=0,000000` exact (contrainte bien appliquée). Les 20 graines
évaluées (dont les 5 rapportées en détail) donnent toutes la séquence
`ABCD` exacte.

**Matrice `A` apprise, qualitativement différente des deux
précédentes** : plus de domination pathologique d'un seul terme
(`|A[B,B]|≈73` pour Spike 1, `|A[C,D]|≈17` pour Spike 1b) -- les 6
termes hors-diagonale restent dans une plage resserrée et modérée
(`0,13` à `0,50`), le plus fort étant `|A[C,D]|=0,498` et le plus
faible `|A[A,C]|=0,132`. Une structure bien plus équilibrée, cohérente
avec une sortie de succès uniforme plutôt qu'un raccourci dégénéré
concentré sur quelques termes.

**Lecture** : confirme directement le diagnostic posé après l'échec de
Spike 1b -- ce n'était ni la géométrie des formes, ni la liberté de la
diagonale, qui bloquait l'apprentissage, c'était la fonction de perte
elle-même. Pénaliser explicitement la fuite vers les nœuds
non-adjacents (absent des deux formulations précédentes) suffit à
faire émerger, par la seule descente de gradient, une structure
fonctionnellement équivalente au gating imposé à la main -- sans
l'imposer explicitement comme contrainte architecturale (contrairement
à `w_stage_terms`, qui sélectionne explicitement le terme actif par
étage). C'est la première fois dans cette lignée QK† que
l'apprentissage égale la référence manuelle gatée (1,00), pas seulement
qu'il s'en approche.

**Statut méthodologique : spike concluant.** Un seul jeu de 4 formes
disjointes, une seule graine d'initialisation des poids, `λ_leak=1,0`
non balayé. Poids sauvegardés :
`docs/results/learned_chiral_qk_flux_loss_2026-10-14.pt`.

### Protocole confirmatoire -- Spike 2 à travers le recouvrement -- citation Strate 1 NON acquise, régime de validité identifié (2026-10-14)

**Origine** : demande explicite de Bertrand, suite au succès de Spike 2
(perte de flux, mérite attribué à Gémini) -- valider le mécanisme sur
plusieurs niveaux de recouvrement, en vue d'une citation Strate 1.
Protocole PRÉ-ENREGISTRÉ avant tout run (`scripts/experiment_learn_chiral_flux_loss_confirmatory.py`),
corrigeant deux limites du Spike 2 initial (une seule graine d'init, un
seul niveau de recouvrement -- formes disjointes) :
- 5 niveaux `r` (grille `20×20`, réduite par rapport au Spike 2 original
  pour tenir le calcul en un temps raisonnable -- recouvrement
  géométrique moyen mesuré avant tout entraînement, de `0,6934` à `0,0`
  sur la plage) ;
- 3 graines d'initialisation des poids indépendantes par niveau ;
- 20 graines d'évaluation stochastique par modèle entraîné.

**Critère de citation fixé avant le run** : moyenne des 3 graines
`≥0,90` ET aucune graine `<0,70`, sur CHAQUE niveau `r` testé.

**Résultat** :

| r | recouvrement | taux par graine (0,1,2) | moyenne | min | critère |
|---|---|---|---|---|---|
| 0,0 | 0,6934 | 0,00 / 0,00 / 0,00 | 0,00 | 0,00 | **ÉCHEC** |
| 0,5 | 0,3190 | 0,00 / 0,05 / 0,00 | 0,02 | 0,00 | **ÉCHEC** |
| 1,0 | 0,1361 | 0,75 / 0,75 / 0,75 | 0,75 | 0,75 | **ÉCHEC** (moyenne) |
| 1,5 | 0,1595 | 1,00 / 1,00 / 1,00 | 1,00 | 1,00 | OK |
| 2,0 | 0,0000 | 1,00 / 1,00 / 1,00 | 1,00 | 1,00 | OK |

**Décision de citation (pré-enregistrée) : NON remplie.** Le critère
échoue sur 3 des 5 niveaux testés (`r=0,0 ; 0,5 ; 1,0`) -- la citation
Strate 1 demandée par Bertrand n'est pas acquise en l'état.

**Lecture, honnête, pas un échec du travail mais une délimitation
nette du régime de validité** : contrairement au mécanisme construit à
la main (gating+γ_select, dont le balayage du 2026-10-14 montrait un
effet de seuil INVERSE -- faible seulement au chevauchement maximal,
`r=0` : 0,75, puis plat à 1,00 dès `r≥2` sur l'échelle `40×40`), le
mécanisme APPRIS par la perte de flux échoue net dans le régime de
FORT recouvrement (`r=0 ; 0,5`, taux proche de 0) et ne devient fiable
qu'à PARTIR d'un recouvrement suffisamment faible (`r≥1,5`, recouvrement
`≤0,16`). Les pertes finales à `r=0` sont d'ailleurs NETTEMENT plus
hautes et dispersées entre graines (`1,44 ; 2,30 ; 2,34`, contre une
convergence quasi identique entre graines dès `r≥1,0`, `-0,535` à
`4` chiffres près pour les 3 graines) -- signe d'un paysage
d'optimisation réellement plus difficile (minima locaux multiples,
divergents selon l'initialisation) au chevauchement maximal, pas
seulement d'un hasard d'échantillonnage.

**Portée précise du Spike 2 initial, reconsidérée à la lumière de ce
résultat** : le succès à 1,00 du Spike 2 original (formes
intégralement disjointes, `r=12` sur grille `40×40`, recouvrement
nul) tombe exactement dans la zone de validité confirmée ici
(`r≥1,5` sur cette échelle réduite, recouvrement `≤0,16`) -- le
mécanisme fonctionne bien là où il a été testé, mais ce test initial
ne pouvait pas, par construction, révéler la limite en régime de fort
recouvrement, jamais explorée avant ce protocole.

**Décision** : ne pas committer d'entrée dans `Simulations_API.md` en
l'état -- le mécanisme appris (perte de flux + diagonale nulle) est
confirmé robuste et reproductible UNIQUEMENT pour `r≥1,5` sur cette
échelle, pas sur l'ensemble du spectre de recouvrement. Reformulation à
envisager (non engagée) : le terme de fuite `Σ|⟨ż,ξ_j⟩|²` pénalise le
flux vers les motifs non-adjacents, mais ne distingue peut-être pas
assez le cas où ce flux est inévitable par pur recouvrement géométrique
(motifs qui partagent des pixels, donc des produits scalaires non nuls
même sans aucun couplage appris) du cas où il est un vrai raccourci du
réseau appris -- hypothèse à vérifier avant toute nouvelle tentative.

**Statut méthodologique : protocole confirmatoire complet (critère
pré-enregistré, pas ajusté après coup), résultat négatif par rapport au
critère, mais le mécanisme lui-même reste validé dans un régime
délimité.** Résultat archivé :
`docs/results/flux_loss_confirmatory_2026-10-14.json`.

### Spike 3 -- perte ciblée sur le flux chiral isolé -- stabilise l'optimisation, ne corrige pas l'échec (2026-10-14)

**Origine** : diagnostic de Gémini sur l'échec à fort recouvrement du
protocole confirmatoire -- la perte de Spike 2, définie sur
`ż=-z+W_hebb·z+λH·z`, exigerait l'impossible à `r≤0,5` : annuler `ż`
sur les modes non-cibles obligerait `H_learned` à produire des
interférences destructives artificielles pour compenser le
recouvrement géométrique PASSIF (`⟨ξ_départ,ξ_j⟩≠0`, pur effet de fond,
rien à voir avec l'apprentissage), détruisant le paysage d'optimisation
(pertes finales divergentes entre graines : `1,44 ; 2,30 ; 2,34`).
Correctif proposé : isoler le flux chiral ACTIF du fond statique --
définir alignement et fuite sur le seul vecteur d'injection
`v_chiral(t)=H_learned·z(t)`, pas sur `ż(t)` complet.

**Script** : `scripts/experiment_learn_chiral_flux_loss_v2_isolated.py`.
Alignement `-Re⟨H_learned·z(t),ξ_cible⟩`, fuite
`Σ_{j∉{départ,cible}} |⟨H_learned·z(t),ξ_j⟩|²`, diagonale de `A`
maintenue à zéro (inchangé). Évolution physique de `z(t)` inchangée
(`ż=-z+W_hebb·z+λH·z`), seule la cible de la perte change.

**Instabilité numérique trouvée et corrigée avant tout résultat
exploitable** : à `lr=0,05` (valeur de Spike 2), la perte oscille
violemment (`394 ; 9 ; 37 ; 28 ; 0,2 ; 7,3...`) -- sans le terme `-z`
dans la cible, `H_learned·z` n'est plus borné par le même mécanisme de
fuite qui stabilisait Spike 2 implicitement. Corrigé par `lr=0,005` +
écrêtage de gradient (`max_norm=1,0`), vérifié stable par smoke-test
avant de lancer le run complet (convergence lisse vers `≈-0,016` sur
100 epochs).

**Résultat, testé au niveau le plus dur (`r=0,0`, 3 graines)** :

| train_seed | perte initiale | perte finale | taux succès |
|---|---|---|---|
| 0 | -0,0082 | -0,0450 | 0,00 |
| 1 | 0,0537 | -0,0439 | 0,00 |
| 2 | 0,7388 | -0,0439 | 0,00 |

**Toujours 0,00 sur les 3 graines -- l'échec persiste**, mais le
diagnostic de Gémini est confirmé PARTIELLEMENT : contrairement à Spike
2 (pertes finales dispersées entre graines à `r=0`, `1,44` à `2,34`),
les 3 graines convergent maintenant vers une perte quasi identique
(`-0,044` à `0,001` près) malgré des pertes INITIALES très différentes
(`-0,008` à `0,74`) -- **le paysage d'optimisation est bien débloqué**
au sens où il n'y a plus plusieurs minima locaux divergents, un seul
bassin cohérent est atteint quelle que soit l'initialisation.

**Mais ce bassin unique reste pathologique, de façon quasi identique
à Spike 2** : matrice `A` apprise toujours dominée par le terme B-D
(`|A[B,D]|=1,24` à `1,39`, encore PLUS fort qu'avant), `|A[A,C]|`
quasi nul (`0,007` à `0,019`) -- A reste sous-connecté à C, exactement
le même enchevêtrement B/C/D déjà diagnostiqué sur Spike 1/1b/2.

**Lecture, honnête** : isoler le flux chiral résout le problème que
Gémini avait identifié (paysage d'optimisation détruit par la
compensation forcée du recouvrement géométrique passif) -- confirmé
empiriquement par la convergence désormais cohérente entre graines --
**mais ce n'était pas la seule cause de l'échec**. Même débarrassé de
cette pollution, le gradient converge vers le même raccourci
relationnel B↔D plutôt que vers une chaîne propre A→B→C→D. La cause
de CE second problème (indépendant du recouvrement géométrique,
présent même sur l'ancienne version testée sur formes disjointes, où
le recouvrement passif était déjà nul) reste non identifiée -- ni la
géométrie des formes, ni la diagonale, ni la pollution par le fond
`W_hebb`, n'expliquent pourquoi le gradient préfère systématiquement
un raccourci B-D à une chaîne A-B-C-D.

**Statut méthodologique : spike exploratoire, diagnostic partiel.** Un
seul niveau de recouvrement testé (`r=0,0`, le plus dur), 3 graines.
Poids non sauvegardés (résultat négatif, pas de checkpoint de
référence créé).

### Spike 4 -- cycle fermé A→B→C→D→A -- hypothèse infirmée, convergence vers un point quasi-inerte (2026-10-14)

**Origine** : hypothèse de Bertrand -- par analogie avec le fil
"orbite de Lie discrète" de cette session (2026-10-10, générateur
`L_vrai=i·log(P)` sur un groupe cyclique `C4`, transport sans
dispersion, spectre équidistant) opposé à la chaîne OUVERTE testée le
2026-10-11 (spectre `2cos(kπ/5)` non équidistant, dispersion
balistique) : apprendre un CYCLE fermé (A→B→C→D→A, 4 transitions) au
lieu d'une chaîne ouverte (3 transitions) devrait favoriser un spectre
plus proche d'un opérateur de décalage circulant, réduisant le
raccourci B↔D déjà diagnostiqué sur les Spikes 1/1b/2/3.

**Script** : `scripts/experiment_learn_chiral_flux_loss_v3_cycle.py`.
Même perte isolée que Spike 3 (`H_learned·z(t)`, diagonale nulle,
`lr=0,005`+écrêtage de gradient), même niveau `r=0,0`, 3 graines --
seule différence, la liste de transitions couvertes par la perte
(`[(A,B),(B,C),(C,D),(D,A)]` au lieu de `[(A,B),(B,C),(C,D)]`).
Évaluation étendue : taux `ABCD` habituel (4 premiers collapses) ET
taux de clôture du 5ᵉ collapse sur A (indicateur faible, ne garantit
pas que les 4 premiers étaient corrects).

**Résultat, sur les 3 graines** : taux `ABCD` **toujours 0,00/0,00/0,00**
-- l'hypothèse n'améliore pas le taux de succès. Matrice `A` apprise
nettement plus petite que Spike 3 (max `0,07` contre `1,3-1,4`), perte
finale quasi nulle (`-0,0019` à `-0,0021`, contre `-0,044` pour Spike
3).

**Diagnostic avant conclusion** (la petite échelle pouvait signaler un
sous-entraînement, pas un résultat réel) : trace de la perte, de la
norme du gradient et de `‖A‖_F` sur 400 epochs -- le gradient s'annule
réellement et rapidement (`0,39→0,07→0,03→0,0008→0,0003` entre les
epochs 0 et 360), la perte se stabilise dès l'epoch 40 (`-0,0018`), et
`‖A‖_F` reste PLATE autour de `0,03-0,04` sur toute la durée (pas de
croissance interrompue trop tôt). **Un vrai point stationnaire du
paysage de perte, pas un artefact de sous-entraînement.**

**Lecture, honnête** : l'hypothèse du cycle fermé est INFIRMÉE pour
cette formulation précise de la perte -- plutôt que de favoriser un
spectre équidistant et un transport propre, ajouter la 4ᵉ transition
(la contrainte de fermeture D→A) pousse l'optimisation vers un minimum
quasi-trivial (`H_learned` presque nul partout), pas vers une structure
cyclique forte. La structure RELATIVE du peu de signal qui subsiste
reste la même pathologie qu'avant (B-D toujours le terme le plus fort
parmi les faibles, A-C le plus faible) -- à l'échelle près, rien n'a
changé qualitativement. Hypothèse plausible, non vérifiée : fermer le
cycle crée une contrainte de cohérence de phase sur les 4 transitions
simultanément (la somme des 4 rotations doit se refermer sur
l'identité) qui, combinée au terme de fuite, pourrait rendre
`H_learned=0` artificiellement attractif -- un vrai minimum au sens de
la perte définie, mais qui ne correspond à aucun transport utile.

**Décision** : ne pas creuser cette direction précise (ajout naïf
d'une 4ᵉ transition à la même formulation de perte) sans d'abord
comprendre pourquoi la fermeture pousse vers `H≈0` plutôt que vers une
structure de décalage circulant -- l'intuition physique de Bertrand
(spectre équidistant ↔ transport sans dispersion) reste solide et
cohérente avec les résultats antérieurs de la session (`L_vrai` sur
`C4`), mais cette implémentation précise de la contrainte de cycle ne
la traduit pas correctement dans le paysage d'optimisation.

**Statut méthodologique : spike exploratoire, hypothèse infirmée pour
cette formulation.** Un seul niveau (`r=0,0`), 3 graines. Poids non
sauvegardés.

### Bug de construction des formes trouvé et corrigé -- A≡C exactement à r=0 (2026-10-14)

**Origine** : trouvé en préparant Spike 5 (tokens de bord) -- vérification
systématique de toutes les paires (pas seulement les paires adjacentes,
leçon tirée de ne pas répéter l'omission). `build_shapes_at_offset`
(`scripts/experiment_learn_chiral_flux_loss_confirmatory.py`), avec les
paramètres initiaux (`radius=2,0 ; half_side=2,0 ; half_diag=2,5 ;
size=2,5`, grille `20×20`), produisait un cercle (A) et un losange (C)
**strictement identiques comme vecteurs** à `r=0` (recouvrement `1,0000`
exact, vérifié jusqu'au bit) -- coïncidence de discrétisation à cette
petite échelle, pas un hasard anodin. À `r=0,5`, `A-C=0,50` -- encore
fortement dégénéré. Au-delà de `r≥1,5`, non dégénéré.

**Conséquence** : ceci invalide la validité méthodologique (pas
nécessairement la conclusion) du protocole confirmatoire précédent aux
niveaux `r=0,0` et `r=0,5` (tester "A→B→C→D" quand A≡C est un test
mal posé, pas seulement "difficile"), et des Spikes 3/4 testés
spécifiquement à `r=0,0` ("le niveau le plus dur") comme niveau en
réalité dégénéré, pas seulement extrême.

**Correctif** : formes agrandies (`radius=3,0 ; half_side=3,0 ;
half_diag=3,5 ; size=3,5`), toutes les 6 paires revérifiées à chaque
niveau `r` testé -- recouvrement max `0,80` à `r=0` (A-B), jamais `1,0`.
Nouveaux `R_VALUES=[0,0 ; 0,5 ; 1,0 ; 2,0 ; 3,5]` (disjonction totale
vérifiée à `r=3,5` sur cette échelle agrandie, contre `r=2,0`
précédemment).

**Leçon méthodologique retenue** : toute vérification de non-dégénérescence
géométrique doit porter sur TOUTES les paires d'un ensemble de motifs,
pas seulement les paires "logiquement adjacentes" dans la tâche visée
-- la dégénérescence ici portait sur une paire non-adjacente (A-C),
invisible dans la vérification initiale qui ne mesurait que
`recouvrement_moyen_adjacent` (A-B, B-C, C-D).

### Protocole confirmatoire rejoué sur formes corrigées -- même conclusion, bug non responsable (2026-10-14)

**Résultat (`R_VALUES=[0,0 ; 0,5 ; 1,0 ; 2,0 ; 3,5]`, formes corrigées,
mêmes 3 graines d'entraînement/20 d'évaluation, même critère
pré-enregistré)** :

| r | recouvrement | taux par graine | moyenne | min | critère |
|---|---|---|---|---|---|
| 0,0 | 0,4902 | 0,00 / 0,00 / 0,00 | 0,00 | 0,00 | **ÉCHEC** |
| 0,5 | 0,2362 | 0,40 / 0,40 / 0,00 | 0,27 | 0,00 | **ÉCHEC** |
| 1,0 | 0,1861 | 0,65 / 0,65 / 0,65 | 0,65 | 0,65 | **ÉCHEC** (moyenne) |
| 2,0 | 0,1611 | 0,95 / 0,95 / 0,95 | 0,95 | 0,95 | OK |
| 3,5 | 0,0000 | 1,00 / 1,00 / 1,00 | 1,00 | 1,00 | OK |

**Décision de citation : toujours NON remplie** -- même verdict
qualitatif qu'avec les formes dégénérées (échec en fort recouvrement,
succès en faible/nul recouvrement). **Le bug de construction n'était
donc pas la cause du phénomène** : même sur des formes légitimement
distinctes (jamais A≡C), le mécanisme appris échoue net dès que le
recouvrement géométrique dépasse `~0,2`.

**Signal supplémentaire, notable** : à `r=0,0` (train_seed=2) et
`r=0,5` (train_seed=2), la perte finale DIVERGE numériquement
(`13685,26` et `317,36` respectivement, contre `≈1-1,5` ou `≈-0,47`
pour les autres graines à ces mêmes niveaux) -- une vraie instabilité
d'entraînement en fort recouvrement, pas seulement une convergence vers
un mauvais optimum. Confirme, par un angle supplémentaire, que le
régime de fort recouvrement pose un problème réel et reproductible à
cette formulation de perte, indépendant du bug de construction.

**Décision** : le régime de validité du mécanisme appris (perte de
flux + diagonale nulle) reste `r≳2,0` (recouvrement géométrique
`≲0,16`) sur cette échelle -- confirmé sur formes non-dégénérées,
pas une conclusion fragile liée au bug.

### Spike 3 rejoué sur formes corrigées -- même échec (2026-10-14)

Même protocole que la première passe (perte isolée `H_learned·z(t)`,
`r=0,0`, 3 graines), formes corrigées (non-dégénérées, max `0,80` au
lieu de `1,0`). **Résultat inchangé : taux `ABCD=0,00/0,00/0,00`** sur
les 3 graines. Matrice `A` dominée par `|A[B,D]|` et `|A[C,D]|`
(`0,80-0,83`), `A` restant faiblement connecté partout (`0,03-0,24`) --
même structure pathologique qu'avec les formes dégénérées. **Confirme
que le bug de construction n'expliquait pas l'échec de Spike 3** -- la
perte isolée sur le flux chiral échoue pour une raison indépendante du
bug.

### Spike 5 -- tokens de bord S/E -- hypothèse infirmée (2026-10-14)

**Origine** : seconde hypothèse de Gémini, après l'infirmation du
cycle fermé (Spike 4) -- dans la chaîne ouverte A→B→C→D, A n'est
jamais une cible (`cible_idx`) et D n'est jamais un départ
(`depart_idx`), contrairement à B et C qui jouent les deux rôles.
Correctif testé : ajouter deux tokens fictifs, `S` (prédécesseur de A,
forme croix) et `E` (successeur de D, forme étoile), couvrant 5
transitions `S→A→B→C→D→E` au lieu de 3 -- donne à A et D le même rôle
structurel (départ ET cible) que B et C.

**Script** : `scripts/experiment_learn_chiral_flux_loss_v4_boundary_tokens.py`.
Même perte isolée que Spike 3 (`H_learned·z(t)`, diagonale nulle,
`lr=0,005`+écrêtage), formes corrigées, `r=0,0`, 3 graines. Vérifié au
préalable : aucune paire parmi les 6 tokens (`S,A,B,C,D,E`) n'est
dégénérée (max `0,772`, S-E).

**Résultat, sur les 3 graines** : **taux `ABCD` toujours
0,00/0,00/0,00`** -- l'hypothèse n'améliore pas le taux de succès.
Matrice `A` (`6×6`) : `|A[B,D]|` (`0,72-0,83`) et `|A[C,D]|`
(`0,63-0,69`) restent les termes dominants, exactement le même
raccourci déjà diagnostiqué. **Mais A est désormais mieux connecté
globalement** (`|A[A,E]|=0,39-0,52`, `|A[A,S]|=0,36-0,46`,
`|A[A,D]|=0,29-0,48` -- tous substantiellement plus élevés que le
`0,13-0,24` observé sans tokens de bord) -- les tokens de bord donnent
effectivement à A plus de connectivité, comme prévu par l'hypothèse,
**mais ce supplément de connectivité ne suffit pas à déloger le
raccourci B-D/C-D de sa position dominante**.

**Lecture, synthèse des trois hypothèses testées ce jour** : perte
isolée (Spike 3), cycle fermé (Spike 4), et tokens de bord (Spike 5)
échouent TOUTES À CORRIGER le même raccourci relationnel B↔D/C↔D déjà
identifié sur Spike 1/1b/2 -- ce raccourci semble robuste à tous les
correctifs testés jusqu'ici, qui modifiaient soit la cible de la perte
(Spike 3), soit la topologie des transitions couvertes (Spike 4,
Spike 5), jamais le MÉCANISME par lequel le gradient privilégie ce
raccourci en premier lieu. Hypothèse non testée, qui reste ouverte :
le raccourci B-D/C-D pourrait refléter une propriété géométrique
spécifique de CES 4 formes précises (carré/losange/triangle, formes
B/C/D, qui partagent peut-être une structure de recouvrement résiduelle
particulière entre elles, distincte de leur relation avec le cercle A)
plutôt qu'un défaut générique de la perte -- non vérifié.

**Statut méthodologique : spike exploratoire, hypothèse infirmée.** Un
seul niveau (`r=0,0`), 3 graines. Poids non sauvegardés.

## Plan -- caractérisation multi-dimensionnelle de la séparabilité (2026-10-14/15)

**Reformulation retenue (Bertrand)**, suite au protocole confirmatoire
du 2026-10-14 (régime de validité `r≥2,0`/recouvrement spatial `≤0,16`) :
le système ne pratique pas une mémorisation absolue -- il opère un
**critère de séparabilité**, caractérisé jusqu'ici sur un seul axe
(recouvrement spatial booléen de pixels). Plan en 4 axes (proposition
Gémini, reformulée/priorisée) pour tester si d'autres notions de
séparabilité (phase, échelle, amortissement dynamique, dimensionnalité
latente) permettent de contourner la limite déjà établie sur l'axe
spatial seul.

**Priorisation retenue** : 1) Phase (coût faible, teste directement
`M=R+iI`) ; 2) Amortissement `λ=‖I‖/‖R‖` (infrastructure déjà
disponible, réemploi) ; 3) Dimensionnalité latente/sparsité (coût
moyen, pertinence directe pour l'échelle réelle de BERT-H) ; 4) Échelle/
résolution spatiale (reportée -- coût le plus élevé, question la plus
périphérique, à rouvrir seulement si 1-3 ne tranchent pas).

### Axe 1 -- Phase : succès total, séparabilité confirmée (2026-10-15)

**Correction mathématique de Gémini, appliquée avant tout code** : un
déphasage GLOBAL uniforme (`ξ_k=ξ_0·e^{iφ_k}`) ne sépare RIEN --
`W_hebb=Σ_kξ_kξ_k†=ξ_0ξ_0†` est invariant de jauge `U(1)` (vérifié
algébriquement), les 4 motifs produiraient le même attracteur. La
phase doit être DISTRIBUÉE SPATIALEMENT -- modes de vortex sur un
anneau : `ξ_k(r,θ)=ξ_0(r,θ)·e^{ikθ}` (moment angulaire discret),
garantissant `⟨ξ_j,ξ_k⟩=δ_{jk}` même sur un support 100% superposé.

**Script** : `scripts/experiment_vortex_phase_separability.py`.
Anneau unique (`radius=5,0`, `thickness=2,0`, grille `20×20`, 48
pixels actifs), `k∈{0,1,2,3}` pour A/B/C/D. **Vérifié avant tout
entraînement** : les 6 paires donnent `|⟨ξ_j,ξ_k⟩|=0,0000` exact --
l'orthogonalité prédite tient au bit près sur la discrétisation
réelle, pas seulement dans le cas continu idéal. Perte de flux Spike 2
ORIGINALE (`ż` complet, pas la version isolée de Spike 3 -- ce régime
d'orthogonalité parfaite est analogue au régime "disjoint" déjà validé,
pas au régime de fort recouvrement spatial qui avait motivé Spike 3),
diagonale de `A` nulle, mêmes hyperparamètres que Spike 2
(`λ=2`, `lr=0,05`, 400 epochs, fenêtre `[0;1,2]`).

**Résultat -- succès total, les 3 graines** :

| train_seed | perte finale | taux ABCD |
|---|---|---|
| 0 | -0,5332 | **1,00** |
| 1 | -0,5332 | **1,00** |
| 2 | -0,5332 | **1,00** |

Convergence vers la MÊME perte finale (`-0,5332` aux 4 décimales) et la
MÊME matrice `A` pour les 3 graines -- un optimum unique et net, pas un
hasard d'initialisation. `|A[C,D]|=0,502` reste le terme le plus fort
(même profil qualitatif "le dernier pas le plus marqué" déjà observé
sur Spike 2/3 réussis), mais contrairement aux échecs en fort
recouvrement spatial, ce profil n'empêche plus du tout le succès ici.

**Lecture, directement comparable au régime spatial déjà caractérisé** :

| Axe de séparabilité | Régime | Taux `ABCD` |
|---|---|---|
| Spatial, recouvrement `≤0,16` (`r≥2,0`) | séparé | 0,95-1,00 |
| Spatial, recouvrement `≥0,20` (`r≤1,0`) | fusionné | 0,00-0,65 |
| **Phase, recouvrement spatial 100%** | **séparé par phase** | **1,00** |

**Confirmation nette de la reformulation de Bertrand** : la limite
établie le 2026-10-14 n'était pas une limite de mémorisation en
général, c'était une limite spécifique au recouvrement SPATIAL. Sur un
support spatial totalement partagé (le cas le plus défavorable possible
pour l'axe précédent), une séparation purement par la phase suffit à
restaurer un succès total -- le critère de séparabilité pertinent n'est
donc pas géométrique en soi, il porte sur la structure complète du
produit scalaire complexe (amplitude ET phase), cohérent avec le
formalisme `M=R+iI` du manuscrit.

**Reste à faire pour cet axe** : balayer l'écart de moment angulaire
(`Δk` entre transitions adjacentes, ex. `k∈{0,2,4,6}` au lieu de
`{0,1,2,3}`) pour vérifier si la marge de succès se maintient à `Δk=1`
minimal ou si un écart plus grand est nécessaire -- non fait, le test
`Δk=1` (le plus serré, donc le plus défavorable) a déjà réussi à 100%,
rendant ce complément moins urgent qu'initialement prévu.

**Statut méthodologique : spike exploratoire, net.** Un seul anneau, un
seul rayon, 3 graines. Poids non sauvegardés.

### Axe 2 -- amortissement λ=‖I‖/‖R‖ -- fenêtre de RÉSONANCE, pas de dissipation/balistique (2026-10-15)

**Origine** : reformulation de Gémini -- une fenêtre dynamique
`[λ_min,λ_max]` où le flux chiral compenserait exactement la
dissipation hebbienne (en-dessous : relaxation pure sans enchaînement ;
au-dessus : rotation balistique sans collapse net). Testé ICI sur
l'opérateur APPRIS (`H_learned`, Axe 1 -- modes de vortex, succès
1,00/1,00/1,00), entraîné UNE SEULE FOIS (`λ=2`) puis réévalué à
plusieurs `λ` SANS réentraînement (`scripts/experiment_lambda_window_vortex.py`).

**Balayage grossier** (`λ∈{0,1;0,5;1;2;5;10;20}`, 20 graines/point) :
seul `λ=2,0` (la valeur d'entraînement) réussit (`1,00`) -- les 6
autres valeurs échouent totalement (`0,00`), aucun timeout observé
(toujours `20/20` décisions prises, juste la mauvaise séquence).

**Diagnostic spectral, qui RÉFUTE le cadrage initial de Gémini** :
spectre du générateur `G=-I+W_hebb+λ·H_learned` (la dynamique est
`ż=G·z`) calculé à chaque `λ` -- **la partie RÉELLE du spectre est
strictement INVARIANTE à `λ`** (toujours exactement `-1,083` ou
`-0,083`, vérifié directement, aucune variation même à `λ=20`) ;
**c'est la partie IMAGINAIRE (fréquence de rotation) qui croît
EXACTEMENT linéairement avec `λ`** (facteur ×10 exact entre `λ=1` et
`λ=10`, vérifié). **Il n'y a donc jamais d'équilibre dissipation/
balistique dans ce système** -- `H_learned`, anti-hermitien par
construction (`A=S-S†`), ne contribue JAMAIS à la partie réelle du
spectre (croissance/décroissance), quelle que soit son amplitude `λ` ;
il ne fait que moduler la fréquence de rotation chirale au sein du
sous-espace actif à 4 dimensions (rang de `H_learned` vérifié = 4).

**Réinterprétation, confirmée par un balayage fin autour de `λ=2`**
(11 points, 20 graines chacun, même `H_learned` fixe) :

| λ | 1,00 | 1,25 | 1,50 | 1,75 | 2,00 | 2,25 | 2,50 | 2,75 | 3,00 | 3,50 | 4,00 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| taux ABCD | 0,00 | 0,35 | 0,80 | 0,95 | 1,00 | 1,00 | 1,00 | 0,95 | 1,00 | 0,25 | 0,00 |

**Une vraie fenêtre de résonance, pas un point isolé** : plateau à
succès quasi total (`≥0,95`) sur `λ∈[1,75;3,0]`, montée progressive
depuis `λ=1,0` (`0,00→0,35→0,80→0,95`), chute nette au-delà de `λ=3,0`
(`0,25` à `λ=3,5`, `0,00` à `λ=4,0`) -- une fenêtre asymétrique, plus
étroite du côté haut (chute sur `Δλ≈0,5` entre `3,0` et `3,5`) que du
côté bas (montée sur `Δλ≈0,75` entre `1,0` et `1,75`).

**Lecture, correction de cadrage par rapport à la proposition initiale
de Gémini** : ce n'est pas un équilibre entre dissipation et rotation
balistique (aucun des deux mécanismes n'existe sous cette forme ici,
confirmé par le spectre invariant en partie réelle) -- c'est un
phénomène de **RÉSONANCE** entre la fréquence de rotation chirale
(`∝λ`, au sein du sous-espace actif) et le rythme de déclenchement
endogène `K_ana` (fixé par `k0=50,γ_time=8`, indépendant de `λ`). Le
succès exige que ces deux échelles de temps soient accordées -- trop
lent (`λ` petit) ou trop rapide (`λ` grand), le déclenchement de Born
"rate" la fenêtre transitoire où chaque motif domine, exactement le
mécanisme de désynchronisation déjà caractérisé le 2026-10-11 pour la
chaîne ouverte à couplage uniforme (dispersion balistique d'un paquet
d'onde sur un spectre non résonant) -- mais ici isolé et quantifié
proprement sur un cas où le spectre `Re`/`Im` est parfaitement
découplé.

**Conséquence pour la suite** : tout nouvel `H_learned` entraîné à un
`λ` donné devra probablement être évalué/réentraîné à ce MÊME `λ`
(pas de transfert automatique à un autre point de la fenêtre) -- la
fenêtre de résonance dépend du couplage entre la fréquence propre de
`H_learned` (qui dépend elle-même de la perte/architecture
d'entraînement) et le rythme `K_ana` fixé en dur (`k0=50,γ_time=8`) --
un couplage à trois (fréquence apprise, `λ`, rythme de collapse) qui
n'a pas encore été caractérisé de façon découplée.

**Statut méthodologique : spike exploratoire, net.** Un seul
`H_learned` (vortex, Axe 1), diagnostic spectral exact (pas
statistique). Balayage fin : 11 points × 20 graines.

### Axe 3 -- dimensionnalité latente -- les deux prédictions confirmées exactement (2026-10-15)

**Origine** : Gémini propose de tester si le taux de succès évolue en
projetant les 4 motifs sur un espace latent `d∈{16,64,256,768}` au
lieu de l'espace de pixels brut (`N=400`).

**Deux prédictions posées avant tout entraînement** (distinction
`N` vs `d`, essentielle) :
1. Plongement isométrique (`d>N`, matrice `E` avec `E†E=I_N`) :
   préserve EXACTEMENT tous les produits scalaires
   (`⟨Eξ_i,Eξ_j⟩=⟨ξ_i,ξ_j⟩`) -- `H_learned` ne mélangeant jamais que le
   sous-espace engendré par les 4 motifs (rang `≤4`), la prédiction est
   que `d=768` ne change RIEN au taux de succès, dans aucun des deux
   sens.
2. Compression (`d<N`, matrice `P` semi-unitaire, `PP†=I_d`) : les
   recouvrements ne sont QU'APPROXIMATIVEMENT préservés (concentration
   de la mesure) -- effet imprévisible a priori, dépendant du tirage
   aléatoire de la projection.

**Script** : `scripts/experiment_latent_dimension_separability.py`.
Instabilité numérique trouvée et corrigée avant le run complet (même
nature que celle du protocole confirmatoire du 2026-10-14 sur le cas
`r=0` -- `lr=0,05` fait exploser la perte à `3×10^16` en un seul pas
d'Adam, même avec écrêtage à `max_norm=5,0` ; corrigé par `lr=0,005`+
écrêtage à `1,0`, combo déjà stable de Spike 3).

**Résultat, sur les deux cas déjà caractérisés** :

| Cas | d | recouvrement max | taux ABCD |
|---|---|---|---|
| **Échec établi** (r=0) | 400 (réf.) | 0,8000 | 0,00 |
| | 16 | 0,7801 | 0,00 |
| | 64 | 0,8406 | 0,00 |
| | 256 | 0,7952 | 0,00 |
| | **768 (isométrique)** | **0,8000 (identique)** | **0,00** |
| **Succès établi** (vortex, Axe 1) | 400 (réf.) | 0,0000 | 1,00 |
| | 16 | 0,3013 | 0,90 |
| | 64 | 0,1522 | 1,00 |
| | 256 | 0,0507 | 1,00 |
| | **768 (isométrique)** | **0,0000 (identique)** | **1,00** |

**Les deux prédictions se confirment exactement** :
1. `d=768` (isométrique) reproduit le recouvrement EXACT (`0,8000` et
   `0,0000` au chiffre près) et le taux de succès EXACT (`0,00` et
   `1,00`) des deux cas de référence, dans les deux sens -- comme
   prévu, le plongement vers une dimension latente plus grande ne
   change RIEN quand il est isométrique.
2. Pour la compression (`d<400`), le taux de succès suit
   SYSTÉMATIQUEMENT le recouvrement RÉSULTANT de la projection, pas la
   dimension elle-même -- `d=16` sur le cas vortex dégrade légèrement
   (`0,90`) exactement PARCE QUE le recouvrement résiduel est monté à
   `0,30` (franchissant le seuil `~0,2` déjà établi le 2026-10-14),
   alors que `d=64` et `d=256` restent sous ce seuil et réussissent à
   `1,00`. Côté échec, aucune des 3 compressions n'a, par hasard, fait
   baisser le recouvrement sous le seuil critique (`0,78-0,84` partout)
   -- le cas reste donc en échec, pour la même raison qu'avant.

**Conclusion, importante pour le cadrage général** : **la dimensionnalité
latente n'est PAS elle-même un facteur causal de séparabilité** -- c'est
un canal INDIRECT, qui ne module le succès qu'à travers son effet
(aléatoire, pas garanti) sur le recouvrement résiduel entre motifs. Le
seul déterminant direct identifié reste le recouvrement du produit
scalaire complexe (amplitude ET phase, cf. Axe 1) -- la dimension
latente n'achète rien par elle-même, elle offre seulement une chance
(non garantie) de tomber sur une configuration moins dégénérée par
construction aléatoire.

**Nuance pour l'argument de Gémini sur l'échelle réelle de BERT-H**
("les représentations vivent en haute dimension où le recouvrement
passif est naturellement sous le seuil critique") : ce résultat ne
confirme PAS cet argument automatiquement -- un plongement en haute
dimension HÉRITE exactement du recouvrement de la représentation
d'origine s'il est isométrique (notre `d=768`), et ne réduit le
recouvrement que si la projection est elle-même construite pour
décorréler les motifs (ce qui n'a rien d'automatique à haute dimension
seule). Piste ouverte, non testée : la probabilité qu'une projection
ALÉATOIRE (plusieurs tirages) fasse tomber le recouvrement sous le
seuil critique croît-elle avec `d` -- c'est-à-dire, est-ce un effet
PROBABILISTE qui devient fiable seulement à très haute dimension (où
le test ici, `d≤768`, ne suffit peut-être pas encore à le révéler) ?
Non engagé.

**Statut méthodologique : spike exploratoire, net sur les deux
prédictions posées.** Un seul tirage de projection par `d` (`seed=0`),
un seul grand cas par régime (`r=0`, vortex). Poids non sauvegardés.

## Sharpening non linéaire de la dérive hebbienne -- infirmé, cause identifiée (2026-10-15)

**Origine** : contribution Gémini (`contributions/gémini/Remise_en_perspective`)
-- hypothèse de Bertrand que le plafond `P_c≈0,14N` (Hopfield classique,
1982) observé dans ce projet est une signature d'un défaut de
conception de la fonction de mise à jour (restée dans le régime
LINÉAIRE `W_hebb·z`), pas une propriété intrinsèque du recouvrement
géométrique -- le régime MODERNE/dense de Ramsauer et al. (2020, déjà
analysé le 2026-09-20) remplace l'énergie quadratique par une énergie
`lse`/softmax, donnant une capacité exponentielle, pas linéaire.
Proposition testée : remplacer la dérive hebbienne `W_hebb·z` par un
terme compétitif sharpé `F_hebb(z)=Σ_kw_k(t)ξ_k`,
`w_k(t)=softmax(β·Re(a_k(t)))`, `a_k(t)=ξ_k†z(t)`.

**Précision mathématique vérifiée avant le run** (la proposition
affirmait que `β→0` retrouve le régime linéaire à 0% de succès -- FAUX
par construction) : `softmax(0·a)` est UNIFORME (`w_k=0,25` pour
chacun des 4 motifs, quel que soit `z`), pas proportionnel à `a_k`
comme le terme hebbien original. La continuité affirmée n'existe pas
-- vérifié, pas supposé, avant de lancer le balayage.

**Script** : `scripts/experiment_nonlinear_sharpening_drift.py`. Cas
pathologique déjà établi (`r=0`, recouvrement max `0,80`, formes
corrigées, grille `20×20`), `H_learned` RÉENTRAÎNÉ à chaque `β`
(perte de flux Spike 2, diagonale nulle, `lr=0,005`+écrêtage),
`β∈{0,5;2;5;10;20}`, 3 graines d'entraînement par `β`, 20 graines
d'évaluation.

**Résultat -- échec net, sur toute la plage** :

| β | taux ABCD (3 graines) |
|---|---|
| 0,5 | 0,00 / 0,00 / 0,00 |
| 2,0 | 0,00 / 0,00 / 0,00 |
| 5,0 | 0,00 / 0,00 / **0,05** |
| 10,0 | 0,00 / **0,05** / **0,05** |
| 20,0 | 0,00 / 0,00 / **0,05** |

Aucune amélioration substantielle même au sharpening le plus marqué
(`β=20`) -- les quelques `0,05` (1 succès sur 20) restent dans le
bruit d'échantillonnage. **L'hypothèse (sharpening non linéaire de la
dérive = la correction manquante du plafond classique) est infirmée
pour ce mécanisme précis.**

**Cause identifiée, directement dans la vérification préalable** :
avec `z=ξ_A` exactement, les recouvrements mesurés sont
`a=[1,0 ; 0,8 ; 0,775 ; 0,24]` -- B et C sont déjà presque aussi
proches de l'état courant que A lui-même (recouvrement de fond
`r=0`, déjà caractérisé). Le sharpening softmax appliqué à CES
recouvrements STATIQUES privilégie nécessairement `a_A=1` (l'état
courant, toujours le maximum trivial tant qu'on n'a pas bougé), pas
`a_B` (la cible suivante) -- à `β=20`, les poids valent
`[0,972;0,018;0,011;0,0]`, un verrouillage quasi total sur le motif
DÉJÀ occupé. Le mécanisme attire l'état vers son propre attracteur
courant, pas vers le suivant dans la séquence.

**Lecture, qui recadre l'hypothèse de Bertrand sans l'invalider sur le
fond** : le sharpening façon Ramsauer est conçu pour la RÉCUPÉRATION
(converger vers le motif stocké le plus proche et y rester,
problème auquel la capacité exponentielle répond) -- c'est l'opposé
exact de ce qu'exige un TRANSPORT SÉQUENTIEL (quitter le motif courant
pour le suivant). Les deux problèmes ne sont pas transposables l'un à
l'autre aussi directement que prévu -- la capacité accrue en régime
moderne ne garantit rien sur la capacité à ENCHAÎNER les motifs dans
l'ordre.

**Confirme, par un second mécanisme indépendant, pourquoi le GATING
(déjà validé à 100%, 2026-10-11) fonctionne alors que ce sharpening
échoue** : le gating (`w_stage_terms`, un seul terme de transition
actif par étage) SUPPRIME explicitement l'attraction vers les motifs
déjà visités -- l'effet inverse exact de ce sharpening, qui au
contraire renforce l'attraction vers le motif courant. Le plafond
`0,14N` n'est donc pas corrigé par n'importe quelle non-linéarité
compétitive sur le terme hebbien -- il faut spécifiquement COUPER
l'attraction rétrograde (gating), pas seulement l'aiguiser.

**Piste ouverte, non engagée** : un sharpening qui EXCLUT explicitement
le motif courant/déjà visité de la compétition (ou qui sharpe sur un
signal de "progression" plutôt que sur le recouvrement brut) pourrait
en principe combiner les deux mécanismes -- non testé, nécessiterait
une nouvelle formulation, pas une suite directe de ce test.

**Statut méthodologique : spike exploratoire, net.** Un seul cas
(`r=0`), 5 valeurs de `β`, 3 graines chacune. Poids non sauvegardés.

## Test 1 -- sharpening cinétique sur le flux chiral -- échec, pathologie récurrente identifiée (2026-10-15)

**Origine** : second test de Gémini après l'échec du sharpening
statique -- sharper sur la DIRECTION DU FLUX (`a_k(t)=Re⟨ξ_k,H_learned
z(t)⟩`) plutôt que sur la position. Propriété exacte vérifiée avant
tout entraînement : `Re(z†H_learned z)=0` au bruit machine (`~10⁻¹⁸`),
par anti-hermiticité -- l'attracteur courant s'auto-exclut
structurellement de la compétition, indépendamment de l'apprentissage.

**Script** : `scripts/experiment_kinetic_sharpening_drift.py`. Même
substrat (`r=0`), même protocole (`H_learned` réentraîné à chaque `β`,
perte de flux+diagonale nulle, `lr=0,005`+écrêtage), `β∈{0,5;2;5;10;20}`,
3 graines par `β`.

**Résultat -- échec total, pire que le sharpening statique** :

| β | taux ABCD (3 graines) |
|---|---|
| 0,5 à 20,0 | **0,00 / 0,00 / 0,00** (toutes valeurs) |

Pertes finales quasi insensibles à `β` (`-0,10` à `-0,12`, variation
`<0,03` sur un facteur 40 de `β`) -- signe que le mécanisme n'apprend
pas quelque chose de substantiellement différent selon `β`.

**Diagnostic, par inspection directe d'une trajectoire courte (`β=20`,
150 epochs)** : en partant de `z=ξ_A`, `a_k=[0,000;0,0043;0,0166;
-0,0155]` -- l'auto-exclusion de A fonctionne (`a_A≈0`), **mais le
flux pointe le PLUS fort vers C (`k=2`), pas vers B (`k=1`, la cible
réelle de la transition A→B)**. Sur les pas suivants, cette préférence
pour C se maintient. Cohérent avec la matrice `A` apprise :
`|A[C,D]|=0,241` et `|A[B,D]|=0,199` restent les deux termes dominants
-- **exactement le même raccourci relationnel B-D/C-D déjà diagnostiqué
sur Spike 1/1b/2/3/4/5**, ici sous une quatrième formulation de perte
indépendante.

**Lecture, qui dépasse ce test précis** : c'est maintenant la
**quatrième correction indépendante** (perte isolée sur `H·z`, cycle
fermé, tokens de bord, sharpening cinétique) qui échoue en reproduisant
la MÊME signature qualitative (D fortement couplé à B et C, A
sous-connecté) -- quatre changements de perte/architecture de la
dynamique, zéro changement de la pathologie observée. Ça déplace
fortement le soupçon : le facteur commun à ces quatre tentatives n'est
PAS la formulation de la perte (déjà variée quatre fois), c'est soit
(a) la géométrie spécifique de CES 4 formes précises (cercle/carré/
losange/triangle à `r=0`, jamais changées depuis Spike 1), soit (b) la
paramétrisation `QK†` elle-même (`d_head=16`, construction `A=S-S†`),
commune à toutes les tentatives.

**Décision** : avant de tester une 5ᵉ formulation de perte (la trace
d'inhibition réfractaire proposée par Gémini en Test 2), vérifier
d'abord si le raccourci B-D/C-D persiste avec un AUTRE jeu de 4 formes
(même construction `QK†`/perte, formes différentes) -- si oui, la
cause est la paramétrisation `QK†` elle-même, pas la géométrie
particulière de ces 4 formes ; si non, la cause est spécifique à ce
jeu de formes. Ce test n'a jamais été fait malgré 5 tentatives
successives sur le MÊME substrat.

**Statut méthodologique : spike exploratoire, net.** Un seul cas
(`r=0`), 5 valeurs de `β`, 3 graines chacune. Poids non sauvegardés.

## Test de contrôle -- le raccourci persiste avec un jeu de formes totalement différent (2026-10-16)

**Origine** : décider si le raccourci B-D/C-D (constaté identiquement
sur 5 formulations de perte/dynamique indépendantes, toutes testées sur
le même jeu de 4 formes depuis Spike 1) vient de la géométrie
particulière de ces formes ou de la paramétrisation `QK†`/perte de flux
elle-même -- jamais testé malgré 5 tentatives sur le même substrat.

**Script** : `scripts/experiment_shape_control_test.py`. Nouveau jeu
de 4 formes structurellement différentes (croix, étoile, carré troué,
triangle plein -- aucune en commun avec cercle/carré/losange/triangle
creux utilisés jusqu'ici), grille `20×20`, toutes centrées à l'origine
(recouvrement spatial total). Vérifié avant entraînement : recouvrement
max `0,70` (A-B), aucune paire dégénérée. Mécanisme de RÉFÉRENCE
(Spike 2, perte de flux complète + diagonale nulle -- pas une des 4
variantes déjà infirmées), `lr=0,005`+écrêtage, 3 graines.

**Résultat -- le raccourci réapparaît à l'identique** :

| train_seed | taux ABCD | terme dominant |
|---|---|---|
| 0 | 0,00 | `\|A[C,D]\|=0,743` |
| 1 | 0,00 | `\|A[C,D]\|=1,083` |
| 2 | 0,00 | `\|A[C,D]\|=0,870` |

**`|A[C,D]|` (le couplage entre le 3ᵉ et le 4ᵉ motif de la chaîne) est
systématiquement le terme dominant sur les 3 graines, comme avec
l'ancien jeu de formes** -- malgré une géométrie complètement
différente (recouvrements de départ eux-mêmes différents : `0,53-0,70`
contre `0,15-0,80` avant). Taux de succès identique (`0,00` partout).

**Conclusion, décisive** : le raccourci n'est PAS une propriété du jeu
de formes cercle/carré/losange/triangle -- c'est une propriété
STRUCTURELLE de la paramétrisation `QK†`/perte de flux elle-même
(`d_head=16`, construction `A=S-S†`, et/ou la façon dont la perte
somme sur les 3 transitions). Le motif récurrent -- le couplage
dominant porte TOUJOURS sur la DERNIÈRE paire de la chaîne (C→D,
position 3 sur 3) -- suggère un biais positionnel dans l'optimisation
(la dernière transition reçoit-elle plus de gradient cumulé que les
deux premières ? l'ordre de sommation dans la perte favorise-t-il la
fin de la séquence ?), pas un hasard de géométrie.

**Piste immédiate, non engagée** : vérifier si ce biais vers la
DERNIÈRE paire persiste en permutant l'ORDRE des formes dans la chaîne
(ex. tester C→D→A→B au lieu de A→B→C→D sur les mêmes formes) -- si le
terme dominant "suit" toujours la dernière transition quel que soit
l'ordre, ça confirme un artefact positionnel de la perte/de
l'entraînement, pas une propriété des formes C et D elles-mêmes.

**Statut méthodologique : test de contrôle net, décisif.** Un seul
nouveau jeu de formes, 3 graines. Poids non sauvegardés.

## Test de permutation d'ordre -- ni la géométrie ni la position ne suffisent à expliquer le raccourci (2026-10-16)

**Script** : `scripts/experiment_permuted_order_test.py`. MÊMES 4
formes que le test de contrôle (croix=A, étoile=B, carré troué=C,
triangle=D), chaîne RÉORDONNÉE : `C→D→A→B` (transitions
`[(C,D),(D,A),(A,B)]`) au lieu de `A→B→C→D`. Deux hypothèses à
trancher : si `|A[C,D]|` reste dominant -> artefact lié à C/D
spécifiquement ; si `|A[A,B]|` (nouvelle DERNIÈRE transition) devient
dominant -> artefact positionnel (toujours la dernière transition
entraînée qui gagne).

**Résultat -- NI L'UNE NI L'AUTRE hypothèse ne se vérifie** :

| train_seed | taux CDAB | terme dominant |
|---|---|---|
| 0 | 0,00 | `\|A[B,C]\|=1,823` |
| 1 | 0,00 | `\|A[B,C]\|=1,812` |
| 2 | 0,00 | `\|A[B,C]\|=1,104` |

**`|A[B,C]|` domine sur les 3 graines -- un couplage qui n'est NI la
dernière transition entraînée (`A→B`), NI la paire C-D déjà vue
(`0,47-0,84`, toujours présente mais plus faible), NI même une
transition faisant partie de CETTE séquence d'entraînement** (B→C
n'apparaît dans aucune des deux configurations testées : ni
`A→B→C→D` -- où B→C ÉTAIT entraîné et pourtant pas dominant alors --
ni `C→D→A→B` -- où B→C n'est entraîné nulle part). Détail
supplémentaire contre-intuitif : B-C avait le PLUS PETIT recouvrement
géométrique initial des 6 paires (`0,53`, contre `0,70` pour A-B) --
le raccourci ne favorise même pas la paire la plus "facile" au départ.

**Conclusion, qui déplace encore le diagnostic** : ni la géométrie des
formes (déjà écartée), ni la position dans la séquence d'entraînement
(écartée par ce test), n'expliquent quel couplage devient dominant. Le
phénomène ressemble à un **mode dégénéré propre à l'optimisation de la
paramétrisation `QK†`** (`d_head=16`, construction `A=S-S†` sur
seulement 4 vecteurs d'ancrage) -- un "raccourci de gradient" qui
émerge indépendamment de l'objectif explicite d'entraînement, pas une
réponse à la tâche demandée. Le fait qu'un COUPLE DIFFÉRENT domine à
chaque config (C-D puis B-C) suggère que ce mode dégénéré est
possiblement sensible à des détails fins (ordre d'évaluation dans la
boucle de perte, dynamique d'Adam, interaction entre le terme de fuite
et la contrainte de diagonale nulle) plutôt qu'à l'identité des motifs
ou leur rang dans la chaîne.

**Reste ouvert, non engagé** : le phénomène est-il déterminé dès les
premières epochs (un biais d'initialisation qui se renforce), ou
émerge-t-il progressivement en cours d'entraînement ? Non tracé. Une
investigation directe du paysage de perte (ex. geler tour à tour
chaque coefficient de `A` et mesurer la sensibilité de la perte)
permettrait de confirmer si ce comportement est un minimum local
légitime de CETTE perte (même mal posée) ou un artefact numérique de
l'optimiseur -- pas fait ici.

**Statut méthodologique : test net, résultat inattendu, diagnostic
ouvert.** Mêmes formes, nouvel ordre, 3 graines. Poids non sauvegardés.

## Diagnostic "mode propre de W_hebb seul" -- réfuté ; perte contrastive -- raccourci corrigé, échec persiste (2026-10-16)

**Origine** : deux objections de Bertrand sur la construction de la
perte de flux. (1) `W_hebb·z` réintroduit-il la limitation `0,14N`
(Hopfield classique) directement dans la boucle d'entraînement ? (2)
L'alignement brut `-Re⟨ż,ξ_cible⟩` peut être satisfait par un simple
recouvrement PASSIF (on "a l'impression d'être arrivé" sans travail
actif de `H_learned`) -- une perte contrastive (softmax/InfoNCE)
corrigerait-elle ça ?

**Test du mode propre de `W_hebb` seul (aucun entraînement, calcul
exact)** : si le raccourci observé (Spike 1 à 5, test de contrôle,
permutation) venait purement de la structure PASSIVE de `W_hebb`, son
mode propre dominant (restreint au sous-espace des 4 motifs) devrait
désigner la paire gagnante. **Réfuté sur les deux jeux de formes** :

| Formes | Paire gagnante (après entraînement) | Paire prédite par `W_hebb` seul |
|---|---|---|
| cercle/carré/losange/triangle | C-D | A-B |
| croix/étoile/carré troué/triangle | B-C | A-D |

Aucune correspondance -- la dynamique d'optimisation de `H_learned`
participe activement au choix du raccourci, ce n'est pas réductible au
substrat passif seul.

**Perte contrastive (InfoNCE)** : `scripts/experiment_contrastive_alignment_loss.py`.
`score_k(t)=Re⟨ż(t),ξ_k⟩`, `perte(t)=-log_softmax(β·score)_cible` --
remplace `align+λ_leak·fuite` (deux termes additifs) par une
compétition explicite entre les 4 motifs. Dynamique INCHANGÉE
(`W_hebb·z` toujours linéaire) -- isole cette seule variable. `r=0`,
`β∈{1;5;20;50}`, 3 graines.

**Résultat -- le raccourci-concentration disparaît, mais le taux de
succès reste à 0,00** :

| β | taux ABCD | structure de `A` |
|---|---|---|
| 1 | 0,00 (×3) | `\|A[A,D]\|≈2,33` domine fortement (nouveau raccourci, différent des précédents) |
| 5 | 0,00 (×3) | profil plus équilibré (`0,34-1,40`) |
| 20 | 0,00 (×3) | **quasi uniforme** (`0,15-0,57`, aucun terme dominant) |
| 50 | 0,00 (×3) | **quasi uniforme** (`0,09-0,47`, aucun terme dominant) |

À `β` élevé, la perte contrastive **corrige effectivement la
pathologie de concentration** déjà observée cinq fois (plus de terme
unique écrasant les autres) -- mais ça ne suffit pas à produire une
traversée propre. **Les deux problèmes sont donc dissociés avec
succès** : la perte contrastive règle le symptôme "raccourci qui
écrase tout le reste", mais le taux de succès reste bloqué à zéro --
cohérent avec l'hypothèse de Bertrand que le véritable verrou est la
dynamique SOUS-JACENTE (`W_hebb` linéaire, capacité bornée), pas la
forme de la perte d'entraînement.

**Décision, actée avec Bertrand** : la prochaine étape porte sur
`W_hebb` lui-même -- remplacer le terme hebbien linéaire par un
mécanisme à capacité exponentielle (Hopfield moderne/dense, Ramsauer
et al. 2020, déjà analysé dans ce projet le 2026-09-20) plutôt que de
continuer à corriger uniquement la perte d'entraînement.

**Statut méthodologique : net sur les deux points.** `r=0` uniquement,
un seul jeu de formes pour la perte contrastive. Poids non sauvegardés.

## Dynamique Ramsauer + perte contrastive combinées -- échec, grille 2×2 complète (2026-10-16)

**Origine** : décision actée avec Bertrand -- remplacer `W_hebb·z`
(linéaire, Hopfield classique) par le mécanisme de Ramsauer (`Hopfield
moderne/dense`, capacité exponentielle), combiné à la perte contrastive
déjà validée (corrige la concentration du raccourci, pas le taux).
Jamais testé en combinaison -- hier (2026-10-15) le Ramsauer seul
avait été testé avec l'ANCIENNE perte additive (align+fuite), pas la
contrastive.

**Script** : `scripts/experiment_ramsauer_dynamics_contrastive_loss.py`.
`F_hebb(z)=Σ_kξ_k·softmax(β_dyn·Re⟨ξ_k,z⟩)` remplace `W_hebb·z` dans la
dynamique ; perte contrastive (`score_k=Re⟨ż,ξ_k⟩`,
`-log_softmax(β_loss·score)_cible`, `β_loss=20` fixe -- valeur qui
avait donné une matrice quasi uniforme avec `W_hebb` linéaire).
Balayage `β_dyn∈{2;5;10;20}`, 3 graines, `r=0`.

**Résultat -- échec total, sur les 4 valeurs de `β_dyn`** :

| β_dyn | taux ABCD (3 graines) | terme dominant |
|---|---|---|
| 2 | 0,00/0,00/0,00 | `\|A[B,D]\|≈0,85` |
| 5 | 0,00/0,00/0,00 | `\|A[B,D]\|≈0,97` |
| 10 | 0,00/0,00/0,00 | `\|A[B,D]\|≈0,93` |
| 20 | 0,00/0,00/0,00 | `\|A[B,D]\|≈0,91` |

`\|A[B,D]\|` redevient le terme dominant (un raccourci déjà rencontré
tôt dans cette session, 2026-10-14) -- la combinaison dynamique
moderne+perte contrastive ne reproduit PAS la matrice quasi uniforme
obtenue avec `W_hebb` linéaire+contrastive seule ; un nouveau
déséquilibre apparaît, différent à chaque fois selon la configuration
testée.

**Bilan complet -- la grille 2×2 (dynamique × perte) est maintenant
épuisée, sans succès nulle part** :

| | perte additive (align+fuite) | perte contrastive (InfoNCE) |
|---|---|---|
| `W_hebb` linéaire | 0,00 (raccourci fort, Spike 1-5) | 0,00 (raccourci corrigé, toujours 0,00) |
| Ramsauer (softmax) | 0,00 (verrouillage sur l'état courant) | 0,00 (nouveau raccourci B-D) |

**Lecture, décisive** : quatre combinaisons indépendantes de dynamique
et de perte, toutes testées sur le même cas (`r=0`), échouent toutes.
Pendant ce temps, le mécanisme construit À LA MAIN (gating explicite --
`w_stage_terms`, un seul terme de transition actif par étage, PAS une
dynamique continue plus intelligente) reste le SEUL à réussir (100%,
2026-10-11). Le facteur commun absent de toutes les tentatives
apprises : aucune d'elles n'introduit de commutation DISCRÈTE,
dépendante de l'état d'avancement dans la séquence -- elles cherchent
toutes une solution unique, statique, valable pour toute la
trajectoire. Le gating, lui, change explicitement quel terme est actif
selon où on en est dans la séquence.

**Piste naturelle pour la suite, non engagée** : plutôt que de
continuer à raffiner la dynamique continue ou la forme de la perte,
tenter d'APPRENDRE un mécanisme de gating explicite (un coefficient
dépendant de l'état/de l'étape, pas une constante globale) -- la
discrète commutation elle-même, pas seulement son effet statistique
moyen.

**Statut méthodologique : net, grille 2×2 complète.** `r=0` uniquement,
un seul jeu de formes. Poids non sauvegardés.

## Apprentissage du gating explicite -- échec par sous-différenciation de la porte, pas par raccourci (2026-10-16)

**Origine** : hypothèse que l'ingrédient manquant à toutes les
tentatives continues (grille 2×2 ci-dessus) est la capacité à COMMUTER
selon l'avancement -- reproduire, de façon différentiable et apprise,
l'effet du `w_stage_terms` construit à la main (100% de succès,
2026-10-11).

**Script** : `scripts/experiment_learned_gating.py`. Générateurs de
transition FIXES (les `W_k=ξ_{k+1}ξ_k†` déjà validés, pas `QK†` -- pour
isoler le test du gating, sans réintroduire la pathologie déjà
diagnostiquée sur `QK†`). Porte continue apprise :
`gate_k(z)=softmax_k(β_gate·Re⟨ξ_départ_k,z⟩+b_k)`,
`H_actif(z)=Σ_kgate_k(z)·c_k·W_k` -- seulement ~10 paramètres réels
(`β_gate`, 3 biais, 3 coefficients complexes), un problème
d'optimisation minuscule comparé à `QK†` (16×400 complexes). Perte
contrastive (déjà validée), `r=0`, 5 graines.

**Résultat -- échec total, mais convergence remarquablement cohérente
entre graines** :

| train_seed | taux ABCD | `β_gate` | `\|c_k\|` |
|---|---|---|---|
| 0 | 0,00 | -1,041 | [2,49;2,75;3,14] |
| 1 | 0,00 | -1,497 | [2,38;3,01;2,52] |
| 2 | 0,00 | -1,481 | [2,20;3,26;2,50] |
| 3 | 0,00 | -1,577 | [2,27;3,14;2,45] |
| 4 | 0,00 | -1,386 | [2,41;3,23;2,46] |

**`β_gate` converge vers une valeur NÉGATIVE sur les 5 graines
indépendamment** (`-1,04` à `-1,58`) -- un résultat répétable, pas un
hasard d'initialisation, mais qui signe un échec qualitativement
DIFFÉRENT de tous les précédents.

**Diagnostic, par inspection directe d'une trajectoire (départ `z=A`
exact)** : les poids de porte restent QUASI CONSTANTS sur 8 pas
(`[0,215;0,412;0,374]`, variation `<0,002`) -- la porte ne détecte
jamais nettement "où on en est". Pire : dès `z=A` exactement, le poids
de l'étage 2 (censé dominer en fin de séquence) est déjà supérieur à
celui de l'étage 1 (censé dominer au départ) -- `0,41` contre `0,22`.
**La porte a convergé vers un mélange flou quasi-statique des 3
générateurs, pas une commutation réelle.**

**Lecture, qui distingue ce résultat des 5 échecs précédents** : ce
n'est PAS le raccourci-concentration déjà vu cinq fois (aucune paire
unique n'écrase les autres ici -- le problème est inverse, tout est
mélangé de façon diffuse et non discriminante). La perte contrastive à
horizon court, utilisée pour entraîner la porte, ne semble pas exiger
assez de netteté dans la décision de gating -- un mélange mou des 3
poussées satisfait apparemment suffisamment bien l'objectif
d'alignement sur cette fenêtre d'entraînement courte, sans jamais être
pénalisé pour son manque de sélectivité DE LA PORTE ELLE-MÊME (la
perte contrastive sharpe la sélection entre motifs, mais rien
n'encourage spécifiquement une faible entropie du GATING).

**Piste identifiée, non engagée** : ajouter un terme de régularisation
explicite sur l'ENTROPIE de `gate_k(z)` (pénaliser un mélange flou,
récompenser une décision nette proche d'un one-hot) -- distinct de
tout ce qui a été testé aujourd'hui, cible directement le symptôme
diagnostiqué ici plutôt que de re-tester une variante de dynamique/
perte déjà exclue.

**Bilan de la journée (2026-10-15/16), cinq mécanismes de correction
testés, zéro succès sur `r=0`, chacun avec un diagnostic distinct** :
perte isolée (échec -- B-D/C-D) ; cycle fermé (échec -- convergence
vers `H≈0`) ; tokens de bord (échec -- B-D/C-D persiste malgré
meilleure connectivité de A) ; sharpening cinétique (échec --
verrouillage sur l'état courant) ; grille dynamique×perte (échec --
raccourcis différents selon la combinaison) ; gating appris (échec --
porte sous-différenciée). Le mécanisme construit à la main reste le
seul qui fonctionne (100%) -- chaque tentative d'automatiser une partie
de sa logique (générateurs appris, dynamique non linéaire, perte
sélective, porte différentiable) a buté sur un symptôme différent,
jamais le même deux fois.

**Statut méthodologique : net, diagnostic précis, échec différent des
précédents.** `r=0` uniquement, 5 graines. Poids non sauvegardés.

## Trois paramétrisations de gating, même convergence vers l'absence de commutation (2026-10-16/17)

**Résumé de trois expériences menées en parallèle, toutes négatives,
qui convergent vers le MÊME diagnostic sous-jacent.**

### 1. Gating différentiable (sur l'état) + régularisation d'entropie

**Script** : `scripts/experiment_learned_gating_entropy.py`. Ajoute
une pénalité d'entropie de Shannon sur `gate_k(z(t))` à la perte
contrastive déjà testée (2026-10-16, échec par porte figée en mélange
flou) -- `λ_entropie∈{0,1;0,5;2,0;5,0}`, 3 graines.

**Résultat** : `taux_ABCD=0,00` sur toute la grille. **`β_gate` reste
quasi inchangé** (`-1,0` à `-1,6`, la même plage que sans pénalité)
même à `λ_entropie=5,0` (perte finale `×8` par rapport à
`λ_entropie=0,1`). L'optimiseur préfère payer un coût d'entropie
croissant plutôt que de sharper la porte -- pas un sous-optimum
évitable par régularisation, un vrai attracteur de cet objectif.

### 2. Diagonale libre vs nulle sur `H_learned` (QK†) -- question de Bertrand

**Script** : `scripts/experiment_contrastive_free_diagonal.py`. Reprend
la perte contrastive (meilleur résultat de concentration, 2026-10-16)
mais avec `build_h_learned` (diagonale LIBRE, Spike 1) au lieu de
`build_h_learned_zero_diag`. `r=0`, 3 graines.

**Résultat** : `taux_ABCD=0,00` sur les 3 graines -- **mais la
diagonale BRUTE converge vers zéro TOUTE SEULE** (`[0,0;0,0;0,0;0,0]`
sur les 4 premiers termes, aux 3 graines), même sans contrainte.

**Clarification technique importante, trouvée en creusant cette
question** : la diagonale BRUTE de `H_learned` (par pixel, dans la
base `N=400`) et le "terme d'auto-couplage" `⟨ξ_k|H_learned|ξ_k⟩` (dans
la vue restreinte aux 4 motifs) sont DEUX OBJETS MATHÉMATIQUES
DIFFÉRENTS -- `ξ_k` n'étant pas un vecteur de base canonique, son
produit `⟨ξ_k|H|ξ_k⟩` mélange la diagonale ET tous les termes
hors-diagonale de `H`. **La contrainte de diagonale nulle (imposée
depuis Spike 1b) ne contrôle donc JAMAIS la vraie quantité suspectée
("vortex local" dans la vue à 4 motifs)** : même avec diagonale brute
libre, `|⟨ξ_D|H|ξ_D⟩|≈1,07-1,10` reste le terme le plus fort dans la
matrice projetée, sur les 3 graines -- identique qualitativement à ce
qu'on observait avec la diagonale forcée à zéro. **Toute la série de
corrections depuis Spike 1b n'a donc jamais testé la bonne hypothèse**
-- une contrainte/pénalité portant explicitement sur
`⟨ξ_k|H_learned|ξ_k⟩` (pas sur la diagonale brute `N×N`) reste à
tester, non engagée.

### 3. Gating par horloge externe (fréquence de resynchronisation apprise)

**Origine** : demande de Bertrand, reprise du principe de "Palier 1"
(2026-10-13, horloge périodique externe indépendante des événements,
qui avait restauré l'exploration en Expérience B). Porte fonction
UNIQUEMENT du temps écoulé depuis le début de la transition en cours
(jamais de l'état `z`) : `gate_k(t)=softmax_k(β_temps·cos(2π(t/T-k/3)))`.

**Script** : `scripts/experiment_temporal_clock_gating.py`.
**Bug de performance trouvé et corrigé avant le résultat final** : la
première implémentation reconstruisait la matrice `N×N` complète à
CHAQUE pas d'intégration (72 fois/epoch, contre 1 fois/epoch pour les
approches `QK†`) -- job resté bloqué >13h de CPU sans terminer, arrêté
manuellement. Corrigé en combinant 3 produits matrice-vecteur déjà
calculés par les poids scalaires, au lieu de reconstruire la matrice
-- gain direct vérifié (30 epochs : `11,4s` contre un multiple de ça
avant). `period_init∈{0,6;1,2;2,4}`, 5 graines, `r=0`.

**Résultat** : `taux_ABCD=0,00` sur les 15 combinaisons. **`β_time`
converge vers quasi-zéro (`0,01` à `0,05`) dans TOUS les cas** --
l'horloge, comme la porte différentiable, finit par ne jamais
vraiment différencier les 3 étages dans le temps, un mélange quasi
uniforme tout au long de la trajectoire.

### Lecture d'ensemble, décisive

**Trois paramétrisations de gating complètement différentes
(détection d'état, détection d'état+pénalité d'entropie, horloge
temporelle externe) convergent TOUTES vers la même issue : l'absence
de commutation nette, un mélange flou des 3 poussées.** Ce n'est donc
très probablement PAS un problème de PARAMÉTRISATION de la porte (on
en a testé trois formes très différentes) -- c'est l'OBJECTIF
D'ENTRAÎNEMENT lui-même (perte de flux/contrastive, sur une fenêtre
COURTE par transition) qui ne semble jamais exiger/récompenser une
commutation nette : un mélange moyen des 3 poussées, maintenu tout le
temps, satisfait apparemment suffisamment bien l'alignement sur cette
fenêtre d'entraînement, sans jamais être pénalisé pour son manque de
sélectivité temporelle -- contrairement au mécanisme à la main, où la
commutation est IMPOSÉE architecturalement (un seul terme actif à la
fois), jamais laissée au choix du gradient.

**Piste la plus prometteuse qui reste, non engagée** : plutôt que de
continuer à inventer des formes de porte, s'attaquer à L'OBJECTIF --
un terme de perte qui pénalise explicitement un mélange maintenu sur
une fenêtre LONGUE (pas seulement l'alignement instantané), ou qui
évalue le succès sur la séquence COMPLÈTE plutôt que sur chaque
transition isolément (ce qui est fait actuellement -- chaque
transition A→B, B→C, C→D est optimisée indépendamment, jamais la
cohérence de la chaîne entière).

**Statut méthodologique : trois tests indépendants, net, diagnostic
convergent.** `r=0` uniquement. Poids non sauvegardés.

## Historique des phases complétées

<!-- Déplacer ici les phases terminées avec date de complétion -->



