# TODO — simulations

> Backlog actif uniquement. Les items résolus sont archivés en bas de page
> (section Historique). Mettre à jour après chaque commit de feature ou
> correctif.

---

## Priorité haute

- [x] Mettre en place l'environnement Python (venv, dépendances figées) — Phase 0 (`.venv`, torch 2.13, pytest 9.1.1)
- [ ] Phase 3 : harnais d'évaluation GLUE (dépend de trancher le point
  d'architecture ci-dessous en priorité normale)

## Priorité normale

- [ ] **⚠️ À signaler pour le manuscrit `RadioHumaine`, pas une tâche
  `simulations/`** : le silence/l'absence de collapse comme réponse
  légitime (« non-résolu / en délibération », pas un échec à corriger
  par un fallback forcé), trouvé en corrigeant le spike de transmission
  synaptique événementielle (Bertrand, 2026-09-27, cf. `docs/DevPlan.md`,
  section « Spike — Transmission synaptique événementielle », point 3,
  et `docs/design_bert_h_conversationnel_comparatif_2026-09-27.md`).
  Rompt délibérément avec le paradigme « je te donne un texte, tu me
  réponds tout de suite » — touche directement au Garant de la Cohérence
  (fonction de recontextualisation, §5) et au chapitre IA réservé
  (question « de gré ou de force »). À transmettre à une session
  manuscrit pour intégration à `methodologie/` — pas à traiter ici.

- [ ] **Protocole confirmatoire — effet d'ordre opérationnel
  attention/FFN** (posé par Bertrand, 2026-09-26, cf. `docs/DevPlan.md`,
  section « Effet d'ordre opérationnel sur le réseau entraîné »).
  Exploration sur 8 phrases (`run_order_effect_validation.py`) :
  `P(A→B)≠P(B→A)` systématiquement dans la même direction sur les 8/8
  phrases (écart moyen 0,0437) — démonstration opérationnelle de
  non-commutativité (pas seulement algébrique) réussie. Reste à faire
  avant citation : pré-enregistrer un échantillon de phrases et un
  seuil de significativité, tester plusieurs couches, éventuellement
  étudier l'évolution de l'écart selon la couche/position (remarque de
  Bertrand : ce test se situe à l'interface attention/FFN, prochaine
  étape naturelle = son évolution dynamique, rejoint le fil `a_rel(t)`).
  **Piste écartée (2026-09-26)** : Bertrand a proposé que ce biais
  d'ordre explique la sous-performance hermitien vs classique
  (protocole multi-seed) — testé sur `bert-tiny` classique
  (`run_order_effect_validation_classical.py`, mêmes 8 phrases) :
  écart classique (0,0513) **plus grand** que l'hermitien (0,0437) sur
  7/8 phrases (ratio moyen ~0,82) — va à l'encontre de l'hypothèse, le
  biais n'est ni spécifique à l'hermitien ni plus marqué chez lui.
  Piste restante non lancée (Bertrand : ne pas y passer de temps) : le
  couplage `V=K`/`W₂=W₁ᵀ` réduit-il ce biais malgré tout ? — probablement
  peu concluant vu le résultat ci-dessus, non prioritaire.

- [ ] **Validation Y seul/modulation K_ana sur réseau entraîné — en
  pause** (Bertrand, 2026-09-26) : `scripts/run_kana_validation_trained.py`
  déjà testé une fois à petite échelle avec un signal net (collapse
  propre `K_ana=0→10`, canal de bruit de phase repoussant légèrement le
  plafond d'entropie) — la suite attend le mécanisme de transmission
  synaptique (communication uniquement lorsque l'état superposé a
  collapsé), pas encore posé. Pas abandonné, différé.

- [ ] **Protocole confirmatoire multi-seed — hermitien vs `bert-tiny`
  classique sur SST-2** (posé par Bertrand, 2026-09-25, cf.
  `docs/DevPlan.md`, section « Premier entraînement par gradient »).
  Comparaisons faites à ce jour (une seed, `SEED=1337`, 1200/872
  exemples) :
  - Embeddings en bruit (`imag_std`) vs classique, **biaisé**
    (`HEAD_SEED` non découplé à ce moment-là) : sonde 0,6388 vs 0,6445 ;
    fine-tuning 0,7317 vs 0,7144 — à ne pas citer tel quel.
  - Bruit vs embeddings structurées (graphe laplacien réel, plus
    l'approximation PCA jugée trop grossière), `HEAD_SEED` découplé :
    sonde 0,6514 vs 0,6468 ; fine-tuning 0,7282 vs 0,7110 — structuré
    légèrement en-dessous, écart non interprétable sur un seul run.
  - PCA vs graphe laplacien (comparaison non biaisée par construction,
    scipy/numpy ne touchent pas le générateur aléatoire de PyTorch) :
    résultat identique au bit près (sonde 0,6342, fine-tuning 0,7122) —
    à cette échelle de perturbation (`theta_max=π/10`), le schéma de
    phase des mots ne change rien de détectable pour cette tâche.
  - **Hermitien (structuré) vs classique, rejoué avec `HEAD_SEED`
    découplé (2026-09-25)** : sonde 0,6468 vs 0,6525 ; fine-tuning 0,7110
    vs 0,7213 — sur ce run unique, jugé alors non interprétable.
  - **Protocole confirmatoire multi-seed exécuté (2026-09-25)**
    (`scripts/run_multiseed_sst2.py`, 2 squelettes × 3 têtes hermitien,
    1 squelette × 3 têtes classique) : hermitien moyenne=0,7062
    (écart-type 0,0034), classique moyenne=0,7179 (écart-type 0,0041) —
    **séparation nette et sans recouvrement** (max hermitien 0,7110 <
    min classique 0,7133). Test de Welch pré-enregistré : `p=0,0184`,
    **significatif**. Le multi-seed inverse donc la lecture du run
    unique : à ce budget précis (bootstrap léger + 3+3 epochs, 1200
    exemples SST-2), **le pipeline hermitien sous-performe le classique
    de façon reproductible (~1,2 pt)** — cf. `docs/DevPlan.md` pour le
    détail et les réserves (portée limitée à ce budget/cette tâche,
    hypothèse d'efficacité d'échantillon non testée).
  - **Couplage `V=K`/`W₂=W₁ᵀ` étendu au modèle complet, rejoué en
    multi-seed (2026-09-25)** (hypothèse de Bertrand : le couplage
    serait nécessaire, pas seulement possible) : hermitien avec couplage
    moyenne=0,7152 (écart-type 0,0059) contre 0,7062 sans — **referme
    l'écart au classique** (`0,7179`), test de Welch `p=0,4606` (non
    significatif, contre `p=0,0184` sans couplage). **Hypothèse
    soutenue empiriquement.** Réserve importante : les diagnostics
    `‖V-K‖`/`‖W₂-W₁ᵀ‖` par couche montrent que ces écarts n'ont
    quasiment pas bougé sur ce budget court (~20 epochs bootstrap+3+3
    fine-tuning, très inférieur aux ~150-200 epochs nécessaires pour une
    vraie convergence, cf. couche unique) — le gain n'est donc
    probablement pas dû à une convergence réelle vers `V=K`, plutôt à un
    effet de régularisation implicite. Mécanisme non élucidé.
  **Reste à faire avant citation Strate 1** : élucider le mécanisme du
  gain avec couplage (régularisation implicite vs convergence réelle,
  testable avec un budget plus long) ; vérifier si l'écart sans couplage
  persiste à budget plus long (hypothèse d'efficacité d'échantillon) ;
  étendre à d'autres tâches ; réduire encore l'incertitude (6 vs 3
  échantillons reste modeste). Scripts existants :
  `scripts/train_full_model_sst2.py` (hermitien, `--hopfield-coupling`
  pour le couplage), `scripts/train_full_model_sst2_baseline.py`
  (classique), `scripts/run_multiseed_sst2.py` (orchestration multi-seed/
  multi-tête, `--hopfield-coupling` idem).

- [ ] **Piste Chladni-Hopfield sur BERT hermitien** (discussion du
  2026-09-18, cf. `contributions/claude/annexe_chladni_hopfield_v3.md`
  et `contributions/claude/Revue_Claude_Analogie_Fig_Chaldni`) : hypothèse
  de Bertrand — l'ajout d'une partie complexe à un réseau de Hopfield
  produit génériquement des transitions topologiques de type Chladni
  (croisements/dégénérescences de valeurs propres), et le même phénomène
  devrait apparaître dans le paysage d'attention du BERT hermitien
  (dynamique des figures probablement différente, physique sous-jacente
  la même). Plausible mathématiquement (généralisable en principe à toute
  famille paramétrée de formes quadratiques avec dégénérescence), mais
  **non testé empiriquement sur l'architecture réelle de `simulations/`**
  — le script `chladni_hopfield_anim_v2.py` porte sur un Hopfield-jouet
  `N=4` à matrice complexe *symétrique* (pas hermitienne), pas sur
  `HermitianSelfAttention`. Reste à formuler un protocole de test (quel
  paramètre jouer le rôle de `λ`/`α` dans l'attention hermitienne ? quelle
  observable jouerait le rôle des lignes nodales ?) avant de pouvoir
  trancher. Non prioritaire, à reprendre plus tard.

- [ ] **Superposition Leggett-Garg — pistes restantes** (protocole
  confirmatoire fait et cité, cf. Historique) : cas `Wᵢᵢ≠0` (self-couplage,
  hors modèle Hopfield standard) pour discriminer non-classicité locale vs
  relationnelle ; étendre le protocole confirmatoire à `Q_i` agrégé (fait
  uniquement sur `Q_global` cette fois) et/ou à d'autres `nN` si jugé utile.
- [ ] **Régime `K_ana` faible — transfert unitaire entre bassins, défaut
  de construction identifié (2026-09-20)** (cf. `docs/DevPlan.md` pour
  le détail complet). Run exploratoire puis protocole confirmatoire
  pré-enregistré (`scripts/run_basin_tunneling_unitary.py`,
  `run_basin_tunneling_confirmatory.py`, réutilisation de
  `src/superposition/`, pas de calcul WKB — abandonné après correction
  du glissement `ħ_eff`→`Y`, cf. contribution Gémini
  `implications_théorème_Stone`). **Résultat : `P_B_max=1` exactement
  pour 80/80 paires testées, y compris à recouvrement quasi nul — fait
  mathématique exact (double puits symétrique, nos états de bassin ont
  tous la même norme via `RMSNorm`), pas une confirmation.** La
  construction hebbienne à poids égaux (`build_two_pattern_weights`)
  efface l'écart d'énergie classique réel entre bassins ; corrélation
  gap classique / période de Rabi mesurée : `r=-0,058` (nulle) contre
  `r=-0,688` pour recouvrement/période — la vitesse de transfert ne
  dépend que de la géométrie des vecteurs, pas de la barrière classique.
  **Aucune citation possible en l'état** (le run exploratoire précédent
  non plus).

  **Piste 2 (tight-binding) explorée (2026-09-20), mise en pause,
  inconclusive.** `scripts/run_basin_tight_binding.py` : chemin
  interpolé + renormalisé, énergie réelle `E(x_n)` sur chaque site —
  corrige bien le défaut ci-dessus (le vrai relief entre à présent dans
  le calcul, états localisés retrouvés en régime de faible couplage).
  Premier test (3 paires, `N` fixe) : relation barrière/séparation
  inversée par rapport à l'intuition WKB — confondant identifié (`N`
  fixe alors que la distance réelle entre bassins varie). Corrigé (`N`
  proportionnel à la distance, pas physique constant) et réétendu à 53
  paires/3 paysages : l'inversion nette disparaît, mais **aucune
  corrélation nette du signe attendu n'émerge** (`r≈+0,29`, faible,
  toujours du mauvais signe). **Fil mis en pause** — ni confirmé ni
  infirmé, poursuivre demanderait de contrôler des facteurs
  supplémentaires (forme du profil, hétérogénéité inter-paysages)
  non isolés à ce stade.

  Piste indépendante toujours ouverte : tester un `K_ana` intermédiaire
  (canal dissipatif GKSL explicite), pas seulement les deux extrêmes
  déjà testés séparément.

- [ ] **Recadrage (2026-09-20) — superposition simultanée + intrication
  réseau/entrée** (cf. `docs/DevPlan.md`, remplace le fil « tunnel »
  ci-dessus, jugé conceptuellement mal posé — le tunnel décrit un
  système déjà localisé qui s'échappe, pas la coexistence cohérente de
  plusieurs bassins avant effondrement). Renvoie à l'Objectif 2 du plan
  d'origine (`contributions/claude/plan_dev_simulation_superposition_intrication.md`,
  jamais commencé), reformulé : le second système couplé est le
  vecteur d'entrée, pas un second réseau.
  **Premier test fait, exploratoire** : `N=8` bassins réels (paysage
  seed=14, croisable avec le fil précédent), `build_n_pattern_weights`
  (généralisation à N motifs, testée), entropie de participation sur
  les 8 bassins plutôt que `K(nS)` (binaire, ne généralise pas à N=8
  sans variante ad hoc). Résultat : sous évolution unitaire pure,
  l'entropie monte au-delà du recouvrement géométrique de fond et se
  stabilise sur un plateau élevé (`N_eff≈5,5-6/8`), sans jamais
  redescendre — signature directe de superposition simultanée, pas de
  bascule entre deux bassins. Pas encore pré-enregistré/confirmatoire.
  **Contraste dissipatif fait (2026-09-20)** : deux faux départs
  (déphasage aléatoire sans collapse, base brute puis base de concepts
  — biais de Jensen identifié, l'entropie de la moyenne d'ensemble
  n'est pas la moyenne des entropies), puis correctif (vrai collapse
  projectif répété, règle de Born, effet Zénon, entropie moyennée par
  trajectoire) — tendance nette à la baisse avec `K_ana` (`1,72→1,33`,
  **pas strictement monotone sur la grille exploratoire**, correction
  actée après relecture de Bertrand).

  **Protocole confirmatoire réussi (2026-09-20)**
  (`scripts/run_n_basin_confirmatory.py`, résultat archivé dans
  `docs/results/n_basin_confirmatory_2026-09-20.json`) : 3 paysages
  frais (seeds `301,302,303`), Test A (superposition maintenue, seuil
  `S>1,0`) et Test B (collapse `K_ana=0` vs `10`, `M=1000` trajectoires,
  seuil `z≥5σ`) **réussissent sur les 3 paysages**, marge large
  (`z` entre `19,7` et `35,9`). **Condition de citation remplie** —
  reste à valider la formulation exacte avec Bertrand avant de commit
  dans `Simulations_API.md`.

  **K_ana endogène — Phase 1 testée (2026-09-20)** : second avis (via
  Gémini) a corrigé une inversion sémantique (K_ana doit croître avec
  la cristallisation, pas la dispersion — erreur tracée à une
  incohérence interne du document source) et proposé un mécanisme
  d'auto-sélection, `λ_saut(t)=K0·p_max(t)²` (taux asservi à l'état
  propre de la trajectoire, pas un taux externe constant). Testé
  (`scripts/run_n_basin_endogenous_kana.py`) : le mécanisme déclenche
  bien l'auto-effondrement (100% des trajectoires dès `K0>0`, de plus
  en plus vite avec `K0`), mais la métrique (entropie en fin de fenêtre
  longue) ne le montre pas — l'état effondré se re-disperse sous
  évolution unitaire après le saut (cycle cristallisation/relâchement,
  pas une décision permanente).

  **Distinction cristallisation spontanée / sélection forcée établie
  (2026-09-20)** : `γ` contrôle la sélectivité (le niveau de dominance
  requis avant de trancher), `K0` contrôle seulement l'urgence (la
  vitesse) — vérifié par balayage (`p_max` au saut monte de `0,53` à
  `0,83` quand `γ` passe de 2 à 20, indépendant de `K0`).

  **Protocole confirmatoire réussi (2026-09-20)**
  (`scripts/run_n_basin_gamma_confirmatory.py`, résultat archivé dans
  `docs/results/n_basin_gamma_confirmatory_2026-09-20.json`) : Test E
  (cristallisation spontanée généralisée, `max p_max>0,5`) et Test C
  (`γ` contrôle la sélectivité, comparaison `γ=2` vs `γ=20`, `z≥5σ`)
  **réussissent sur les 3 paysages frais** (seeds `401,402,403`), marge
  large (`z` entre `27,5` et `47,0`). **Condition de citation
  remplie** — reste à valider la formulation avec Bertrand.

  **Signal réellement interne trouvé (2026-09-20)** : `p_max`
  demandait une liste de concepts nommés (externe) ; `ΔE²(ψ)` proposé
  en remplacement s'est révélé structurellement figé (quantité
  conservée sous l'évolution qu'il générait lui-même — pas un signal).
  Retenu : entropie de participation sur les **coordonnées natives du
  réseau** (`c(t)=1-S_brut/S_max`, aucun étiquetage externe, évolue
  réellement sous `Y` seul). Cristallisation/sélectivité revalidées
  avec ce signal (`scripts/explore_raw_participation_crystallization.py`)
  — même comportement qualitatif que `p_max` (`γ` contrôle la
  sélectivité).

  **Protocole confirmatoire lancé, bug trouvé et corrigé (2026-09-20)**
  (`scripts/run_c_signal_confirmatory.py`, résultat archivé dans
  `docs/results/c_signal_confirmatory_2026-09-20.json`) : normalisation
  par `ln(80)` retirée (constante architecturale globale, irréaliste ;
  de toute façon annulée par la normalisation empirique en aval) —
  mais ce changement a révélé que le critère du Test E' n'était pas
  bien posé sous le nouveau signe (vacuoirement toujours vrai).
  Corrigé. **Résultat après correction : Test C' (sélectivité de `γ`)
  réussit toujours sur les 3 paysages (`z` entre `13,2` et `77,1`) ;
  Test E' (cristallisation) échoue net** (baisse d'entropie réelle
  `6,6-9,3%`, sous le seuil `20%` pré-enregistré). **Condition de
  citation NON remplie** pour ce signal — le mécanisme de
  cristallisation reste établi sur `p_max` (entrée déjà validée,
  inchangée), mais le signal purement interne le dilue trop pour le
  détecter au seuil fixé.

  **Signal Kuramoto `R(t)` trouvé, prometteur (2026-09-22)** (seconde
  contribution Gémini, cf. `docs/DevPlan.md`) : `R(ψ)=|Σψⱼ|/Σ|ψⱼ|`,
  zéro dépendance à `W`, invariant de jauge, corrige les deux défauts
  d'`S_brut` (dépendance de jauge, dilution spatiale). Exploratoire :
  plage naturelle large (`0,006-0,286`), sélectivité de `γ` reproduite
  nettement (`R` au saut : `0,146→0,248`). **Protocole confirmatoire pas
  encore fait.**

  **Limite de `R(t)` identifiée (2026-09-22)** : ne référence jamais
  `W` (les poids/la mémoire), seulement `ψ` — ne peut pas distinguer
  une cohérence incidente d'une vraie convergence vers un attracteur
  appris. Même limite pour la piste `ρ_liens` (Gram inter-tokens),
  jamais testée, qui ne référence que `X` (l'état), pas `W` non plus.

  **`a_rel(t)` testé (2026-09-22)** : `(1/Y)⟨ψ|i[W_ffn,W_att]|ψ⟩`,
  reconnecté à l'architecture réelle (`W_att` depuis `K` de l'attention
  liée, `W_ffn` depuis `W₁` du FFN lié) — utilise `W`, pas seulement
  `ψ`. Confirmé non trivial (`a_rel(t)` varie réellement,
  `‖[W_att,W_ffn]‖=104,5≠0`), mais **la sélectivité de `γ` ne se
  reproduit pas** (`|a_rel|` au saut reste `~1,4` quel que soit `γ`,
  pas monotone) — comportement qualitativement différent des signaux
  précédents, pas encore compris (hypothèse : oscillation trop rapide).
  Exploratoire, résultat mitigé, pas de protocole confirmatoire
  envisagé pour l'instant.

  **Reste à faire** : protocole confirmatoire pour `R(t)` ; tester
  l'entropie de liens ; raffiner la métrique d'entropie post-saut (le
  mécanisme de « respiration » — durée du régime effondré avant
  re-dispersion) ; volet plasticité interprétative (`W_imag`, `M=R+iI`,
  cf. `docs/DevPlan.md`, discussion du 2026-09-20 sur la reconsolidation
  mnésique) ; volet intrication réseau/entrée, pas commencé ; piste
  théorique de la transformée de Hilbert pour l'entrée (notée à part,
  `docs/DevPlan.md`).

- [ ] **Requalifier tous les signaux endogènes (`p_max`, `S_brut`, `R(t)`,
  `a_rel`) sur un réseau réellement entraîné** (posé par Bertrand,
  2026-09-22) : tous les tests de ce fil (superposition simultanée,
  collapse, sélectivité de `γ`) ont été faits sur des constructions
  **non entraînées** — `K`/`W₁` tirés au hasard indépendamment (jamais
  co-adaptés), motifs stockés par construction hebbienne plutôt
  qu'appris. Le comportement collectif « normalement attendu » d'un
  couplage attention/FFN (par exemple la nature et la vitesse de
  l'oscillation `a_rel`, cf. discussion du 2026-09-22 sur le manque
  d'apprentissage entre les deux couches) ne peut probablement pas être
  correctement capté sur un réseau jamais entraîné. Nécessite de
  reprendre ces mêmes signaux sur un réseau ayant véritablement appris
  (fine-tuning réel sur une tâche, ou au minimum un entraînement
  auto-supervisé même simple) avant de tirer des conclusions générales
  sur ces comportements collectifs. Dépend indirectement de la Phase 3
  (harnais GLUE), jamais commencée.

- [ ] **`K_ana` local par nœud — plasticité synaptique différenciée —
  requalifié verrou de passage à l'échelle pour les contextes longs
  (2026-09-28)** (posé par Bertrand, 2026-09-25, initialement traité à
  part du premier entraînement pour ne pas cumuler les inconnues) : au
  lieu d'un `K_ana` global, chaque nœud/dimension porterait sa propre
  capacité de plasticité apprise `κᵢ`, entrant dans la loi de saut comme
  facteur local (`λ_saut⁽ⁱ⁾(t)=K0·κᵢ·signal(t)^γ`) — l'analogue réseau de
  la plasticité synaptique différenciée en biologie. Cohérent avec la
  distinction phase d'entraînement (mode 1, tout s'apprend ensemble) vs
  exploitation (mode 2, dynamique `K_ana`) actée le 2026-09-22/25.

  **Requalification (2026-09-28)** : ce n'était initialement qu'une
  amélioration architecturale différée. Le spike de découplage
  événementiel encodeur/décodeur (2026-09-27,
  `spike_encoder_decoder_handoff.py`) et son protocole confirmatoire
  (`spike_collapse_signal_confirmatory.py`) ont établi que la
  diagonalisation monolithique de `W_total` (dimension `T·d_model`, coût
  `eigh` cubique) est un **mur de scalabilité concret, pas seulement
  théorique** — impraticable au-delà de `T≈20-30`. Or Bertrand signale
  (2026-09-28) que le contexte long est un objectif en soi : les
  manifestations réelles de l'exploration simultanée de bassins
  d'attraction (superposition) sont attendues précisément quand le
  contexte s'allonge — un plafond `T` bas écarterait donc le phénomène
  que le projet cherche à observer, pas seulement une limite
  d'implémentation secondaire. Le calcul de `R_i(t)` restreint au
  voisinage local (`W_ij`, cf. contribution Gémini `Regulation_K_ana`,
  2026-09-27) est la seule voie identifiée qui répond aux deux besoins à
  la fois : physique (percolation/cascade de collapses locaux, pas
  d'opérateur central décrétant un effondrement synchrone) et
  computationnelle (évite la diagonalisation de l'espace `T·d` entier).
  **Toujours non commencé** — reste séquencé après un premier
  entraînement de base fonctionnel de l'interface encodeur/décodeur
  (plafond pragmatique `T≤20` maintenu pour ce premier entraînement),
  mais sa priorité relative dans la feuille de route Phase 3 est
  désormais plus élevée qu'initialement estimé.

- [ ] **Recherche séparée — compression hermitienne pour portage mobile**
  (cf. `docs/DevPlan.md`, section dédiée) : objectif et protocole posés
  avec Bertrand le 2026-08-14 (`d² ≪ 768`, comparaison à budget de réels
  égal contre un bottleneck réel non contraint). Point ouvert avant tout
  codage : arbitrer la ou les valeurs de `d` cible et la métrique de
  succès (fidélité de reconstruction / perplexité / score GLUE — ne pas
  mélanger).

- [ ] **Recherche séparée, long terme — tokenisation native sur le tore
  des phaseurs unitaires** (proposition Gémini, 2026-09-29, en marge de
  l'ablation phase/amplitude du décodeur d'interface — cf. `docs/DevPlan.md`,
  section entraînement de l'interface encodeur/décodeur). Constat de
  départ : `HermitianEmbeddings` dérive sa partie imaginaire d'un
  découpage/projection de poids réels pré-entraînés (bruit gaussien ou
  plongement laplacien structuré, cf. Phase 1/2) — la phase initiale d'un
  token résulte d'un calibrage indirect, pas d'une géométrie de phase
  pensée pour porter le sens nativement. Proposition : des embeddings de
  mots construits directement comme phaseurs purs, amplitude unitaire
  constante (`w_k=e^{iθ_k}`), sur le tore `𝕋^d` — ouvrirait la possibilité
  d'un bouclage de bout en bout sans mesure destructive intermédiaire
  (l'état complexe de sortie `z_out` d'un bloc pourrait être réinjecté
  directement comme état initial d'un bloc suivant, sans passage forcé
  par un `argmax` discret puis un ré-encodage).

  **Non engagé, refonte architecturale majeure — pas une suite du spike
  d'interface en cours.** Point de départ empirique déjà disponible avant
  tout codage : l'ablation phase/amplitude du 2026-09-28/29 a montré que
  ni la phase seule ni l'amplitude seule ne discriminent sur l'interface
  actuelle (0% top-1 chacune, contre 4,67% pour leur somme) — un résultat
  qui ne confirme pas proprement l'hypothèse « la phase porte le sens,
  l'amplitude est aveugle au calibrage » (l'amplitude, invariante de
  jauge, aurait dû s'en sortir seule si c'était le cas). Interprétation
  causale (« bassin restreint par l'amplitude, sélection fine par la
  phase ») proposée mais **non vérifiée empiriquement** — à confirmer
  (inspection directe des tokens les mieux classés par chaque métrique)
  avant de fonder une refonte de la tokenisation dessus. À reprendre
  seulement après que le spike d'interface actuel soit mené à son terme.

## Améliorations / Nice-to-have

- [ ] Évaluation spectrale parcimonieuse (dernière couche seulement) si le
  coût de `torch.linalg.eigh` devient un goulet d'étranglement mesuré

---

## Historique (items résolus)

- [x] **Architecture native (échelle `d_model`) — portage complet BERT↔Hermitien**
  (2026-09-18) : `HermitianFFN`/`gating.py` (gate `g(z)=z·Φ(Re(z))`,
  corrigé en BUG-003 — la première version sur `|z|` ne se réduisait pas
  à `GELU` réel), `HermitianRMSNorm`/`HermitianLayerNorm` (deux variantes,
  `RMSNorm` par défaut — préservation de phase —, `LayerNorm` réservée à
  la vérification de portage), `HermitianBertLayer`/`HermitianBertModel`
  (empilement Post-LN), `HermitianEmbeddings`. `WeightProjector` étendu à
  l'ensemble (`project_bert_ffn/_layer_norm/_layer/_model/_embeddings`).
  I-01 étendu vert à toutes les échelles (couche, empilement, modèle
  complet embeddings+encodeur) — `Im=0` reproduit `BertModel` HuggingFace
  exactement, du premier coup à chaque niveau. **Réserve importante
  soulevée par Bertrand (2026-09-18), non résolue** : voir le nouveau
  point ouvert ci-dessus sur l'équivalence Hopfield de la couche complète
  (FFN+Norm non vérifiés vis-à-vis du cadre Hopfield, seule l'attention
  seule l'a été en Phase 1).
- [x] Phase 1 — `ComplexLinear`, `HermitianSelfAttention`, module d'équivalence
  Hopfield 1-pas (`src/hermitian/`, `src/hopfield/`), tests U-01 à U-04 verts
  (`tests/`). 2026-08-14.
- [x] Spike weights — correspondance state_dict BERT ↔ `ComplexLinear`
  confirmée (`docs/spike-weights-state-dict-mapping.md`). 2026-08-14.
- [x] Phase 2 (bloc d'attention) — `WeightProjector`
  (`src/weights/projector.py`), test I-01 vert (`tests/test_weights.py`).
  Deux bugs Phase 1 corrigés au passage (BUG-001 fuite de biais, BUG-002
  softmax sur S symétrisé — cf. `docs/CorrectifPlan.md`).
  `requirements.txt` créé (torch, pytest, transformers + dépendances
  figées aux versions installées). 2026-08-14.
- [x] Superposition Leggett-Garg — P1 résolu, protocole complet fixé
  (`nN`, `nS=3`, `M=300`, seuils 5σ/Bonferroni), primitives
  (`src/superposition/`) et TU U-05 à U-07 verts
  (`tests/test_superposition.py`). Point de vigilance noté sur la dérive
  numérique de `matrix_exp` composé (`SW_Design.md`). 2026-09-13.
- [x] Superposition Leggett-Garg — harnais Monte-Carlo
  (`src/superposition/harness.py` : `two_time_correlation`,
  `leggett_garg_k3`, `aggregated_local_k3`, version exacte sans bruit),
  TI I-04 vert (`tests/test_superposition_harness.py`) — écart au plan
  initial noté (`K(3)=3/2` non reproduit exactement, régression bâtie sur
  deux faits plus modestes mais vérifiés, cf. `docs/test_plan.md`).
  2026-09-13.
- [x] Superposition Leggett-Garg — run I-05 complet, deux passes
  (`M=300` fixe : PARTIEL, 2/10 à 5σ ; `M` recalculé par `nN` via
  `required_m_for_significance` : 9/10 à 5σ), script CLI relançable
  (`scripts/run_superposition_i05.py`), résultats archivés
  (`docs/results/i05_run_2026-09-13.json`). Exploration multi-tirages sur
  `nN=3`/`nN=10` (50 tirages chacun, `run_multi_realization_exact`) :
  l'anomalie `nN=3` du premier tirage ne tenait pas (82 % de violation
  locale en moyenne, comparable à `nN=10`). Hypothèse « solides de Platon
  hermitiens » (référence `Hopfield_Géométrie_Sacrée_atome_Mémoire`)
  explorée et écartée (prémisse disparue + absence de pont mathématique
  avec la construction actuelle de `W`). 2026-09-13.
- [x] Superposition Leggett-Garg — **protocole confirmatoire
  pré-enregistré et lancé** (`run_confirmatory_binomial_test`,
  `scripts/run_superposition_confirmatory.py`, plafond `M≤200000` ajouté
  après un hang constaté sur des tirages à marge quasi nulle) : `nN=3`
  (17/30 succès, `p=7,13×10⁻¹⁰⁴`) et `nN=10` (24/30, `p=5,63×10⁻¹⁵²`), tous
  deux très en-dessous du seuil pré-enregistré. Résultat archivé
  (`docs/results/confirmatory_run_2026-09-18.json`) et **cité dans
  `docs/Simulations_API.md`** (`contract_version: 2026-09-18-v2`, entrée
  `[PENDING: RadioHumaine]` dans `Simulations_API_CHANGELOG.md`) — premier
  résultat citable de ce projet. 2026-09-18.
- [x] **Équivalence Hopfield / tying `V=K` et `W₂=W₁†` — clos (2026-09-20)**,
  branche `dev/hopfield-energy-tying`, détail complet dans
  `docs/DevPlan.md`. Bilan final : deux sens d'« équivalence Hopfield »
  distingués (formule, inconditionnelle et quasi tautologique ; énergie,
  restreinte à `V=K`, jamais acquise pour BERT réel). Tying `V=K` et
  `W₂=W₁†` implémentés et testés (`src/hopfield/tied_dynamics.py`,
  `src/hermitian/tied_ffn.py`) — décroissance d'énergie confirmée à
  poids strictement fixes, mais rupture nette dès la moindre variabilité
  (aucune marge de tolérance), `Q≠K` casse la propriété indépendamment
  de `V≠K` (Jacobien non symétrique dès `W_Q≠I`), et l'empilement complet
  n'est pas automatiquement monotone par composition de deux composantes
  pourtant monotones séparément. Approfondissement : les violations
  observées sont un dépassement transitoire intra-bassin (dynamique non
  normale), pas un franchissement de barrière ; un même paysage produit
  bien une structure multi-bassins réelle (17 bassins/60 tirages, écarts
  0,5-3 unités), et un bruit d'entrée de 5-10% du signal suffit à
  produire un étalement du même ordre — confirme quantitativement le
  régime `K_ana` fort. Régime `K_ana` faible/tunnel explicitement hors
  de portée du système classique actuel, noté en piste séparée
  ci-dessus. Conséquence pour le manuscrit : toute affirmation Strate 1
  citant « Hopfield » pour BERT réel doit se limiter à l'équivalence de
  formule, jamais à la dynamique d'attracteur.

<!-- Format : - [x] YYYY-MM-DD — description (commit: abc1234) -->
