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

- [ ] **Réouverture conditionnelle — oracle à deux segments / fermeture
  bicausale (2026-10-29)** : fil gelé (cf. Historique ci-dessous,
  commits `3f1382c`/`58fdc85`/`f4ff8da`/`a47d7b7`) après infirmation du
  solveur balistique séquentiel ET du critère minimax de sélection de
  pivot (`η_k` n'est pas un proxy de la stabilité de la trajectoire
  rétrograde). Ne pas reprendre en poursuivant un nouveau proxy
  empirique ad hoc (déjà écarté explicitement par Gémini/Bertrand) —
  **à rouvrir uniquement une fois établies les conditions correctes
  d'une étude de rétrocausalité raisonnée** (un cadre qui fonde le choix
  du pivot/de la segmentation sur autre chose qu'une surprise locale en
  marche avant ou qu'un critère de portée improvisé) — condition de
  réouverture non encore formulée, à poser avant tout nouveau spike sur
  ce fil.

- [ ] **Recherche séparée, long terme — professeur/tokenizer FRANÇAIS
  (2026-10-04)** : préférence explicite de Bertrand (francophone,
  notamment pour l'évaluation de la finesse du langage — nuance,
  interprétation, encore plus pertinent avec des modèles plus avancés).
  Chantier de reconstruction de fond, PAS un ajustement de l'existant :
  nouveau portage depuis un professeur français (ex. CamemBERT, FlauBERT),
  nouvelle distillation MLM, nouveau squelette — tout le pipeline actuel
  (`HERMITIAN_MLM_CHECKPOINT`, embeddings à direction de phase
  indépendante v20b) est bâti sur `bert-tiny`/WikiText-2 anglais, non
  réutilisable tel quel. Note de prudence actée au passage (2026-10-04,
  discussion sur le fil grammaire/concept) : le français n'élimine pas
  l'ambiguïté de rôle grammatical en soi (`"que"`/`"si"`/`"comme"` sont
  tout aussi polysémiques que leurs équivalents anglais) — l'intérêt du
  passage au français est la préférence de Bertrand et la finesse
  d'évaluation visée, pas une simplification technique du problème de
  catégorisation grammaire/concept en cours. Non engagé — séquencé après
  le fil grammaire/concept actuel (testé sur l'anglais/`bert-tiny`
  existant, cf. point ci-dessous).

- [x] **Étape 1 (VICReg) + Top-K sémantique — v22c consolidé comme
  référence (2026-10-04)** : VICReg sur perte harmonique (γ=0,54 calibré
  empiriquement, λ_var=0,3, λ_cov=0,1) casse l'effondrement 1D de v19/v21
  (3 composantes pour 90% de variance contre 1) ET porte, mesuré sur un
  Top-K sémantique pré-enregistré (k=20, indépendant du décodeur), le
  meilleur score de toute la lignée (0,1333, devant v21/v23/v24). Sommeil
  (étapes v23/v25, deux porteurs testés) : effet faible et négatif sur
  cette fenêtre d'entraînement courte — gelé pour l'instant, hypothèse de
  régularisation à long terme non testée (nécessiterait un entraînement
  prolongé sans arrêt anticipé précoce). Cf. `docs/DevPlan.md` pour le
  détail complet et la cartographie du graphe computationnel.

- [ ] **Cause du quasi rang-1 de `H_scores` (générateur spectral,
  2026-10-04)** — `H_scores=β(QK†)` (le pathway LINÉAIRE, sans softmax,
  qui construit réellement `W_total`/`mem` pour l'interface) est mesuré à
  99,93% de variance sur une seule valeur propre. Ni les poids `q_proj`/
  `k_proj` (SVD bien répartie, non dégénérés) ni la colinéarité des
  tokens intra-phrase (cosinus moyen modéré, 0,1595, réfute l'hypothèse
  d'anisotropie) ne l'expliquent. Piste non testée : effet combiné
  réel+imaginaire d'un `ComplexLinear` (SVD mesurée séparément sur
  `fc_real`/`fc_imag`, pas sur l'opérateur complexe combiné). Cf.
  `docs/DevPlan.md`, section cartographie du graphe computationnel.

- [ ] **Décalage de nature représentationnelle `z_out`/`W_emb`
  (2026-10-04)** — `z_out` (sortie de l'interface entraînée) est
  spectralement ~8x plus proche d'un état FFN dynamique que de la table
  d'embeddings statique (distance L1 0,19 contre 1,57). Décoder par
  produit de Born contre `W_emb` est potentiellement un désaccord
  d'impédance structurel, pas seulement un problème de perte/
  régularisateur. Piste non engagée : adapter le décodeur pour
  redéployer les modes de champ de `z_out` vers les modes lexicaux de
  `W_emb` plutôt que par simple produit scalaire.

- [ ] **Écart grammaire/concept — accuracy confirmée, mécanisme de
  dispersion différenciée RÉFUTÉ (2026-10-04)** — v22c réussit
  nettement mieux sur le lexique de contenu (Top-K sémantique=15,83%,
  n=120) que sur les mots-fonction (3,33%, n=30, échantillon petit).
  Hypothèse d'un régime de collapse différencié (grammaire=effondrement
  serré, concept=dispersion) testée directement via l'entropie de la
  distribution de Born par catégorie : AUCUNE différence significative
  (z=1,56, écart même dans le sens opposé à l'hypothèse). L'écart
  d'accuracy est réel mais sa cause reste à expliquer autrement (effet
  de surface sur un petit ensemble fermé très fréquent, ou bruit
  d'échantillonnage à n=30) — pas par un mécanisme physique différencié
  déjà actif.

- [ ] **Perte d'alignement direct d'observable (option 3, énergie de Born
  non normalisée + répulsion)** (proposé par Gémini, 2026-10-01, discuté
  avec Bertrand — cf. `docs/DevPlan.md`, section entraînement de
  l'interface encodeur/décodeur). Suite au diagnostic de rang de Born
  (2026-10-01, `scripts/diagnose_born_rank.py`) montrant qu'un signal réel
  existe sous la cross-entropie standard mais plafonne tôt (top-1
  trompeur), trois pistes de perte évaluées : température `τ` (testée en
  premier, cf. run v15), marge contrastive, et alignement direct
  `L=1-|⟨w_target|z_out⟩|²/(‖w_target‖²‖z_out‖²)`. Cette dernière jugée la
  plus élégante physiquement par Bertrand et Gémini mais **risque
  d'effondrement de représentation identifié et reconnu par les deux**
  (aucun terme répulsif — le gradient peut tricher en poussant `z_out`
  vers une direction générique à fort recouvrement avec tout le
  vocabulaire plutôt que d'apprendre une discrimination contextuelle,
  mode d'échec documenté des méthodes auto-supervisées sans négatifs,
  type SimSiam/BYOL sans stop-gradient). Correction proposée par Gémini :
  terme de répulsion/frustration sur un échantillon de négatifs
  (`B_neg`, ~16-32 tokens tirés au hasard par exemple), coût
  `O(|B_neg|·d)` au lieu de `O(|V|·d)`. **Non engagé** — reporté après le
  test de `τ` (changement structurel plus risqué, à n'introduire qu'en
  dernier si `τ` et la marge contrastive s'avèrent insuffisants). Si
  repris : surveiller l'effondrement dimensionnel avec le même outil que
  le test de factorisation u⊗v (similarité de Fubini-Study entre
  `z_out` de différents exemples de validation — une hausse near 1 sur
  des mots sans rapport signale l'effondrement, pas l'apprentissage).
  **Mise à jour (2026-10-02)** : `τ` testée (v15/v16/v18, cf.
  `docs/DevPlan.md`) — meilleur point trouvé τ=2,5 (v15, N=4000), falaise
  thermique confirmée à τ≥20. Sommet exact dans `[1-5]` encore incertain
  (balayage resserré v18 bruyant, pas de pic net). **Marge contrastive
  jamais testée** — reste la prochaine étape avant d'envisager l'option 3.

- [ ] **Perte contrastive à marge (hinge)** — deuxième des trois options
  de reconception de la perte (cf. point ci-dessus), jamais testée.
  Garde un terme discriminatif (distracteurs échantillonnés) tout en
  tolérant la dispersion une fois la marge acquise (gradient nul) —
  risque d'effondrement bien moindre que l'option 3. Candidat naturel
  si un balayage `τ` plus propre (voir point suivant) ne suffit pas à
  dépasser le plafond ~33% de Top-50 observé jusqu'ici.

- [ ] **Protocole `τ` plus propre, moins bruyant** (2026-10-02) : le
  balayage resserré v18 (τ=1,5/2,0/3,0/3,5, N=1000) n'a pas reproduit
  un pic net autour de 2,5-3 — résultat probablement dominé par le bruit
  (N=1000 au lieu de 4000, validation à seulement 150 exemples, un seul
  seed). Avant de considérer `τ≈2,5` comme acquis, reprendre avec soit
  un jeu de validation plus grand, soit plusieurs seeds moyennés.

- [x] **Hypothèse Chladni — testée en trois temps, infirmée proprement
  (2026-10-01/02)**, cf. `docs/DevPlan.md` pour le détail complet.
  1. Sonde `loss_smooth` sur l'axe `D_MODEL` (proposition Gémini) :
     défaut méthodologique identifié avant test (ordre arbitraire des
     dimensions) puis confirmé par un bug — la quantité mesurée ne
     dépendait même pas du checkpoint entraîné.
  2. Sonde corrigée sur l'axe TOKEN (poids d'attention appris,
     `extract_cross_attn_weights`) : validée sur cas synthétiques,
     confirmée sensible au checkpoint — mais aucune corrélation avec la
     qualité (Top-50) ni d'explosion à τ=50.
  3. **Statistique d'espacement des valeurs propres de `W_total`**
     (statistique `r` d'Oganesyan-Huse) — seul test sans ambiguïté de
     choix d'axe, avec témoin aléatoire propre (somme de Kronecker de
     matrices GUE indépendantes, même tailles) : témoin `<r>=0,3866`
     (≈Poisson, confirme que la structure en somme de Kronecker seule ne
     produit aucune régularité par défaut) contre `<r>=0,4664` pour le
     `W_total` réel — **écart net, mais vers GUE (chaotique), pas vers
     Poisson (régulier/Chladni)**. Les poids Q/K/FFN appris introduisent
     une vraie corrélation spectrale, dans le sens opposé à l'hypothèse.
  **Verdict final : infirmée proprement, avec contrôle.** Décomposition
  architecture/apprentissage faite (2026-10-02, cf. `docs/DevPlan.md`) :
  squelette à poids aléatoires (aucun entraînement) → `<r>=0,4087` contre
  `0,3866` pour le témoin Kronecker pur (effet architectural seul,
  +0,022) et `0,4664` pour le squelette MLM entraîné (apprentissage
  +0,058 par-dessus, >2x l'effet architectural). **L'apprentissage
  contribue réellement à la répulsion spectrale, pas qu'un artefact de
  construction.** Mécanisme non tranché — labels "verre de spin"/
  "frustration géométrique" jugés excessifs (la statistique `r` ne
  signe qu'un chaos quantique générique, pas un mécanisme spécifique).

- [ ] **Mécanisme du décalage spectral appris (vers GUE) — non engagé**
  (2026-10-02, intuition de Bertrand, pas une hypothèse à traiter comme
  acquise) : deux pistes concurrentes, non distinguées par les tests
  faits jusqu'ici — (a) symptôme d'un apprentissage défectueux/
  surapprentissage, (b) signature d'une forte énergie dans les exemples
  appris (texte complexe/dense). Pour trancher : comparer `<r>` à
  différents stades d'entraînement (post-projection BERT pré-bootstrap,
  post-bootstrap pré-MLM, MLM complet) et/ou sur des corpus de
  complexité différente. Non prioritaire, à reprendre si utile pour le
  manuscrit ou pour la suite de l'interface encodeur/décodeur.

- [x] **Perte de résonance harmonique (v19) — effondrement de
  représentation confirmé, abandonnée en l'état** (2026-10-02/03,
  contribution Gémini `représentation_sémentique_résonnante`, traduite
  via la correction répulsive déjà validée pour l'option 3 —
  `resonance_harmonic_loss`, `scripts/train_cross_attention_interface.py`).
  Gain de rang de Born spectaculaire mesuré (3405 contre 19297 pour v15)
  mais **invalidé par le test de diversité inter-exemples** (similarité
  de Fubini-Study entre `z_out` de 150 exemples différents : médiane
  0,90 ; paires de même cible vs cibles différentes quasi indistinguables,
  0,87 vs 0,85) et confirmé par décomposition spectrale (**1 seule
  composante explique 86,3% de la variance**, 2 composantes 94,4%, sur
  128 dimensions). Le gain de rang était porté par une direction
  générique, pas un apprentissage contextuel réel — le terme de
  répulsion vocabulaire seul (`lambda_dispersion`/négatifs lexicaux)
  ne suffit pas à empêcher l'effondrement inter-exemples, prédit avant
  l'entraînement (mode d'échec type SimSiam/BYOL). Pistes de correction
  identifiées mais non engagées (discussion Bertrand) : terme contrastif
  inter-exemples (nécessite de restructurer la boucle en minibatch,
  changement d'ampleur) et/ou régularisateur de variance/décorrélation
  type VICReg (moins invasif, pas testé). **Détourné depuis vers un
  chantier plus fondamental** (cf. point ci-dessous) avant de reprendre
  cette piste.

- [x] **Embeddings — direction de phase indépendante (v20b/v21,
  2026-10-03), chantier complet** : en creusant pourquoi un scan d'angles
  de phase donnait un artefact (pic brutal à 0°/180°, cf. DevPlan), Claude
  a découvert que la partie imaginaire des embeddings ne représentait que
  ~6% de la norme réelle (héritage du portage BERT, `theta_max=π/10`
  bridé depuis le 2026-09-25 pour éviter de corrompre le canal réel).
  Audit passif (`scripts/audits/scan_theta_max_phase_schemes.py`) :
  schéma additif (`z_real=w_BERT` intact) permet de monter `theta_max`
  à 90° avec **zéro corruption** (contre effondrement numérique du
  schéma multiplicatif historique au même angle). Objection de Bertrand
  identifiée et corrigée : dans les deux schémas, `z_imag` restait
  **colinéaire** à `z_real` (une seule phase globale par mot, aucune
  structure interne multi-harmonique possible). Corrigé par
  `phase_scheme="independent"` : réutilise la même décomposition
  spectrale du graphe k-NN (déjà codée), mais garde les `d_model`
  vecteurs propres suivants comme direction par mot — quasi-orthogonale
  à `w_BERT` (`|cos|` moyen mesuré = 0,068). Squelette MLM ré-entraîné
  (`docs/results/trained_mlm_bichannel_v20b_independent_theta90_2026-10-03.pt`,
  `HERMITIAN_MLM_CHECKPOINT` mis à jour) : accuracy MLM quasi identique à
  l'original (19,88%/22,79% contre 19,95%/23,05% — aucune régression).
  Interface ré-entraînée dessus (v21, cross-entropie τ=2,5, config v15) :
  rang Born quasi identique (19056 vs 19297) mais Top-10/Top-50 en retrait
  (8,0%/25,3% contre 17,3%/33,3%) — la richesse de phase ne s'est pas
  encore traduite en gain d'accuracy. Scan d'angles refait : **artefact
  disparu**, distribution lisse et continue (pic à 0°/conjonction,
  creux à ±90°, remontée douce vers ±180°/opposition), **pas de pics
  discrets aux angles d'aspect** (60°/90°/120°) — ne confirme pas
  l'hypothèse d'angles privilégiés sous cette forme. Résidu hors-plan
  encore plus élevé qu'avant (93,0%/96,2%, contre 90,7%/91,9%) — le
  cadre à 2 vérités (plan) est probablement trop pauvre pour capturer
  la structure réelle, maintenant que l'espace a une vraie richesse à
  128 dimensions indépendantes. v12-v19 ne sont plus comparables à v21
  (squelette différent) — toute comparaison future doit recharger
  l'ancien `HERMITIAN_MLM_CHECKPOINT` ou ré-entraîner sur le nouveau.

  **⚠️ Invalidation (2026-10-03)** : test de diversité Fubini-Study +
  SVD refait sur v21 (demandé par Bertrand après coup) — **v21 est
  encore plus effondré que v19** (similarité médiane 0,9918 contre
  0,9038 ; même cible vs cibles différentes quasi indiscernables ;
  1 seule composante explique 98,81% de la variance de `z_out`, contre
  86,3% pour v19). L'effondrement dimensionnel n'est donc pas
  spécifique à la perte harmonique (v19) — il se produit aussi avec la
  cross-entropie standard (v21), et la richesse de phase n'a pas aidé.
  **Le scan d'angles fait sur v21 (ci-dessus) est donc probablement
  contaminé et ne doit plus être cité comme fiable** — sa distribution
  lisse reflète vraisemblablement la table d'embeddings vue à travers
  une direction quasi-fixe, pas une vraie variation contextuelle de
  `z_out`. Les tests 1/2 sur le couplage d'attention et la transmission
  (squelette gelé seul, jamais l'interface entraînée) ne sont pas
  affectés.

- [ ] **Effondrement de l'interface — problème général, pas spécifique
  à une perte** (2026-10-03, reclassé suite à l'invalidation ci-dessus) :
  confirmé maintenant sur DEUX configurations différentes (v19 perte
  harmonique, v21 cross-entropie + embeddings riches) — l'effondrement
  dimensionnel de `z_out` sur exemples différents semble être une
  propriété du petit module `HermitianCrossAttention`/de son régime
  d'entraînement actuel (un exemple à la fois, supervision par un seul
  token masqué), pas de la perte ou de la richesse des embeddings.
  Reprend la priorité des pistes de correction déjà identifiées pour
  v19 (terme contrastif inter-exemples — nécessite une boucle en
  minibatch — et/ou régularisateur de variance/décorrélation type
  VICReg) : désormais nécessaires quelle que soit la perte retenue,
  avant tout nouveau scan d'angles sur `z_out` d'une interface
  entraînée. Cadre à plus de 2 "vérités" (3-4 dimensions au lieu d'un
  plan) pour le scan d'angles, évoqué précédemment, n'a plus de sens
  tant que cette collapse n'est pas corrigée — mesurer un `z_out`
  quasi constant avec plus de dimensions ne changerait rien.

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

- [ ] **Recherche séparée, long terme — tokenisation réel=concept-racine /
  imaginaire=axe de polarité-nuance** (intuition de Bertrand, 2026-10-04,
  distincte de la piste "tore des phaseurs unitaires" ci-dessus : celle-ci
  proposait des phaseurs purs sans magnitude dédiée au sens ; celle-ci
  propose une décomposition sémantique explicite — partie réelle = le
  concept fondamental stable d'un mot, partie imaginaire = un axe continu
  de nuance/polarité/intermédiaires sémantiques autour de ce concept, ex.
  "juste"/"injuste"/"arbitraire" comme points de phase différents autour
  d'un même radical "justice"). Origine : discussion du 2026-10-04 sur le
  diagnostic de cohérence sémantique (`scripts/audits/diagnose_semantic_coherence.py`)
  — Gémini a illustré une objection valide (l'audit, mesuré sur le seul
  canal réel, est aveugle à tout ce que la phase pourrait coder) avec cet
  exemple ; Bertrand a reconnu que l'exemple reflétait sa propre intuition
  de conception plutôt qu'un mécanisme réellement implémenté.

  **Statut factuel, important à ne pas perdre** : ce schéma n'est PAS ce
  que fait l'architecture actuelle. `graph_laplacian_phase_word_init`
  (`phase_scheme="independent"`, v20b) dérive la direction de phase d'un
  mot de sa position dans le graphe k-NN de similarité cosinus **du canal
  réel lui-même** (proximité générale BERT) — pas d'un axe de polarité
  construit ou appris. Des antonymes comme "justice"/"injustice" sont deux
  tokens BERT distincts avec deux embeddings RÉELS déjà différents (pas un
  même radical réel partagé avec deux phases) — le mécanisme décrit par
  cette piste n'existe dans aucune partie du pipeline actuel.

  **Ce qui rendrait cette piste falsifiable avant tout codage** : vérifier
  d'abord, sur l'architecture EXISTANTE, si un pattern de polarité émerge
  malgré tout dans le déphasage `Δθ` entre paires antonymes/nuancées
  connues (ex. juste/injuste, chaud/froid, possible/impossible) — si oui,
  la piste a un point d'ancrage empirique réel à exploiter ; si non (plus
  probable, la phase actuelle n'a jamais été conçue pour ça), ce serait
  une refonte de tokenisation à construire de zéro (comment forcer la
  partie imaginaire à apprendre un axe de polarité plutôt qu'une direction
  arbitraire de voisinage), pas un ajustement de l'existant.

  **Non engagé.** Nécessite de trancher d'abord le spike d'interface en
  cours et la piste "tore des phaseurs" ci-dessus, qui touchent au même
  sous-système (`HermitianEmbeddings`) sans se substituer l'une à l'autre.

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

- [x] **Oracle à deux segments (fermeture bicausale amont/aval) — fil gelé,
  état documenté (2026-10-29)**, branche `dev/k-ana-faible-transfert-
  unitaire`, trois spikes successifs (commits `3f1382c`, `58fdc85`,
  `f4ff8da`). Question : un découpage de trajectoire en deux segments
  (rétrodiction amont + propagation aval depuis un pivot reconstruit)
  bat-il le saut direct sur `Sinai_billiard` chaotique ?
  **Validé et acquis** : la détection endogène temporelle des ruptures
  cinématiques par `argmax(η_n)` ; la topologie de champ spatiale
  (`A`, `R`, `J`, `S_plaine`) intégrée sur le faisceau, qui localise le
  col sans a priori externe (cf. travail antérieur col/J/width,
  `docs/DevPlan.md`).
  **Infirmé** : piloter la fermeture bicausale comme un solveur
  balistique séquentiel (découpage discret en tronçons amont/aval
  réinjectés point par point) — trois correctifs physiques appliqués
  et vérifiés corrects un par un (dégagement de frontière radial,
  distinction angle incident/réfléchi, fermeture bicausale déjà
  correcte), un critère de sélection de pivot par minimax causal
  (`P_k=η_k/max(τ_amont,τ_aval)` et sa variante gaussienne) testé et
  infirmé à son tour (1/4 et 2/4 d'accord avec le meilleur pivot
  empirique, pas mieux que le hasard) — cause de fond : `η_k` (surprise
  locale en marche avant) n'est pas un proxy de la stabilité de la
  trajectoire rétrograde qui en découle, dégénère en multiple quasi
  constant de lui-même sur un cas temporellement symétrique et perd
  tout pouvoir de discrimination. **Décision (Gémini/Bertrand,
  2026-10-29) : clôture du spike, pas de nouveau proxy empirique
  (« pure portée » notamment, explicitement écarté) — chantier gelé
  sous cet état documenté, pas repris sans nouvelle idée structurelle.**

<!-- Format : - [x] YYYY-MM-DD — description (commit: abc1234) -->
