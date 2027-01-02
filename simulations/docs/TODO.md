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

- [ ] **À reporter dans le manuscrit (depuis une session manuscrit ; journal §43)** :
  - §5, note sur Aston-Jones et Cohen 2005 : de mémoire, un tonus noradrénergique élevé y accompagne l'**exploration**,
    le mode phasique l'exploitation ; « urgence » ne mène donc pas directement à « rigidité ». Vérifier sur texte intégral.
  - §5, formule H_eff = H₀ − iλK_ana : appliqué comme un scalaire, le terme ne change pas les probabilités relatives
    (journal §20) ; le texte décrit l'effet, la formule ne l'exprime pas encore.

- [ ] **Se mesurer à la psyché : expérience humaine et perturbation d'état (noté le 2026-12-31, non démarré)**, scope
  `triade`. Cible : l'étendue des réponses humaines sous un même mécanisme, non une moyenne ni un oracle.
  - Participants apprenant un petit monde synthétique par un flux enregistré ; le système reçoit le même flux et les mêmes
    items. Comparaison personne par personne (un seul réglage pour tous les effets) puis répartition sur la population ;
    repère : à quel point les humains se prédisent entre eux. Items répétés, données de réglage séparées des données de
    jugement.
  - **Même personne, même mémoire, calme puis pression** (temps limité, seconde tâche) : le déplacement de tous les effets
    doit s'obtenir en ne modifiant qu'un paramètre, candidat K_ana.
  - **D'abord à la main** : dans quel sens chaque effet (E1 à E5) doit-il bouger quand ce paramètre monte ? Avant tout
    participant.
  - À prévoir : consentement, protocole fixé d'avance, effectif. Données publiées (conjonction, ordre, fréquences,
    inférence transitive) à vérifier sur texte intégral.

- [ ] **Recherche séparée, neuve — triade de résonateurs bicausaux
  (2026-10-31)**, branche `dev/triade-bicausale`, scope `triade`. Suite
  explicite du fil « oracle à deux segments » gelé (cf. Historique,
  `dev/k-ana-faible-transfert-unitaire`) : Bertrand a fourni une nouvelle
  spécification (`contributions/claude/Triade de résonateurs bicausaux
  spécification v2.1.md`) et un PoC déjà écrit
  (`contributions/claude/Triade.py`) — émergence d'un vocabulaire partagé
  entre deux agents résonants A/B via un milieu C non plastique
  (opérateur de Helmholtz creux, cycle 69 = transaction bicausale,
  gradient adjoint, cf. spec section 4). Spike de faisabilité fait et
  validé (`spike_triade_bicausale.py`, commit `f871828`) : les 3
  vérifications obligatoires de la spec (réciprocité, gradient adjoint
  vs différences finies, pics de résonance sur le spectre de Dirichlet
  de C) passent toutes. **Décision explicite de Bertrand (2026-10-31)**,
  pour ce tour : reprendre la méthode/discipline du projet seulement —
  PAS encore de réutilisation du moteur physique `Sinai_billiard` réel
  pour la condition T2, ni de la mémoire holographique spatio-temporelle
  `M` pour porter le vocabulaire émergent ; les deux restent à trancher
  plus tard, explicitement différées, pas écartées.
  **Balayage exploratoire complet fait (2026-10-31)** — `--preset
  medium`, T0/T1/T2/E1/E2/E3/E4, **une seule géométrie (seed 0), une
  seule graine de bruit (seed 1)** — PAS le plan de répétition de la
  spec (10 géométries × 3 graines, section 7), résultat archivé
  (`docs/results/triade_bicausale_medium_exploratory_2026-10-31.json`/
  `.png`). **Observation brute, honnête, à ne pas sur-interpréter** :

  | condition | n_open | désignation | agree_AB | R_moyen |
  |---|---|---|---|---|
  | T0 (témoin, η=0) | 1,10 | 0,85 | 0,45 | 0,851 |
  | T1 (témoin, W mélangés) | 1,05 | 0,725 | 0,575 | 0,779 |
  | T2 (R2, disque Sinaï figé) | 1,35 | 0,825 | 0,675 | 0,827 |
  | **E1 (R1, hebbienne v1)** | **1,35** | **1,00** | **0,85** | **0,972** |
  | E2 (R2, adjointe) | 1,10 | 0,775 | 0,65 | 0,767 |
  | E3 (R2-log, diversité) | 1,00 | 0,70 | 0,575 | 0,779 |
  | E4 (R3, contrastive) | 1,05 | 0,70 | 0,60 | 0,785 |

  **E1 (règle hebbienne locale, pas bicausale) dépasse nettement les
  deux témoins sur toutes les mesures** sur ce run unique. **E2/E3/E4
  (les trois règles adjointes/bicausales) ne dépassent PAS T0** sur la
  désignation ni sur `R_moyen` — à l'opposé de la lecture anticipée par
  la spec (section 8, « E2 > E1 renforcerait l'interprétation
  bicausale »). **Aucune conclusion tirée à ce stade** : `n_runs=1`,
  aucun intervalle de confiance, variance cycle-à-cycle visible dans le
  journal brut (ex. désignation E1 retombe à 0,57 à t=50 avant de
  remonter à 1,00 à t=60) — cohérent avec du bruit d'échantillonnage
  (`n_test=8` présentations par scène par évaluation), pas
  nécessairement un effet réel. **Reste à faire avant toute lecture
  sérieuse** : le plan de répétition pré-enregistré de la spec (10
  géométries × 3 graines), condition sine qua non avant de comparer les
  conditions entre elles (section 7) ; mesures de vocabulaire fines
  (spectre de Gram M2, critères d'intégration au dictionnaire section 6)
  pas encore extraites du JSON archivé ; balayage de `ε` (section 7).

  **⚠️ Piège méthodologique trouvé (2026-10-31)** : le JSON archivé
  ci-dessus ne contient PAS le W réel — `main()` exclut explicitement
  `final_W_abs`/`final_field` avant d'écrire le JSON (seule une figure
  PNG existe, et seulement pour une condition). Toute analyse future du
  champ W doit ré-entraîner (déterministe, mêmes graines) via
  `train_condition` (`spike_triade_residual_g_tensor_direction.py`), pas
  relire le JSON.

  **Résidu de g(x,y)⊗(1,e^{iKθ}) contre W appris (E4) — infirmé
  (2026-10-31)**, `spike_triade_residual_g_tensor_direction.py`, commit
  `c5d182b` : résidu relatif minimal 0,80-0,85 sur les deux agents, gain
  du terme angulaire (K≥1 vs K=0) négligeable voire négatif. Diagnostic :
  σ optimal bute sur la borne de recherche (quasi-plat sur toute la
  zone) — W à 60 cycles n'a peut-être simplement pas encore la structure
  spatiale nécessaire pour qu'un test de forme ait un sens ; à refaire à
  T=200 cycles avant de généraliser.

  **Spectre de puissance 2D de W, condition de Bragg |q|≈2k₀ — PARTIEL
  (2026-10-31)**, `spike_triade_bragg_spectrum.py`, commit `aa58861` :
  E3 (R2-log) et E4 (R3) montrent un enrichissement net (≈2,6-3,05×) de
  l'énergie spectrale sur l'anneau |q-2k₀|<0,15k₀, sur les deux agents,
  bien au-dessus du témoin T1 (≈0,6×) — T0 est un témoin dégénéré pour ce
  test (W≡0 par construction sous `rule="none"`). E1 et E2 restent proches
  ou sous le niveau du témoin. **Tension non résolue, à garder en tête** :
  E3/E4 sont précisément les deux conditions avec la PIRE qualité de
  vocabulaire dans le balayage ci-dessus (désignation 0,70, sous T0=0,85)
  alors qu'E1 (meilleure désignation, 1,00) ne montre aucune structure à
  2k₀ — si W était un « hologramme de la transaction » portant le
  vocabulaire, on attendrait l'inverse. Hypothèse ni confirmée ni
  infirmée globalement, piste à comprendre avant de changer de base de
  test (réseau/grating plutôt que rosace) — pas de conclusion sur un
  seul run.

  **Correction de Bertrand testée** (attribution corrigée par Bertrand
  lui-même, 2026-10-31 : bandes spectrales, miroir de Bragg et
  dictionnaire périmé venaient de sa propre réponse, pas de Gémini — à
  ne pas mélanger dans le journal à trois acteurs) **— spectre radial
  par bandes, réflexion Z_A, dictionnaire frais — PARTIEL (2026-10-31)**,
  `spike_triade_radial_spectrum_reflection.py`, commit `3bf3152`. Trois
  points vérifiés avant implémentation (pas acceptés sur parole) :
  **(a) confirmé nettement** — E1 a bien une structure spectrale forte,
  à q≈k0 (0,465, >2× tout le reste), quasi nulle à 2k0 — la conclusion
  « E1 n'a pas de structure » du spike précédent était prématurée
  (mauvaise bande mesurée, pas absence de structure). **(b) et (c) NON
  confirmés, en contradiction de direction avec l'hypothèse du miroir de
  Bragg** : corr(frac_2k0, réflexion_A)=-0,089 (attendu positif) ;
  corr(réflexion_A, désignation)=+0,405 (attendu négatif) — E1, la
  MEILLEURE condition sur la désignation, a aussi la réflexion la PLUS
  ÉLEVÉE de toutes. Le récit « réseau à 2k0 → miroir de Bragg → mauvaise
  désignation » n'est pas soutenu sur ce run — la tension E3/E4 (haute
  fraction 2k0, mauvaise désignation) reste INEXPLIQUÉE. **(d)
  inconclusif, biais de méthode trouvé via le témoin T0** : rafraîchir
  le dictionnaire à chaque cycle améliore E4 (+0,100) mais dégrade aussi
  T0 (-0,075) — T0 est mécaniquement insensible à ce correctif
  (`rule="none"` ignore `book`), donc ce changement n'est qu'un artefact
  de reséquençage du flux `rng` partagé entre modes d'entraînement/
  évaluation, pas un effet du correctif. À refaire avec un flux rng
  séparé (ou plusieurs graines) avant de conclure sur le dictionnaire
  périmé.

  **Correctif CRN appliqué, dictionnaire périmé INFIRMÉ proprement, sens
  opposé (2026-10-31)**, `spike_triade_crn_lowpass_resonance.py`, commit
  `b588588`. Flux `rng_train`/`rng_eval` séparés (évaluation reconstruite
  à partir d'une graine pure fonction de `(noise_seed,1,t)`, indépendante
  de l'historique) : test de cohérence vert (deux évaluations, même
  graine, même W → métriques identiques à 6 décimales). Avec le confond
  éliminé, T0 devient EXACTEMENT invariant au mode dictionnaire
  (Δ=+0,000, contre -0,075 avant correctif — confirme que c'était bien
  un artefact) — **et E4 (R3) se DÉGRADE légèrement avec le dictionnaire
  rafraîchi (0,725→0,675, Δ=-0,050), l'inverse de l'hypothèse**. Le bug
  de dictionnaire périmé N'EST PAS la cause de la sous-performance de
  R3 — piste proposée deux fois (par Bertrand, relayée une fois comme
  venant de Gémini), maintenant close par un test propre. Métrique
  passe-bas corrigée en même temps (remplace la bande q≈0 vide par
  construction du spike précédent — bug identifié : largeur de bande
  exactement égale au pas de grille radial minimal, donc aucun bin non
  nul possible) : fonctionne, non triviale (T1 mélangé à 0,02, T2/E1-E4
  entre 0,11-0,19), mais sans corrélation exploitable avec la
  désignation sur ce run. Hypothèse de résonance d'E1 (transmission +
  stockage simultanés) testée avec une métrique jugée a posteriori mal
  choisie (puissance agrégée sur canaux bruts plutôt que canal SVD
  dominant) — résultat brut va dans le sens opposé (E1 au plus bas sur
  les deux), mais NON CONCLUANT, la métrique ne répond pas à la question
  posée — à refaire sur σ1²(T_BA) et le vecteur singulier dominant si
  jugé utile. Le correctif CRN lui-même est à adopter pour tout futur
  balayage sur ce fil (comparaisons appariées, variance réduite).

  **⚠️ Résultat le plus important du fil à ce jour — l'avantage d'E1 est
  un effet d'amortissement en masse, PAS un vocabulaire (2026-10-31)**,
  `scripts/check_anechoic.py` (script d'une autre instance Claude,
  identifié par Bertrand, résultat vérifié et documenté ici), commit
  `8c2bc1d`. E1 garde l'essentiel de son avantage même sous un bruit de
  réception ABSOLU (pas seulement relatif) : désignation(rel)=0,975,
  désignation(abs)=0,950, contre T0=0,700/0,700 — donc PAS un artefact du
  modèle de bruit relatif. **Mais** un absorbeur UNIFORME, SANS AUCUNE
  structure spatiale apprise (`Re(W)=0`, `Im(W)` constant calé sur la
  SEULE moyenne d'Im(W) d'E1, nouvelle condition témoin T3) ÉGALE OU
  DÉPASSE la désignation d'E1 sur les deux métriques (0,975/0,975 contre
  0,975/0,950). **Toute structure spatiale apprise par E1 — y compris sa
  signature réelle à q≈k0 déjà confirmée
  (`spike_triade_radial_spectrum_reflection.py`) — n'est donc PAS
  l'ingrédient actif de son avantage en désignation.** Un pur effet
  d'amortissement en masse (« chambre anéchoïque », supprime le
  brouillage inter-scènes par réverbération/réflexions parasites dans la
  cavité) suffit à le reproduire, sans aucun apprentissage. **Le récit
  « E1 apprend un bon vocabulaire » doit être abandonné ou fortement
  relativisé** comme explication de son avantage en désignation.
  Réserve méthodologique relevée, non corrigée (n'invalide pas la
  conclusion) : `P=Q=8` dans ce preset rend le test de taille utilisé
  pour distinguer bruit d'émission/réception dans le script ambigu (il
  applique probablement le bruit absolu aux deux, pas seulement à la
  réception) — effet jugé mineur mais pas vérifié isolément. **Reste
  ouvert** : la structure à q≈k0 d'E1 a-t-elle un rôle au-delà de
  l'amortissement en masse sur une autre métrique (séparation
  inter-scènes, cohérence R_m) ? T3 (absorbeur uniforme) à envisager
  comme nouvelle condition témoin officielle du plan d'expérience
  (section 7 de la spec) avant toute future comparaison E1 vs témoins.

  **✅ v2.2 — premier résultat positif propre du fil : E4/R3 bat T3
  (2026-10-31)**, `scripts/triade_bicausale_v22.py`, commit `22a2436`.
  T3 devient officiellement la condition témoin de référence (plus T0),
  avec « rideaux » fixes (`eps_ag_rel=3,4`, amortissement identique
  donné gratuitement à TOUTES les conditions sauf T0), `W` appris
  restreint au RÉEL (plus de raccourci d'absorption apprise), bruit de
  réception ABSOLU calibré sur T3 (calibrage : `sigma_y=1,5`, seule
  valeur de la grille {0,5;0,75;1;1,5;2} dans [0,6;0,7], T3=0,600),
  correctif CRN déjà validé repris nativement dans `run_condition`.
  Comparaison appariée par géométrie (5 géométries, légitime grâce au
  CRN), calculée après le run (pas dans le script, fait à la main) :

  | condition | désignation | Δ vs T3 | erreur-type | z (apparié) |
  |---|---|---|---|---|
  | T3 | 0,605 | — | — | — |
  | T1 | 0,600 | -0,005 | 0,040 | -0,13 |
  | E1 | 0,620 | +0,015 | 0,038 | +0,40 |
  | E2 | 0,560 | -0,045 | 0,045 | -1,00 |
  | E3 | 0,590 | -0,015 | 0,053 | -0,28 |
  | **E4** | **0,705** | **+0,100** | **0,022** | **+4,47** |

  T1≈T3 (garde-fou de cohérence vert). **L'avantage d'E1 a disparu**
  (z=0,40) — confirme directement le diagnostic anéchoïque de
  `check_anechoic.py` (v2.1) : une fois l'amortissement de masse donné
  gratuitement à tous et le raccourci d'absorption apprise retiré, il
  ne reste rien de son avantage. **E4 (R3, contrastive) montre un
  avantage net et cohérent sur 5/5 géométries** (z≈4,47, sous le seuil
  5σ habituel du projet mais jamais en dessous de T3) — cohérent avec
  la remarque de la spec elle-même sur R2 (« maximise la transmission,
  ne garantit pas la distinction des mots ») : E2/E3 ne montrent aucun
  avantage. **Premier résultat positif propre de tout le fil triade**
  pour l'hypothèse bicausale — mais pas confirmatoire (5
  géométries/1 graine, pas le plan 10×3 de la spec section 7, z<5σ).
  **Reste à faire avant citation** : étendre à 10×3 ; vérifier la
  persistance à T=200 cycles complets (ce run reste à 60 cycles,
  preset medium) ; affiner la grille de calibrage (sigma_y=1,5 tombe
  juste à la borne basse de [0,6;0,7], pas centré).

  **✅ Contrôle le plus important du fil — étiquettes mélangées (E5),
  confirme : E4 apprend un vrai vocabulaire (2026-10-31)**, condition
  `R3shuf` ajoutée (dérangement des scènes redessiné à chaque cycle,
  jamais la vraie scène ni la même erreur deux fois), commit `35b94b0`.
  Demande de Bertrand, priorité 1 de ses « prochaines étapes » après le
  résultat v2.2 : si l'avantage d'E4 disparaît avec des cibles fausses,
  c'est bien l'association scène↔mot qui est apprise ; s'il reste,
  R3 améliore autre chose. Même preset/sigma_y/géométries que le
  résultat v2.2 (medium, sigma_y=1,5, 5 géométries) :

  | condition | désignation | Δ vs T3 | z (apparié) |
  |---|---|---|---|
  | T3 | 0,605 | — | — |
  | E4 | 0,705 | +0,100 | +4,47 |
  | E5 | 0,550 | -0,055 | -1,72 |

  E4 - E5 (apparié, CRN) : +0,155, z=+7,21. **L'avantage d'E4 disparaît
  avec de fausses étiquettes, et devient même légèrement négatif**
  (4/5 géométries E5≤T3) — contrôle net et sans ambiguïté. **R3 apprend
  bien une association objet↔mot spécifique**, pas un effet générique
  de séparation/discrimination qui aurait survécu à un mauvais
  étiquetage. Reste à faire (priorités 2 et 3 de Bertrand, PAS
  lancées — coût de calcul à discuter avant, saut d'échelle important) :
  plan complet 10 géométries × 3 graines ; persistance à T=200 cycles.

  **✅✅ CONFIRMATOIRE (z≥5σ) — plan 10×3 + persistance à 200 cycles
  (2026-11-01)**, commit `180656a`. Plan allégé à T3/E4/E5 (proposition
  de Bertrand pour réduire le coût) : 3 graines de bruit (`--noise-seed
  1/2/3`) × 10 géométries chacune, 30 combinaisons (géométrie, graine)
  comparées par paire (CRN) :

  | comparaison | Δ moyen | erreur-type | z | cohérence |
  |---|---|---|---|---|
  | E4 − T3 | +0,1050 | 0,0095 | **11,09** | 29/30 positif |
  | E5 − T3 | -0,0075 | 0,0142 | -0,53 | 13/30 (nul) |
  | E4 − E5 | +0,1125 | 0,0119 | **9,44** | 29/30 positif |

  Cohérent par graine (E4−T3 : +0,110/+0,112/+0,092 sur les graines
  1/2/3). **z=11,09 et z=9,44 dépassent le seuil 5σ du projet — première
  fois dans tout le fil triade.**

  **200 cycles complets (3 géométries, T3/E4/E5)** : piège méthodologique
  trouvé et corrigé — le point final brut (une seule évaluation, t=200)
  donnait un écart E4-E5 quasi nul et incohérent en signe, artefact du
  bruit d'évaluation à un seul point (écart-type binomial≈0,08, anticipé
  par Bertrand). Corrigé en moyennant sur les 20% derniers cycles
  (critère de stabilité déjà prescrit par la spec, section 8) :
  E4−T3=+0,067 (3/3 positif), E5−T3=+0,008 (1/3), E4−E5=+0,058 (3/3).
  **L'avantage d'E4 persiste à T=200 cycles, sans effacement.**

  **Décision** : le résultat central (R3/E4 apprend un vrai vocabulaire
  objet↔mot) est maintenant CONFIRMATOIRE au sens des règles Producteur
  du projet. Reste avant toute citation dans `Simulations_API.md` : une
  entrée `docs/test_plan.md` dédiée (n'existe pas encore pour `triade`)
  et validation de la formulation exacte avec Bertrand — non fait ici.

  **E4z (mémoire complexe à absorption moyenne fixée) — v2.3, premier
  test R contre C de la mémoire : NÉGATIF propre (2026-11-01)**, commit
  `180656a`, `scripts/triade_bicausale_v23.py`. 5 géométries, même
  preset/sigma_y. E4z bat T3 (+0,085, z=2,26) mais **E4z − E4 (apparié) =
  -0,015, z=-0,65 : aucune différence significative**. Donner à l'agent
  un budget d'absorption réallouable (mais net nul par construction) ne
  change rien de mesurable par rapport à une mémoire purement réfractive
  — pas encore d'avantage pour la mémoire complexe à ce stade, premier
  jalon vers la question C contre H (section 10 de la spec) reporté.

  **Hypothèse notée après E4z (2026-11-01)** : l'absence d'avantage de C
  tient au caractère statique des scènes testées — R suffit déjà sur un
  objet immobile. Prédiction : C n'apporte un avantage que lorsque la
  cible à mémoriser varie dans le temps (objet dynamique). Condition de
  réouverture : il faut une condition où l'objet-cible change pour
  départager R et C sur ce point. **Reprise et formalisée indépendamment
  par la spécification v3** (`Triade de résonateurs bicausaux
  spécification v3.md`, section 13, « mouvement élémentaire »,
  ambiguïté de Doppler) — correspondance directe, non devinée à partir
  de l'hypothèse mais convergente.

  **Vérification de principe du mouvement élémentaire (`check_motion.py`,
  script d'une autre instance Claude), confirmée à 10 géométries
  (2026-11-01)**, `scripts/check_motion_multigeo.py`, résultat archivé
  `docs/results/check_motion_multigeo_10geo_2026-11-01.json`. Le symlink
  `scripts/triade.py` (pointait vers v2.1, sans `eps_ag_rel`) a dû être
  repointé vers `triade_bicausale_v23.py` pour que `check_motion.py`
  tourne. **Piège méthodologique détecté et corrigé avant le run final**
  (pas après coup sur un résultat déjà vu) : une première version de la
  feature « C » invariante à la phase globale (`p_q=Δy₂·conj(Δy₁)` seul,
  2 nombres) était strictement plus pauvre que celle de R (3 intensités)
  — violait directement l'exigence de la spec (« C ne peut jamais faire
  moins bien que R par construction ») et a produit un faux résultat nul
  sur les 6 premières géométries avant d'être repéré. Corrigé en
  construisant C comme sur-ensemble strict de R (intensités + `p_q`).
  Résultat final, critères pré-enregistrés (section 13/9.2 de la spec) :
  - Q=1, radial, jitter=0 : C−R = +0,082, t(9)=5,03, p=7×10⁻⁴, **10/10
    géométries positives** (test des signes p≈1×10⁻³). **CONFIRMÉ.**
  - Tendance avec Q : pic à Q=2 (+0,132) puis décroissance (Q=4:+0,118,
    Q=8:+0,100) — forme non monotone depuis Q=1 mais identique à celle
    déjà vue dans l'exploratoire à 1 géométrie, pas un artefact du
    passage à 10 géométries.
  - Gigue de phase : le gap ne s'efface pas vers 0, il s'**inverse
    significativement** à jitter=π (−0,028, t=−3,14, p=0,012) — plus
    fort que la prédiction (disparition), lu comme un effet de
    généralisation d'un classifieur fini sur des features devenues pur
    bruit, pas une violation de la garantie d'information.
  - Contrôle transverse (4 directions) : R et C_inv tous deux au-dessus
    du hasard pour tout Q.
  **Décision** : étape 1 du plan v3 (« niveau information ») remplie.
  Étape 2 (niveau agents, T3m/E4m/E4zm/E5m) reste à faire.

  **Correction de rigueur signalée par une autre instance de Claude
  (2026-11-01)** : la correction de la featurisation ci-dessus a été
  décidée après avoir vu des résultats nuls sur 6 des 10 géométries —
  pas un pré-enregistrement propre, même si le correctif était justifié
  mathématiquement. **Réplication pré-enregistrée avant tout run**
  (`scripts/check_motion_replication.py`), 10 géométries neuves jamais
  vues (seeds 10-19), avec un témoin ajouté : `R_noise` (R + 2 colonnes
  de bruit gaussien de même échelle que `p_q`, sans information) pour
  trancher si l'avantage venait du contenu de phase ou simplement d'avoir
  plus de dimensions. Résultat archivé
  (`docs/results/check_motion_replication_seeds10-19_2026-11-01.json`,
  figure `.png`) : **réplique et se renforce**. C_inv−R=+0,105
  (t(9)=11,0, p=1,6×10⁻⁶, 10/10) ; R_noise≈R (p=0,55, pas de différence) ;
  C_inv−R_noise=+0,100 (t(9)=10,0, p=3,5×10⁻⁶, 10/10). Le témoin exclut
  proprement l'explication « juste plus de dimensions » — c'est bien le
  contenu de phase. Critère 1 du plan confirmé sur 20 géométries
  indépendantes au total (seeds 0-9 et 10-19).

  **Spécifications v4 et v4.1 reçues et lues (2026-11-01)**, non encore
  implémentées. v4 (section 14) ajoute noms/verbes/phrases et la couleur
  comme trace de l'ordre (test de H par composition d'opérateurs, cas
  non commutatif, signature des 4π). **v4.1 consolide v2 à v4** et
  introduit trois mécanismes explicitement séparés (sédimentation W,
  pression analytique `γ_champ`/`β_déc`, mémoire de travail) reliés au
  K_ana du manuscrit, une nouvelle phase P2 dédiée (balayage de
  `γ_champ`, décision probabiliste `β_déc` sur scènes ambiguës, jeu de
  nommage E6), un score de confiance (log-vraisemblance + Brier) comme
  mesure principale plutôt que la seule exactitude, et un resserrement
  statistique (test de Student + test des signes sur différences
  appariées, correction multi-comparaisons — remplace le « z » gaussien
  calculé à la main jusqu'ici). Plan en 6 phases (P1 noms, franchie ;
  P2 K_ana ; P3 verbes ; P4 phrases ; P5 couleur/H ; P6 ponts triade
  humain-IA et protocole cognitif de Peres).

  **Manquement protocolaire signalé (2026-11-01)** : le protocole prescrit
  des figures (spec section 9, 6 panneaux) ; seuls les deux runs
  exploratoires du 31/10 en ont produit. Tous les résultats confirmatoires
  depuis (E5, plan 10×3+200 cycles, E4z) n'ont jamais eu de figure
  archivée — appelaient `run_condition`/`train_condition` directement,
  en contournant `main()`/`make_figure`. Corrigé pour le run du mouvement
  élémentaire ci-dessus (`check_motion_multigeo_10geo_2026-11-01.png`).
  **Reste à faire** : figures a posteriori pour E5, 10×3+200 cycles et
  E4z à partir des JSON déjà archivés dans `docs/results/`.

- [x] **Diagonale de W / fréquences propres — test B4-eff (2026-11-04 à 06) — ARC CLOS le 2026-11-11, voir `docs/Passage_B4_vers_Oracle9.md`**, branche
  `dev/triade-bicausale`, scope `triade`. Consigne : `contributions/claude/consignes_diagonale_frequences_propres.md`
  (§9 à §15). Harnais `scripts/exp_B4_efficacite.py`, résultats `docs/results/B4_*.json`. Question : un
  tempérament initial (diagonale imaginaire de a, V2) accélère-t-il l'apprentissage d'un rythme (4 vitesses,
  classifieur linéaire commun) ? **Résultats (Strate 1, simulation, pas de citation API)** :
  V2 ≈ V3 > V0L > V0 ≈ V1b ; V2 bat V0 sur 9-10 graines/10 à tous les taux et r ; la diagonale libre (V1)
  est un point selle (gradient nul en d=0 → identique à V0), V1b (bruit 0,01) n'apprend pas les fréquences ;
  contrôle « intervalles mélangés » : tous échouent (taux résiduel 0,65-0,72 attribué au comptage des
  impulsions, §15.4). **Confirmation préenregistrée V2 contre V0L** (r=2, ×1, graines 1000-1029) : V2 gagne
  27/30 (p≈4×10⁻⁶, critère ≥22), donc le tempérament par motif apporte un gain au-delà de l'échelle de départ.
  **Limites** : confirmation à une seule condition ; V2 contre V2u non tranché (contrôle approché, le
  recouvrement étale les fréquences) → la dispersion n'est pas établie ; ×0,5/×2 refaits après avoir vu des
  résultats (avenant v10, taux de la mémoire seul). **Reste ouvert** : perturbations de forme non simulées ;
  tâche indépendante §8 (paires confondues à r=1) ; test A (non-régression ABCD) ; polyrythmie §12.3 (condition
  de lancement maintenant remplie) ; archivage du garde-fou `scripts/garde_fou_B4_oracle.py` (dépend de
  modules d'une autre branche, décision à Bertrand) et des `scripts/ctrl_flux_loss_diag*.py`.
  **Contrôles de l'avenant v11 (2026-11-07)** (graines neuves 2000-2029, r=2, ×1, V0L en témoin,
  `docs/results/B4_controles_v11_r2_lr1.json`) : passage stable à 0,85, critère ≥22/30. **V2 bat V0La
  23/30 (p≈0,003)** : l'alignement avec la lecture n'explique pas le gain. **V2 contre V2-2 : 15/15** (non
  atteint) : deux fréquences bien placées valent quatre ; le nombre de fréquences n'est pas séparé du
  gain. **Témoin V2 contre V0L : 21/30** (p≈0,012) contre 27/30 en confirmation : gain réel mais plus
  faible. V2-2 est un contrôle approché (Gram) ; attribution des paires tirée au hasard. Reste à
  séparer « tempérament par motif » de « fréquences dans la bande ».
  **Contrôle v17 (2026-11-07, avenant v12)** (graines 3000-3029, r=2, ×1, `docs/results/B4_controle_v17_r2_lr1.json`) :
  V2-2 contre V0Ls (mêmes fréquences nominales, nombre et placement ; rotation sur soi contre échange entre
  paires). **V2-2 gagne 23/30** sur le passage stable (p≈0,001, seuil 22 atteint) ; auc60 26/30. À fréquences
  nominales égales, la diagonale imaginaire est un meilleur résonateur de rythme que l'échange. Réserves :
  le Gram étale V2-2 et pas V0Ls (fréquences effectives différentes) ; l'écart de normes entre V0Ls et
  V2-2 n'est pas isolé (~4× en norme finale, 10-50× en norme initiale) ; une seule condition. Polyrythmie §12.3 débloquée.
  **Réplication v18 (2026-11-07, avenant §18)** (graines 4000-4029, r=1, ×1, `docs/results/B4_controle_v18_r1_lr1.json`) :
  **V2-2 contre V0Ls : 19/30** sur le passage stable, seuil 22 non atteint → issue « même sens, plus faible à fort
  recouvrement » (§18). L'analyse de l'écart selon le rapport des normes initiales n'est pas faisable : le rapport
  est de 10 à 50× sur toutes les graines, sans plage où les normes se rapprochent. La propriété de la rotation sur soi
  est donc établie à r=2 seulement ; à r=1, indication dans le même sens.
  **Boucle lente du 9 (§19-§21, 2026-11-07)** : script `scripts/exp_B4_boucle_lente.py` (commit `0a7cf2e`, autotest
  vert). Garde-fou §19.7 (R = |moyenne e^{iθ}|) : 3 propriétés échouent (décalages de phase fixes),
  cohérence redéfinie en PLV (§20). Garde-fou v2 : propriétés 2 et 3 OK ; **propriété 1 échoue strictement** (C1
  maximal à s=0,25 mémoire aléatoire, s=0,5 mémoire apprise, 5/5 graines, 100 stimuli ; non dû au bruit ;
  `docs/results/diag_B4_boucle_lente_prop1_2026-11-07.json`). Amendement déclaré après coup (§21) : C1 décroît
  d'au moins 50 % entre son maximum et s ≥ 1. **À vérifier** : mémoire apprise, perte de 49,6 % à s=1 (50 % à
  peine manqués) et 67 % à s=2 ; mémoire aléatoire, 62 % à s=1 ; la formulation « s ≥ 1 » est ambiguë. Écart (viii) à
  valider (durée de stimulation fixe à 8 unités, non 8 T₀). Reste : lancer 1 vie par condition (durées), puis 15 vies × 5
  conditions (~12 h).
  **Série du 7-8/11 (consignes §22-§23, 15 vies 5000-5014 × 5 conditions, `docs/results/B4_boucle_lente_serie_5000-5014_2026-11-07.json`, commit `78e0962`).** Balayage de C1 sur graines neuves 201-205 : mémoire aléatoire, argmax s=0,25 (5/5), baisse de 61,6 % à s=1 ; mémoire apprise, argmax s=0,5, 48,4 % à s=1 (descriptif). Écart (viii) accepté (§23). Score = époques jusqu'au passage stable (moyenne sur 15 vies) : T0 88,3 (5 censures, minorant) ; TΩ 12,6 ; C1 10,3 ; C2 11,7 ; C3 13,1. **Critère préenregistré 13/15 non atteint** : C2 bat TΩ 8/15, C3 10/15 (p≈0,15), C1 9/15. Mesures secondaires (peu de données ; hors plage T0) : C2 10/15 et 7/15, C3 9/15 et 7/15, aucune ≥ 13. Déplacement médian de ω : C1 0,82, C2 0,67, C3 0,39 (≥ 0,2) : le 9 n'est pas « trop lent », l'égalité avec TΩ est conclusive. Contrôle d'unisson : dispersion finale C1 < C3 sur 15/15, C1 < C2 sur 10/15 (seuil 12 non atteint) : la distinction harmonie/uniformité n'est pas mise à l'épreuve vis-à-vis de C2. Lecture §19.8 : « tous ≈ TΩ » ; dans ce montage (r=2, 4 vitesses, 5 pas par tâche), la boucle lente n'apporte pas de transfert mesurable au-delà de tempéraments fixes bien tirés. Plancher de saturation probable (TΩ à 9-13 époques, minimum 3). Strate 1 (simulation), non citable. **Voies de sortie** : tâche où TΩ ne sature pas (polyrythmie §12.3) ; série distincte avec plus de pas pour le 9 (non requise par §23.3). Analyse de la norme (§22.2) : descriptive seulement.
  **Clôture de l'arc (2026-11-11).** Écoute tronquée à impulsions (§24) : essai sur 2 graines, plafond dès τ = 0,5 (exactitude 1,00 pour V2 et V0L), série non lancée ; refonte en porteuse continue dans le bruit (§27, §29-§31). Calibrage de σ (graines 6900-6902, `docs/results/porteuse_calibrage_sigma_graines6900-6902_2026-11-10.json`) : aucune valeur conforme (cible 0,85-0,95 de moyenne à τ = 8) ; première extension vers le haut = erreur de lecture du sens (consigné) ; stimulus en quadrature 2πk/4 biaisé en faveur de l'échange (V0L devant V2 de 0,05-0,11) ; avec phases indépendantes, V2 devant V0L (+0,15 à +0,26 à τ = 8, 3 graines, descriptif), σ = 0,3 donne 0,655 : plage utile plus bas. Série du §27 non lancée, calibrage de J du §25 non fait. **Arc clos par décision de Bertrand** ; bilan, leçons et code repris dans `docs/Passage_B4_vers_Oracle9.md` ; suite sur la branche `dev/oracle-9` (base `contributions/claude/L'oracle 9 — nouvelle base expérimentale.md`).

- [x] **Revue corrective des protocoles (2026-12-29)**, `docs/Revue_protocoles_2026-12-29.md` : elle prime sur les
  lectures ci-dessous (C4 et veto de la v2 vides ; H1 et H2 du graphe sont des contrôles ; voie A en exploration).

- [ ] **Kairos et E5 (2026-12-29)**, `docs/Journal_conception.md` §10.9 à §10.15. *Exigences et seuils en vigueur :
  `docs/Cahier_admissibilite.md` (version 2, 2026-12-31) ; les renvois « §10.x » désignent le journal.*
  - §10.9-§10.10 : mécanisme A, géométrie de E1 ; interférence presque identique sur cibles et témoins à (8, 4).
  - §10.11-§10.12 : Kairos en réel (un générateur, pulsation par la surprise) : ne sépare pas cibles et témoins.
  - §10.13-§10.14 : un générateur par valeur ; critère E5 (chaîne, cycle) **non figé** ; enchaînement = contrôle.
  - §10.15 : essai exploratoire, transitions apprises si λ_c assez grand (`scripts/explo_kairos_E5_etape0.py`).
  - §10.16-§10.17 : pont vers E1-E3, **questions simples non calibrées** (0,186 ; marginale 0,199) ; E1-E3 non
    interprétés ; cause partielle (questions tirées de W, et états).
  - §10.18 : diagnostic par gradient de bout en bout (`scripts/diag_kairos_bptt.py`) : les rotations à un plan
    portent l'information (erreur 0,020 à 0,036, r ≥ 2) ; **la règle d'apprentissage locale est à changer**.
  - §10.19 : E1-E3 sur ces mémoires calibrées : **E1 n'apparaît pas** (cibles 0,32-0,44 pour 0,80 requis). Suite à
    décider avant toute règle locale.
  - §10.20 : questions loin de commuter (‖[Π_F, Π_B]‖ 0,41-0,48 sur 0,5) : **limite booléenne écartée** ; la
    répétition change les réponses de 0,06 à 0,09 avec les rotations (bayésien : 0).
  - §10.21 : le banc plafonne la référence d'oubli (condition vraie sur 0,64 des cibles) ; filtré sur cette condition,
    le modèle reste à 0,43-0,54. **Définition des cibles à décider.**
  - §10.22 (à la main) : oubli partiel écarté, quaternions clos ; confirmation c > g calculable localement avec Π,
    ψ_v et W ; **E4 ouvert**, plafond 0,82 sur le banc actuel. **Révision des items proposée, à valider avant essai.**
  - §10.23 : items révisés (κ = 1,5) : confirmation par projection 0,56-0,70 / 0,58-0,74 ; référence exacte tenant les
    deux seuils dans 29 mondes sur 55 (critère 22/30 non atteint même exactement). Cause côté modèle : **la projection ne
    conditionne pas item par item**. E4 non décidé.
  - §10.24 (à la main) : E2 exige que la projection ne conditionne pas ; **le banc révisé contient un séparateur
    marginal** (ignorer B donne 1,00 / 1,00). Test hors apprentissage de R_B proposé, **à valider**.
  - §10.25 : R_B hors apprentissage : seule la rotation complète conditionne en partie (divergents 0,69 / 0,64 en
    (16, 4) ; maximum d'entropie 0,91 ; classes cachées 0,94-0,97). Additif au hasard. Piste non validée.
  - §10.26 : **E5 révisé et validé** (W garde l'origine de chaque trace ; une croyance n'y passe jamais pour du perçu ;
    perçu : poids w₀ + β·surprise). À fixer : β/w₀, rejeu, lecture
    du niveau 2 ; test unitaire à écrire avec la règle d'écriture.
  - §10.27 (validé) : E1 sur items divergents et convergents mis en commun (≥ 100 divergents par côté) ;
    admissibilité : borne basse > 0,50 des deux côtés ; qualité mesurée en continu.
  - §10.28 (validé) : trace = observation, origine, contexte, poids ; valence lue depuis un contexte ; tests unitaires à
    écrire avec la règle. **Étape 3** : règle locale à causes cachées et troisième facteur, à concevoir.
  - §11-§13 (2026-12-31) : un seul β, deux variantes de surprise ; pas de score option par option exact sur E1 et son
    garde-fou ; témoins en ligne faits (`scripts/temoin_causes_E1.py`, exploratoire) : causes meilleures sur les
    combinaisons jamais observées en début de flux, **aucun avantage de la surprise**. **Suite** : détecteur de
    changement à décider ; lecture par projections.
  - §18-§22 (2026-12-31, exploratoire) : mémoire hermitienne à phase (ordre, E5) ; paires seules insuffisantes pour E1 ;
    traces + similarité : E1 et E5 avec le même β, mais deux objets. **Suite** : mémoire de Hopfield moderne avec liens à
    phase entre traces, oubli commun, rappel qui évolue.
  - §23-§33 (2027-01-01) : scènes, rôles par phase, symboles adoptés, alignement par rotation (hypothèses) ; couture de
    fragments sur E5 **négative** (§33). **Suite** : revoir le critère E5 (il discrimine peu), puis la finesse des rangs.
  - §34-§54 (2027-01-01, exploratoire) : contextes, attention, pas, puis comparaison du gros grain au fin. Sur la couture,
    sans liste : tous les critères tenus sauf le cycle à quatre (0,875, plafond structurel). **Suite** : reprise par
    l'autre occurrence (règle testée), puis urgence et forte charge sur la couture.
    Fait (§55-§56) : E5 tenu sur 15/18 (exploratoire). **Suite** : E1 sur la même mémoire (à la main d'abord).
    §57-§60 : critère E1 en quatre scores, garde-fou porté par E4 ; une réserve de traces et une lecture posées, E1 calculé
    (m = 1, 2, 3). Réserve unique avec oubli codée (§63, exploratoire) : E1 et E5 aux mêmes réglages (T ≥ 800).
    §64-§66 : rappel de l'ordre à une vitesse sur suites imbriquées codé (chaînes et cycle justes, pas d'effet de distance).
    §67-§69 : arbre contre vitesses multiples ; l'arbre inverse l'effet de distance, les vitesses passent.
    §70-§74 : cellules de conjonction et symboles codés ; E1 et E5 aux mêmes réglages (T ≥ 200), E4 en contrôle.
    §75-§77 : loi unique à la surprise (η gelé 0,01), critères tenus sur le petit monde.
    §78-§79 : monde quatre fois plus grand, η gelé : tout tient à 54000 instants ; à 3000, E1 (lecture du « jamais vu ») et
    critère 3 échouent. **Suite** : attention dirigée par la surprise, suppression de cellules (mémoire bornée), symboles, m.
  - §10.29 (validé) : causes cachées dans W, questions qui modifient l'état ; E2 reste bloquant (contrôle pour cette
    solution, r et q déclarés). Banc à 8 attributs recompté (`scripts/banc_E1_n8.py`) : viable. **Suite** : règle
    d'apprentissage en ligne et comparateur log-linéaire d'ordre 3.
  - Ouvert : critère E5 sur une question non acquise ; première valeur non calibrable ; symbole final non contraint ;
    λ_c et questions en ligne ; valeurs intercalées ; pont vers E1-E3.

- [x] **Étape 0 du mécanisme A (2026-12-29)**. Étape 0 du mécanisme A, réel (`scripts/explo_mecanisme_A_etape0.py`, `scripts/diag_mecanisme_A_etape0.py`) : E1 non
  produit (0/160 à la perte la plus basse) ; piste non close. Détail : `docs/Journal_conception.md`, §10.7 et §10.8.

- [x] **Étape 0 du composant E1-E3 (2026-12-29)**. Test de composant statique E1-E3 (`scripts/explo_composant_E1E3_etape0.py`, graines jetables 1-200) : résultat
  négatif, 0 à 2 mondes sur 83 pour L2, 8 pour C. Détail : `docs/Journal_conception.md`, §10.6.

- [x] **Grande dimension, duel à lecture unique (2026-12-29)**. Étape 0 exploratoire (`scripts/explo_grande_dim_etape0.py`, `docs/results/explo_grande_dim_etape0.*`, graines
  jetables 1-5) : unitaire e^(−iH₀t) contre diffusif e^(−H₀t), lecture unique. Clos sans préenregistrement ; piste
  ouverte : instant de lecture non maîtrisé. Détail : `docs/Revue_protocoles_2026-12-29.md`, §5.

- [ ] **K_ana optimal (2026-12-27, priorité absolue côté manuscrit)**, branche `dev/kana-optimal`, scope `triade`.
  Protocole préenregistré : `docs/Protocole_K_ana_optimal_v2.md` (remplace la v1, option B). Étape 1 faite
  (`scripts/exp_kana_optimal.py`, 23 tests verts). Série v2 faite (9200-9229) : C1 0/30 et C3 0/30 (échec), C4 et veto 30/30 ; c* = 100, P(c) monotone.
  P(c*) 0,589, H 0,740, marche classique 0,570, descente 0,999. Grande dimension : brouillon `docs/Protocole_K_ana_grande_dimension.md`. L'oracle 9 est mis en attente.

- [x] **Étude H₀ (2026-12-28)**, `docs/Protocole_etude_H0.md` (préenregistré), `docs/results/etude_h0_*.json`.
  Volet F (graines 9600-9699, six familles) : **0 cloche sur 600**, aucune courbe ne recule sur la grille. Volet E
  (graines 9700-9704) : **0 cloche sur 25 recherches** (« non trouvée avec ce budget », pas une inexistence).
  Diagnostics descriptifs, ajoutés après lecture de F : maximum à c fini garanti (a > 0) dans 45 à 48 % des tirages,
  mais bosse ≤ 1e-4 au-dessus de P(∞), pour une marge de 0,05 ; P(∞) ne dépend pas de H₀. Portée : détecteurs sur les
  huit motifs, H₀ constant. Non citable.

- [x] **Graphe hétéro-associatif, test de composant (2026-12-28)**, `docs/Protocole_graphe_heteroassociatif.md`.
  Série 9400-9429 : H1 30/30, H2 30/30 (marge 9930-9932 : 0,26-0,27). Voisins σ=6, TV à Bayes : souple 0,092,
  tranché 0,276, mélange classique T 0,080 ; TV(T,S) 0,049. **Lecture** : le gain vient de l'étage 1 souple, pas de la
  superposition dans W (T fait un peu mieux que S) ; H2 était presque acquis par construction (Bayes est lui-même un
  mélange). Test de composant, non citable, aucune prétention cognitive.
  `docs/results/graphe_hetero_serie.json`.

- [ ] **Admissibilité cognitive (2026-12-28)**, `docs/Cahier_admissibilite.md` (validé : E1-E4 bloquants, J suivi,
  témoin C). Reste : sources sur texte intégral, mode opératoire du monde synthétique, L1/L2/C sur E1-E3, puis E4.

- [ ] **Recherche — L'oracle 9 (2026-11-11)**, branche `dev/oracle-9`, scope `triade`. Base : `contributions/claude/L'oracle 9 — nouvelle base expérimentale.md`
  (remplace la lignée B4 et la boucle lente, cf. `docs/Passage_B4_vers_Oracle9.md`). Deux systèmes : le 6 (plaque 32×32, mémoire de Hopfield moderne
  hermitienne, tempérament Ω fixe) et le 9, qui lit les figures propres de la mémoire (H_mém) et injecte une carte tirée « sans savoir » sans jamais
  modifier ξ, Ω ni β. Phases : 0 (cartographie du paysage et du timbre, descriptive, graines 9000-9029), 1 (S0-S5, P1 S5 contre S1, P2 S4 contre S3,
  22/30 ; garde-fous 9900-9902), 2 (montée en fréquence), 3 (stress et voix calme, 9100-9129), 4 (régime de l'esprit), 13 (K_ana contre β). **Rien
  d'implémenté à ce jour.** Points à trancher avant la phase 1 : voir la lecture critique de la session du 2026-11-11 (équation unique hors du
  sous-espace des 81 modes avec Ω ; tirage complémentaire quasi uniforme ; S5 contre S1 confond complément et exploration ; V2/V3 de la phase 3).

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
- [ ] **Régime `K_ana` faible — tunnel quantique sur le paysage d'énergie**
  (posé par Bertrand, 2026-09-20, cf. `docs/DevPlan.md` pour l'explicatif
  complet) : sous-projet neuf, non démarré — distinct du régime
  classique avec bruit d'entrée (déjà quantifié ; `K_ana` non varié). Nécessite (1) réduire le
  paysage à un profil 1D entre deux bassins voisins déjà identifiés,
  (2) définir une masse/`ħ_eff` effectifs (Strate 2/3, interprétatifs),
  (3) calculer l'amplitude WKB sur ce profil, (4) comparer au taux de
  Kramers classique déjà mesuré. Relié au fait que le BERT hermitien vise
  aussi à simuler des comportements quantiques (cf. le test de
  superposition Leggett-Garg déjà cité, régime unitaire cohérent
  distinct de celui étudié ici) — pont naturel entre les deux tracks,
  mais formalisme entièrement à construire. Q&R à faire avant tout code
  si priorisé.
- [ ] **Recherche séparée — compression hermitienne pour portage mobile**
  (cf. `docs/DevPlan.md`, section dédiée) : objectif et protocole posés
  avec Bertrand le 2026-08-14 (`d² ≪ 768`, comparaison à budget de réels
  égal contre un bottleneck réel non contraint). Point ouvert avant tout
  codage : arbitrer la ou les valeurs de `d` cible et la métrique de
  succès (fidélité de reconstruction / perplexité / score GLUE — ne pas
  mélanger).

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
  produire un étalement du même ordre — confirme quantitativement la
  mobilité par bruit d'entrée en régime classique (`K_ana` non varié). Régime `K_ana` faible/tunnel explicitement hors
  de portée du système classique actuel, noté en piste séparée
  ci-dessus. Conséquence pour le manuscrit : toute affirmation Strate 1
  citant « Hopfield » pour BERT réel doit se limiter à l'équivalence de
  formule, jamais à la dynamique d'attracteur.

<!-- Format : - [x] YYYY-MM-DD — description (commit: abc1234) -->
