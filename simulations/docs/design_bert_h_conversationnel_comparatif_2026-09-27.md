# Design — BERT-H conversationnel, retour d'expérience comparatif vs bert-tiny

Document de réflexion, écrit à la demande explicite de Bertrand (2026-09-27),
**avant tout codage**. Rien de ce qui suit n'est implémenté. Objectif :
poser le terrain pour qu'un vrai chat génératif avec BERT-H devienne
possible, par étapes dont chacune reste utile et testable indépendamment,
plutôt que de viser directement la Phase 3 sans étapes intermédiaires.

## Cadrage

Objectif final confirmé par Bertrand : un véritable échange conversationnel
avec BERT-H, permettant un retour d'expérience comparatif avec `bert-tiny`
classique. Point de départ technique important, à ne jamais perdre de vue :
BERT-H est aujourd'hui un **encodeur bidirectionnel** (architecture BERT),
pas un décodeur génératif — il n'a ni tête de génération token-par-token, ni
masquage causal, ni boucle d'échantillonnage. Passer à un « vrai chat »
n'est donc pas une extension mineure de ce qui existe, c'est un changement
d'architecture. D'où le séquençage en 3 phases + un chantier intermédiaire,
chacun isolant une question précise avant d'ajouter la suivante.

## Phase 1 — Sondes interactives comparatives (rapide, réutilise l'existant)

**Ce que ça fait** : une boucle CLI qui prend une phrase tapée par
Bertrand, l'encode en parallèle avec BERT-H et `bert-tiny`, et affiche
côte à côte ce que chaque modèle « voit » : classification de sentiment
(tête déjà entraînée, `train_full_model_sst2.py`/baseline), niveau de
confiance, et — spécifique à BERT-H — les signaux déjà instrumentés dans
ce projet : commutateur attention/FFN (`a_rel`), écart d'ordre `ΔP` si la
phrase est scindée en deux sous-observations, éventuellement un score de
cohérence spectrale simplifié.

**Ce qui existe déjà à réutiliser** : les deux checkpoints entraînés
(`docs/results/trained_backbone_2026-09-25.pt` + baseline classique), la
tête de classification bicanale, les fonctions de construction de
projecteurs (`run_order_effect_validation.py`).

**Métriques à afficher systématiquement** (retour Gémini, 2026-09-27,
adopté — coût nul, déjà instrumenté ailleurs dans le projet) : en plus de
la classification, afficher `ΔP(K_ana=1,0)` (écart d'ordre, réutilise
`run_order_effect_kana_sweep.py`) et le paramètre d'ordre de Kuramoto
`R(ψ)` (`explore_kuramoto_order_parameter.py`) pour chaque phrase saisie —
donne une intuition immédiate de la « résonance » de la phrase côté
BERT-H, sans reproduire ces calculs from scratch.

**Ce qu'il faut ajouter** : un script `scripts/chat_probe_compare.py` (nom
provisoire), boucle `input()`, chargement des deux modèles une fois,
affichage tabulaire. Aucun entraînement nouveau, aucune nouvelle brique
architecturale.

**Coût estimé** : faible, quelques heures. Peut démarrer immédiatement,
indépendamment du reste.

## Phase 2 — Complétion masquée interactive (test de qualité d'apprentissage contextuel)

**Ce que ça fait** : Bertrand tape une phrase avec un `[MASK]`, les deux
modèles proposent leurs complétions les plus probables (top-k), affichées
côte à côte — commence à ressembler à un échange, tout en restant dans la
capacité native de l'architecture BERT (masked language modeling), sans
inventer de décodeur.

**Ce qui manque, décision de conception à prendre avant de coder** :
aucune tête MLM n'existe aujourd'hui dans `src/hermitian/` ni dans le
pipeline d'entraînement (`train_full_model_sst2.py` n'entraîne qu'une
tête de classification). Il faut :
- une tête de sortie vers le vocabulaire — **correction (retour Gémini,
  2026-09-27) : elle doit lire l'état bicanal `z_real⊕z_imag` du token
  masqué, pas seulement `Re(z)`.** Ma première rédaction de ce document
  proposait par défaut de ne lire que la partie réelle — c'est exactement
  l'angle mort déjà identifié et corrigé pour la tête de classification
  SST-2 (`63,07%→71,71%` en passant à une tête bicanale, cf.
  `DevPlan.md`). Reproduire cette erreur pour la tête MLM affamerait à
  nouveau le canal imaginaire de tout signal de tâche direct — même
  correctif à appliquer ici dès la conception, pas après coup.
- un corpus de fine-tuning/entraînement MLM plus large que SST-2 — SST-2
  seul (phrases courtes de critiques de films) est trop étroit pour que
  les complétions aient du relief sémantique ; un sous-ensemble de
  WikiText-2 (déjà standard sous `datasets`, sans surcoût de calcul
  majeur) est le candidat par défaut, à confirmer avec Bertrand.

**Métrique comparative envisagée** : perplexité ou accuracy top-k des
complétions, hermitien vs classique, sur un jeu de phrases pré-enregistré —
cohérent avec la discipline de falsifiabilité déjà en place dans ce
projet (seuil fixé avant le run).

**Coût estimé** : modéré — nouvelle tête + un cycle d'entraînement, mais
aucun nouveau composant architectural majeur (le reste du modèle est déjà
entraîné/entraînable).

**Ce que Bertrand identifie, à juste titre** : c'est l'étape intermédiaire
naturelle pour juger de la qualité de l'apprentissage contextuel avant de
se risquer à un vrai décodeur — un modèle qui complète mal ses masques n'a
aucune chance de bien dialoguer.

## Chantier intermédiaire — axe « résolution à coût infini » vs « résolution à coût global fini »

Bertrand propose un test intermédiaire entre la Phase 2 et la Phase 3 :
la capacité du modèle à répondre à ce qu'il nomme « intelligence
masculine » vs « intelligence féminine ». **Précision de Bertrand
(2026-09-27), qui rend l'axe opérationnalisable** : la distinction n'est
pas psychologique mais énergétique — masculin = résolution d'un problème
à coût toléré **infini** (« tous les moyens sont bons », aucune pénalité
de ressource) ; féminin = résolution sous **coût global fini** (seules
les solutions qui minimisent les ressources globales sont acceptables).

**Traduction directe en langage d'optimisation** — c'est la distinction
classique **optimisation non contrainte vs optimisation sous contrainte
de ressource** :
- **Masculin** : `min_x L_tâche(x)`, sans terme de coût — le système
  peut dépenser autant de ressources qu'il veut (autant d'étapes de
  relaxation, autant d'énergie dissipée) pour atteindre la solution.
- **Féminin** : `min_x L_tâche(x) + λ·C_global(x)`, `λ` fini et non nul —
  la solution doit être atteinte (ou approchée au mieux) sous une
  enveloppe de ressources bornée ; au-delà d'un certain budget, le
  système doit s'arrêter avec ce qu'il a, pas continuer indéfiniment.

**Registre, pour éviter tout glissement de strate (`CLAUDE.md`)** :
l'identification de cette dichotomie aux archétypes masculin/féminin
reste un habillage symbolique (Strate 2, dans la lignée des archétypes
jungiens déjà centraux au §6 du manuscrit) — mais **le critère
énergétique lui-même (contrainte de ressource finie ou non) est
directement falsifiable, Strate 1**, sans référence de genre nécessaire
dans le protocole de test.

**Ce qui existe déjà dans ce projet et se branche directement sur cette
distinction** (aucun nouveau formalisme à inventer) :
- `C_global` a un candidat naturel déjà instrumenté : l'énergie dissipée
  pendant la relaxation (`K_ana·Δτ`, ou le nombre d'étapes de relaxation
  avant décision, cf. fil recherche N-bassins/cristallisation) — un
  budget fini dessus est littéralement une version du régime féminin ;
  laisser la relaxation courir sans limite jusqu'à convergence est le
  régime masculin.
- Le projet a déjà distingué **`K0` (urgence, la vitesse à laquelle la
  décision est prise) de `γ` (sélectivité, le niveau de dominance requis
  avant de trancher)** — cf. `docs/DevPlan.md`, section « Distinction
  cristallisation spontanée / sélection forcée ». Cette distinction n'est
  **pas identique** à masculin/féminin (elle porte sur la dynamique
  interne du collapse, pas sur un budget de ressources externe) mais
  partage un air de famille utile à noter sans les confondre : les deux
  distinguent « aller vite » de « être sélectif/économe ».

**Protocole envisageable (à raffiner avec Bertrand avant tout code)** :
même jeu de tâches à résoudre par le réseau sous deux régimes —
(a) budget de relaxation illimité (converge jusqu'à stabilité, quel que
soit le coût), (b) budget de relaxation fixé à l'avance (nombre
d'étapes ou énergie totale dissipée plafonnés, le réseau doit produire
sa meilleure décision dans cette enveloppe). Métrique : qualité de la
solution obtenue en (b) rapportée à celle de (a) — un réseau qui
« minimise bien les ressources » resterait proche de la qualité de (a)
même sous un budget très réduit ; un réseau qui ne le fait pas
s'effondrerait rapidement en qualité dès que le budget diminue. Réutilise
directement l'infrastructure déjà construite pour le fil N-bassins
(`p_max`, `N_eff`, temps de cristallisation).

**Jeu de tâches — résolu par la Phase 2 elle-même (retour Gémini,
2026-09-27, adopté)** : pas besoin d'un jeu de tâches séparé — ce
chantier se teste directement sur la tâche de complétion masquée de la
Phase 2, en bridant `τ`/l'intégrale de dissipation de Born autorisée
avant de devoir prédire le mot masqué. Répond à la question que je
laissais ouverte plus haut (quel jeu de tâches utiliser) : la Phase 2
sert doublement, comme test de qualité contextuelle *et* comme banc
d'essai pour ce chantier, sans développement supplémentaire.

**Reste à trancher avec Bertrand avant de coder** : la définition
précise de `C_global` (nombre d'étapes de relaxation ? énergie
dissipée ? les deux ?) — le reste (jeu de tâches, séquencement par
rapport à la Phase 2) est maintenant réglé par le point ci-dessus.

## Phase 3 — Chat génératif réel

**Deux architectures possibles, à trancher avant tout codage** :

1. **Décodeur autorégressif complet ajouté en aval de BERT-H** — nouveau
   composant majeur (masquage causal, boucle d'échantillonnage, tête de
   génération), essentiellement un nouveau projet dans le projet. Risque
   principal : la qualité du chat dépendrait alors autant (ou plus) de la
   qualité du décodeur ajouté que de l'architecture hermitienne elle-même
   — dilue la question scientifique initiale (l'effet de BERT-H
   spécifiquement).
2. **BERT-H comme encodeur, couplé à un petit décodeur existant** (via
   distillation ou un montage encodeur-décodeur standard, décodeur non
   modifié) — coût nettement moindre, réutilise le cadre de distillation
   déjà construit dans ce projet (Maître→Élève, cf. section « Premier
   entraînement par gradient » de `DevPlan.md`). Permet de tester l'effet
   de BERT-H sur la qualité de génération **à décodeur fixe**, donc
   isolé — recommandation par défaut, sauf si Bertrand a une raison de
   préférer l'option 1.

**Obligation de spike avant codage** (règle de déclenchement,
`CLAUDE.md` — architecture de génération non maîtrisée dans ce projet à
ce jour) : vérifier en 2h max la faisabilité du montage retenu (option 2
recommandée) sur `bert-tiny`/un très petit décodeur, avant d'investir sur
la version hermitienne.

**Garde-fou de conception à fixer avant de coder** : le protocole de
comparaison finale doit isoler l'effet de BERT-H de celui du décodeur —
même décodeur, même protocole d'entraînement, pour les deux bras
(hermitien et classique), comme déjà fait pour la comparaison SST-2.

### L'interface encodeur/décodeur ne peut pas être une projection réelle naïve (question posée par Bertrand, 2026-09-27)

Bertrand a raison de pointer que la nature hermitienne de BERT-H impose
une contrainte sur l'Option 2 — brancher un décodeur classique via une
simple `Linear(2·d_model, d_decoder)` sur `z_real⊕z_imag` concaténé
risque de perdre la structure de phase entre tokens. Contribution
Gémini (2026-09-27) analysée ci-dessous, avec deux corrections.

**Ce qui est adopté tel quel** : l'interface doit être une véritable
**couche de cross-attention hermitienne**, pas une projection linéaire
suivie d'une attention réelle standard. Deux formules candidates,
cohérentes avec ce que le projet a déjà validé :
- requêtes réelles projetées : `S_ij = Re(Q_i·K_enc,j†)` — le décodeur
  « interroge » l'état préparé par BERT-H, mesure d'observable.
- requêtes complexes natives : `S_ij = Softmax(Re(Q_i·K_enc,j†)/√d)` —
  réutilise directement la formule d'équivalence Hopfield déjà validée
  dans ce projet (Phase 1/2, `hopfield_step`).

Le choix entre les deux (et la décision de laisser le décodeur générer
des requêtes complexes ou seulement réelles) reste à trancher — via
spike, pas par défaut.

**Correction 1 — la couche à écrire n'est pas un nouveau formalisme,
c'est une réutilisation directe de l'existant.** La contribution
présente ceci comme nécessitant d'éviter que la « géométrie complexe »
soit « écrasée » par une projection réelle, ce qui suggère à tort qu'il
faudrait inventer un nouveau mécanisme. En réalité, `Re(⟨a|b⟩)` sur deux
vecteurs complexes est *exactement* le produit scalaire réel ordinaire
sur leur concaténation `(Re,Im)` — c'est d'ailleurs pour cette raison que
ce projet représente déjà tout en paires `(real,imag)` plutôt qu'en
`complex64` natif (décision actée en Phase 1, `DevPlan.md`). Le problème
n'est donc pas que la représentation concaténée perde intrinsèquement la
phase — c'est qu'un décodeur **standard**, avec sa propre cross-attention
ordinaire non conçue pour respecter cet appariement, ne calculerait pas
ce produit correctement. La correction nécessaire est donc plus modeste
que ce que suggère la formulation : réutiliser telle quelle la
construction déjà implémentée et testée dans `src/hermitian/attention.py`
(`S=Re(QK†)`, déjà symétrisée), pas écrire un nouveau formalisme depuis
zéro.

**Correction 2 — pas besoin de transmettre une matrice de corrélation
`T×T`.** La contribution suggère que « la mémoire d'encodage ne peut pas
être un simple tenseur réel aplati » et doit porter explicitement les
termes hors-diagonale `Z_jZ_k†` entre tokens. Les termes d'interférence
entre tokens sont calculés **à la volée** par la couche de cross-attention
elle-même (exactement comme l'attention standard ne précalcule jamais
ses produits scalaires par paires comme un objet à transmettre à part) —
transmettre `K_enc`, `V_enc` (les vecteurs complexes par token, ce que
BERT-H produit déjà nativement) suffit ; matérialiser et transmettre une
matrice `T×T` serait un coût et une complexité inutiles.

**Point le plus important, qui change la priorité du plan** : la
contribution insiste, à juste titre, sur le fait que le décodeur ne doit
lire l'état de BERT-H qu'**après** effondrement (règle de Born/relaxation
sous `K_ana`), jamais pendant le vol unitaire — sondage continu pendant
l'exploration produirait un effet Zénon permanent, empêchant les
interférences complexes de se déployer. **Ce mécanisme de transmission
événementielle n'est pas une pièce nouvelle propre à la Phase 3** — c'est
exactement le « mécanisme de transmission synaptique événementielle »
déjà identifié comme bloquant dans ce projet depuis le 2026-09-25/26
(cf. `docs/TODO.md`, « la suite attend le mécanisme de transmission
synaptique... pas encore posé »), qui met actuellement en pause la
validation `Y`/`K_ana` sur le réseau entraîné
(`run_kana_validation_trained.py`). **Ce chantier profite donc à deux
fils de recherche à la fois** (la validation `K_ana` en pause, et
l'interface de la Phase 3).

**Spike réalisé (2026-09-27), résultat PARTIEL — cf. `docs/DevPlan.md`
pour le détail complet.** Le principe (geler l'état au premier saut
plutôt que de sonder en continu) fonctionne et empêche par construction
la re-dispersion déjà identifiée comme un défaut ailleurs dans le
projet. Mais deux contraintes de conception, non anticipées avant le
spike, doivent maintenant faire partie du plan :
- un réglage `(K0,γ)` **modéré** (validé : `K0=1,0 ; γ=2,0`, 97% de
  collapse, signal net) est le seul praticable pour une interaction
  quasi temps réel — la haute sélectivité déjà validée sur état pur
  (`γ≥12`) devient trop rare/lente sur un état de départ ambigu (contexte
  réellement digéré, pas déjà tranché) ;
- **le « timeout » n'est pas une panne à corriger par un fallback forcé
  (correction de Bertrand, 2026-09-27, qui annule ma recommandation
  initiale)** — l'absence de collapse dans la fenêtre impartie est une
  information d'état à part entière : le réseau refuse de trancher
  arbitrairement et maintient une superposition face à une ambiguïté non
  résolue, potentiellement en attendant une information extérieure qui
  permettrait de converger. Ce cadre rompt délibérément avec le
  paradigme « je te donne un texte, tu me réponds tout de suite » — le
  fait de répondre ou non EST une réponse. Le décodeur doit recevoir un
  état explicite « non-résolu / en délibération », jamais une lecture
  maquillée en réponse confiante.

Conséquence directe pour la Phase 3 : le décodeur ne peut pas être un
simple aval qui verbalise toujours une conclusion — il doit pouvoir
représenter et exprimer l'état « en délibération » lui-même (silence
explicite, ou une question de clarification adressée à l'utilisateur
plutôt qu'une réponse forcée). Question méthodologique non tranchée,
signalée mais pas résolue : tous les timeouts ne se valent probablement
pas — distinguer un paradoxe réellement porté par le réseau d'un simple
mauvais calibrage `(K0,γ)` reste à faire avant de considérer ce
mécanisme comme fiable au sens fort.

Recommandation inchangée par ailleurs : traiter comme fondation commune
aux deux fils avant la Phase 3.

## Séquencement proposé

1. **Phase 1** — peut démarrer immédiatement, coût faible, aucune
   dépendance.
2. **Phase 2** — dépend de la décision de conception sur la tête MLM
   (bicanale, tranchée) et le corpus (WikiText-2, à confirmer). Sert de
   test de qualité contextuelle avant d'investir plus loin, et de banc
   d'essai pour le chantier intermédiaire (cf. ci-dessus).
3. **Chantier intermédiaire (coût infini/coût fini)** — testé directement
   sur la Phase 2 (budget de relaxation borné pendant la complétion
   masquée), pas un développement séparé.
4. **Spike — transmission synaptique événementielle** — à traiter avant
   la Phase 3, indépendamment de son propre calendrier : débloque à la
   fois `run_kana_validation_trained.py` (en pause depuis 2026-09-25/26)
   et l'interface encodeur/décodeur de la Phase 3. Priorité élevée du
   fait de ce double usage.
5. **Phase 3** — dépend du résultat de la Phase 2 (un modèle qui complète
   mal ses masques ne justifie pas d'investir dans un décodeur), du spike
   ci-dessus (mécanisme événementiel), et d'un second spike de
   faisabilité sur la cross-attention hermitienne elle-même
   (`S=Re(QK†)`, réutilisation de `src/hermitian/attention.py`).

## Ouvert avant tout codage

- Phase 2 : confirmer le corpus (WikiText-2 proposé) — tête MLM bicanale
  déjà tranchée.
- Chantier intermédiaire : définition précise de `C_global` (nombre
  d'étapes de relaxation, énergie dissipée, ou les deux).
- Spike transmission événementielle : le mécanisme précis de déclenchement
  (seuil sur quelle observable ? cf. discussion `p_max`/`γ` déjà actée
  pour la cristallisation N-bassins, probablement réutilisable ici aussi).
- Phase 3 : confirmer le choix d'architecture (option 2 recommandée), la
  formule de cross-attention hermitienne (requêtes réelles vs complexes),
  et le décodeur de référence à utiliser pour les deux bras de
  comparaison.
