# Registre des hypothèses de conception — généré automatiquement

Ne pas éditer à la main : régénérer via `python scripts/scan_assumptions.py` après toute modification des blocs `PORTÉE:`/`INVALIDE_SI:` dans les docstrings (cf. `docs/DevPlan.md`, audit du 2026-09-30).

**Usage** : avant de réutiliser une fonction existante dans un nouveau contexte, chercher son entrée ci-dessous et confirmer qu'aucune condition `INVALIDE_SI` ne s'applique au nouvel usage.

## `scripts/run_order_effect_validation.py`

### `build_layer_operators` (ligne 69)
- **Portée** : test d'effet d'ordre sur DEUX observables (A=W_att, B=W_ffn) réduit à une dynamique confinée au token saillant (cf. shared_ffn_attractor_projector, corrigé le 2026-09-26).
- **Invalide si** : réutilisé pour une dynamique censée mélanger l'information entre positions de la séquence — w_att ET w_ffn sont construits SANS AUCUN terme hors-diagonale (t,s), t≠s ; leur somme W_total est donc exactement bloc-diagonale, ses vecteurs propres vivent nécessairement à l'intérieur d'un seul bloc-token. Cause racine identifiée de l'extinction à 93% du mode dominant dans le spike interface encodeur/décodeur (cf. docs/DevPlan.md, 2026-09-30).

### `dominant_eigenvector_projector` (ligne 106)
- **Portée** : sélection d'UN token saillant (A) dans le test d'effet d'ordre à deux observables.
- **Invalide si** : interprété comme un mode global mélangeant plusieurs tokens — `w_att` est bloc-diagonal (cf. build_layer_operators), ce vecteur propre est structurellement confiné à un seul token.

### `shared_ffn_attractor_projector` (ligne 125)
- **Portée** : sélection d'UN mode FFN partagé (B) dans le test d'effet d'ordre à deux observables, confiné au token saillant repéré par A.
- **Invalide si** : réutilisé pour représenter un mélange d'information entre plusieurs positions de la séquence — `w_ffn` est bloc-diagonal (cf. build_layer_operators), aucun terme hors-diagonale.

## `scripts/train_cross_attention_interface.py`

### `dominant_mode_projection` (ligne 95)
- **Portée** : choix du régime de collapse (déterministe vs stochastique), indépendant de la construction de `eigvecs` en amont.
- **Invalide si** : `eigvecs` provient d'un `W_total` bloc-diagonal (cf. build_layer_operators, run_order_effect_validation.py) — corrigé ici après coup (2026-09-30) : cette fonction a été écrite le 2026-09-28 en réutilisant ce générateur SANS relire cet avertissement, pourtant déjà documenté depuis le 2026-09-26 dans le même fichier source (cf. shared_ffn_attractor_projector). Le "mode fondamental" retourné ici est en réalité confiné à un seul token, jamais un mode global — cause racine de l'extinction à 93% constatée dans ce fil (docs/DevPlan.md, 2026-09-30).

## `src/hermitian/attention.py`

### `HermitianSelfAttention` (ligne 25)
- **Portée** : `forward` retourne aussi `(h_real, h_imag)`, la version symétrisée de `S` — réservée à l'inspection/l'exploitation spectrale en aval (ex. `eigh`).
- **Invalide si** : `(h_real, h_imag)` est réutilisée comme si elle avait servi au softmax — ce n'est jamais le cas, le softmax porte sur `Re(S)` brut (non symétrisé). Symétriser avant softmax romprait l'équivalence avec l'attention standard dès que Q≠K.

## `src/hermitian/embeddings.py`

### `laplacian_phase_word_init` (ligne 61)
- **Portée** : approximation PCA superflue, conservée pour comparaison historique (`use_graph_laplacian=False` dans `project_bert_embeddings`).
- **Invalide si** : utilisée comme la construction de référence — l'axe principal n'explique que 7,3% de variance sur `bert-tiny` et sépare surtout « vocabulaire utilisé » de tokens réservés, pas une vraie proximité sémantique (cf. `graph_laplacian_phase_word_init`, qui corrige ce défaut et est le défaut réel du projet).

### `graph_laplacian_phase_word_init` (ligne 106)
- **Portée** : redistribue la phase de mots dont `word_embeddings_real` porte déjà les poids BERT pré-entraînés réels — doit être appelée APRÈS la copie des poids réels, jamais avant/sur une table encore aléatoire.
- **Invalide si** : `reserved_token_mask` omis sur un vocabulaire contenant des tokens `[unusedNNN]`/caractères rares — ils pollueraient le graphe de k-plus-proches-voisins (déjà diagnostiqué comme dominant l'ancien axe PCA). Coût `O(vocab²)` par blocs : praticable pour `bert-tiny` (30522 tokens, k-NN ~1,8s), pas testé à plus grande échelle.

## `src/hermitian/ffn.py`

### `HermitianFFN` (ligne 18)
- **Portée** : fidèle au FFN BERT (aucun mélange entre positions, par construction — le même bloc de poids agit identiquement, en parallèle, sur chaque token).
- **Invalide si** : un générateur/opérateur linéaire construit à partir de ce FFN (ex. `w1.conj().T @ w1` répété sur la diagonale, cf. `run_order_effect_validation.build_layer_operators`) est supposé porter un couplage entre tokens — le partage de poids position-wise rend ce bloc *exactement* dégénéré de multiplicité `T` (T = longueur de séquence) : cause racine identifiée de l'extinction à 93% du mode dominant dans le spike interface encodeur/décodeur (cf. `docs/DevPlan.md`, 2026-09-30).

## `src/hermitian/gating.py`

### `phase_preserving_gate` (ligne 21)
- **Portée** : variante « portage BERT » (`HermitianFFN`) — fidélité à `GELU` réel exacte à `Im=0`.
- **Invalide si** : utilisé dans un contexte exigeant une garantie d'énergie/ décroissance de Lyapunov (ex. `TiedHermitianFFN`, tying `V=K`) — ce gate n'est pas conservatif (condition de Schwarz violée), aucune fonction de Lagrange n'existe pour lui. Utiliser `conservative_radial_gate` dans ce cas.

### `conservative_radial_gate` (ligne 46)
- **Portée** : variante « Hopfield hermitien strict » (`TiedHermitianFFN`) — conservatif, admet une fonction de Lagrange (`radial_gate_lagrangian`).
- **Invalide si** : utilisé dans la variante « portage BERT » (`HermitianFFN`) ou tout contexte testant la fidélité à `GELU` réel — se réduit à une fonction impaire de `Re(z)`, pas à `GELU` (non impaire), casserait un test de portage de poids.

## `src/hermitian/layer.py`

### `HermitianBertLayer` (ligne 25)
- **Portée** : `norm_cls=HermitianLayerNorm` réservé à la vérification de portage de poids (I-01 étendu) — pas l'architecture principale.
- **Invalide si** : `HermitianLayerNorm` utilisé hors contexte de portage — centre les données avant de diviser, projette sur une variété différente de `RMSNorm` (sphère ∩ hyperplan, pas la sphère simple), ne préserve pas la phase de la même façon.

## `src/hermitian/norm.py`

### `HermitianLayerNorm` (ligne 44)
- **Portée** : `eps` (défaut `1e-8`, souvent réduit à `1e-12` pour coller au portage exact) suppose une variance d'entrée non-dégénérée.
- **Invalide si** : l'entrée peut être authentiquement quasi nulle sur certaines lignes (ex. un token à amplitude nulle par construction en amont) — `std=sqrt(variance+eps)` avec un `eps` minuscule ne protège pas contre l'amplification de bruit numérique résiduel : diviser par un `std` proche de zéro peut gonfler ce bruit à une magnitude arbitraire (observé concrètement dans le spike interface encodeur/décodeur, `docs/DevPlan.md`, 2026-09-30 — bug corrigé côté appelant, pas ici). Augmenter `eps` ou garder une garde explicite en amont si ce cas est possible.

## `src/hermitian/tied_ffn.py`

### `TiedHermitianFFN` (ligne 21)
- **Portée** : la garantie d'énergie (`=∇_x ΣF(|h_a(x)|)`) suppose `fc1` sans biais actif.
- **Invalide si** : `self.fc1.bias_real`/`bias_imag` (hérités de `ComplexLinear`, initialisés à zéro mais **entraînables par défaut**) dérivent de zéro pendant l'entraînement — la dérivation de Wirtinger citée ci-dessus ne les inclut pas ; geler ces deux paramètres explicitement si la garantie d'énergie doit tenir pendant l'entraînement, pas seulement à l'initialisation.

## `src/hopfield/equivalence.py`

### `build_dense_attention_generator` (ligne 31)
- **Portée** : fournir un `W_att` à véritables termes croisés `(t,s)`, t≠s, pour la dynamique de collapse de l'interface encodeur/décodeur (cf. `docs/DevPlan.md`, extinction à 93% du 2026-09-30, cause racine = absence de ces termes dans `build_layer_operators`).
- **Invalide si** : utilisé comme s'il reproduisait le calcul réel de `HermitianSelfAttention.forward` (softmax non-linéaire sur `Re(S)` brut, par tête) — c'est un générateur linéaire simplifié pour l'analyse spectrale, pas l'attention réelle du modèle (même classe de réserve que `build_layer_operators`). Coût de `eigh` toujours cubique en `T·d` — le plafond pragmatique `T≲20-30` déjà documenté (`docs/TODO.md`, requalification `κ_i` local) reste inchangé, cette fonction ne le résout pas.

### `hopfield_energy` (ligne 100)
- **Portée** : `s_real` doit avoir été calculé avec `V=K` (cf. `hopfield_step` appelé avec `k_real=v_real, k_imag=v_imag`) pour que cette énergie garantisse une décroissance de Lyapunov sous la dynamique associée (Ramsauer et al. 2020, condition dérivée le 2026-09-20, `docs/DevPlan.md`).
- **Invalide si** : `s_real` vient d'une attention à `Q,K,V` indépendants (cas général BERT/`HermitianSelfAttention`, portage de poids réel) — la formule reste calculable mais ne garantit alors **aucune** décroissance d'énergie ; l'équivalence de *formule* Hopfield↔attention est inconditionnelle, l'équivalence *dynamique/énergétique* ne l'est pas. Ne jamais citer une décroissance d'énergie Strate 1 sur un modèle à poids réels sans vérifier `V=K` au préalable.

## `src/hopfield/full_stack_tied_dynamics.py`

### `full_stack_tied_step` (ligne 18)
- **Portée** : `k_real,k_imag` fixes (poids figés, pas rééévalués depuis `x`), tying `V=K` forcé en argument de `hopfield_step`.
- **Invalide si** : appelé avec des `Q,K,V` indépendants issus de poids réels appris séparément (cas BERT général) — aucune garantie d'énergie dérivée pour ce cas (cf. `hopfield_energy`), et empilée (attention+FFN), même à `V=K`/`W2=W1†` strict, la monotonie n'est déjà plus garantie (2/20 graines violent la décroissance stricte, `docs/DevPlan.md`, 2026-09-20 — overshoot transitoire, dynamique non normale).

### `full_stack_state_energy` (ligne 50)
- **Portée** : diagnostic empirique (suivre l'évolution d'une somme de deux énergies individuellement valides) — jamais une fonction de Lyapunov démontrée pour l'empilement complet.
- **Invalide si** : interprété comme garantissant une décroissance monotone sous `full_stack_tied_step` — la somme de deux fonctions de Lyapunov décroissantes sous leurs propres champs de vecteurs n'a aucune raison de rester décroissante sous une composition séquentielle des deux (vérifié : 2/20 graines violent la monotonie stricte, `docs/DevPlan.md`, 2026-09-20).

## `src/hopfield/tied_dynamics.py`

### `tied_iteration` (ligne 17)
- **Portée** : `Q=ξ` (l'état lui-même, pas une projection apprise) ET `V=K` — les deux conditions ensemble sont nécessaires pour la garantie d'énergie testée dans ce module.
- **Invalide si** : `Q` devient une projection apprise `W_Q·ξ` avec `W_Q≠I` — casse la symétrie du Jacobien (donc la propriété de gradient) indépendamment de `V=K`, vérifié le 2026-09-20 (`docs/DevPlan.md`) : un second trou distinct de `V≠K`, jamais couvert par ce module.

## `src/superposition/dynamics.py`

### `evolution_operator` (ligne 12)
- **Portée** : `dt` fixe, appelé une fois par pas de taille constante (coût `matrix_exp` amorti sur toute une trajectoire).
- **Invalide si** : rappelé à chaque pas avec un `dt` qui varie (ex. un schéma à pas adaptatif) — `matrix_exp` est `O(n³)`, recalculé à chaque valeur de `dt` distincte ; devient le goulot dominant (mesuré : 41 min sur un run qui en prenait 20s après correctif, `docs/DevPlan.md`, 2026-09-27/28). Préférer une diagonalisation unique (`eigh`) puis `exp(-iλdt)` appliqué élément par élément dans la base propre, valable pour n'importe quel `dt` sans nouveau `matrix_exp`.

## `src/superposition/harness.py`

### `leggett_garg_k3` (ligne 64)
- **Portée** : `nS=3` uniquement (LG standard) — la formule `C12+C23-C13` est codée en dur, pas une somme générique sur `nS` paires.
- **Invalide si** : réutilisé pour un `nS>3` — nécessiterait une vraie généralisation de la formule de Leggett-Garg (cycle de `nS` corrélations), non implémentée dans ce module.

## `src/superposition/patterns.py`

### `build_n_pattern_weights` (ligne 16)
- **Portée** : tester la superposition/collapse entre bassins de poids hebbien **égal** — tous les motifs stockés avec la même norme, par construction.
- **Invalide si** : utilisé pour représenter une asymétrie d'énergie classique réelle entre bassins (ex. un test de type « effet tunnel ») — ce stockage efface l'écart d'énergie réel entre motifs avant même de commencer : `P_B_max=1` exactement dès que le recouvrement est non nul, indépendamment de toute barrière classique (artefact de construction identifié le 2026-09-20, `docs/DevPlan.md` — corrélation gap classique/vitesse de transfert mesurée `r=-0,058`, nulle). Pour une vraie asymétrie, pondérer le stockage ou discrétiser directement le paysage d'énergie (piste tight-binding, même section).

### `local_axis` (ligne 74)
- **Portée** : test `Q_i` local dans la représentation phasor scalaire (espace de Hilbert composite unique, pas de produit tensoriel par nœud).
- **Invalide si** : interprété comme une vraie mesure de sous-système au sens de l'intrication quantique (nécessiterait le modèle qubit de l'Objectif 2, jamais implémenté) — ne pas citer comme test d'intrication rigoureux.

## `src/weights/projector.py`

### `project_bert_ffn` (ligne 68)
- **Portée** : variante « portage BERT » (`HermitianFFN`, `fc1`+`fc2` indépendants) — fidélité exacte à BERT classique à `Im=0`.
- **Invalide si** : appelé sur un `TiedHermitianFFN` (variante « Hopfield hermitien strict », `fc2` n'existe pas comme paramètre séparé, la sortie utilise `conj(fc1.weight)`) — cette fonction ne s'applique pas, `hermitian_ffn.fc2` lèverait une `AttributeError`.
