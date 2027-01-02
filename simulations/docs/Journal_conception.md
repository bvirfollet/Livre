# Journal de conception (architectures candidates, diagnostics, résultats)

> **Séparé le 2026-12-31** de `Cahier_admissibilite.md`, qui porte désormais seul les exigences et les seuils. Ce journal
> garde le texte d'origine et sa numérotation : un renvoi « Cahier §10.x » (scripts, `TODO.md`, `DevPlan.md`) se lit ici.
> Les §1 à §6 ci-dessous sont la version 1 du cadre, **conservée pour mémoire : elle n'est plus en vigueur**.
> Les décisions du jour de la séparation sont au §11.

> **Revue du 2026-12-29** (`Revue_protocoles_2026-12-29.md`) : témoin C à préciser ; les identités sont des contrôles.

Rédigé le 2026-12-28. **Statut : validé par Bertrand le 2026-12-28 (liste E1-E4 et seuils ; J suivi, non bloquant ; témoin C).
Aucun code, aucune donnée.**

**Révision du 2026-12-29** : E5 (consolidation séquentielle) ajouté à la liste fermée, bloquant ; §10 qualifié de test de
composant.

## 1. Règle

Un système n'est candidat comme modèle de la cognition que s'il reproduit **toute** la liste du §3 avec **une même
mémoire, les mêmes paramètres et la même règle de lecture**. D'un effet à l'autre, seuls changent l'indice et les
questions posées.

- Condition nécessaire, pas suffisante.
- Un système non admissible garde ses résultats mathématiques ; ils ne sont pas cités comme des résultats sur la
  cognition. Cela vaut pour les succès comme pour les échecs (dont K_ana v2 : C1, C3 non atteints).
- La liste est fermée. Un ajout se fait par une révision datée, avant toute série qui s'en servirait.

## 2. Protocole commun

- **Monde synthétique** : des individus décrits par des attributs, dont les fréquences conjointes sont connues. Elles
  obéissent à Kolmogorov : tout écart vient du système, pas du monde.
- La mémoire apprend sur des observations tirées de ce monde. **La géométrie des questions vient de la mémoire
  apprise** ; aucun angle ni sous-espace n'est réglé à la main. *Révision du 2026-12-29* : pour l'admissibilité, ces
  observations arrivent en flux séquentiel (E5) ; des observations statiques indépendantes ne servent qu'aux tests de
  composant.
- Paramètres choisis sur des items de calibrage, évaluation sur des items et des graines jamais utilisés.
- 30 graines ; un critère est acquis s'il est tenu sur au moins 22.

## 3. Liste fermée (bloquante)

| Code | Effet | Ce que le système doit montrer | Critère proposé | Source |
|---|---|---|---|---|
| E1 | Erreur de conjonction (Linda, scénarios de risque) | « F et B » jugé plus probable que B quand l'indice évoque F et pas B ; pas sur les items témoins | signe correct sur ≥ 80 % des items cibles **et** ≥ 80 % des témoins | Tversky & Kahneman 1983, *Psychol. Rev.* 90 |
| E2 | Effet d'ordre et égalité QQ | l'ordre de deux questions change les réponses, avec q = [p(AoBn)+p(AnBo)] − [p(BoAn)+p(BnAo)] = 0 | écart de marginale ≥ 0,05 sur les paires cibles ; \|q\| ≤ 0,02 | Wang et al. 2014, *PNAS* 111 |
| E3 | Non-réciprocité | P(B\|A) ≠ P(A\|B) | écart médian ≥ 0,05 | Boyer-Kassem et al. 2016, *Math. Soc. Sci.* 80 |
| E4 | Raisonnement correct quand le format s'y prête | l'erreur E1 diminue quand la question est posée en fréquences | taux d'erreur réduit d'au moins moitié, sans changer de paramètres | Hertwig & Gigerenzer 1999, *J. Behav. Decis. Mak.* 12 |

**Ajout du 2026-12-29 (révision de la liste, avant toute série qui s'en servirait)**

| Code | Exigence | Ce que le système doit montrer | Critère | Source |
|---|---|---|---|---|
| E5 | Apprendre d'un flux vécu (révisé le 2026-12-30, §10.26) | rien ne s'inscrit dans W sans son origine (physique, émotionnelle, intellectuelle) ; une croyance n'y porte jamais la marque du perçu | §10.14 (contrôle sur les faits ; critère bloquant sur la composition), plus invariance des traces perçues sous supposition ; seuils provisoires | exigence du projet |

E5 est une exigence d'architecture, non un effet tiré de la littérature ; il est bloquant comme E1-E4. Les seuils
chiffrés sont des choix de ce cahier, pas des valeurs tirées de la littérature.

À fixer avec son critère :

- ce qu'est un invariant (stable à travers quels contextes et quelles durées) ;
- le monde séquentiel et la règle d'écriture dans W (§10.26 ; remplace la consolidation de M vers W) ;
- un témoin classique à armes égales (comptage de transitions) ;
- **une condition que la moyenne statique ne remplit pas** : si W consolidé n'est que la moyenne temporelle des ψψ†
  du flux, il est égal au W appris directement sur les mêmes observations, quel que soit leur ordre. Le critère doit
  porter sur ce que l'ordre seul permet d'extraire.

Travaux voisins à vérifier : McClelland, McNaughton et O'Reilly 1995 (*Psychol. Rev.* 102).

## 4. Critère en attente : J, conjonction sans effet d'ordre

Pour des questions lues par projections successives, quel que soit le rang :

P(F oui puis B oui) ≤ P_{F d'abord}(B oui).

Si l'ordre ne change pas la marginale de B, la conjonction ne peut donc pas la dépasser : **une lecture purement
projective ne peut pas produire E1 sans effet d'ordre sur la même paire**. Boyer-Kassem et al. (2016, *Theory and
Decision*) rapportent des erreurs de conjonction que ce compte projectif n'explique pas, à partir de ce test et de deux
autres. Résultat d'une seule équipe, lu ici en résumé automatique du texte : **à vérifier sur le texte intégral**.
J n'est pas bloquant tant que ce n'est pas fait ; il est toujours mesuré et rapporté.

## 5. Surveillés, non bloquants

| Effet | Pourquoi hors liste |
|---|---|
| Effet de disjonction (Tversky & Shafir 1992) | réplication instable (échec de Kühberger et al. 2001) |
| Verbal overshadowing (Schooler) | répliqué (Alogna et al. 2014), mais porte sur la reconnaissance en mémoire ; demande un protocole propre |
| Indécision oscillante (§2 du manuscrit) | pas de cible quantitative ni de source identifiée à ce jour |
| Surextension des concepts (Hampton 1988), sous-additivité | à instruire |

## 6. Formes de lecture à comparer

| Forme | Lecture d'une question | Attendu |
|---|---|---|
| L1 | sauts actuels, rang 1 (\|ξ⟩⟨ξ\| ou \|x_t⟩⟨x̃_t\|·W) | **échoue E3** : P(B\|A) = P(A\|B) par construction |
| L2 | projecteur Π_F sur un sous-espace de rang r appris sur les observations « F », puis état renormalisé | E1, E2, E3 possibles ; E4 ouvert |
| L3 | L2 avec bruit de lecture | idem ; q ≠ 0 possible, à surveiller |
| C (témoin classique) | fréquences apprises plus bruit de lecture (Costello & Watts 2017) | si C passe toute la liste, la passer ne distingue rien |

- Sous L2, q = 0 est une identité mathématique : E2 vérifie alors que la lecture est bien projective, et seul l'écart
  de marginale est informatif.
- Des états aléatoires en grande dimension donnent des sous-espaces presque orthogonaux, donc commutants : les états
  doivent porter les attributs partagés (composition), sinon aucun effet n'apparaîtra.

> **Note du 2026-12-29 (correction de la ligne L1).** « P(B|A) = P(A|B) par construction » vaut pour la forme
> |ξ⟩⟨ξ| seulement. Pour |x_t⟩⟨x̃_t|·W, P(B|A) est la probabilité apprise p_AB, qui n'est pas réciproque. Les critères
> du §3 sont inchangés.

## 7. Point dur : E4

Il faut un mécanisme qui rende le raisonnement correct sans interrupteur réglé effet par effet. Candidat à formuler
avant tout code : le format en fréquences présente l'indice comme un mélange de cas plutôt que comme un état unique.
À lui seul cela ne suffit pas : des projections non commutantes sur un mélange peuvent encore violer la conjonction.
C'est ici que les deux régimes du manuscrit (et K_ana) doivent produire une prédiction, ou non.

## 8. Ordre de travail

1. Vérifier les sources du §3 et du §4 sur les textes intégraux.
2. Rédiger le mode opératoire : monde synthétique, composition des états.
3. Comparer L1, L2 et C sur **E1 à E3 d'abord**, comme test de composant (§10).
4. Spécifier E5 et son critère ; puis E4 (pistes : indice en mélange ou état pur, régime analytique ou intuitif).
   L'admissibilité exige E1 à E5.

Le protocole du graphe (`Protocole_graphe_heteroassociatif.md`) est un test de composant, mené en parallèle et sans
prétention cognitive.

## 9. Étape 0 en grande dimension : close (2026-12-29)

Duel transport unitaire contre diffusif à lecture unique, clos sans préenregistrement (commit `c72a3a4`,
`Revue_protocoles_2026-12-29.md` §5, `results/explo_grande_dim_etape0.{json,png}`). La fiche « instant de lecture non
maîtrisé » est **reportée**. La priorité passe à la règle d'apprentissage (§10).

## 10. Test de composant : lecture auto-associative statique sur E1-E3 (proposition du 2026-12-29, à valider)

**Aucun code de L1, L2 ou C, aucune donnée.** R1 à R3 sont les trois temps de la règle ; E1 à E5 restent les exigences
du §3.

**Statut.** Brique en amont de E5 : W y est rempli directement par des observations statiques. Ce test est nécessaire
et non suffisant ; **aucune admissibilité cognitive ne peut en être prononcée** tant que E5 n'est pas spécifié et
tenu.

### 10.0 Monde et codage

- n = 5 attributs binaires. Monde : mélange de 4 classes latentes, P(x_j = 1 | classe) ~ Beta(0,5 ; 0,5), poids de
  classes de Dirichlet uniforme. 5000 observations x ∈ {0,1}⁵.
- Codage additif : ψ(x) = n^(−1/2)·Σ_j e_{j,x_j}, les e_{j,v} orthonormés (dimension 2n).

Faits démontrés (vérifiés numériquement ; à placer en tests avant tout code de série) :

1. ⟨ψ(x)|ψ(y)⟩ = fraction d'attributs communs ; les profils engendrent un espace de dimension n+1, pour 2ⁿ profils.
2. Le résultat ne dépend pas de la dimension d'accueil N ≥ 2n.
3. Tout est réel. Des codes à phases complexes orthonormés sont unitairement équivalents : **les phases ne jouent
   aucun rôle sur E1-E3 avec ce codage**.
4. Profils orthonormés (un vecteur par profil, dimension 2ⁿ) : les projecteurs commutent, ni effet d'ordre ni erreur
   de conjonction. La compression n+1 < 2ⁿ est ce qui rend les effets possibles.

### R1. Contraintes d'admissibilité de la règle

| | Invariant | Raison |
|---|---|---|
| I1 | poids de Hebb hermitiens (symétriques dans le cas réel), semi-définis positifs, de trace 1 | ρ est un état ; aucune divergence |
| I2 | mise à jour linéaire en ψψ†, sans itération exponentielle | la limite est le second moment, pas son seul vecteur dominant |
| I3 | les questions viennent de la mémoire apprise (§2) | aucun angle réglé à la main |
| I4 | mêmes hyperparamètres pour tous les attributs, effets et mondes | §1 |
| I5 | projecteurs de rang r ≥ 2 | en rang 1, P(B\|A) = P(A\|B) pour tout état : E3 échoue |

Rôles des objets :

- **W** : poids de Hebb, et eux seuls (W, W_j⁺, W_j⁻).
- **M** : opérateur de mémoire spatio-temporelle. **Ni appris ni lu** par cette règle.
- **Termes unitaires et dissipatifs** (e^(−iH₀t), e^(−H₀t), sauts) : absents. E1-E3 se lisent sans temps d'évolution.
  L'étape 0 portait sur la propagation et ne contraint pas cette règle.

### R2. Mise à jour et lecture

À l'observation k, ψ = ψ(x_k). Temps discret, pour tout j :

- W ← W + (ψψ† − W)/k ;
- W_j^s ← W_j^s + (ψψ† − W_j^s)/k_j^s, seulement pour s = x_kj, k_j^s comptant les observations de cette valeur.

Temps continu : dW_j^s/dt = γ(t)·1[x_j(t) = s]·(ψψ† − W_j^s).

**Question j** : D_j(λ) = W_j⁺ − λ·W_j⁻ ; Π_j = projecteur sur les r vecteurs propres de plus grandes valeurs de D_j.
La réponse « non » est I − Π_j. *Ce calcul par diagonalisation est une approximation numérique de validation (§10.5).*

| Hyperparamètre | Sens | Valeurs |
|---|---|---|
| r | rang de la question | {2, 3, 4} |
| λ | part de contraste | {0 ; 0,5} |

λ = 1 (contraste pur) est exclu de la grille par une **analyse externe**, faite sur le papier : sous indépendance des
attributs, D_j n'a qu'une valeur propre positive (§10.5 pour ce que le système peut voir localement).
Si l'écart entre la r-ième et la (r+1)-ième valeur propre est < 10⁻⁶, la question est dégénérée : item écarté et
compté.

**Indice** : une description partielle S (les trois attributs autres que F et B) : φ = |S|^(−1/2)·Σ_{j∈S} e_{j,v_j},
ψ_c = Wφ/‖Wφ‖ (un pas de rappel par la mémoire), ρ_c = ψ_c ψ_c†.

**Jugements** : P(j) = tr(Π_j ρ_c). Conjonction : projections successives, la question la plus probable d'abord,
P(F∧B) = tr(Π₂Π₁ρ_cΠ₁). Convention d'ordre à vérifier sur Busemeyer et al. 2011 (*Psychol. Rev.* 118).

**Stabilité.** W et W_j^s restent des moyennes de matrices ψψ† : spectre dans [0, 1], spectre de D_j dans [−λ, 1],
à tout k et tout N. Quand k → ∞ ils convergent vers les seconds moments du monde, avec une erreur en k^(−1/2). Avec un
pas constant η, ils fluctuent autour avec une variance d'ordre η (non retenu ici).

### R3. Protocole de validation

**Items**, définis sur les fréquences vraies du monde, jamais sur la géométrie du modèle. (F, B) parcourt les paires
ordonnées d'attributs, v les 8 descriptions.

- cible : P(F|v) ≥ 0,7 et P(B|v) ≤ 0,3 ;
- témoin : P(F|v) ≤ 0,3 et P(B|v) ≤ 0,3.

Un monde de moins de 10 cibles ou 10 témoins est retiré avant tout calcul du modèle.

**Métriques et seuils** (seuils du §3 ; précisions proposées en italique)

| Effet | Métrique par monde | Seuil |
|---|---|---|
| E1 | part des cibles avec P(F∧B) > P(B) ; part des témoins avec P(F∧B) ≤ P(B) | ≥ 0,80 **et** ≥ 0,80 |
| E2 | *médiane sur les cibles* de \|P_{F d'abord}(B) − P(B)\| ; \|q\| moyen | ≥ 0,05 ; ≤ 0,02 |
| E3 | médiane, *sur toutes les paires, état ρ = W*, de \|P(B\|A) − P(A\|B)\| | ≥ 0,05 |

Un monde est acquis s'il tient les trois ; il en faut 22 sur 30. J (§4) est mesuré et rapporté.

**Lecteurs**

| Nom | Définition |
|---|---|
| L2 | la règle ci-dessus, r ≥ 2 |
| L1 | la même, r = 1 |
| C (borne d'information, non transposable au continu) | table des fréquences des mêmes observations ; bruit de lecture d, conjonction bruitée à 2d (Costello & Watts 2017) ; biais de répétition κ : P(B oui après A) = (1−κ)·P(B\|A) + κ·1[A oui] |

Budget de réglage : deux hyperparamètres pour L2 (r, λ) et pour C (d, κ). C détient la table complète (31 réels) ; L2
détient des matrices de dimension n+1. C suppose connu tout l'espace des valeurs possibles (2⁵ − 1 fréquences) : il
borne par le haut l'information tirée des observations, mais ne se transpose pas tel quel à l'apprentissage en
continu.

**Calibrage et série** : (r, λ) et (d, κ) choisis sur les graines 9960-9962 (le plus grand nombre de critères tenus,
puis la plus petite marge manquante), gelés, puis graines 9500-9529. Si aucun (r, λ) ne tient E1-E3 au calibrage, la
règle est **rejetée** ; la grille n'est pas élargie.

**Contrôles** (un échec arrête tout ; aucun ne compte comme succès)

- profils orthonormés : les projecteurs commutent, donc ni erreur de conjonction ni effet d'ordre (les probabilités
  classiques exactes ne sont rendues que si le rang égale celui du support, pas en rang r tronqué) ;
- q = 0 à 10⁻¹² près sous L2 et L1 (identité des projecteurs) ;
- L1 : écart de E3 nul à 10⁻¹² près ;
- invariance de tous les jugements par une rotation unitaire commune des codes.

**Issues connues pour C** : avec le biais de répétition, q = 0 exactement et l'effet d'ordre vaut κ·|P(A) − P(B)| ;
E3 est tenu par toute table classique aux marges inégales. E2 et E3 ne séparent donc pas L2 de C. La séparation ne
peut venir que de E1, de E4 ou de J.

### 10.4 Points ouverts

1. **La question ouverte** : L2 donne-t-il le bon signe de E1 sur au moins 80 % des cibles **et** des témoins ? À
   traiter par une étape 0 (graines jetables, sans seuil), qui lit aussi la sensibilité à (r, λ) et à la dégénérescence.
2. Codage additif : choix de ce cahier. Un codage à termes d'interaction élargit l'espace et change les projecteurs.
3. M et les phases : leur donner un rôle demande une donnée que E1-E3 n'ont pas (ordre ou temps des observations).
4. Forme de C (biais de répétition) à vérifier sur la littérature, dont Kellen, Singmann et Batchelder 2018.
5. E4 non traité.
6. **Ce qu'un succès validerait.** M, les phases complexes, les termes unitaires et dissipatifs sont absents. Un succès
   de L2 sur E1-E3 validerait d'abord un effet de compression additive (n+1 < 2ⁿ) et de projection de rang r sur une
   mémoire auto-associative statique ; ni la dynamique hermitienne complète, ni le flux hétéro → auto (E5).

### 10.5 Validation ponctuelle et apprentissage en continu

| Élément | Dans la validation E1-E3 (approximation assumée) | En continu (à spécifier) |
|---|---|---|
| Π_j | diagonalisation exacte de D_j | r directions mises à jour à chaque observation |
| dégénérescence (écart < 10⁻⁶) | garde-fou du script contre les artefacts | **ne fait pas partie de la règle** ; remplacée par un signal local |
| codes e_{j,v} | 2n vecteurs orthonormés connus d'avance | un code attribué à la première rencontre d'une valeur |
| λ = 1 | exclu par analyse externe | le système ne voit que les quotients de ses propres directions |
| témoin C | table complète | comptage des seuls cas rencontrés |

**Esquisse de Π_j en ligne** (itération de sous-espace, dans la famille des règles d'Oja et de Sanger). Pour chaque
question, r vecteurs V_j et la fréquence courante p̂_j de la réponse « oui ». À chaque observation :

- s = 1/p̂_j si x_j = 1, et s = −λ/(1 − p̂_j) sinon ;
- V_j ← orth(V_j + η_k·s·ψ(ψ†V_j)) ; Π_j = V_j V_j†.

orth est une orthonormalisation de r vecteurs (Gram-Schmidt, soit la déflation de Sanger). En moyenne le pas suit
D_j(λ), sans jamais former D_j ni calculer son spectre. Le pas η_k décroît et doit garder I + η_k·s·ψψ† positive
(η_k < (1 − p̂_j)/λ si λ > 0). La convergence vers le sous-espace des r premiers vecteurs est attendue s'il existe un
écart spectral ; les garanties classiques portent sur des matrices positives, et le cas signé est **à vérifier**.

**Dégénérescence sans le spectre.** Deux signaux locaux :

- un vecteur de garde (r+1 directions) : comparer les quotients μ_i = v_i†D_j v_i, estimés par moyenne courante de
  s·|v_i†ψ|² ; μ_r − μ_{r+1} proche de 0 signale un rang mal défini ;
- la dérive du sous-espace entre deux instants, ‖(I − Π_j(k−m))·V_j(k)‖ : tant qu'elle reste forte, la question n'est
  pas formée.

**Ensemble des valeurs inconnu.** À une valeur nouvelle : un code neuf (orthogonal, ou quasi orthogonal en grande
dimension), puis des directions et une fréquence créées pour elle. Pour un attribut à plusieurs valeurs, la question
oppose la valeur v au reste, D_{j,v} = W_{j,v} − λ·W_{j,¬v}. La normalisation de ψ porte sur les attributs présents
dans l'observation.

**Restent ouverts** : le choix et l'adaptation de r sans connaître n ; l'oubli (pas constant) en monde non
stationnaire ; la croissance de W avec les codes. Un passage au continu aura son contrôle : en monde stationnaire, le
sous-espace en ligne rejoint celui de la diagonalisation.

### 10.6 Étape 0 : résultat négatif (2026-12-29)

`scripts/explo_composant_E1E3_etape0.py`, `docs/results/explo_composant_E1E3_etape0.json`. Exploratoire : graines jetables
1-200, 83 mondes retenus (au moins 10 cibles et 10 témoins), aucun seuil figé ; les seuils du §3 servent à décrire.

| Lecteur | E1 cibles | E1 témoins | E2 | E3 | mondes tenant E1-E3 |
|---|---|---|---|---|---|
| L1 (λ = 0,5) | 0,12 | 0,91 | 0,104 | 0,000 | 0/83 |
| L2 r = 2, λ = 0,5 | 0,13 | 0,91 | 0,059 | 0,068 | 0/83 |
| L2 r = 4, λ = 0 | 0,29 | 0,98 | 0,027 | 0,072 | 0/83 |
| L2 r = 4, λ = 0,5 | 0,33 | 0,80 | 0,073 | 0,108 | 2/83 |
| C (d = 0,05, κ = 0,2 ; choisi après coup) | 0,71 | 0,67 | 0,130 | 0,204 | 8/83 |

Sur les huit réglages de L2, 0 à 2 mondes sur 83 tiennent E1-E3. L2 r = 4, λ = 0,5 écarte 29 % des items (dégénérescence).
Les probabilités rendues suivent les fréquences (corrélation 0,77) mais sont tassées vers le haut : quand la fréquence
vraie est ≤ 0,3, P moyenne vaut 0,42 (λ = 0,5) ou 0,69 (λ = 0). Les contrôles passent.

**Décision.** Le prototype (codage additif, indice Wφ, projecteur top-r sur D_j) n'est pas retenu pour étudier E1-E3.
Pas de préenregistrement ; ni E4 ni E5 avant correction du mécanisme.

### 10.7 Périmètre du mécanisme A (2026-12-29)

Mécanisme A (prédiction en ligne d'un attribut masqué), étape 0 en **réel** : prototype minimal, **distinct du BERT
hermitien**, dont il ne reprend que ce principe. Le BERT hermitien (phases, nœuds et attention hermitiens, spectre de
cohérence) reste la cible et sera comparé sur le même protocole, à armes égales, pour séparer ce qui relève de la
prédiction masquée de ce qui relève de la structure hermitienne. Un résultat de A ne valide ni n'invalide cette
architecture : ni les phases, ni M, ni les termes unitaires et dissipatifs n'y sont testés.


### 10.8 Étape 0 du mécanisme A (2026-12-29, réel, exploratoire)

`scripts/explo_mecanisme_A_etape0.py`, `docs/results/explo_mecanisme_A_etape0.json`. 20 mondes, 8 initialisations,
100 000 observations en ligne, graines jetables, sans seuil. Pas η₀ = 0,03 (τ = 20 000) choisi sur la seule perte.

| (d, r) | perte | calibration | E1 cibles / témoins | E2 | E3 | rang effectif | mondes × init tenant E1-E3 |
|---|---|---|---|---|---|---|---|
| (4, 1) | 0,506 | 0,108 | 0,27 / 0,81 | 0,082 | 0,000 | 1,00 | 0/160 |
| (8, 1) | 0,505 | 0,103 | 0,22 / 0,86 | 0,067 | 0,000 | 1,00 | 0/160 |
| (4, 2) | 0,497 | 0,091 | 0,50 / 0,73 | 0,111 | 0,107 | 1,42 | 0/160 |
| (8, 2) | 0,491 | 0,076 | 0,25 / 0,88 | 0,047 | 0,052 | 1,46 | 0/160 |
| (16, 2) | 0,490 | 0,074 | 0,18 / 0,92 | 0,045 | 0,042 | 1,44 | 0/160 |
| (8, 4) | 0,487 | 0,069 | 0,56 / 0,77 | 0,098 | 0,119 | 2,21 | 4/160 |
| (16, 4) (perte la plus basse) | 0,485 | 0,064 | 0,28 / 0,92 | 0,040 | 0,073 | 2,33 | 0/160 |

Perte plancher (entropie vraie) : 0,4765. Témoin « oubli du contexte » : avec f et p appris, 0,38 à 0,50 / 0,83 à 0,84 ;
avec f et p vrais, 0,62 / 0,80 (2 mondes sur 20).

**Stabilité entre initialisations** (16, 4) : accord des verdicts de E1 par item 0,86 (0,74 au hasard) ; écart-type de
la part de cibles en erreur 0,08 ; corrélation de q₁ 0,57 et des recouvrements 0,61.

**Cause immédiate** (16, 4) : sur les cibles, q₁ obtenu (médiane 0,12) suit P(B|F, v) vraie (0,12 ; écart médian 0,05),
alors que q₁ > p/f = 0,19 serait nécessaire. La projection, non entraînée, se comporte à peu près comme un
conditionnement. Or l'erreur de conjonction (F lu en premier) équivaut à f·q₁ > p, avec f = P(F), p = P(B) et q₁ = P(B
après F) lus par le modèle ; si les trois valent les fréquences, f·q₁ = P(F∧B|v) ≤ p. Sur les témoins l'écart à
P(B|F, v) est plus grand (0,13). La raison de ce comportement n'est pas démontrée.

Rejouer le dépouillement et le diagnostic : `scripts/diag_mecanisme_A_etape0.py`.

*Correction (§10.9)* : « la projection se comporte comme un conditionnement » vaut en médiane pour (16, 4), pas pour (8, 4).

**Statut.** Pas de préenregistrement. Piste non close au sens du protocole : ni borne ni contre-exemple analytique.

### 10.9 Quand la projection sur F équivaut à un conditionnement (2026-12-29)

Notations : ψ l'indice, a = Π_Fψ, b = ψ − a, f = ‖a‖², p = ‖Π_Bψ‖², q₁ = ‖Π_Ba‖²/f, q₀ = ‖Π_Bb‖²/(1 − f),
I = 2⟨Π_Ba, Π_Bb⟩ = 2⟨ψ|Π_FΠ_B(I−Π_F)|ψ⟩ (réel).

**Résultats démontrés**

1. **Identité** : p = f·q₁ + (1−f)·q₀ + I.
2. **Condition exacte de E1** (F lu en premier) : avec x = ‖Π_Ba‖, y = ‖Π_Bb‖ et φ l'angle des deux images,
   **cos φ < −y/(2x)**. Il faut une interférence destructive dans le sous-espace de B : I < −(1−f)·q₀.
3. Si I = 0 (dont [Π_F, Π_B] = 0 sur ψ), alors f·q₁ ≤ p : pas d'erreur, quelles que soient les valeurs apprises.
4. **q₁ = P(B|F, v)** équivaut, à f juste, à ⟨ψ_v|Π_FΠ_BΠ_F|ψ_v⟩ = P(F∧B|v). Il exclut E1 si p est juste.
5. **Cas exact (référence, non un modèle)** : codage d'amplitude sur les profils, ψ_v = Σ_x √P(x|v)·e_x, et
   Π_j diagonal (x_j = 1). La projection est alors exactement le théorème de Bayes. Il demande la liste des profils.
6. **Avec la composition additive, projection = composition est impossible pour tout v** : si Π_F s_v est colinéaire à
   s_v + u_F pour v = {a}, {b}, {a,b}, avec u_a, u_b, u_F indépendants, les trois coefficients sont nuls. L'égalité
   avec un conditionnement par les codes ne peut être qu'approchée.

**Mesuré sur les cibles** (`scripts/diag_mecanisme_A_etape0.py`, médianes)

| | (8, 4) | (16, 4) |
|---|---|---|
| cos φ (requis : environ −0,36) | −0,47 | −0,03 |
| part des cibles sous leur seuil | 0,56 | 0,27 |
| cos² entre Π_Fψ_v et ψ_{v,F} | 0,76 | 0,72 |
| q₁ par projection / vraie P(B\|F,v) | 0,20 / 0,12 | 0,12 / 0,12 |
| écart absolu à la vraie : projection / composition | 0,099 / 0,030 | 0,053 / 0,030 |

**Lecture.** La projection n'est pas la composition. À (16, 4) les images dans B sont à peu près orthogonales (I ≈ 0) :
la lecture est alors quasi classique. À (8, 4), où 10 codes tiennent dans 8 dimensions, elle interfère et q₁ dépasse le
seuil sur 56 % des cibles. Le lien de cause entre compression et interférence n'est pas démontré : (8, 2) n'interfère
pas assez (E1 0,25).

**Pour obtenir q₁ > p/f** il faut cos φ < −y/(2x) sur les cibles et non sur les témoins. La perte n'agit sur φ
qu'indirectement. Si les états d'entraînement de B engendrent toutes les matrices symétriques de leur sous-espace (non
vérifié), la perte fixe Π_B sur ce sous-espace, codes donnés ; la liberté restante est dans les codes, dans d, r, et
dans les directions hors de ce sous-espace.

**Non démontré** : ni qu'un apprentissage sur les seules questions simples puisse donner le bon signe de I sur cibles et
témoins, ni qu'il ne le puisse pas. La piste reste ouverte.


### 10.10 Cibles contre témoins, et ce qu'une phase peut changer (2026-12-29)

`scripts/diag_mecanisme_A_etape0.py`, partie 5. Valeurs regroupées sur 20 mondes × 8 initialisations.

| (d, r) | cos φ médian cibles / témoins | erreur quand F est lu en premier, cibles / témoins | F lu en premier, cibles / témoins | séparation sur cos φ / sur la marge |
|---|---|---|---|---|
| (4, 2) | −0,55 / −0,48 | 0,50 / 0,58 | 0,98 / 0,50 | 0,56 / 0,63 |
| (8, 2) | +0,23 / +0,17 | 0,25 / 0,23 | 0,99 / 0,50 | 0,48 / 0,67 |
| (8, 4) | −0,46 / −0,36 | 0,56 / 0,48 | 0,99 / 0,50 | 0,59 / 0,74 |
| (16, 4) | −0,03 / −0,07 | 0,27 / 0,15 | 0,99 / 0,50 | 0,50 / 0,74 |

Séparation : probabilité qu'une cible ait une valeur plus basse qu'un témoin dans le même apprentissage (0,5 =
aucune).

**Lecture.** L'interférence créée à (8, 4) touche les cibles et les témoins à peu près également. L'écart d'erreur entre
eux (0,55 contre 0,24) vient surtout de l'ordre de lecture : sur les témoins, F n'est lu en premier qu'une fois sur
deux, et l'erreur est alors presque aussi fréquente que sur les cibles.

**Démontré : des phases complexes n'ajoutent aucune possibilité à ce mécanisme.** Poser x = (Re ψ, Im ψ) dans ℝ^{2d} et
W = [[Re V, −Im V], [Im V, Re V]] : ‖V†ψ‖² = ‖Wᵀx‖², les sommes de codes et les projections successives sont
conservées. Tout modèle de A en ℂ^d de rang r est un modèle réel de dimension 2d et de rang 2r, avec les mêmes f, p, q₁
et I. Le passage au complexe est une contrainte sur le réel à 2d, qui peut changer ce que l'apprentissage trouve, non ce
qui est représentable. Une phase n'apporterait une information nouvelle que si elle était apprise d'une donnée absente
de la perte actuelle (ordre ou temps).

Portée : ceci concerne le mécanisme A (projecteurs et règle de Born), non le BERT hermitien.

### 10.11 Chronos et Kairos : définition en réel et analyse à la main (2026-12-29)

**Définitions** (B. Virfollet). Chronos : horloge externe du contexte (séquence, ordre, cadencement). Kairos : horloge
interne du modèle.

- **Rotation** : ψ(t) = e^(At)ψ₀, A = −Aᵀ.
- **Mesure faible** : projection partielle, qui n'arrête pas la rotation. M_oui = αΠ + β(I−Π), M_non = βΠ + α(I−Π),
  α² = (1+ε)/2, β² = (1−ε)/2 ; ε = 1 est la mesure projective.
- **Concomitance** : le Kairos n'est pas une durée apprise, mais la phase atteinte par la rotation au moment où survient
  l'événement externe.
- A est fixé par l'apprentissage du flux (au sens de E5), sans regarder E1.
- Contrôles : dates du flux mélangées (l'effet doit disparaître) ; Kairos neutralisé (θ = 0, on retrouve A).

Elle remplace le signal « durée apprise pour Δ » de la première rédaction, qui plaçait la cause de E1 dans les
fréquences du monde.

**Précisions algébriques**

- En dimension d, A réel antisymétrique correspond à H = iA, imaginaire pur. Un H hermitien complet en dimension d est
  un A antisymétrique de dimension 2d (§10.10 vaut aussi avec le temps).
- « Une phase θ » n'existe que si A n'a qu'une fréquence. En général e^(At) en porte jusqu'à ⌊d/2⌋.
- p(θ) = x² + y² + 2xy·cos(φ+θ) avec q₁ inchangé décrit un **déphasage relatif** entre les parts F et non F. Il lui
  faut un A lié à la question F. Une rotation générale change à la fois p et la conjonction.

**Résultats.** L'erreur requise par item est « oui » au moment de la mesure, sur au moins 80 % des cibles.

1. **Déphasage relatif, instant indépendant de l'indice** (θ uniforme) : la part des instants en erreur vaut
   arccos(min(1, y/2x))/π ≤ **1/2**. Aux seuils médians mesurés à (8, 4) : environ 0,38 sur les cibles et 0,33 sur les
   témoins. La moyenne de p sur θ vaut x² + y² : en moyenne, la lecture est classique.
2. **Rotation dans un plan, F et B de rang 1** : l'erreur demande un angle dans (0, atan(2 cot γ)), modulo π ; sa part
   est **< 1/2** quel que soit γ.
3. **Latence fixe après l'indice** : θ ne dépend que de l'indice. C'est un autre état d'indice, appris ou non ; on
   retrouve un mécanisme statique.
4. **Mesure faible** (F faible, puis B) : erreur ⇔ cos(φ+θ) < −(β²x² + α²y²)/(2xy(1 − αβ)). Le seuil est −y/2x à ε = 1 et dépasse 1 en
   valeur absolue à ε = 0 (aucune erreur possible). Pour x/y ≈ 1,4 (cibles), affaiblir la mesure durcit la condition.
5. **Flux aux dates indépendantes des attributs** : P(B | faits, dates) = P(B | faits). L'apprentissage ne demande
   aucune dépendance des questions entraînées envers t ; A n'est pas contraint dans les directions qu'elles ne lisent
   pas. La phase au moment de la mesure y est alors arbitraire, non apprise.

**Réponse à la question posée.** Dans les deux cas résolus (1 et 2), avec des instants indépendants de l'indice, **la
concomitance ne peut pas atteindre en moyenne 80 % d'erreur sur les cibles**, quel que soit A appris. Elle ne sépare les groupes
que faiblement. Plus généralement, ce qui est entraîné tend vers les fréquences du monde, et ce qui ne l'est pas n'est
pas fixé par l'apprentissage : une séparation ne peut venir que du monde, d'un biais inductif ou d'une limite de
capacité.

**Non résolu** : A à plusieurs fréquences en dimension d ≥ 3 (l'état moyen dans le temps peut garder une interférence,
comme un indice mélangé statique) ; un flux où les dates dépendent des attributs. La piste n'est pas close.

### 10.12 Kairos à pulsation pilotée par la surprise : évaluation (2026-12-29, non validé)

**Proposition** (B. Virfollet). dψ/dt = ω(t)·Aψ, A = −Aᵀ, ω ≥ 0 pilotée par la surprise sur le flux Chronos ; lecture
par mesure faible au moment de l'événement. « Intellect » : ω ≈ 0 ; « cœur » : ω réactif. Gain de ω et A fixés sans
regarder E1.

**Falsifiable : oui**, si le gain est fixé par la seule prédiction. Telle quelle, elle ne répond pas aux attentes :

1. **L'ordre n'entre que par Θ = ∫ω.** Avec un seul A, les rotations commutent. Si ω est proportionnelle à la surprise
   d'un prédicteur calibré, Θ(v) = −κ·log P(v), indépendante de l'ordre et des dates : **le contrôle (a) ne fait pas
   disparaître l'effet**. (Une loi ω non linéaire dépendrait de l'ordre, par les seules fréquences.)
2. **Pas de séparation.** Avant la question, B n'est pas observé : aucune surprise ne le concerne. Sur les 20 mondes,
   −log P(v) a pour médiane 2,32 (cibles) et 2,54 (témoins) ; P(cible < témoin) médiane 0,52, de 0,31 à 0,77 selon le
   monde (`diag_mecanisme_A_etape0.py`, partie 6).
3. **La rotation est un autre état d'indice** ψ′_v = e^(AΘ(v))ψ_v (§10.11, point 3). Si les questions sont apprises sur
   ces états, elle est absorbée et la lecture est calibrée ; sinon A n'est pas appris.
4. **Une mémoire pondérée par la surprise reste cohérente** : des poids g(x) par observation définissent une loi
   P̃ ∝ g·P. Des lectures calibrées sur P̃ ne produisent pas d'erreur de conjonction.
5. **E5 non satisfait** : des rotations qui commutent ne mémorisent aucune transition.
6. **E2 menacé si la rotation continue entre les deux questions.** Sans rotation, la mesure faible garde q = 0. Avec une
   rotation aléatoire entre les questions (essai numérique, d = 8, projecteurs de rang 4), |q| médian vaut 0,02 pour un
   angle maximal de 0,1 rad et 0,10 pour 0,5 rad, contre ≤ 0,02 requis.
7. **ω = 0 redonne A** seulement avec ε = 1 ; une mesure faible diffère de A même à l'arrêt.

**Modification minimale pour que l'ordre compte** (à discuter, non testée) : un générateur A_x par valeur observée,
ψ ← e^(ω_k·A_{x_k})ψ. Les rotations ne commutent plus, le contrôle (a) devient décisif et la mémoire de transitions de
E5 a un support. Cela ne produit pas E1 à soi seul : des questions calibrées sur tous les ordres l'excluent toujours.

**Portée.** E1 à E4 ne sont pas établis pour cette loi ; aucun code de mécanisme avant qu'elle soit fixée.

### 10.13 Kairos pour E5 : un générateur par valeur observée (spécification à la main, 2026-12-29, à valider)

Aucun code de mécanisme. Une seule mémoire, M = {A_x} et W ; une seule règle de lecture (§1).

#### Objets et flux

- Chronos : épisodes (un individu) ; les valeurs observées x₁ … x_n arrivent l'une après l'autre. L'état repart de ψ₀ à
  chaque épisode (la coupure vient du flux).
- Pour chaque valeur x, créée à sa première rencontre : un plan (a_x, b_x orthonormés) et une intensité λ_x.
  A_x = λ_x·J_x, J_x = a_x b_xᵀ − b_x a_xᵀ.
- ψ_t = R_{x_t}ψ_{t−1}, R_x = I + sin(ω λ_x)·J_x + (cos(ω λ_x) − 1)·P_x, P_x = a_x a_xᵀ + b_x b_xᵀ. Forme close : aucun
  spectre.
- Kairos : ω_t = κ·s_t, s_t = −log P(x_t | ψ_{t−1}), surprise calculée avant la mise à jour. κ est fixé par la seule
  perte de prédiction. Des plans d'une valeur à l'autre ne commutent pas s'ils se coupent sans coïncider.

Un plan par valeur est une restriction (hyperparamètre). Voisin : réseaux récurrents orthogonaux (Arjovsky, Shah et
Bengio 2016, à vérifier).

#### Deux faits à connaître

1. R_y R_x − R_x R_y = ω²λ_xλ_y[J_y, J_x] + O(ω³) : **la trace de l'ordre est du second ordre en ω**. En régime calme
   la mémoire ne retient presque pas l'ordre.
2. Au premier ordre, ψ = ψ₀ + ω·Σ_x A_xψ₀ : c'est la **composition additive** du mécanisme A, à un terme commun près.
   « Intellect » est la limite commutative.

Conséquence : **ω = 0 ne redonne pas A** (tous les états valent ψ₀). La neutralisation du Kairos est la version sans
ordre, ψ = e^(ω ΣA_x)ψ₀.

#### Règle de mise à jour

À chaque observation x_t = (attribut j, valeur v), dans cet ordre :

1. **Prédire** : P(v) = ‖Π_{j,v}ψ_{t−1}‖² ; calculer s_t.
2. **Apprendre M** : un pas de gradient sur −log P(v) pour (a, b, λ) de la dernière valeur observée x_{t−1}, puis
   réorthonormalisation. Gradient tronqué à un pas : *approximation provisoire* ; les dépendances plus longues demandent
   une trace d'éligibilité.
3. **Consolider vers W** : le contexte qui a précédé v entre dans la mémoire auto-associative de cette réponse,
   W_{j,v} ← W_{j,v} + η(ψ_{t−1}ψ_{t−1}ᵀ − W_{j,v}), et W de même sans condition.
4. **Questions** : Π_{j,v} suivi en ligne à partir de W_{j,v} − λ_c·W_{j,¬v} (§10.5).
5. **Tourner** : ψ_t = R_{x_t}ψ_{t−1}.

#### « Non réductible à une moyenne statique »

Si, dans chaque épisode, l'ordre est indépendant des valeurs, W est la moyenne sur tous les ordres : une fonction du
seul ensemble des valeurs, qu'un apprenant statique muni de cet encodage obtient aussi. **E5 n'est alors pas
testable.** Le test demande des **mondes appariés** : mêmes épisodes (mêmes fréquences statiques), ordres différents.

- Contrôle (issue connue) : avec des générateurs non commutants, reconnaître dans W l'ordre vu le plus souvent est
  acquis par construction de Hebb ; une moyenne statique reste au hasard. Aucun des deux ne compte comme succès.
- Critère (**à définir**) : un invariant d'ordre tenu sur des contextes jamais rencontrés, lu par W et les mêmes
  questions, M gelée.
- Témoin à armes égales : table des précédences par paires, à budget de réels comparable.
- Contrôle par mélange des dates : les W des mondes appariés deviennent égaux.

#### E2 : pas de rotation entre deux questions

Seule une observation de Chronos fait tourner l'état. Une question, et sa réponse, n'en sont pas : entre les deux
questions d'une paire, l'état ne change que par la projection. L'égalité q = 0 reste une identité.

#### Pont vers E1

Après l'apprentissage E5, tout est gelé (M, W, κ, les questions). E1 à E3 sont lus avec la même règle : l'indice est la
suite des observations de la description, les questions sont les Π_{j,v}. **Aucune conjonction ni paire de questions
dans la perte** : q₁ n'est pas entraîné. Mesures : E1 à E3, q₁ contre P(B|F, v), cos φ, sensibilité à l'ordre de
l'indice. La calibration des questions simples est la condition de lecture. Rien ne garantit que E1 apparaisse.

#### Non établi

Que l'apprentissage garde des plans non commutants ; que la troncature à un pas suffise ; que le couplage entre
questions, états et W soit stable ; que les questions tirées de W soient calibrées (elles ne l'étaient pas avec le
codage additif, §10.6).

### 10.14 Critère de E5 à deux niveaux, et conséquences pour E1-E3 (2026-12-29, **non figé** : lecture à corriger)

**Distinction** (B. Virfollet). W (poids de Hebb) enregistre les faits attestés ; M = {A_x} porte l'hypothèse, au sens
de ce qui est posé sous les observations pour les relier. Une relation composée n'est **pas écrite** dans W.

#### Trois faits établis à la main

1. **Le produit des rotations n'implique pas la transitivité.** Pour toute lecture quadratique Q, l'écart entre « x puis
   y » et « y puis x » vaut au premier ordre non nul 2ω²ψ₀ᵀQ[A_y, A_x]ψ₀ : une forme bilinéaire **antisymétrique** en
   (A_x, A_y). De telles formes admettent des cycles (trois directions à 120° dans un plan : x avant y, y avant z, z
   avant x). Elle n'est transitive que dans un cas particulier (un rang commun à toutes les valeurs), que rien n'impose.
2. **Au second ordre, les rotations ne portent que des précédences par paires.** Les distinctions propres à trois
   éléments sont du troisième ordre en ω.
3. **W ne contient que de l'attesté, mais sa lecture répond à tout.** Une forme quadratique attribue une valeur à l'état
   d'une paire jamais vue. « Ne rien inventer » se vérifie sur les réponses, non sur ce qui a été écrit.

#### Critère

Monde : chaîne a < b < c < d < e ; seuls les épisodes de paires **adjacentes** sont observés, ordre respecté. Deux
chaînes sans lien par monde. Lecture « x précède y ? » : P(y | après x) comparée à P(x | après y), avec la règle
unique (états par M, questions tirées de W), rien n'étant écrit pendant la lecture.

| | Énoncé | Nature | Seuil provisoire |
|---|---|---|---|
| Niveau 1 | paires adjacentes, avec des valeurs intercalées jamais vues ensemble | contrôle (faits) | requis pour lire le niveau 2 |
| Niveau 2 | **paire intérieure non adjacente (b, d)** : b précède d | **critère bloquant** | juste sur ≥ 80 % des chaînes, 22 mondes sur 30 |
| Cycle | monde séparé, épisodes (x, y), (y, z), (z, x) : les trois précédences sont conservées | fidélité (départage d'un score unique) | trois sur trois, même mécanisme et mêmes hyperparamètres que la chaîne |
| Retenue | paires entre les deux chaînes : pas de préférence | rapporté | écart à comparer à celui de (b, d) |
| Neutralisation | rotations additionnées sans ordre ; mondes appariés d'ordres inversés | contrôle | hasard ; réponse inversée |

La paire (b, d) évite un biais : avec (a, c), « c est souvent second, a jamais » suffit à répondre, sans composition.
C'est le schéma classique d'inférence transitive (Bryant et Trabasso 1971, à vérifier).

**Deux régimes.** Sur la chaîne, on cherche si une transitivité **apparaît** sur (b, d). Sur le cycle, on vérifie que la
non-transitivité attestée **est préservée**.

**Témoins à armes égales.** Un score par valeur (Elo / Bradley-Terry) réussit la chaîne et ne peut avoir juste que deux
précédences sur trois dans le cycle. Une table de paires réussit le cycle et échoue sur (b, d). Une table de paires avec
recherche de chemin (lien direct, sinon le plus court chemin) réussit les deux. La conjonction écarte les deux premiers,
non le troisième. Le cycle ne porte que sur des paires observées, entraînées par la perte : il ne demande aucune
composition.

#### Défaut de la lecture (établi à la main)

Comparer P(d | après b) à P(b | après d) ne teste rien. Dans ce monde, après b vient toujours c. Avec des questions
exclusives entre valeurs, ou des questions oui/non calibrées, P(c | après b) = 1 entraîne **P(d | après b) = 0**, et de
même P(b | après d) = 0. La cible de l'apprentissage est 0 contre 0 : le signe mesuré serait celui des résidus de
convergence. (La première rédaction disait P(d | après b) non contrainte : c'est faux, sauf si les « non » ne sont
jamais appris, et une question qui répond toujours oui n'est alors pas pénalisée.)

Le niveau 1 avec valeurs intercalées n'est pas non plus acquis par construction : aucun épisode d'entraînement ne
contient d'intercalation.

**Lecture retenue, au rang de contrôle** (2026-12-29) : *enchaînement*. À partir de b, le modèle prédit la valeur
suivante, la prend pour observation **d'un nouvel épisode** (ψ₀, §10.15), et recommence ; « b précède d » si d est atteint depuis b en moins de pas que
b depuis d. Elle règle la chaîne et le cycle, mais réussit avec tout prédicteur calibré des paires : c'est la table avec
recherche de chemin. Elle serait un contrôle de la composition, non un résultat propre aux rotations.

#### E1-E3 après gel

- Les questions n'étant pas des observations, M n'agit que sur **l'état d'indice** ; q₁ reste la projection par les
  questions tirées de W. La condition de E1 est inchangée : f·q₁ > p.
- La « tension » entre interprétation et faits se mesure : q₁^W = ‖Π_BΠ_Fψ‖²/f (projection) contre
  q₁^M = ‖Π_B R_F ψ‖² (« supposer F » par rotation). La seconde est entraînée à prédire : calibrée, elle n'excède pas
  p/f. E1 ne peut venir que de la première, non entraînée.
- En petit ω, l'indice est la composition additive : comportement attendu voisin du mécanisme A, au terme commun ψ₀ près.
- E1 dépendrait de l'ordre de la description au second ordre en ω : prédiction à rapporter.

### 10.15 La règle du §10.13 sur la chaîne et le cycle : analyse avant essai (2026-12-29)

Question : la règle apprend-elle les transitions locales ? Symboles : chaque valeur v a une question oui/non Π_v tirée de
D_v = W_v − λ_c·W_¬v (§10.5). Contextes rencontrés : ψ₀ et les états s_x = R_xψ₀.

1. **Les transitions sont représentables.** Avec des s_x orthonormés et orthogonaux à ψ₀, Π_(x+1) = s_x s_xᵀ donne
   P(x+1 | x) = 1 et 0 pour les autres. Il faut d ≥ 5 (chaîne).
2. **La première valeur d'un épisode ne peut pas être calibrée.** Les vecteurs propres de D_v sont alors ψ₀ et les s_x :
   P(v | ψ₀) vaut 0 ou 1, jamais 1/4. Si elle vaut 1, la surprise est nulle, l'angle aussi, et **s_v = ψ₀** (état
   confondu, gradient nul). Dans la chaîne, le coefficient de ψ₀ est (1 − λ_c)/2 pour b, c, d, et 1 − 3λ_c/7 pour a.
3. **Une observation attendue ne fait pas tourner l'état** (ω = κ·surprise). Après b, prédire c avec certitude puis le
   réinjecter dans le même état laisse s_b : l'enchaînement prédirait c sans fin. Il repart donc de ψ₀ à chaque pas.
   Plus généralement, une observation parfaitement prévue ne laisse aucune trace.

**Prédictions** : λ_c = 0,5 : états confondus ; λ_c = 1,5 : la chaîne perd la transition a → b, le cycle non ;
λ_c = 3 : apprentissage possible. Le symbole final e n'a aucun successeur observé : sa prédiction n'est pas contrainte.

#### Essai exploratoire (`scripts/explo_kairos_E5_etape0.py`, 20 graines jetables, d = 8, 20 000 épisodes, sans seuil)

| Monde | λ_c | transitions justes | graines entièrement justes (r = 1 ; 2) | enchaînement (r = 1 ; 2) |
|---|---|---|---|---|
| chaîne | 0,5 | 0 | 0 ; 0 | 0 ; 0 |
| chaîne | 1,5 | 0,85 (a → b : 0,50 ; 0,45) | 8 ; 9 | 17 ; 20 |
| chaîne | 3 | 1,00 | 20 ; 20 | 18 ; 18 |
| cycle | 0,5 | 0,33 | 0 ; 0 | 0 ; 0 |
| cycle | 1,5 et 3 | 1,00 | 20 ; 20 | 20 ; 20 |

« Juste » : le successeur est la valeur la plus probable, au-dessus de 1/2. À λ_c = 3 sur la chaîne et à λ_c ≥ 1,5 sur
le cycle, P(successeur) = 1 et P(autres) = 0.

- **Prédictions** : λ_c = 0,5 confond les états (vérifié) ; λ_c = 3 permet l'apprentissage (vérifié) ; λ_c = 1,5 laisse
  le cycle intact (vérifié) et perd a → b **une fois sur deux**, non toujours : ψ₀ et les s_x n'y sont pas orthogonaux.
- **Calibration** : les transitions sont apprises ; la première valeur ne l'est pas (P = 0 à λ_c = 3, contre 1/4).
- **Enchaînement** : à λ_c = 3, toutes les transitions sont justes et la chaîne échoue pourtant sur 2 graines sur 20 :
  le seul chemin restant est d → e → b, par la prédiction non contrainte du symbole final. Le défaut est dans la lecture.
- **λ_c** : la borne 7/3 vient des fréquences du monde, qu'un apprenant en ligne ne connaît pas. λ_c reste un réglage.

**Portée.** Montré : la règle apprend les transitions de ces deux mondes quand λ_c est assez grand. Conditions : épisodes
de deux valeurs, d = 8, diagonalisation exacte des questions, gradient à un pas. Non testé : valeurs intercalées,
épisodes longs, rôle de la non-commutativité (l'essai ne la sollicite pas), E1 à E4.


### 10.16 Pont vers E1-E3 : analyse avant essai (2026-12-29)

Flux : un individu par épisode, ses cinq attributs dans un ordre aléatoire (indépendant des valeurs : E5 n'y est pas
testé). Symboles : les dix couples (attribut, valeur). Question de (j, v) : D = W_(j,v) − λ_c·W_(j,¬v). Après
apprentissage, tout est gelé ; l'indice est la suite des trois valeurs, lue dans ses six ordres.

1. **λ_c ≥ 1 est nécessaire.** ψ₀ précède une valeur aussi souvent que l'autre : son coefficient dans D est
   proportionnel à 1 − λ_c. Si λ_c < 1, les deux réponses valent 1 sur ψ₀, la surprise est nulle et le premier pas ne
   tourne pas (états confondus, §10.15). À λ_c = 1, les deux sous-espaces d'un attribut sont orthogonaux.
2. **Condition de lecture** : les questions simples doivent être calibrées. Référence sans information : répondre la
   fréquence marginale. Si la mémoire ne fait pas mieux, les lectures E1 à E3 ne disent rien.
3. **E1** : la condition reste f·q₁ > p ; q₁ n'est pas entraîné. L'issue n'est pas déductible à la main.
4. **Ordre** : il n'entre qu'au second ordre en ω (§10.13) ; la sensibilité à l'ordre de l'indice est rapportée.

Approximations provisoires du script : diagonalisation exacte, questions rafraîchies tous les 50 pas, d et r fixés.

### 10.17 Pont vers E1-E3 : résultat (2026-12-29, exploratoire, 20 mondes × 4 initialisations)

`scripts/explo_kairos_pont_E1E3.py`, `scripts/diag_kairos_pont_E1E3.py`, résultats dans `docs/results/`.

**La condition de lecture n'est pas remplie** (§10.16, point 2). Erreur moyenne sur P(j = 1 | trois valeurs) :

| Lecture | erreur |
|---|---|
| fréquence marginale (sans information) | 0,199 |
| règle du §10.13, λ_c = 1 | 0,186 à 0,200 |
| règle du §10.13, λ_c = 2 | 0,32 à 0,42 (les réponses s'éteignent) |
| mêmes états, questions apprises par gradient (diagnostic) | 0,136 à 0,174 |
| mécanisme A (§10.7), pour repère | 0,064 à 0,108 |

E1 à E3 ne sont donc pas interprétés. Pour trace, à λ_c = 1 : E1 0,14-0,18 sur les cibles et 0,66-0,74 sur les témoins,
aucune des 320 lectures ne tenant les deux seuils. q = 0 reste une identité.

**Cause, partiellement isolée.** Les questions tirées de W perdent de l'information (le gradient lit mieux les mêmes
états), mais elles ne sont pas seules en cause : les états restent loin du repère. La dépendance à l'ordre (dispersion
de p d'environ 0,05) ne suffit pas à expliquer l'écart. Les intensités des rotations augmentent bien pendant
l'apprentissage. **Non séparé** : la composition par rotations elle-même, et l'apprentissage à un seul pas. Le
diagnostic n'a qu'un réglage (pas, rang, un sous-espace par attribut). La piste n'est pas close.


### 10.18 Diagnostic : rotations et questions apprises ensemble par gradient (2026-12-29)

**Instrument, non candidat** : perte exacte sur la population (fréquences vraies, tous les ordres), rétropropagation sur
toute la séquence, Adam ; ni en ligne ni local. Une question par attribut (un sous-espace de rang r), comme le
mécanisme A. Quatre bras, mêmes mondes, mêmes réglages :

| Bras | État après une suite de valeurs | Rôle |
|---|---|---|
| additif | somme normalisée de codes | **contrôle** : doit approcher le mécanisme A, sinon l'instrument est en cause |
| plan + surprise | un plan par valeur, angle = surprise × intensité | la composition du §10.13 |
| plan, angle fixe | idem sans surprise | sépare le rôle de la surprise |
| rotation complète | e^(A_x) antisymétrique quelconque | sépare la restriction à un plan |

Lecture fixée avant l'essai (B. Virfollet) : erreur vers 0,07, les rotations portent l'information et la règle locale est
à changer ; vers 0,15, le réglage des rotations est en cause.

#### Résultat (20 mondes × 4 initialisations, 3000 itérations)

Erreur moyenne sur P(j = 1 | trois valeurs), réponse moyennée sur les six ordres ; entre parenthèses, la perte sur les
contextes non vides (minimum exact : 0,4765).

| d, r | additif (contrôle) | plan + surprise | plan, angle fixe | rotation complète |
|---|---|---|---|---|
| 8, 1 | 0,239 (0,754) | 0,114 (0,528) | 0,099 (0,530) | 0,237 (0,784) |
| 8, 2 | 0,048 (0,4809) | 0,036 (0,4798) | 0,033 (0,4787) | 0,022 (0,4777) |
| 16, 2 | 0,045 (0,4805) | 0,034 (0,4795) | 0,031 (0,4784) | 0,018 (0,4773) |
| 16, 4 | 0,027 (0,4776) | 0,020 (0,4777) | 0,018 (0,4771) | 0,006 (0,4766) |

**Verdict** (r ≥ 2) : l'erreur descend sous 0,07. **Les rotations à un plan par valeur peuvent porter l'information** ;
c'est la façon de les apprendre qui est à changer. Elles font au moins aussi bien que les codes additifs.

- Le contrôle additif (0,027 à 0,048) fait mieux que le mécanisme A (0,064 à 0,108) : une part de l'écart de A venait
  de son apprentissage en ligne, non de ses codes.
- **r = 1 ne conclut pas** : la rotation complète y échoue alors qu'elle contient le plan, ce qui désigne
  l'optimisation, non la capacité.
- La surprise n'apporte rien ici (ordre sans information) et accroît la dépendance à l'ordre.
- **Non séparé** : dans la règle locale, les parts des questions tirées de W, du gradient à un pas et du flux en ligne.
- E1 à E3 ne sont pas lus sur ces mémoires.

### 10.19 E1 à E3 sur les mémoires calibrées et gelées (2026-12-30, instrument)

`scripts/diag_kairos_bptt_E1E3.py`, `docs/results/diag_kairos_bptt_E1E3.json`. Mémoires du §10.18 réapprises à
l'identique (écart de calibration nul sur les 16 configurations). 20 mondes × 4 initialisations.

Configurations calibrées (r ≥ 2, quatre bras, trois tailles) :

| Mesure | valeur | requis |
|---|---|---|
| E1, cibles en erreur | 0,32 à 0,44 | ≥ 0,80 |
| E1, témoins sans erreur | 0,82 à 0,89 | ≥ 0,80 |
| lectures tenant les deux seuils de E1 | 0 à 3 sur 80 | |
| E2, écart d'ordre médian ; q | 0,038 à 0,053 ; nul (identité) | ≥ 0,05 ; ≤ 0,02 |
| E3 | 0,03 à 0,08 | ≥ 0,05 |
| q₁ sur les cibles | 0,13 à 0,16 (P(B \| F, v) : 0,12 ; P(B \| F) : 0,23) | |
| cos φ cibles / témoins | −0,18 à +0,08 / −0,14 à +0,19 | |

**E1 n'apparaît pas.** Une meilleure calibration ne l'amène pas (rotation complète 16, 4 : erreur 0,006, E1 0,44).
La projection se comporte près du conditionnement : q₁ est proche de P(B | F, v), et l'erreur de conjonction demande
q₁ > p/f.

**J.** Entre un tiers et la moitié des erreurs surviennent avec un effet d'ordre inférieur à 0,05. Comme
conj ≤ P_(F d'abord)(B), leur ampleur est alors elle aussi inférieure à 0,05.

**Repère d'oubli du contexte.** Avec f et p du modèle et q₁ = P(B | F) vraie : cibles 0,56 à 0,62, témoins 0,80 à 0,82.
Négliger le contexte ne suffit donc pas non plus à tenir 0,80 sur ces mondes (cf. §10.10).

**Portée.** Montré : les solutions calibrées atteintes par gradient ne produisent pas E1 au seuil, avec une lecture par
projections successives sur un indice statique. Non montré : que toute mémoire calibrée l'exclue. La perte ne fixe pas
q₁, et une règle locale pourrait atteindre d'autres solutions ; rien ici n'indique qu'elle le ferait dans le bon sens.


### 10.20 Rotations et algèbre de Boole : analyse à la main, avant mesure (2026-12-30)

Deux objets distincts. Les **R_x** (une par valeur observée) composent l'état : elles disent comment des indices
s'accumulent. Les **Π_j** sont les questions : ce sont elles, les propositions. L'algèbre de Boole porte sur les secondes.

#### Questions

1. Des projecteurs engendrent une algèbre de Boole **si et seulement s'ils commutent**. Alors conjonction, distributivité
   et probabilité totale tiennent pour tout état : conj ≤ p, **donc pas de E1, quels que soient les A_x et ω**.
2. Borne. Avec a = Π_Fψ, b = ψ − a, le terme d'interférence vaut I = 2⟨Π_F ψ, [Π_F, Π_B] b⟩. Une erreur (F d'abord) exige
   I < −‖Π_B b‖², donc **‖[Π_F, Π_B]‖ > ‖Π_B b‖² / (2·√(f(1 − f)))**.

#### Accumulation des indices

3. Un postérieur bayésien est insensible à l'ordre des observations et idempotent (observer deux fois x n'apprend rien).
   C'est à cela qu'il faut comparer [R_x, R_y], non à la logique des propositions.
4. **R_x² = R_x entraîne R_x = I** (R_x inversible) : ‖R_x²ψ₀ − R_xψ₀‖ = ‖R_xψ₀ − ψ₀‖ exactement. Cette distance n'est
   que le déplacement produit par x ; ce qui se mesure est l'effet de la répétition **sur les réponses**.
5. ω → 0 rend tout commutatif parce que rien ne bouge : les états se confondent avec ψ₀ et l'information disparaît.
   Ce n'est pas une limite classique utile. Des rotations non petites peuvent commuter (plans orthogonaux).
6. Le codage additif normalisé est commutatif et, pour une valeur seule répétée, idempotent. Il donne pourtant le même E1
   que les rotations (§10.19) : la non-commutativité des observations n'est pas la source des erreurs mesurées.

#### Substitution

7. R_z R_y R_x = R_z R_T R_x comme opérateurs entraîne R_y = R_T. Sur l'état, l'égalité de R_zR_yψ et R_zR_Tψ équivaut à
   celle de R_yψ et R_Tψ (isométrie) ; et deux états égaux le restent après toute suite. Deux états proches donnent des
   réponses proches. La réciproque est fausse : **des réponses égales à une question n'entraînent rien pour les suivantes**.
8. **Ces mémoires ne permettent pas de tester une séquence inédite** : la perte du §10.18 parcourt tous les contextes
   ordonnés jusqu'à quatre valeurs. Le test de substitution décrit la fonction apprise, non sa généralisation.
9. Avec la surprise, l'angle dépend de l'état : x n'agit plus comme un opérateur fixe, et les points 4 et 7 ne
   s'appliquent pas à ce bras. Une observation certaine n'y tourne plus rien (idempotence retrouvée dans ce seul cas).

E4 (format en fréquences) n'est pas la même question que la limite booléenne ; des questions qui commutent en seraient un
mécanisme possible, s'il est déclenché par le format sans changer de paramètres.

#### Résultats (12 configurations calibrées, 20 mondes × 4 initialisations)

`scripts/diag_kairos_bptt_algebre.py`, `docs/results/diag_kairos_bptt_algebre.json`. Médianes sur les 80 mémoires ;
étendue sur les configurations.

| Mesure | rotations fixes (plan_fixe, complete) | plan_surprise | additif |
|---|---|---|---|
| ‖[A_x, A_y]‖ / (‖A_x‖·‖A_y‖) | 0,34–0,47 | 0,37–0,48 | 0 |
| ‖[Π_F, Π_B]‖ (maximum possible 0,5) | 0,41–0,48 | 0,42–0,48 | 0,42–0,48 |
| ordre de deux observations : écart des réponses | 0,003–0,014 | 0,014–0,022 | 0 |
| répétition : écart des réponses | 0,08–0,09 | 0,06–0,07 | 0 |
| substitution : ‖écart après z − écart avant z‖ | 0 | 0,07 | 0,45–0,47 |
| substitution : corrélation avec les écarts vrais | 0,98–0,999 | 0,97–0,99 | 0,96–0,99 |

- **Commutateurs.** Les questions sont loin de commuter : pas d'algèbre de Boole sur [Π_F, Π_B]. La borne est respectée
  sur tous les items en erreur (vérification d'un fait démontré). Le commutateur est plus grand sur les items en erreur
  que sur les autres de 0,07 au plus, et de 0,004 au plus en taille (16, 4), cibles comme témoins.
- **Ordre.** Des générateurs non commutatifs donnent un effet d'ordre faible sur les réponses (complete 16, 4 : 0,003 ;
  calcul bayésien : 0).
- **Répétition.** Pour les rotations fixes, le déplacement d'état égale exactement celui de x (point 4). Les réponses
  changent de 0,06 à 0,09 à la seconde occurrence (bayésien : 0) ; la seconde surprise vaut 0,75–0,78 de la première.
- **Substitution.** Isométrie vérifiée pour les rotations fixes. Les écarts de réponses (0,16–0,17 en moyenne) suivent les
  écarts vrais (0,17) ; tous ces contextes figuraient dans la perte (point 8).

**Verdict.** La limite booléenne est écartée : sur ces mémoires, l'absence de E1 ne vient pas d'une commutation des
questions.

### 10.21 Diagnostic du banc E1 : que demandent les cibles ? (2026-12-30, fréquences vraies, sans modèle)

`scripts/diag_cibles_E1.py`, `docs/results/diag_cibles_E1.json`. Cibles actuelles : P(F | v) ≥ 0,7 et P(B | v) ≤ 0,3.

| Critère appliqué à l'item | cibles (20 mondes ; 83 mondes) | témoins |
|---|---|---|
| oubli du contexte : f·P(B \| F) > p | 0,64 ; 0,64 | 0,19 ; 0,17 |
| représentativité : P(v \| F, B) > P(v \| B) | 0,82 ; 0,81 | 0,23 ; 0,26 |
| les deux | 0,50 ; 0,51 | 0,04 ; 0,04 |
| F favorise B : P(B \| F) > P(B) | 0,28 ; 0,30 | 0,71 ; 0,70 |

- **Oubli.** Il ne porte que sur les deux tiers des cibles (médiane par monde 0,67, de 0,05 à 0,86 sur 20 mondes) : la
  référence d'oubli ne peut pas atteindre 0,80 sur ce banc. Filtrer les cibles par cette condition la porte à 1 **par
  construction** : c'est un contrôle, jamais un succès.
- **Représentativité.** Au sens de la vraisemblance, v est plus typique de « F et B » que de B sur 0,81 des cibles : la
  tension de type Linda est présente dans la plupart des items. Lue ainsi, elle tient les deux seuils de 0,80 dans 8
  mondes sur 20 (24 sur 83). Ce n'est pas la lecture projective.
- **Taille après filtrage sur l'oubli** (83 mondes) : 75 gardent au moins 5 cibles et 5 témoins sans oubli, 52 au moins 10.
- **Pour une lecture qui conditionne (q₁ = P(B | F, v)), aucun filtrage n'amène E1** : f·q₁ = P(F et B | v) ≤ p.

#### E1 des mémoires gelées sur les classes du banc

`scripts/diag_kairos_bptt_E1_filtre.py`, `docs/results/diag_kairos_bptt_E1_filtre.json` (12 configurations calibrées,
points de reprise relus, rien de réappris). Part des items en erreur de conjonction.

| Items | modèle | référence d'oubli (f, p du modèle ; P(B \| F) vraie) |
|---|---|---|
| cibles avec oubli | 0,43–0,54 | 0,83–0,99 |
| cibles sans oubli | 0,13–0,26 | 0,01–0,10 |
| témoins avec oubli | 0,45–0,66 | 0,79–0,97 |
| témoins sans oubli | 0,02–0,07 | 0,01–0,04 |

Les deux seuils (cibles avec oubli ≥ 0,80, témoins sans oubli ≥ 0,80) sont tenus par 0 à 9 lectures sur 72.

**Verdict.** Filtrer le banc retire son plafond et ne fait pas apparaître E1 : sur les items où la référence d'oubli
dépasse 0,80, le modèle reste à 0,43–0,54. Les deux limites sont distinctes, celle du banc et celle de la lecture.
Les erreurs du modèle suivent la condition d'oubli plus que l'étiquette cible ou témoin.

### 10.22 Options pour E1 : comparaison à la main et renormalisation locale (2026-12-30, sans code)

#### Comparaison A / B et quaternions

Notations : c = P(F | B, v), g = P(F | B).

| Signal | part maximale des cibles en erreur | mondes avec cibles ≥ 0,80 (critère : 22 sur 30) |
|---|---|---|
| A : oubli partiel, q₁ = (1−λ)·P(B \| F, v) + λ·P(B \| F) | 0,64 | 5/20 ; 19/83 |
| B : confirmation, c > g | 0,82 | 12/20 ; 52/83 |

- **A, écartée.** f·q₁ > p exige f·P(B | F) > p, quel que soit λ. Un q₁ indépendant du contexte demande
  Π_F Π_B Π_F = s·Π_F ; à rangs égaux, P(B\|A) = P(A\|B) = s : E3 disparaît à la limite.
- **B.** score(H) = P(H | v)·[P(v | H)]^α : l'erreur apparaît si c^(1+α) > g^α, donc seulement si c > g. Les deux seuils
  ne sont tenus que dans 8 mondes sur 20 (24 sur 83). Cette formule à α fini est la nôtre ; Tentori, Crupi et Russo
  (2013, *J. Exp. Psychol. Gen.* 142) soutiennent la confirmation inductive, dont le signe (c > g) est la limite α → ∞.
- **Moyenne de f et p** : erreur sur toutes les cibles, mais sur environ la moitié des témoins. Écartée.
- **Quaternions, clos pour E1.** (H^d, rang r) est un cas particulier de (R^4d, rang 4r) sous contrainte de symétrie ;
  même règle de Born. Le modèle réel (16, 4) contient le cas quaternionique (4, 1).

#### Renormalisation locale : quelles quantités ?

R(H | v) = P(H | v)/P(H) = P(v | H)/P(v), donc R(F∧B | v)/R(B | v) = c/g : P(v), Ω et une table des paires
disparaissent. Il ne faut que la conditionnelle de F sachant B, dans l'état du contexte et dans un état de référence :

c = ‖Π_F Π_B ψ_v‖² / ‖Π_B ψ_v‖²,  g = Tr(Π_F Π_B ρ Π_B) / Tr(Π_B ρ).

| Référence | g | remarque |
|---|---|---|
| ψ₀ | ‖Π_F Π_B ψ₀‖²/‖Π_B ψ₀‖² | ψ₀ n'est calibré que pour les questions simples (bras à rotations ; non défini en additif) ; le conditionnement à ψ₀ n'est contraint par rien |
| ρ = W (retenue) | p_W(F \| B) | moyenne courante d×d (§10.13). Probabilité totale : g = P(F \| B) si les lectures séquentielles sont calibrées contexte par contexte. C'est exactement la quantité lue par E3 |

- **Stockage** : n projecteurs et W. Rien ne croît avec le nombre de cas ni avec n². Une fréquence courante par question
  simple suffirait à p̂_B ; aucune n'est nécessaire avec ρ = W.
- **Correction (§10.23).** Les écarts cités ci-dessous sont des écarts de moyennes ; item par item, l'erreur est bien plus
  grande.
- **Viabilité, conditionnelle.** Elle suppose que la projection séquentielle conditionne. §10.19 (F d'abord, contextes de
  3 valeurs) : écarts moyens de 0,01 à 0,09 avec P(B | F, v). L'ordre B d'abord, g sur W et l'erreur par item ne sont pas
  mesurés ; le signe de c − g sera instable quand c ≈ g.

#### Unité du modèle

Mêmes objets (Π, ψ_v, W) et même opération (projection puis lecture) que E2 et E3 : le signal compare la conditionnelle
dans l'état à la conditionnelle dans la mémoire. E2, QQ et E3 sont inchangés. **La règle de décision, elle, est nouvelle**
: la comparaison d'une hypothèse à sa conjonction n'est plus « conj > p ». Unité de la représentation, non de la règle de
lecture. Un α fini serait un paramètre à fixer hors de E1 ; la version sans paramètre est α → ∞ (la probabilité c ne joue
alors plus que par son écart à g).

#### E4 : l'effacement n'est pas automatique

| Présentation | effet sur le signal |
|---|---|
| Population sans description (enquête de santé de Tversky et Kahneman, p. 308-309) | ρ = W : c = g, aucune erreur, sans interrupteur. Mais la version en pourcentages n'a pas non plus de v : B ne produit pas les 65 % d'erreurs observées (25 % en fréquences) |
| « 100 personnes correspondant à la description » | ρ_v est un mélange de compléments de v ; la lecture est linéaire en ρ, donc c(ρ_v) = c(v) : **le signal persiste** |
| Comptage cas par cas | la part des cas F∧B ne dépasse pas celle des cas B : aucune erreur, mais parce que la question fait lire un compte et non un score. C'est un choix de règle selon le format |

Hypothèse possible, non retenue en l'état : α proportionnel à la pureté Tr(ρ²) de l'indice (1 pour ψ_v, environ 1/N pour
N cas distincts orthogonaux). Elle évite l'interrupteur et prédit des taux intermédiaires pour les petits N, mais demande
un α fini et une forme posée pour obtenir E4. **E4 reste ouvert pour B.**

#### Proposition de révision des items (NON VALIDÉE, figée avant tout essai si validée)

Source : Tversky et Kahneman (1983, *Psychol. Rev.* 90), p. 296 : un attribut est représentatif d'une classe « if the
relative frequency of this attribute is much higher in that class than in a relevant reference class » ; p. 297 : la
description de Linda est construite représentative de F et non représentative de B. Traduction, référence = population :

| | représentativité | ordre des constituants |
|---|---|---|
| cible | P(v \| F) ≥ κ·P(v) **et** P(v \| B) ≤ P(v)/κ | P(F \| v) > P(B \| v) |
| témoin | P(v \| F) ≤ P(v) **et** P(v \| B) ≤ P(v)/κ | aucun |

- κ = 1,5 proposé ; « much higher » n'est pas chiffré par la source : c'est un choix.
- La définition porte sur les marginales P(v | F) ; le signal B sur P(v | F, B) contre P(v | B). Elles sont corrélées,
  non identiques.
- Filtre de monde inchangé (au moins 10 cibles et 10 témoins), compté avant tout calcul de signal ou de modèle. Seuils
  inchangés. Les résultats sur l'ancien banc restent publiés.
- Ni les effectifs ni les taux de passage de cette proposition n'ont été calculés.
- Avec la lecture projective, les témoins à P(F | v) ≤ P(B | v) ne peuvent pas être en erreur (B est lue d'abord).

**Défaut constaté après essai (§10.24).** Ignorer B (P(F | v) comparé à P(F)) donne 1,00 et 1,00 par construction : les
taux E1 bruts sur ces items ne montrent pas qu'une lecture conditionne sur B.

### 10.23 E1 sur les items révisés, mémoires gelées (2026-12-30)

Définition du §10.22 validée par Bertrand avec κ = 1,5, figée avant tout calcul. Rien de réappris.
`scripts/diag_kairos_bptt_E1_confirmation.py`, `docs/results/diag_kairos_bptt_E1_confirmation.json`. Lecture figée avant
essai : c = P(F | B) lu sur ψ_v (B d'abord, moyenne sur les 6 ordres), g sur W ; « F et B » préféré si c > g.

**Banc.** 55 mondes sur 200 retenus (médianes : 13 cibles, 23 témoins) ; 15 des 20 mondes des mémoires (15 et 23).

**Référence exacte** (fréquences vraies) : cibles en erreur 0,92, témoins sans erreur 0,82 ; les deux seuils dans
**29 mondes sur 55** (0,53 ; cibles seules 50, témoins seuls 31), et 9 sur 15. Le critère de 22 sur 30 (0,73) n'est pas
atteint même par un lecteur exact : les témoins limitent.

**Mémoires** (12 configurations, 60 lectures monde × initialisation chacune)

| Lecture | cibles en erreur | témoins sans erreur | lectures tenant les deux |
|---|---|---|---|
| confirmation par projection (§10.22) | 0,56–0,70 | 0,58–0,74 | 0–10 |
| référence exacte | 0,93 | 0,80 | 36 |
| ancienne lecture projective (contrôle) | 0,17–0,32 | 0,70–0,80 | 0–1 |

Par item, |c − c_vrai| = 0,23–0,30 et |g − g_vrai| = 0,12–0,15 ; accord avec la référence 0,58–0,70.

**E2, E3.** La lecture de E2 et E3 n'a pas changé. Sur les nouvelles cibles, écart marginal médian 0,042–0,060 (seuil 0,05,
tenu par 21 à 43 lectures sur 60) ; q ≈ 10⁻¹⁵. E3 ne dépend pas des items : 0,025–0,077.

#### Diagnostic ajouté après ces résultats : d'où vient l'erreur sur c ?

`scripts/diag_kairos_bptt_E1_conditionnement.py`, `docs/results/diag_kairos_bptt_E1_conditionnement.json`. Mêmes
mémoires, items et règle ; B est supposé en appliquant sa rotation apprise au lieu de projeter.

| | projeter Π_B | observer B (rotation) |
|---|---|---|
| \|c − c_vrai\| | 0,23–0,30 | 0,03–0,11 |
| cibles en erreur / témoins sans erreur | 0,56–0,70 / 0,58–0,74 | 0,94–0,97 / 0,79–0,86 |
| lectures tenant les deux (sur 60) | 0–10 | 29–44 |
| accord avec la référence | 0,58–0,70 | 0,86–0,98 |

- **Cause.** La projection Π_B ne conditionne pas item par item (ordre B d'abord). Hypothèse non testée : B étant peu représenté dans l'état, la direction projetée est instable.
  La perte du §10.18 ne contraint que les réponses après observation, jamais un état projeté.
- **Portée.** Choisi après coup : c'est un diagnostic, non un résultat de E1. Les états v puis B figuraient dans la perte :
  il lit une fréquence apprise, sans généralisation. La lecture par rotation n'est plus l'opération de E2 et E3.

### 10.24 Projeter ou simuler : analyse à la main (2026-12-30, sans code)

#### Défaut du banc révisé

Ignorer B, c'est-à-dire comparer c = P(F | v) à g = P(F), donne 1,00 sur les cibles et 1,00 sur les témoins **par
construction** (cible : P(F | v) ≥ 1,5·P(F) ; témoin : P(F | v) ≤ P(F)). C'est mieux que la référence exacte
(0,92–0,93 ; 0,80–0,82). La définition proposée au §10.22 contient un séparateur marginal : un taux E1 élevé sur ce
banc ne montre pas qu'une lecture conditionne sur B. Seuls les items **discriminants** le montrent (cibles où c ≤ g,
environ 0,07 ; témoins où c > g, environ 0,20) : ignorer B y obtient 0.

#### Trois opérations

| Opération | déclencheur | modifie l'état | propriété |
|---|---|---|---|
| lire ‖Π_j ψ‖² | évaluation sans réponse | non | |
| répondre : ψ → Π_j ψ normé | question posée et répondue | oui | idempotente |
| observer ou supposer : ψ → R_x ψ | information donnée | oui | réversible, non idempotente |

#### Conséquences de la distinction

- **E1.** La conjonction écrite avec R vaut p·‖Π_F R_B ψ‖² ≤ p : **jamais d'erreur**. Avec Π : 0,17–0,32. E1 ne vient ni
  de Π ni de R, mais de la règle de décision c > g (§10.22), troisième ingrédient, qui choisit de supposer B.
- **E2.** QQ est une identité de deux projecteurs : conservée tant que répondre est Π. Si Π conditionnait exactement,
  P_{F d'abord}(B) = P(F)·P(B | F) + P(¬F)·P(B | ¬F) = P(B) : l'écart d'ordre serait nul. **E2 exige que Π ne conditionne
  pas.** Remplacer Π par R après une réponse, avec un R calibré, supprime E2 et ne garantit plus QQ hors calibration.
  L'erreur de 0,23–0,30 n'est donc pas à corriger sur Π.
- **E3.** Lu sur W par Π : inchangé. Lu sur R_B ψ₀ : il devient la non-réciprocité bayésienne (taux de base inégaux), que
  donne toute table de fréquences. La référence g (W ou R_B ψ₀) est à figer.
- **E5.** L'enchaînement (§10.14, contrôle) est déjà la composition : une lecture choisit le symbole, R l'applique. La
  distinction ne change ni le critère ni la lecture des questions tirées de W.
- **Unité.** La règle « question → Π, information → R » est unique et déclenchée par la tâche pour E2, E3 et E5. Pour E1
  elle ne suffit pas : B n'est pas donné dans la question.
- **Comparateur.** Table de fréquences et règle c > g : 0,93 ; 0,80. Par cette voie, les projecteurs n'ajoutent rien à
  E1 ; leur apport propre reste E2 et QQ.

#### Pourquoi 0,94–0,97 et 0,79–0,86

- Sur les 15 mondes des mémoires, la référence exacte tient les deux seuils dans 9 (36 lectures sur 60) ; les 29 sur 55
  portent sur d'autres graines.
- La mieux calibrée (complete 16, 4 ; erreur sur c 0,026) coïncide presque avec la référence : 0,95 ; 0,82 ; 36/60.
- Des configurations moins bien calibrées la dépassent (jusqu'à 44/60). Un bruit symétrique rapprocherait les deux taux
  de 0,5 ; les voir monter indique un écart orienté. **Hypothèse non vérifiée** : un conditionnement incomplet sur B tire c
  vers P(F | v), donc vers l'étiquette de l'item. Ce dépassement ne serait pas un mérite.

#### Test proposé (non lancé)

Question ouverte : R_B conditionne-t-elle dans des contextes jamais appris ?

- **Retrait.** Mémoires neuves (les gelées restent intactes). Pour chaque monde, des ensembles {v, B} tirés d'avance sont
  retirés de la perte au niveau 4. Correction (§10.25) : la case (v, B, F) reste observée par d'autres contextes.
- **Lecture figée.** c = ‖Π_F R_B ψ_v‖², g = ‖Π_F R_B ψ₀‖² ; la projection est lue à côté.
- **Comparateurs à information égale.** Maximum d'entropie ajusté sur les fréquences vues (il n'ignore que l'interaction
  d'ordre 5) ; « ignorer B », c = P(F | v).
- **Critères.** Erreur |c − P(F | v, B)| sur les ensembles retirés ; accord avec la référence **sur les items
  discriminants**. Les taux E1 bruts sont rapportés, non retenus comme critère.
- **Mondes.** Graines retenues non encore utilisées (40 des 55), régime exploratoire ; seuils figés au préenregistrement
  seulement ensuite.
- **Ce que la structure impose déjà.** ψ(v, B) = R_B ψ_v : la réponse sur un ensemble retiré est fixée par une rotation
  apprise ailleurs. Une isométrie ne peut ni rapprocher ni écarter les états selon v, ce qu'un conditionnement fait en
  général : la réussite n'est pas acquise.

### 10.25 R_B hors apprentissage : protocole (écrit avant tout calcul)

Validé par Bertrand. `scripts/diag_kairos_horsdist.py`. Régime exploratoire.

**Correction du §10.24.** Retirer le contexte {v, B} ne retire pas P(F | v, B) : la case (v, B, F) est observée par
d'autres contextes de 4 valeurs (v et F, question sur B). Le maximum d'entropie y vaut alors la valeur exacte. D'où deux
régimes :

| Régime | retiré de la perte | ce que le test demande | maximum d'entropie |
|---|---|---|---|
| partiel (validé) | 20 des 80 ensembles de 4 valeurs, tirés par monde (graine 10 000 + monde) | composer R_B avec un contexte jamais présenté | exact |
| total (ajouté) | tous les contextes de 4 valeurs | extrapoler à une 4ᵉ observation ; aucune case d'ordre 5 n'est vue | interaction d'ordre 5 nulle |

- **Mondes** : les 40 graines retenues par les items révisés et non encore utilisées, 2 initialisations ; les 12
  configurations calibrées.
- **Lecture figée** : c = ‖Π_F ψ‖² après v (6 ordres, moyenne) puis B ; g = ‖Π_F R_B ψ₀‖² ; « F et B » si c > g.
  Contrôle : c et g par projection (§10.22).
- **Comparateurs** : maximum d'entropie sur les mêmes fréquences (IPF) ; ignorer B.
- **Critères** : erreur |c − P(F | v, B)| sur les combinaisons retirées ; accord avec la référence sur les seuls items
  divergents (ignorer B y vaut 0, le hasard 0,5, la référence 1). Piste viable si l'accord dépasse nettement 0,5 sur les
  cibles **et** sur les témoins. Les taux E1 bruts sont informatifs.

#### Cadre « réorientation réversible » et prédictions (écrit pendant le calcul, avant lecture des résultats)

- **Isométrie, précision du §10.24.** c(v) = ⟨ψ_v, R_Bᵀ Π_F R_B ψ_v⟩ est la lecture d'un autre projecteur : les écarts
  lus peuvent différer des écarts de P(F | v). La contrainte est la borne |c(v) − c(v′)| ≤ (1 − ⟨ψ_v, ψ_v′⟩²)^½ ; des
  états assez séparés la satisfont. L'isométrie seule n'interdit pas le conditionnement sur un nombre fini de contextes.
- **Mélanges.** Sur ρ = Σ w_v ψ_v ψ_vᵀ, la lecture après R_B donne Σ w_v c(v) ; conditionner donne
  Σ w_v P(B | v) c(v) / Σ w_v P(B | v). Une rotation ne repondère pas les composantes : elle ne sélectionne pas.
- **Rang.** Pour une rotation d'un seul plan, R_Bᵀ Π_F R_B − Π_F est de rang au plus 4. La rotation complète n'a pas cette
  limite. Sur les contextes appris (§10.23, taille 16, 4) : erreur sur c 0,026 (complète), 0,062 (plan).
- **Prédictions.** (1) partiel : erreur sur les retirés proche de celle des appris ; (2) total : erreur plus grande ;
  (3) rotation complète meilleure que plan ; (4) le bras additif, qui n'est pas une rotation, est le témoin du cadre :
  s'il fait aussi bien, la réversibilité n'est pas ce qui produit le résultat.
- **Comparateur à classes cachées (ajouté à la demande de Bertrand, défini avant lecture des résultats ; lancé après le
  run).** `scripts/diag_kairos_horsdist_classes.py` : mélange de K classes ajusté sur les mêmes fréquences que le maximum
  d'entropie. K = 4 connaît la forme du monde (borne, non comparateur à information égale) ; K = 8 ignore le nombre de
  classes.

### 10.26 E5 révisé : ce qui écrit dans W (2026-12-30, formulation validée par Bertrand, critère non figé)

**Formulation antérieure** (2026-12-29) : « M capte les transitions et l'ordre temporel ; des invariants en sont extraits
et consolidés dans W, sans que W soit rempli directement par des observations statiques indépendantes. » Elle laissait
une déduction écrire des faits.

**Formulation retenue** (révisée le 2026-12-30). Apprendre d'un flux vécu. **Rien ne s'inscrit dans W sans son origine**,
physique, émotionnelle ou intellectuelle. Une croyance peut s'y inscrire, mais **jamais sous la marque de ce qui a été
perçu**. **M** porte les transitions et les invariants supposés.

**Formulation validée plus tôt le même jour, remplacée** : « W n'enregistre que ce qui est arrivé. M porte les transitions
et les invariants supposés, que l'intelligence peut enrichir hors du vécu. Aucune supposition n'écrit dans W. »

| Régime | poids d'écriture dans W |
|---|---|
| 1. supposition, récit (R aller-retour) | jamais sous la marque « perçu » ; inscription possible sous la marque « intellectuelle », poids à fixer |
| 2. vécu et attendu (surprise ≈ 0) | poids de base w₀ |
| 3. vécu et surprenant | w₀ + β·s, s = −log P |

Les poids des régimes 2 et 3 portent sur les traces perçues. Le rejeu (sommeil) conserve la marque d'origine de la trace.

**Critères.** Niveau 1 (faits, contrôle) et niveau 2 (paire (b, d), lue sans écrire, bloquant) : §10.14, lecture du niveau 2
toujours à corriger. Ajout : **test unitaire**, une suite quelconque de suppositions laisse les traces perçues
inchangées (à écrire avec la règle d'écriture, qui n'est pas encore implémentée).

**Deux conséquences, établies à la main.**

- Avec β > 0, W ne donne plus exactement les fréquences : elle surpondère le rare. Pour une observation de probabilité
  0,9, avec β = w₀, la fréquence écrite est 0,75. E3 et les questions tirées de W lisent cette W. β/w₀ est à fixer
  avant essai, sans regarder E1-E4.
- Dans un monde stationnaire, une fois les prédictions stables, s ne dépend plus que de la fréquence : le poids de l'ordre
  sur W s'efface avec la longueur du flux. Il pèse pendant l'apprentissage et après un changement du monde.

**À fixer** : β/w₀ ; au rejeu, poids repris du moment vécu (non recalculé) et nombre de rejeux ; poids des croyances
(confiance accordée au récit, besoin touché) ; ce que lisent E3 et les questions (traces perçues seules, ou tout W).

#### Critique ouverte (B. Virfollet) : la valence manque

s = −log P n'a pas de signe : déception et bonne surprise de même probabilité écrivent le même poids. Un poids signé
w = w₀ + β₊·s (mieux qu'attendu) ou w₀ + β₋·s (pire qu'attendu) demande une **valeur** des issues, que la description du
monde ne donne pas. La littérature n'oriente pas le signe de façon uniforme : négativité de l'impact (Baumeister et al.
2001, *Rev. Gen. Psychol.* 5) ; mise à jour plus forte pour les nouvelles favorables sur soi (Sharot, Korn et Dolan 2011,
*Nat. Neurosci.* 14) et pour les résultats meilleurs qu'attendu dans une tâche de choix (Lefebvre et al. 2017, *Nat. Hum.
Behav.* 1). Références identifiées, textes non relus. Deux places possibles : dans l'écriture de W (les fréquences crues
sont alors déformées) ou dans la décision (fréquences intactes, choix déplacés). Non tranché ; β₊ et β₋ à ne pas régler
sur un effet visé.

#### Résultats (2026-12-30)

`docs/results/diag_kairos_horsdist.json` (24 entraînements : 12 configurations × 2 régimes, 40 mondes neufs, 2
initialisations) et `diag_kairos_horsdist_classes.json`. Divergents : accord avec la référence, cibles / témoins.

| Lecture (régime total) | erreur sur c | divergents |
|---|---|---|
| classes cachées, K = 4 (borne) | 0,005 | 0,94 / 0,97 |
| classes cachées, K = 8 | 0,010 | 0,89 / 0,97 |
| maximum d'entropie | 0,022 | 0,91 / 0,91 |
| rotation complète (16, 4) | 0,066 | 0,69 / 0,64 |
| rotation complète (16, 2) ; (8, 2) | 0,087 ; 0,085 | 0,73 / 0,50 ; 0,64 / 0,59 |
| rotation d'un plan (6 configurations) | 0,075–0,125 | 0,41–0,61 / 0,44–0,61 |
| additif (3 configurations) | 0,085–0,119 | 0,26–0,39 / 0,59–0,60 |
| ignorer B | 0,171 | 0 / 0 |
| projection (12 configurations) | 0,26–0,31 | 0,35–0,62 |

- **Critère.** Rotation complète (16, 4), moyenne des deux côtés 0,67 (intervalle à 95 % par rééchantillonnage des
  mondes : 0,57–0,76) ; (16, 2) 0,62 ; (8, 2) 0,61 ; plan_surprise (16, 4) 0,51 ; additif 0,49. « Nettement au-dessus de
  0,5 » n'était pas chiffré : signal réel et modeste, piste non validée. La moyenne et les intervalles sont ajoutés après
  coup ; 12 configurations lues, sans correction de multiplicité.
- **Régime partiel** (rotation complète 16, 4) : erreur sur c 0,028 sur les combinaisons apprises, 0,050 sur les
  retirées ; divergents retirés 0,61 / 0,76 (18 et 80 items seulement). Maximum d'entropie exact ; classes cachées
  0,001–0,002.
- **Prédictions.** Erreur plus grande en régime total : tenue. Complète meilleure que plan : tenue, de peu. Erreur sur les
  retirés proche de celle des appris : non tenue pour la meilleure configuration. Additif : proche en erreur, au hasard
  sur les divergents ; la rotation complète fait ce que l'addition ne fait pas.
- **E1 bruts** (information) : 0,89–0,97 / 0,80–0,91 pour les rotations et l'additif, contre 1,00 / 1,00 pour
  « ignorer B ».
- **Instrument.** La première perte du comparateur à classes cachées était biaisée en régime partiel (cases retenues
  comptées en nombre inégal ; écart d'ajustement 0,027). Corrigée et régime partiel relancé ; le régime total n'était pas
  touché.
- **Lecture.** Le bon invariant retrouve ce qui n'a jamais été observé (0,005) : l'information est dans les fréquences
  d'ordre 4. R_B en tire une partie, non l'essentiel.


### 10.27 Critère E1 sur les items divergents (2026-12-31, validé)

**Définitions.** Référence exacte : oui si c = P(F|B,v) > g = P(F|B). « Ignorer B » : oui si P(F|v) > P(F). Un item est
**divergent** si les deux réponses diffèrent, **convergent** sinon. S_div : moyenne des taux d'accord avec la référence
sur les cibles divergentes et sur les témoins divergents. S_conv : même moyenne sur les convergents.

**Admissibilité (seuil bloquant).** Borne basse à 95 % (rééchantillonnage des mondes) > 0,50 pour S_div **et** pour
S_conv : le mécanisme bat le hasard des deux côtés, ce qu'aucun recopiage ou inversion d'« ignorer B » ne permet.

**Qualité (mesure continue, non bloquante).** Les scores eux-mêmes, situés face à 0,75 (mi-chemin), au maximum d'entropie
et aux classes cachées.

La condition sur les convergents est nécessaire : la règle inverse d'« ignorer B » obtient 1,00 sur les divergents. Toute
règle qui ne fait que recopier ou inverser « ignorer B » a S_div = 1 − S_conv et ne peut pas tenir les deux.

| Contrôle obligatoire (fréquences vraies, 40 mondes du §10.25) | S_div | S_conv |
|---|---|---|
| référence exacte | 1,00 | 1,00 |
| ignorer B | 0,00 | 1,00 |
| inverse d'ignorer B | 1,00 | 0,00 |
| toujours oui ; hasard | 0,50 | 0,50 |
| P(F\|v) > P(F\|B) | 0,25 | 0,98 |
| P(F\|v) > 0,5 | 0,27 | 0,85 |
| P(F\|v) > P(B\|v) | 0,42 | 0,71 |

Un contrôle qui ne redonne pas sa valeur signale un défaut de l'instrument.

**Effectifs.** Les 40 mondes donnent 47 cibles divergentes (médiane 1 par monde, 23 mondes avec au moins une de chaque
côté) et 168 témoins divergents : un score par monde n'est pas exploitable. Les items sont donc **mis en commun**, avec
au moins 100 divergents de chaque côté (environ 85 mondes retenus). Pour E1, cela remplace la règle « 22 graines sur 30 ».

**Information seulement** : E1 brut (signe cibles / témoins), erreur sur c.

**Connu au moment du choix** (S_div du §10.25 : classes cachées 0,96, maximum d'entropie 0,91, rotation complète 0,67 ;
S_conv non calculé sur les modèles). L'évaluation se fait sur des mondes neufs, avec une configuration principale désignée
avant le run.

**Portée.** Le critère prend la confirmation pour comportement cible, contre la représentativité ; le monde étant
synthétique, aucune donnée humaine ne porte sur ces items. E4, défini comme une réduction de l'erreur E1, sera à
reformuler à son étape.

### 10.28 Spécification minimale du §10.26 : valence contextuelle (2026-12-31, validée)

*Depuis le 2026-12-31 : la pondération β·s est la variante « surprise-trace » (§11.3) ; β unique pour tous les effets
(§11.2), ce qui annule « E1 évalué avec β = 0 » ci-dessous.*

**Mémoire.** Chaque trace garde son observation x, son origine, son contexte d'écriture C et son poids. Le rejeu conserve
les quatre. Une relecture ne réécrit jamais une trace.

| Origine | Ce qui s'y inscrit | Poids écrit |
|---|---|---|
| p, perçu (physique) | l'observation vécue | w₀ + β·s, s = −log P |
| e, émotionnel | x vécu, quand δ_C(x) ≠ 0 | β₊·max(δ_C, 0) + β₋·max(−δ_C, 0) |
| i, intellectuel | une supposition ou une inférence **adoptée** | w_b |

Une supposition non adoptée n'écrit rien.

**Valence.** Elle n'est pas une propriété de la trace : c'est la lecture de x depuis un contexte, sur **toutes** les
mémoires. Un contexte désigne des attributs avec une valeur voulue et un niveau exigé a_C ; r_C(x) est la fraction
satisfaite ; δ_C(x) = r_C(x) − a_C. Relire sous un autre contexte C' produit une seconde lecture δ_C'(x), à côté de la
première. Le contexte est donné dans les tests ; son apprentissage (l'ego mobile) est laissé ouvert. Le corps est un
contexte à consignes données. Par défaut β₊ = β₋ ; variante séparée β₋ > β₊.

**Lecture.** Factuelle (A, défaut) : traces p, sans valence. Située (B, depuis C') : p + e + i avec δ_C'. La façon dont
δ_C' module la réponse, et le rôle de la valence comme signal d'erreur sur i (troisième facteur), relèvent de l'étape 3.

**Fréquences.** Avec β > 0, p apprend q ∝ p·(w₀ + β·s) et non les fréquences du monde. ~~E1 (§10.27) est évalué avec
β = 0 ; β > 0 est une variante rapportée.~~ *(Annulé le 2026-12-31 : un seul β pour E1 à E5, §11.2.)*

**Deux erreurs distinctes.** L'écart à la prédiction dit que le réel dit non ; la valence dit que le point de vue présent
n'est pas servi. Les deux peuvent orienter la recherche ; seule la première juge de la justesse.

**Tests unitaires (contrôles, jamais comptés comme succès).**

1. *Invariance* : après des suppositions et des écritures d'origine e ou i, la lecture A est identique au bit près.
2. *Non-vacuité* : une observation vécue change A ; une croyance adoptée change B et pas A ; une supposition non adoptée
   ne change ni A ni B.
3. *Rejeu* : une trace rejouée garde son origine, son contexte et son poids.
4. *Neutralité* : avec β = 0, w_b = 0, β₊ = β₋, un seul attribut voulu et a = 0,5, B donne les mêmes fréquences que A.
5. *Relecture* : il existe x, C, C' tels que δ_C(x) > 0 > δ_C'(x) ; après relecture sous C', les traces sont inchangées.

**Critère.** Les tests 1 et 5 sont des exigences bloquantes d'architecture, acquises par construction si les origines sont
séparées. Le critère ouvert de E5 reste le niveau 2 (§10.14), à figer avec la règle d'apprentissage.

**Contrainte transmise à l'étape 3.** La structure lue en A est apprise sur p seul, y compris si des causes cachées sont
partagées entre origines.

### 10.29 Témoin classique : causes cachées et questions qui modifient l'état (2026-12-31)

*Reclassé le 2026-12-31 (§11.4) : ce modèle est un **témoin classique**, non le modèle candidat. Sa modulation de η par
la surprise est la variante « surprise-pas » (§11.3). Le « R » de cette section est la lecture sans écriture, non la
supposition (§11.1).*

#### Ce qui produit E2, à la main

L'acte d'interroger modifie l'état. **Toute modification ne convient pas** : si la réponse est seulement ajoutée aux
indices par conditionnement de Bayes sur les causes, P(A puis B) = P(B puis A) = P(A, B) et l'ordre ne change rien.

Il faut un terme qui ne soit pas un conditionnement : la trace de la réponse précédente dans le contexte. Pour la seconde
question (distincte de la première), avec une probabilité r on reprend la réponse précédente, avec une probabilité q on
prend son opposé, sinon on lit les causes conditionnées par la première réponse. Avec p_A, p_B les marginales :

- effet d'ordre sur B : r·(p_A − p_B) + q·(1 − p_A − p_B), non nul en général ;
- désaccord P(Ao Bn) + P(An Bo) = (1 − r − q)·[P(A¬B) + P(¬AB)] + q, symétrique en A et B : **égalité QQ exacte**, si r et
  q ne dépendent pas de l'ordre de la paire ;
- A, B, puis A de nouveau : la réponse à A est dans les indices, elle est redonnée (**réplicabilité**).

Antécédents : des modèles classiques à répétition de choix donnent l'égalité QQ sans paramètre ajusté (Kellen et al.
2018, *Decision*) ; les modèles quantiques usuels ne tiennent pas ensemble effet d'ordre et réplicabilité (Khrennikov,
Basieva, Dzhafarov et Busemeyer 2014, *PLoS ONE* 9). Les deux lus en résumé.

**Statut.** E2 **reste un critère d'acceptation** (§3, bloquant) : la solution doit le tenir, écart de marginale et
égalité QQ compris. Pour la solution étudiée ici, il est acquis par construction : c'est un contrôle, qui ne compte pas
comme résultat scientifique. r et q ne sont contraints par aucune fréquence du monde ; leurs valeurs sont déclarées, et
l'écart obtenu en dépend. Piste : les déduire de la mémoire (proximité des profils de A et B sur les causes) et les
confronter à des données humaines.

#### Architecture

| Élément | Contenu | Modifié par |
|---|---|---|
| W, structure | θ_kj = P(x_j = 1 \| cause k) | les observations perçues seules |
| W, poids par origine | π_k^p, π_k^e, π_k^i | les traces de chaque origine |
| état courant | indices établis, contexte C, dernière réponse | chaque question posée (Π) |

- **Π (se poser la question)** : répondre, puis ajouter la réponse aux indices et à la trace du contexte. N'écrit pas dans p.
- **R (supposer)** : lire sans rien ajouter. Ni effet d'ordre, ni trace.
- **Kairos** : écrit dans W une observation vécue, avec son origine et son contexte (§10.28).
- **E1** : c = P(F \| B, v) contre g = P(F \| B), lus sur les causes ; r et q n'y entrent pas.

#### Règle d'apprentissage

K_max = 12 causes, au-dessus du K du monde ; les causes inutiles gardent un poids proche de 0. Pour chaque
observation : r_k ∝ π_k·P(x \| θ_k) (compétition), θ_kj ← θ_kj + η·r_k·(x_j − θ_kj), π_k ← π_k + η·(r_k − π_k). Apprentissage
en ligne, sans table ni spectre. Troisième facteur : la surprise module η sur le perçu ; la valence sur π^e et π^i.

#### Mondes

n = **8** attributs (au lieu de 5) : à n = 5, une table de 32 fréquences suffit et coûte moins de paramètres que les
causes. K tiré entre 3 et 8, inconnu de la règle ; quelques paires d'attributs dépendantes à l'intérieur des causes ;
changement de monde au milieu du flux.
Les items E1 gardent leur forme : v désigne 3 attributs connus parmi les 6 autres, les 3 restants sont inconnus (moyennés).
Les effectifs d'items divergents sont à recompter sur ces mondes avant tout apprentissage.

#### Contrôles et critères

*Contrôles* : égalité QQ, réplicabilité, tests du §10.28, récupération d'un monde de la forme exacte de la règle.

*Critères* (η réglé sur des mondes de calibrage) :

1. E1 après la phase stable : admissibilité et qualité du §10.27.
2. Combinaisons jamais observées : erreur sur c plus faible qu'un modèle log-linéaire d'ordre 3 appris en ligne sur le
   même flux (92 paramètres, contre 107 pour les causes).
3. Après le changement : η modulé par la surprise récupère en moins d'observations qu'un η constant réglé.

Une table de fréquences avec oubli est rapportée comme repère (connaissance globale, hors modèle).

#### Recompte du banc à 8 attributs (2026-12-31, fréquences vraies, sans modèle)

`scripts/banc_E1_n8.py`, `docs/results/banc_E1_n8.json`, 200 mondes (graines 30001-30200), 0,3 s pour les effectifs.
Dépendances : dans chaque cause, 2 paires disjointes, marginales conservées, intensité uniforme entre 0,3 et 0,8 de la
borne, signe tiré au sort. Ces valeurs sont des choix de ce banc.

| Items | total | médiane par monde | min – max |
|---|---|---|---|
| cibles divergentes | 5 237 | 18 | 0 – 184 |
| cibles convergentes | 55 839 | 252 | 12 – 1 011 |
| témoins divergents | 40 545 | 194 | 15 – 448 |
| témoins convergents | 156 362 | 762 | 208 – 1 982 |

Les 200 mondes sont retenus (≥ 10 cibles et ≥ 10 témoins) ; 181 ont au moins un divergent de chaque côté. Le minimum de
100 divergents par côté est atteint dès 4 mondes : le nombre de mondes sera fixé par la précision du rééchantillonnage
et non par ce minimum.

| Raccourci | S_div | S_conv |
|---|---|---|
| P(F\|v) > P(B\|v) | 0,41 | 0,67 |
| P(F\|v) > P(F\|B) | 0,14 | 0,97 |
| P(F\|v) > 0,5 | 0,23 | 0,82 |
| toujours oui | 0,50 | 0,50 |

Aucun ne dépasse 0,50 des deux côtés. Ces graines ont été regardées : l'évaluation se fera sur d'autres. Le changement
de monde en cours de flux n'intervient pas dans ce recompte.

## 11. Décisions de la séparation (2026-12-31, validées)

### 11.1 Six événements

| Événement | État courant | Écriture en mémoire |
|---|---|---|
| lire | inchangé | aucune |
| supposer | copie hypothétique, jetée | aucune |
| répondre | réponse ajoutée, marquée « répondue » | aucune |
| adopter | inchangé | origine intellectuelle |
| observer (vécu) | observation ajoutée | perçu, et émotionnel si la valence n'est pas nulle |
| rejouer | inchangé | origine conservée |

Correction de vocabulaire : au §10.24, « observer ou supposer » réunit sous R deux événements distincts ; au §10.29,
« R » désigne « lire ». Le mot « Kairos » a trois sens (§10.11 : phase atteinte à l'événement ; §10.13 : angle
proportionnel à la surprise ; §10.29 : écriture d'une observation vécue). Le Cahier ne l'emploie pas.

### 11.2 Un seul β

La pondération par la surprise, quand un modèle en a une, a la même valeur pour E1 à E5. Son coût éventuel sur E1 fait
partie du résultat.

### 11.3 Deux variantes de la surprise

| Variante | Où agit la surprise s | Ce qui reste | Sections |
|---|---|---|---|
| **surprise-trace** | poids de la trace, w₀ + β·s | le poids est gardé avec la trace et repris au rejeu | §10.26, §10.28 |
| **surprise-pas** | pas d'apprentissage η(s) de l'observation courante | rien n'est gardé avec la trace | §10.29 |

Les deux déforment les fréquences apprises d'un monde stationnaire : à l'équilibre, chaque observation compte en
proportion de p·f(s).

**Antécédents** (recherche dans les autres branches et dans ce journal).

- Branche **locale** `dev/k-ana-faible-transfert-unitaire` (non poussée), `scripts/spike_holographic_novelty.py`, commits
  `b495dba` et `664b9ac` (2026-10-28) : écriture η = max(η_min, (1 − F)^p), F = recouvrement entre la prédiction de la
  mémoire et l'observation (proposition de Gémini). C'est une variante surprise-pas. Sur une trajectoire à un rebond :
  le maximum de η localise le rebond ; **sans plancher η_min le régime stable cesse d'être écrit** (fidélité en vol libre
  tardif −0,05 et 0,46, contre 0,78 et 0,76 avec η_min = 0,01) ; une mémoire muette au point de lecture avait été comptée
  comme surprise maximale (corrigé). La nouveauté comptée par répétition (poids 1/compteur) échoue : elle privilégie le
  premier instant de chaque régime.
- Même branche, 2026-10-29 : la surprise en marche avant ne permet pas de choisir un pivot de rétrodiction.
- §10.12 : une mémoire pondérée par la surprise définit une loi g·P cohérente, sans erreur de conjonction.
- §10.19 et §10.25 : sur des mondes stationnaires où l'ordre n'informe pas, un angle piloté par la surprise n'apporte
  rien.

### 11.4 Statut du §10.29

Témoin classique. Il ne contient ni mémoire spatio-temporelle M, ni dynamique unitaire ou dissipative. S'il passe toute la
liste E1 à E5, la liste ne distingue pas un modèle hermitien d'un modèle classique, et un critère qui les distingue sera à
ajouter par révision datée.

### 11.5 Portée des énoncés sur les phases

- §10.0 : « les phases ne jouent aucun rôle » vaut pour le codage additif à codes orthonormés, statique.
- §10.10 et §10.11 : des projecteurs, la règle de Born et une évolution unitaire en ℂ^d se réécrivent dans ℝ^{2d} : à
  dimension doublée, le complexe n'ajoute rien de représentable. Cela ne dit rien d'une comparaison à nombre de paramètres
  égal, de ce que l'apprentissage trouve sous contrainte de structure, ni de la partie dissipative de M, que A = −Aᵀ ne
  contient pas.

### 11.6 Invariants I1 à I5

Ils contraignent la famille à projecteurs du §10 et restent dans ce journal. I1 a été reformulé en poids hermitiens.

## 12. Une règle de lecture unique pour E1 et son garde-fou ? (2026-12-31, à la main)

**Question.** Une règle répond « oui » à « X plus probable que Y ? » si s(X′) > s(Y′), où X′ et Y′ sont les options privées
de leur partie commune C. Le score s d'un reste Z ne dépend que de P(Z | C, v) = p et de P(Z | C) = π ; un reste vide a un
score fixe τ. Cette règle peut-elle être exacte à la fois sur la conjonction (confirmation) et sur le garde-fou
(probabilité) ?

**Non.** Garde-fou (B contre F, C vide) : s(p, π_B) > s(q, π_F) équivaut à p > q quels que soient π_B et π_F ; donc s ne
dépend que de p : s = h(p), h croissante. Conjonction (F et B contre B, C = B) : il faut h(p) > τ si et seulement si
p > π. Le membre de gauche ne dépend pas de π : contradiction.

**Portée.**
- Montré : aucun score calculé option par option à partir des deux fréquences n'est exact sur les deux références.
- Conditions : reste vide à score fixe ; s fonction de (p, π) seuls.
- Non couvert : (a) un niveau de comparaison qui dépend de l'autre option, c'est-à-dire un aiguillage selon l'inclusion,
  donc un contrôle au sens du §3 ; (b) un score qui dépend de tout l'état, par exemple la projection successive
  ‖Π_B Π_F ψ_v‖² contre ‖Π_B ψ_v‖², qui est une règle unique mais n'est pas tenue d'être exacte. Les seuils du Cahier
  (> 0,50) n'exigent pas l'exactitude.

**Conséquence.** Le témoin à causes cachées n'obtient E1 et le garde-fou que par aiguillage : contrôle. Pour une famille
à projections, la question reste ouverte et se mesure : marginales calibrées, le garde-fou est presque acquis, et E1 dépend
de ce que la projection successive fait de B (le défaut « ignorer B », §10.24).

## 13. Témoins classiques en ligne sur le banc à 8 attributs (2026-12-31, exploratoire)

`scripts/temoin_causes_E1.py` ; `docs/results/temoin_causes_{calibrage,evaluation}.jsonl`, `temoin_causes_resume.json`.
Deux phases de 20 000 observations (le second monde est entièrement retiré au sort). Réglages choisis par modèle sur les
mondes 40001-40010 (KL moyenne sur tout le flux) ; mesures sur les mondes 41001-41040, graines jetables. Lecture de E1 et
du garde-fou par aiguillage : **contrôle** (§12), seule la précision des estimations est lue.

**Fin de la phase stable** (items mis en commun ; entre crochets, borne basse à 95 %).

| Modèle | KL | erreur sur c | S_div | S_conv | garde-fou div / conv | E3 |
|---|---|---|---|---|---|---|
| causes (107) | 0,079 | 0,077 | 0,67 [0,62] | 0,94 | 0,89 / 0,93 | 0,189 |
| causes, pas modulé par la surprise | 0,082 | 0,075 | 0,68 [0,62] | 0,94 | 0,89 / 0,93 | 0,184 |
| log-linéaire d'ordre 3 (92) | 0,068 | 0,081 | 0,50 [0,44] | 0,96 | 0,92 / 0,95 | 0,189 |
| table avec oubli (repère) | 0,095 | 0,079 | 0,79 [0,75] | 0,90 | 0,92 / 0,96 | 0,199 |

**Critère 2, combinaisons jamais observées** (v et B jamais vus ensemble ; définition fixée ici). Erreur sur c, causes
moins log-linéaire, par monde : à 500 observations −0,015 [−0,028 ; −0,003] ; à 2 000, −0,045 [−0,068 ; −0,022] ; à
20 000, −0,011 [−0,085 ; +0,062], 6 mondes seulement en ont encore. Les causes généralisent mieux tôt dans le flux, alors
que le log-linéaire a la plus petite KL globale à la fin.

**Critère 3, surprise : pas d'avantage.** KL moyenne après le changement, surprise moins constant : +0,002
[−0,006 ; +0,013] ; récupération 28/40 contre 29/40.
- *Cause.* La surprise, rapportée à sa moyenne glissante, vaut 1,29 sur les 100 premières observations du nouveau monde,
  puis 1,08 et 1,03 ; d'une observation à l'autre, elle varie de 0,33. Avec le γ = 0,25 retenu, le gain du pas vaut au plus
  quelques pour cent ; un γ plus grand amplifie davantage le bruit que le signal.
- *Portée.* Vaut pour cette formule (une observation contre une moyenne sur environ 100). Non testé : un détecteur qui
  compare une moyenne courte à une moyenne longue.

**E1.** Les causes et la table passent le seuil, le log-linéaire non ; la table, la plus simple, estime le mieux les
divergents. Avec une règle de lecture déclarée, E1 mesure la précision d'estimation et ne distingue pas les modèles par
leur structure. Non diagnostiqué : l'écart de S_div entre causes et table.

**Non testé** : E2 (règle de répétition non codée, acquise par construction), E4 (contrôle), E5 (le témoin ne représente
aucun ordre), origines et valence (flux perçu seul).

## 14. Lectures de E1 sur les fréquences vraies : projection idéalisée et règle à un paramètre (2026-12-31)

`scripts/diag_lectures_E1.py`, `docs/results/diag_lectures_E1.json` ; 200 mondes déjà regardés, sans modèle.

**Projection successive idéalisée** (« oui » si P(F|v)·q₁ > P(B|v), q₁ entre P(B|F,v) et P(B|F)). S_div ≤ 0,50 pour tout λ :
famille non admissible. Non couvert : un q₁ hors de cet intervalle, que des interférences peuvent produire.

**Règle unique** : score(X) = P(X|v) / P(X)^α, la même pour les deux options, sans retrait de partie commune. Elle répond
« oui » à la conjonction si c > g^α. α = 0 : probabilité ; α = 1 : confirmation (exacte sur E1, garde-fou nul). C'est la
famille du §10.22, P(H|v)·P(v|H)^α reparamétrée, relue avec le critère et le banc actuels.

| α | E1 divergents | E1 convergents | garde-fou divergents |
|---|---|---|---|
| 0,2 | 0,52 | 0,62 | 0,84 |
| 0,3 | 0,53 | 0,69 | 0,75 |
| 0,4 | 0,56 | 0,76 | 0,66 |
| 0,5 | 0,59 | 0,82 | 0,56 |

Pour α de 0,2 à 0,5, les bornes basses dépassent 0,50 partout (garde-fou convergents : 1,00). À α = 0,1, la marge est
quasi nulle. E3 : score(B|A)/score(A|B) = [P(B)/P(A)]^(1−α), la non-réciprocité subsiste pour α < 1.

**Correction des §12 et §13.** « Le témoin n'obtient E1 et le garde-fou que par aiguillage » est faux : il peut employer
cette règle unique. Le théorème du §12 tient (aucune règle de ce type n'est **exacte** sur les deux), mais les seuils ne
demandent pas l'exactitude. E1 et son garde-fou ne sont donc pas bloquants, et ne séparent pas non plus les structures :
tout système qui estime P(X|v) et P(X) y accède.

**Limites.** α est un paramètre libre, vu ici sur les fréquences vraies ; il serait à fixer avant une évaluation sur des
mondes neufs. La marge est faible : quand α monte, E1 s'améliore et le garde-fou se dégrade. Qualité loin de 0,75 sur les
divergents.

## 15. E5 : comment lire « b précède d » ? (2026-12-31, à la main)

**Contraintes.** E5 exige que rien ne s'inscrive sans son origine : une relation composée ne s'écrit donc pas en
mémoire, elle se calcule à la lecture. Une lecture du pas immédiat ne compose rien (§10.14 : 0 contre 0).

**Lecture.** Partant de b, supposer l'élément suivant, puis le suivant (événement « supposer » : copie jetée, rien
d'écrit) : S(b, d) = Σ_k γ^k · P(d au k-ième pas | b), 0 < γ < 1. « b précède d » si S(b, d) > S(d, b). Avec un T
attesté (compté ; zéro pour le jamais vu) :
- **chaîne** : S(b, d) = γ² et S(d, b) = 0 : juste pour tout γ ;
- **cycle** x → y → z → x : S(x, y) / S(y, x) = 1/γ : les trois précédences sont conservées ;
- **chaînes sans lien** : 0 et 0, aucune préférence ;
- **embranchements inégaux** (x → y avec probabilité p, sinon ailleurs ; y → z → x) : S(x, y)/S(y, x) = p/γ. La
  précédence attestée est **renversée si γ > p** ;
- **mémoire bruitée** (transition résiduelle ε entre éléments jamais liés) : il faut γ > ε, sinon le bruit à un pas
  l'emporte sur la chaîne à deux pas.

**Conséquence.** Sur la chaîne et le cycle, cette lecture réussit avec toute mémoire qui compte les transitions : c'est la
table avec recherche de chemin du §10.14. La composition seule est un **contrôle**, non un critère discriminant.

**Ce qui peut discriminer : l'effet de distance.** Dans l'inférence transitive, l'exactitude monte en général avec la
distance entre les deux éléments (revue : Jensen, Terrace et Ferrera 2019, *Frontiers in Neuroscience* 13 ; lue en
résumé, à vérifier). La recherche de chemin prédit l'inverse (γ^k décroît). Un score par valeur le produit mais échoue au
cycle. Exiger **ensemble** l'effet de distance (chaîne de 7, paires intérieures) et le cycle écarte les deux témoins.

**Existence d'une règle unique** (candidate, non testée). V(x) = Σ_y S(x, y), et
D(b, d) = [S(b, d) − S(d, b)] + [V(b) − V(d)]. Sur la chaîne, avec m successeurs après d et k = distance,
D = γ^k + γ^(m+1) + … + γ^(m+k), qui croît avec k si γ^(m+1) > 1 − γ. Sur le cycle pur, les V sont égaux et D garde
l'ordre attesté. γ est un paramètre libre ; la somme des deux termes est un choix posé pour ce besoin ; embranchements et
bruit non examinés pour D.

**Proposition pour le Cahier** (à valider) : E5 composition = lecture par suppositions successives, sans écriture ;
chaîne et cycle en contrôles ; critère = effet de distance sur la chaîne de 7 **avec** le cycle conservé.

## 16. Que fait chaque effet quand K_ana monte ? (2026-12-31, à la main)

K_ana (manuscrit, §5) est la pression qui pousse à trancher : très faible, rien ne se cristallise ; très forte, les
catégories se figent. **Identification proposée** (Strate 2) : à chaque pas de supposition, on tranche au lieu de
continuer avec une probabilité qui croît avec K_ana. Le γ du §15 est la probabilité de continuer : γ = e^(−K_ana).

**E5 : la direction se déduit.** Choix lu comme la part S(x, y) / [S(x, y) + S(y, x)].

| K_ana | γ | cycle x → y → z → x | embranchements, bruit | effet de distance (D, §15) |
|---|---|---|---|---|
| très faible | → 1 | part 1/(1 + γ) → 1/2 : **on ne tranche plus** | un détour peut renverser une précédence vécue (γ > p) | présent |
| intermédiaire | ε < γ < p | précédences conservées | précédences conservées | présent tant que γ^(m+1) > 1 − γ |
| très fort | ≤ ε | net | le bruit à un pas l'emporte sur la chaîne : **plus de composition** | disparaît |

Les deux extrêmes du manuscrit se retrouvent, avec la fenêtre ε < γ < p du §15. Prédiction : sous pression, l'effet de
distance diminue avant que les précédences directes ne soient touchées.

**E1 et E3 : couplés par α, sans lien déduit avec K_ana.** Avec la règle du §14, score(B|A)/score(A|B) =
[P(B)/P(A)]^(1−α). Quand α monte, les erreurs de conjonction augmentent **et** l'asymétrie entre P(B|A) et P(A|B)
diminue. Prédiction falsifiable quelle que soit la cause qui déplace α. Le sens dans lequel K_ana déplace α n'est pas
déduit : il dépend de ce qu'on tient pour la lecture par défaut (la probabilité ou la ressemblance).

**E2.** Une reprise plus forte de la réponse précédente (r) sous pression agrandirait l'effet d'ordre en gardant QQ :
**posé**, non déduit. **E4** : rien de déduit.

**État du test « un seul paramètre ».** Il n'est pas encore formulable : K_ana ne commande par déduction que E5. Il manque un
lien entre α et γ. Sans lui, la perturbation d'état demanderait au moins deux paramètres.

**Limites.** Identification γ = e^(−K_ana) choisie, non démontrée ; D est la règle candidate du §15 ; « temps limité »
comme moyen de monter K_ana est une hypothèse expérimentale de plus.

## 17. Revenir ou non sur sa réponse : une habitude qui s'écrit elle-même (2026-12-31, strate 3)

**Idée** (B. Virfollet). La tendance à maintenir sa réponse quand on repose la question s'apprend tôt, par l'observation
des autres puis par sa propre pratique ; elle n'est pas un paramètre ajouté.

**Démonstration.** p = tendance à maintenir. À chaque nouvelle question, on maintient avec la probabilité p (x = 1, sinon
0), puis l'acte vécu est appris : p ← p + η (x − p). E[p′ | p] = p ; p est borné, donc converge ; la variance du pas,
η² p(1 − p), doit s'annuler : la limite est 0 ou 1, et la probabilité de 1 est la valeur de départ. Sans cette boucle,
une trace ancienne s'efface en (1 − η)^t (0,2 % après 200 observations à η = 0,03).

**Condition.** Les actes propres doivent dominer ce qu'on continue d'observer chez les autres ; sinon p reste entre les
deux et l'habitude reste révisable.

**Portée.** Mathématique pour la règle ; rien de nouveau dans le système (apprentissage en ligne, événement « observer »).
Le récit de l'enfance et son application aux personnes sont à confronter à l'observation (profils adultes tranchés et
stables attendus).

**Liste d'admissibilité.** La réplicabilité n'est pas retenue (B. Virfollet) : répéter ou non dépend de l'histoire de la
personne. À noter : les modèles quantiques usuels ne tiennent pas ensemble effet d'ordre et réplicabilité (§10.29) ; ne
pas l'exiger lève donc une difficulté possible pour un modèle hermitien.

## 18. E5 : l'ordre vécu dans la phase d'une mémoire hermitienne (2026-12-31, exploratoire)

`scripts/explo_phase_ordre_E5.py`. Traces exactes, sans apprentissage ni bruit.

**Mémoire.** Chaque paire vécue « x puis y » ajoute e^(iθ) en H[x, y] et son conjugué en H[y, x] : la partie réelle dit que
x et y sont liés, la partie imaginaire dans quel ordre. ψ = vecteur propre dominant de H (l'état où la mémoire se
relâche ; ici calculé globalement, approximation provisoire).

**Lecture.** R(x, y) = Im[ψ_x* (H[x, y] − 1) ψ_y] ; « x avant y » si R > 0. Elle réunit un **courant** (le long d'un lien
vécu, non nul dans une boucle) et un **écart de phase** (entre éléments même jamais liés).
- *Chaîne* (à la main) : sans boucle, la phase se lit comme une position, ψ_x = r_x e^(−ixθ) ; courant nul,
  R(x, x+k) = r_x r_(x+k) sin kθ : la composition vient de la phase, rien n'est écrit entre éléments non liés.
- *Cycle pur* : à θ petit, phases égales ; l'ordre est porté par le courant.

**Constats** (θ de 10° à 45°). Précédences vécues conservées sur la chaîne, les cycles de 3 et 5, cycle avec queue et
raccourci. Renversée dans un cycle où un lien pèse 0,2 contre 1 (le lien faible).
Marge moyenne par distance, chaîne de 7, paires intérieures (distances 2, 3, 4) : 0,065 / 0,082 / 0,080 à 10° ;
0,121 / 0,141 / 0,123 à 20° ; 0,164 / 0,163 / 0,108 à 30°. Les distances 3 et 4 dépassent la distance 2 à 10° et 20°, non
à 30° ni 45°.

**Portée.** La marge n'est pas encore une part de réponses justes : il faut les fluctuations d'un apprentissage en ligne.
θ est un paramètre ; la fenêtre dépend de la longueur de la chaîne (sin kθ doit croître). La formule de R a été choisie en
cherchant à réunir les deux cas. Antécédents probables, de mémoire et à vérifier : adjacence hermitienne et laplacien
magnétique des graphes orientés, synchronisation angulaire, HodgeRank (décomposition d'un classement en gradient et
rotation).

## 19. E5 en ligne : mémoire à phase, trace rapide et résidu (2026-12-31, exploratoire)

`scripts/explo_phase_ligne_E5.py`, `docs/results/explo_phase_ligne_E5.json`. Cadre fixé par B. Virfollet : la phase de I
porte l'ordre vécu ; valence et interprétation viennent du contexte de lecture ; la trace s'efface vite et laisse un
résidu (manuscrit, K_mém ; ici une part ρ de chaque contact persiste, le reste décroît avec les contacts suivants).

**Antécédents dans le projet** (la règle du §18 n'est pas nouvelle).
- Avenant v5, §4 (`contributions/claude/`) : R symétrique, I antisymétrique ; « le sillon d'une onde en avance d'un quart
  de tour sur l'autre s'inscrit dans I ». Le script en annexe du manuscrit prend bien I antisymétrique ; le texte du §4 ne
  l'énonce pas et sa boussole dit « non hermitiennes » (correction déjà notée dans `methodologie/`).
- Branche `dev/k-ana-faible-transfert-unitaire` (2026-10-10 et 11) : **rejouer** une séquence dans l'ordre. Générateur
  hermitien chiral en évolution unitaire : non concluant ; dynamique linéaire dissipative : un seul attracteur ; verrouillage
  K_ana : une traversée puis errance. Ici on ne rejoue pas : on lit l'ordre dans l'état relâché.

**À la main.**
- Sur une chaîne (sans boucle), le signe de R(x, x+k) est celui de la somme des k phases écrites : les poids ne le changent
  pas. **Des phases exactes ne donnent donc aucune erreur**, quelle que soit la fluctuation de l'apprentissage.
- Avec θ = ω·Δt et Δt variable, la somme de k phases indépendantes a un rapport signal sur bruit en √k : **l'exactitude
  monte avec la distance**, les paires adjacentes étant les plus faibles. Ce résultat vaut pour toute estimation de
  position à pas bruités, hermitienne ou non.
- Le résidu moyenne le bruit : avec l'expérience les erreurs, et l'effet de distance, **disparaissent**.

**Essai** (400 mondes, θ moyen 15°, η = 0,1 ; σ = écart-type de la phase en unités de θ ; réglages choisis par moi).

| ρ | σ | contacts par paire | d = 1 | d = 2 | d = 3 | d = 4 | cycle |
|---|---|---|---|---|---|---|---|
| 0 | 2 | 5 | 0,79 | 0,86 | 0,90 | 0,92 | 0,77 |
| 0 | 2 | 200 | 0,84 | 0,92 | 0,95 | 0,97 | 0,84 |
| 0 | 4 | 200 | 0,69 | 0,73 | 0,75 | 0,73 | 0,66 |
| 0,3 | 2 | 5 | 0,82 | 0,91 | 0,93 | 0,95 | 0,79 |
| 0,3 | 2 | 200 | 1,00 | 1,00 | 1,00 | 1,00 | 1,00 |

Moyennes sans intervalle. σ = 2 signifie qu'environ 31 % des contacts sont écrits avec une phase de signe contraire.

**Ce que cela met en cause dans le Cahier** (à décider, rien changé). Le cycle doit conserver « les trois précédences » :
un système qui se trompe n'y parvient pas à tout coup (part par lien 0,66 à 0,93, proche des paires adjacentes). Et un
système à résidu passe le critère de distance au début puis le perd : l'âge de la mémoire au moment du test doit être fixé.

**Non fait.** K_ana (transition dissipatif / cohérent) n'intervient pas ; un nœud par élément ; diagonalisation et
normalisation globales.

## 20. K_ana et la lecture de l'ordre dans la mémoire à phase (2026-12-31, exploratoire)

`scripts/explo_kana_ordre_E5.py`, `docs/results/explo_kana_ordre_E5.json`. K_ana règle la dissipation de l'état (manuscrit,
H_eff) : ψ(T) ∝ e^((K − i)HT) ψ₀, T = 5, mémoire fixée. Trois départs : indice (les deux éléments demandés), uniforme,
spontané (aléatoire). 400 mondes ; bruit de phase σ = 2, 200 contacts par paire, sans résidu.

**Traces bruitées, départ spontané.**

| K | d = 1 | d = 2 | d = 3 | d = 4 | cycle |
|---|---|---|---|---|---|
| 0 | 0,52 | 0,49 | 0,49 | 0,51 | 0,51 |
| 0,1 | 0,68 | 0,56 | 0,53 | 0,50 | 0,75 |
| 0,4 | 0,79 | 0,76 | 0,72 | 0,67 | 0,83 |
| 0,8 | 0,80 | 0,85 | 0,85 | 0,85 | 0,83 |
| 6,4 | 0,83 | 0,91 | 0,95 | 0,98 | 0,83 |

**Constats.**
- K nul : au hasard depuis un état spontané, **on ne tranche pas** (manuscrit, K_ana très faible). Avec un indice, les
  paires adjacentes restent lisibles (0,67), les plus lointaines non (0,48).
- K faible à moyen : l'exactitude **décroît** avec la distance. K grand : elle **croît**. Le basculement se fait vers K = 0,8,
  comparable à l'écart spectral de la chaîne (0,43 × T = 2).
- Traces exactes : mêmes erreurs à K faible (relaxation inachevée), aucune à K grand. La relaxation inachevée est une
  seconde source d'erreurs, mais elle donne l'effet inverse : elle ne remplace pas la gigue de phase.
- La courbe en cloche du manuscrit n'apparaît que d'un côté : un K très grand ne dégrade rien ici. Une dynamique linéaire
  n'a pas de quoi « figer les catégories ».

**Prédiction.** Moins de temps (T plus court, ce qui réduit K·T) : les paires lointaines se perdent les premières, les
paires adjacentes résistent ; l'effet de distance s'atténue puis s'inverse.

**Contradiction avec le §16, à noter.** Au §16 (lecture par suppositions successives), un K_ana fort empêchait de composer.
Ici, un K_ana fort achève la relaxation et compose mieux. Les deux modèles s'accordent sur l'effet d'un temps court, non
sur le sens de K_ana : le §16 posait γ = e^(−K_ana) par choix, et ce choix ne vaut pas pour la mémoire à phase.

**Non testé.** K_ana à l'écriture (rôle de couplage plastique) ; dynamique non linéaire ; durée T autre que 5 ;
diagonalisation globale.

**Correction du §20 (2026-12-31).** La formule essayée, (K − i)H, n'est **pas** celle du manuscrit. Celui-ci écrit
H_eff = H₀ − iλK_ana. Si λK_ana est un nombre, e^(−iH_eff t) = e^(−λK t) e^(−iH₀t) : toute l'amplitude décroît de la même
façon et l'état normalisé ne change pas. **Ce terme seul ne produit aucun choix** ; il faut que la dissipation soit un
opérateur, qui distingue des états. (K − i)H est l'un de ces choix, le mien. Les résultats du §20 valent pour lui.

## 21. Une mémoire par paires peut-elle tenir E1 ? (2026-12-31, exploratoire)

`scripts/diag_paires_E1.py`, `docs/results/diag_paires_E1.json`. **Pourquoi.** Règle d'unité : la mémoire essayée sur E5
doit aussi tenir E1 à E4. Sur le banc à 8 attributs, les attributs d'un individu sont observés ensemble : aucun ordre, donc
I = 0, et la mémoire à phase se réduit à des liens par paires.

**Essai.** Loi d'entropie maximale ajustée aux marginales et paires vraies de chaque monde (36 paramètres, 200 mondes),
règle du §14.

| α | E1 divergents | E1 convergents | garde-fou divergents |
|---|---|---|---|
| 0 | 0,50 | 0,50 | 0,89 |
| 0,2 | 0,48 | 0,58 | 0,81 |
| 0,5 | 0,37 | 0,79 | 0,61 |
| 1 | 0,26 | 0,92 | 0,19 |

S_div ≤ 0,50 pour tout α : **non admissible sur E1** (avec les fréquences vraies, α de 0,2 à 0,5 passait, §14). Erreur
médiane sur c : 0,120. E3 reste présent (0,185).

**Portée.** Montré pour la lecture d'entropie maximale des paires, sans apprentissage. Non couvert : une lecture par paires
qui ne suivrait pas ce principe ; des unités d'ordre supérieur.

**Piste.** Une mémoire qui garde les **observations entières** comme traces (§8, §10.28 ; Hopfield moderne hermitien) porte
les conjonctions d'ordre élevé, et la phase peut lier les traces successives. À éprouver : E1 et E5 sur la même mémoire.

## 22. Mémoire à traces sur E1 et E5 avec le même β (2026-12-31, exploratoire)

`scripts/explo_traces_E1_E5.py`, `docs/results/explo_traces_E1_E5.json`. Traces = observations entières, activées avec le
poids e^(β·accords). E1 : moyenne sur les traces activées, règle du §14 (40 mondes, 41001-41040). E5 : lecture du §19, les
éléments étant des motifs de 8 bits que la ressemblance mélange (400 mondes, σ = 2, 200 contacts).

**Ce que c'est.** Une mémoire consultée, équivalente à **un pas** de Hopfield moderne : ni itération, ni énergie, ni
attracteur. Les comptes sont tenus sur les 256 situations (table globale). La phase n'est pas dans les traces : elle est
dans une matrice hermitienne entre éléments. E1 et E5 partagent β, **pas un même objet**.

**Résultats** (α = 0,3 ; E1 divergents / convergents ; 2000 traces).

| β | E1 | E5 d = 1 | E5 d = 4 | cycle |
|---|---|---|---|---|
| 0,5 | 0,50 / 0,50 | 0,65 | 0,83 | 0,73 |
| 2 | 0,51 / 0,53 | 0,79 | 0,94 | 0,84 |
| 5 | 0,55 / 0,67 | 0,81 | 0,94 | 0,85 |
| 50 | 0,56 / 0,69 | 0,81 | 0,95 | 0,85 |

- β ≥ 2 convient aux deux : pas de tension entre E1 et E5 sur ce paramètre.
- À β grand la mémoire **est** la table des fréquences ; le passage d'E1 y est celui du §14, prévisible à la main.
- Avec 20 traces (environ ce que laisse l'oubli η = 0,1 utilisé sur E5 ; tirage à poids égaux, pas un oubli réel) : E1
  passe encore pour β = 2 et 3, de justesse (bornes basses 0,50 à 0,51).
- **Faiblesse du critère** : à β = 1, des scores de 0,50 des deux côtés franchissent « borne basse > 0,50 » (0,501). Une
  réponse presque constante peut passer.

**Non fait.** Rappel itératif ; liens à phase entre traces ; oubli réel avec résidu dans la même mémoire.

## 23. Anticiper dans le flux : règle posée à la main (2027-01-01, aucun code)

**Point de départ** (B. Virfollet). Au piano, l'harmonie est sentie avant d'être jouée ; cela s'acquiert par le travail et
demande de ne pas revenir sur le choix. La mémoire n'est pas seule : le réel répond.

**La matrice du §18 ne suffit pas pour jouer.** Avec des liens entre éléments, la lecture « que vient-il après x ? » vaut
Im H[x,y] = (n(x→y) − n(y→x))·sin θ. Dans « do ré do ré », les deux sens sont aussi fréquents : le lien s'annule, alors que
la suite est parfaitement prévisible. Même défaut pour une note répétée, et pour un accord dont la suite dépend de ce qui
précède.

**Proposition.** La trace est la scène entière, le passé récent y résonnant encore, plus faible et plus tourné à mesure qu'il
s'éloigne : z_t = Σ_k λ^k e^(ikθ) e(x_(t−k)). Écriture : garder z_t (Hebb hermitien ordinaire, sans lien orienté séparé ;
l'ordre est dans les phases du contenu). Anticipation : l'indice est le passé vieilli d'un cran, la place du présent vide ;
la mémoire la complète. Activation d'une trace μ : a_μ = w_μ e^(β s_μ), s_μ = Re⟨passé_μ, indice⟩.

**Ce qui se déduit.**
- Même élément au même rang k : contribution λ^(2k). Aux rangs j et k différents : λ^(j+k)·cos((k−j)θ), crédit partiel.
  **θ règle la finesse de l'ordre** (θ = 0 : un sac de souvenirs récents). Les confusions attendues sont entre rangs voisins.
- Premier rappel (la trace la plus active) avec λ² < 1/2, hors termes croisés : le passé proche l'emporte sur tout le
  lointain ; on retrouve la suite du contexte commun le plus long. C'est une chaîne de Markov d'ordre variable.
- « Deux passages identiques sur m pas » ne sont départagés que par λ^(2(m+1)) : la portée de l'anticipation est bornée par λ.
- Le travail fait le flow : l'anticipation n'est juste que pour les contextes déjà rencontrés.
- Trois usages de la même mémoire : un rappel et l'on joue (flow) ; rappels enchaînés sans le monde (entendre en avance,
  ou composer des suppositions, §16) ; revenir et comparer (travail).
- La fausse note est écrite comme le reste, avec sa correction : le réel fournit la trace suivante.

**Antécédents probables** (cités de mémoire, à vérifier) : modèle du contexte temporel (Howard et Kahana, 2002), mémoires
associatives à phaseurs (Frady et Sommer), attente musicale par chaînes d'ordre variable (Pearce, IDyOM ; Huron, *Sweet
Anticipation*).

**Ouvert, donc à essayer.**
- Un même (β, λ, θ) tient-il l'anticipation, E5 et E1 ?
- E5 en paires isolées : les traces seules ne composent pas b et e ; il faut des rappels enchaînés. En flux continu, elles
  cohabitent dans une même scène. Les deux bancs ne donneront pas le même effet de distance.
- E1 avec un seul rappel : la réponse dépend de la dernière scène semblable ; non calculé.
- Les erreurs sont-elles des transpositions entre voisins, comme dans le rappel sériel humain ?
- Comparateur : chaîne d'ordre variable à mémoire égale. L'anticipation juste est un contrôle, non un critère.

Le calcul de toutes les activations à la fois est une approximation numérique provisoire.

## 24. Lier un contenu à un rôle par la phase (2027-01-01, à la main)

Éléments et rôles : vecteurs de n phases tirées au hasard. Composé : s = Σ_(i=1..k) r_i ⊙ x_i (⊙ : produit composante par
composante, les phases s'ajoutent). Lire le rôle q : conj(r_q) ⊙ s = x_q + bruit, puis reconnaître parmi M contenus connus.
Antécédents : représentations holographiques réduites (Plate), architectures vectorielles symboliques (cités de mémoire).

**Capacité.** Score du bon contenu : 1 + bruit de variance (k−1)/2n ; d'un autre : variance k/2n. Borne sur M−1 rivaux
(approximation) : pour une erreur ε, k ≈ n/z² + 1/2, avec z = Φ⁻¹(1 − ε/(M−1)). Linéaire en n, faible dépendance en M.

| n (ε = 1 %) | M = 100 | M = 1000 |
|---|---|---|
| 100 | 7 | 5 |
| 256 | 19 | 14 |

Contrôle numérique (400 essais) : erreur de 0 à 0,75 % à ces k, de 9 à 17 % au double.

**Conséquences.**
- Le composé a la taille de ses parties : aucune énumération des associations. Le coût de lecture est linéaire en M.
- La combinatoire ne disparaît pas : elle devient du brouillage, borné par k. D'où la **session** : la fermer en un symbole
  neuf (vecteur propre à lui), dont la mémoire garde le contenu. Avec nettoyage à chaque niveau, L niveaux portent de
  l'ordre de k^L feuilles, pour L lectures. Sans symbole intermédiaire, les bruits se cumulent et la borne reste sur le
  nombre total de feuilles.
- **Correction du §23** : une phase θ unique par rang ne sépare pas le même élément à deux rangs (les phaseurs
  s'additionnent en un seul). Il faut des phases propres à chaque composante. La ressemblance entre rangs devient la
  moyenne de cos(θ_j·Δrang) : c'est la dispersion des θ_j qui règle la finesse de l'ordre.

**Ne résout pas** : d'où viennent les rôles (la position est donnée par le flux ; « croissance », « déclin » seraient à
apprendre) ; quand fermer une session ; quoi composer.

## 25. Point d'étape : ce qui s'accorde, ce qui diverge (2027-01-01)

Demandé par B. Virfollet, avant d'ajouter autre chose. Sections §18 à §24 et échanges du jour.

### 25.1 Objets essayés : ils ne font pas une mémoire

| Objet | Sections | Tient | Ne tient pas, ou non essayé |
|---|---|---|---|
| causes cachées (témoin classique) | §10.29, §13 | E1 et son garde-fou avec la règle à α ; E2 par construction | E5 |
| matrice hermitienne entre éléments | §18-§20 | ordre et distance sur une chaîne, avec phase bruitée | E1 (§21) ; anticiper une suite qui revient (§23) |
| mémoire à traces | §22 | E1 (à β grand : la table des fréquences) | l'ordre reste dans une matrice à part |
| scènes avec passé résonant | §23 | posé | aucun essai ; corrigé au §24 |
| liaison rôle × contenu, symboles | §24 | capacité calculée | aucune mémoire construite |

La **règle d'unité** (Cahier §1) n'est remplie par aucun objet hermitien.

### 25.2 Ce qui s'accorde

- **La trace est une scène**, pas une paire (§21, §22, échanges du jour).
- **La phase porte l'ordre, le contexte porte l'interprétation** (cadre du §19) ; la liaison de rôle l'étend : la phase
  porte la place dans la session.
- **Deux niveaux** : verbes puis phrases (spécification v4 de la triade, non codée), symboles puis suites de symboles
  (§24), et la structure de SAIMS (parties fixes et variables, croissance, affinage ; projet antérieur de B. Virfollet).
- **Composer à la lecture** (§10.14, Cahier E5) et rappels enchaînés sans le monde (§23).
- **La fausse note explore** : l'erreur est écrite avec sa correction, sans bruit ajouté (cohérent avec §17).
- **Le réel ferme la boucle** : il agit sur l'écriture, les croyances sur la lecture (Cahier §8).

### 25.3 Ce qui diverge

| | Tension | Détail | Piste, à décider |
|---|---|---|---|
| D1 | **Symbole de session** contre **E5 du Cahier** | « une relation composée n'est jamais écrite » ; fermer a, b, c, d en un symbole écrit une composition | le symbole s'écrit avec l'origine **intellectuelle** (événement « adopter »), jamais perçue |
| D2 | **Superposition** contre **origines** (Cahier §8, test 1) | des origines dans un même vecteur se brouillent : la lecture factuelle ne serait plus identique au bit près | mémoires séparées par origine ; le rôle ne suffit pas |
| D3 | **Quatre rôles de K_ana** | probabilité de s'arrêter de composer (§16) ; dissipation à la lecture (§20) ; couplage plastique à l'écriture (cadre du §19) ; temps ou nombre de rappels (§23, échanges) | en choisir un à partir du manuscrit ; les §16 et §20 se contredisent sur son sens |
| D4 | **Le terme −iλK_ana du manuscrit** | s'il est un nombre, il ne produit aucun choix (§20) | à reprendre au §5 du livre |
| D5 | **Trois rôles de la surprise** | poids de la trace, pas d'apprentissage (§11.3), frontière de session (jour) | distinguer mesure (une seule) et usages ; garder un plancher d'écriture (b495dba) |
| D6 | **Frontière : surprise ou résolution** | une cadence ferme au moment le moins surprenant ; elle s'apprend (B. Virfollet) | la surprise découvre, puis le signal de fin devient un symbole ; non posé |
| D7 | **Quatre explications de la distance** | somme γ^k (§15), phase bruitée (§19), relaxation (§20), rappels enchaînés (§23) ; prédictions différentes | choisir par ce qu'elles prédisent sous pression de temps |
| D8 | **E1 en flow** | avec un seul rappel, E1 n'est pas calculé ; « la scène plus vive vient d'abord » est une hypothèse, non un résultat | à poser à la main |
| D9 | **E2 et valence** | aucun objet des §18-§24 ne les porte | à ne pas perdre de vue |

### 25.4 Strates

- **Établi** (à la main ou contrôle) : §21 (pour la lecture d'entropie maximale), capacité du §24, annulation des deux sens
  (§23).
- **Exploratoire** : §18-§20, §22.
- **Hypothèses** : sessions et symboles, flow, anticipation.
- **Strate 3** : étapes de vie comme rôles, rapprochement avec le tirage de tarot, attracteurs culturels en musique.

### 25.5 Ordre proposé

1. Décider **D1 et D2** : ils disent ce qu'un symbole a le droit d'écrire, et dans quelle mémoire.
2. Poser à la main **une** mémoire : scènes, rôles par phase, symboles ; vérifier E5 puis E1 sur le papier (D8).
3. Fixer le rôle de K_ana (D3, D4), puis seulement la surprise et les frontières (D5, D6).
4. Coder ensuite, contre une chaîne d'ordre variable et le témoin à causes.

## 26. D1 tranchée : le symbole est adopté (2027-01-01, B. Virfollet)

**Décision.** Le symbole d'une session s'inscrit comme **adopté** (origine intellectuelle), jamais comme perçu.

**Deux voies de convergence avec le vécu.**
- **Jouer ce qu'on a envisagé** au travail : l'exécution est vécue et écrit une trace perçue. Le symbole reste adopté ; à
  côté de lui naît un vécu. Précision proposée : marquer la trace **produite par soi**. La répéter atteste qu'on sait la
  jouer, non que le monde la produit de lui-même (cf. §17, l'habitude qui s'écrit) ; la réponse du monde à l'exécution
  (l'oreille) est perçue.
- **La reconnaissance** : l'instant où la suite est reconnue comme telle dans la mémoire la **cristallise** en un élément
  (Kairos). Les occurrences sont perçues ; le symbole qui les réunit est adopté. Un symbole ne naît donc pas à la première
  rencontre, mais à la première reconnaissance.

**Effet sur D6.** La frontière peut venir de la reconnaissance, y compris à un moment peu surprenant (cadence).

**E5.** Sur le banc, seules des paires adjacentes sont vécues : la relation composée passe par les rappels enchaînés, ne
s'écrit qu'adoptée, et n'entre dans le perçu que si elle est ensuite jouée.

**Ouvert.** Quel critère fait une reconnaissance, sans seuil posé à la main ; si la cristallisation est un septième
événement à côté des six du Cahier §8 (aucune révision du Cahier à ce stade).

## 27. L'origine portée par la mémoire ; symboles entre individus (2027-01-01, échange, hypothèses)

**Origine sans étiquette** (B. Virfollet). Le marquage artificiel de l'origine ne ressemble pas à la biologie : la zone qui
porte l'association dit d'où elle vient. **Traduction proposée** : trace en blocs (sensations, geste, émotion, langage et
raisonnement), matrice par blocs ; l'origine se lit au profil des blocs actifs. Des blocs juxtaposés ne se brouillent pas,
au contraire d'une superposition. À confronter : l'origine se juge aussi à la relecture et se trompe (« source
monitoring », Johnson et al. 1993 ; faux souvenirs après imagination), cité de mémoire. Si le rappel réactive le bloc
sensoriel, la séparation n'est plus au bit près (Cahier §8, test 1) : **D2 ouverte**, aucune révision du Cahier.

**Symboles** (B. Virfollet). Reconnaître, c'est ne plus être surpris ; les mots naissent d'un accord entre individus puis se
transmettent. « La même suite » : tant que le mot reste compris (seuil fixé par l'usage et non à la main). Antécédent dans
le projet : vocabulaire partagé appris entre deux agents (triade, E4/R3, objets immobiles).

**Deux modes** (B. Virfollet). Rejouer le passé (chercher la plus longue suite connue) ou vivre chaque instant comme neuf ;
le réel est entre les deux. Traduction : le gain de ressemblance β (grand : on complète vers le connu ; nul : rien ne
résonne). **Candidat pour D3** : K_ana, dont les deux extrêmes du manuscrit (figer, ne rien cristalliser) ont cette forme.
Analogue biologique cité de mémoire : complétion et séparation de motifs (hippocampe).

## 28. Confusion par recouvrement ; le geste, le motif, l'imagination (2027-01-01, échange)

**D2, piste retenue** (B. Virfollet). « Au bit près » est une approximation du premier ordre : la confusion entre traces
vient de leur proximité ou des dimensions partagées, comme dans un réseau de Hebb. La séparation des origines n'est alors
pas une règle mais une **conséquence graduée du recouvrement** entre blocs (nulle pour des blocs disjoints, §24 pour le
brouillage). Le test 1 du Cahier §8 deviendrait une mesure ; **aucune révision tant que ce n'est pas construit et confronté**.

**D3** (K_ana comme vitesse d'effondrement sur un souvenir) : à mûrir, non tranché.

**Observation** (B. Virfollet, pianiste). Sur un morceau connu, les mains jouent seules et la conscience s'occupe de
l'émotion et des nuances. En y pensant, le motif vient d'abord ; le geste s'imagine si on l'évoque, jusqu'à la sensation
sans mouvement (comme en yoga nidra).

**Ce que cela suggère** (hypothèses) :
- la suite se déroule dans le bloc du geste pendant qu'un autre bloc module l'exécution sans changer la suite : c'est
  « la phase porte l'ordre, le contexte porte l'interprétation » (§19), en acte ;
- un symbole se redéploie bloc par bloc, selon ce que l'indice appelle (réponse partielle au point dur du §24) ;
- activer n'est pas agir : il faut une **porte de sortie** distincte de la mémoire ; supposer serait activer porte fermée.
  Imagerie motrice et entraînement mental (Jeannerod ; Pascual-Leone 1995), cités de mémoire.

## 29. Le fixe et le variable ; vers l'alignement (2027-01-01, à la main, aucun code)

### 29.1 Émergence par accumulation

Occurrences d'une suite, **supposées alignées** : s_t = Σ_i r_i ⊙ x_i(t) (§24). Accumulation locale :
s̄ ← (1 − η)·s̄ + η·s_t. Lecture du rôle q pour un contenu c : score = Re⟨x_c, conj(r_q) ⊙ s̄⟩ / n.

- score(c, q) ≈ p_c(q), la fréquence (récente) de c dans le rôle q, à un brouillage près d'écart-type au plus
  √((k−1)/2n) (0,13 pour k = 10, n = 256).
- **Fixe** : un contenu à p ≈ 1. **Variable** : m contenus à p ≈ 1/m, donc une amplitude qui s'affaisse. C'est un continu,
  mesuré par Σ_c p_c², sans opération de découpe ni seuil dans l'écriture.
- **Ce que la moyenne perd** : les dépendances entre rôles variables (tel contenu ici va avec tel autre là). Le symbole
  (prototype) ne remplace pas les traces : E1 a besoin d'elles (§21, §22). Extraction de prototype connue (Plate).

### 29.2 L'alignement comme rotation

Avec des rôles de rang r_i = r^i (phases θ_j propres à chaque composante), une fenêtre commencée δ rangs trop tôt donne
s' = r^δ ⊙ s. **Décaler, c'est tourner.** Pour un symbole connu : δ* = argmax_δ Re⟨s̄, conj(r^δ) ⊙ s'⟩. Coût linéaire en
nombre de décalages et de symboles ; aucune énumération des découpes. Un mauvais δ dilue aussi le fixe : la netteté de s̄
juge l'alignement. Compter les rangs en événements (et non en temps d'horloge) rend la suite insensible au tempo.

**Limite** : une note ajoutée ou omise ne décale que la suite après elle ; une rotation globale ne la rattrape pas.

### 29.3 D'où vient le premier repère

| Source | Principe | Quand |
|---|---|---|
| symbole connu | rotation du §29.2 | après apprentissage |
| répétition | deux passages du flux qui résonnent à un décalage donné : le symbole naît à la reconnaissance (§26) | première formation |
| rupture de prédiction | la suite devient incertaine (cf. probabilités de transition, Saffran et al. 1996, cité de mémoire) | terra incognita |
| signal partagé | cadence, pause, mot de l'autre (§27) | apprentissage entre individus |

### 29.4 Antécédents dans le projet (branche `dev/k-ana-faible-transfert-unitaire`)

- 2026-10-10 : « tokenisation dynamique » (proposition Gémini) : le mot comme orbite d'une rotation continue, qui
  s'effondre sur l'attracteur reconnu. Montré sur des formes en pixels seulement.
- 2026-10-14 : jetons de début et de fin ajoutés à une chaîne : plus de connexions, le raccourci relationnel demeure.
- 2026-10-29 : la surprise locale en marche avant ne suffit pas à choisir un pivot de découpage ; réouverture conditionnée
  à un autre fondement. **La reconnaissance (§26) est un candidat**, non éprouvé.

**Ouvert** : fenêtre et taille de session ; insertions et omissions (alignement élastique, ou observateurs à la SAIMS) ;
critère de « même » sans seuil posé (l'usage, §27).

## 30. Clarifications après échange avec Gémini (2027-01-01 ; réponses validées par B. Virfollet)

### 30.1 Réponses

| Question | Réponse | Réserve ou précision (Claude) |
|---|---|---|
| Nouveaux événements ? (Cahier §8) | Non. Porte fermée et reconnaissance = **lire** ; cristallisation = **écrire** (origine adoptée). Liste fermée. | L'entraînement mental fait progresser (§28) alors que « supposer » n'écrit rien : répéter de tête = supposer **puis** écrire adopté, ou contamination graduée. À trancher. |
| Test 1 « au bit près » (D2) | Maintenu tant que les blocs ne sont pas construits. Une mesure de contamination ne doit pas perturber le système (mesure faible). | Calculer un recouvrement depuis le simulateur ne modifie aucun état : un diagnostic de l'expérimentateur n'a pas besoin de mesure faible. La notion ne servirait que si le **système** se mesurait lui-même (cf. E2, où la question modifie l'état). |
| Prototype contre traces (§29.1) | Pas deux niveaux : **auto-associatif** (qualia, reconnaissance) et **hétéro-associatif** (composition, liens), deux fonctions. | Voir 30.2. |
| Rôles de K_ana (D3, D4) | Pas de vision tranchée ; remis à plus tard. | Aucune brique à venir ne doit supposer un rôle de K_ana. |
| Note ajoutée ou omise (§29.2) | La surprise coupe la suite en deux ; chaque partie s'aligne par rotation. | Voir 30.3. |

### 30.2 Une mémoire, deux fonctions

- Proposé : auto = partie réelle symétrique, hétéro = partie imaginaire antisymétrique. La partie antisymétrique **entre
  éléments** s'annule sur « do ré do ré » (§23) : elle ne porte pas à elle seule la composition.
- Ce qui réunit les deux en un objet : l'auto-association de **scènes qui contiennent le passé en phase** (§23, §24).
  Compléter la scène présente est la reconnaissance ; compléter la place suivante est la transition.
- Cela ne sauve pas les dépendances fines à lui seul. Une matrice de Hebb Σ s s† ne retient que des liens **par paires** ;
  le §21 montre que les paires ne suffisent pas à E1. Il faut garder les traces (Hopfield moderne, §22).
- Les « niveaux » reviennent par la capacité (§24) : un symbole est un élément de la même mémoire, employé par la même
  règle ; ce n'est pas un second objet.

### 30.3 Couper où une autre rotation résonne mieux

« do ré mi fa » connu, « do ré la mi fa » entendu : δ = 0 pour « do ré » ; « la » surprend ; « mi » résonne à δ = +1.
La coupure est là où **un autre décalage l'emporte sur le décalage courant** : une comparaison, sans seuil posé sur la
surprise. Substitution : δ reste 0 ; ajout : +1 ; omission : −1. Avec des notes répétées, plusieurs notes sont nécessaires
pour départager. Dérivé à la main ; non codé.

### 30.4 La surprise agit aussi sur ce qu'on imagine (B. Virfollet, hypothèse)

Supposer n'empêche pas la surprise : un résultat imaginé « jamais vu » est probablement enregistré, selon l'attention de
la personne. Faible : il passe inaperçu. Forte : tout est noté, au risque de se perdre dans les détails.

- **Compatible avec le Cahier §8** : la supposition n'écrit rien ; la surprise déclenche un **adopter** (origine
  intellectuelle). La lecture factuelle reste intacte. Pas de septième événement.
- **Quelle surprise** : imaginer tire de la mémoire, qui ne peut guère contredire ses propres prédictions à un pas. Le
  « jamais vu » est une combinaison qui ne résonne avec **aucune** trace, par exemple au bout de rappels enchaînés. La
  relation ainsi composée peut ensuite être lue directement : apprendre en pensant.
- **Attention** : seuil de ce qu'on remarque à l'écriture. À budget fini (traces ou temps), trop bas ou trop haut
  dégradent tous deux : une cloche, attendue et non montrée.
- **Ne pas la confondre avec K_ana** : « tout noter » est à l'opposé de « ramener vite au connu » (§27). Deux réglages
  distincts tant que D3 n'est pas tranchée.

**Paramètre à part** (B. Virfollet) : l'attention à l'écriture est distincte de K_ana. Note symbolique (strate 3, sans rôle
dans le modèle ni dans le Cahier) : à rapprocher peut-être de Jupiter ou de Saturne en Vierge, pour le chapitre 6 du livre.

## 31. Qualia et ressenti (2027-01-01, B. Virfollet)

**Définition retenue.** Le ressenti est la perception du qualia par le système lui-même : le qualia relu déclenche des
rappels d'autres symboles, événements, séquences. « Rouge » est un attracteur commun ; son ressenti dépend de l'histoire
de chacun. (Remplace la réserve formulée en séance : « le modèle ne dit rien du ressenti ».)

**Traduction** (hypothèses).
- Qualia : contenu des blocs sensoriels et émotionnels ; ressenti : la suite de rappels qu'il déclenche dans **cette**
  mémoire.
- Commun et personnel : entre individus, le mot et le contenu partagé sont la part fixe, les rappels la part variable
  (même forme que le §29.1, appliquée à une population ; cf. §27).
- « Perçu par le système lui-même » demande une boucle : ce qui est rappelé redevient un indice, et peut à son tour être
  retenu (surprise puis adopter, §30.4). Sans cette boucle, il n'y a qu'une consultation.

**Conséquence de la définition** : tout système qui relit ainsi ses contenus ressent, en ce sens. Savoir si ce sens
épuise l'expérience vécue est la question philosophique ouverte ; le modèle ne la tranche pas et n'en dépend pas.

## 32. La mémoire unique sur le papier : ce qui échoue, ce qu'il vaut la peine d'essayer (2027-01-01)

### 32.1 E1 avec un seul rappel : écarté (calcul exact, `scripts/explo_un_rappel_E1.py`)

Une scène compatible avec l'indice est rendue avec sa probabilité ; la réponse se lit sur elle. Mondes 30001-30200.

| | divergents [borne basse] | convergents [borne basse] |
|---|---|---|
| E1 | 0,538 [0,535] | 0,521 [0,518] |
| garde-fou | 0,431 [0,420] | 0,654 [0,649] |

Le garde-fou échoue : **non admissible**. E1 franchit le seuil à la lettre, en répondant presque toujours « non »
(cibles 0,97, témoins 0,11 sur les divergents) : la faiblesse du critère notée au §22 se confirme. Il faut donc plusieurs
rappels, ou la lecture moyennée du §22 : « répondre d'instinct » ne suffit pas à ce critère.

### 32.2 E5, une scène par paire vécue : échoue sur la distance (à la main)

Les paires adjacentes étant vécues séparément, enchaîner les rappels revient à la table des successions avec recherche de
chemin (§15) : chaîne et cycle tenus, sûreté **décroissante** avec la distance.

### 32.3 Candidat à essayer : la couture par rotation

Deux fragments qui partagent un élément sont alignés par rotation (§29.2) et réunis en une suite **adoptée**, à rangs.
« x précède y ? » compare les rangs des occurrences **les plus proches** (choix posé).

- Chaîne : une ligne a(1)…g(7). Sans lien : aucun élément commun, aucun rang commun, aucune préférence.
- Cycle : x(1) y(2) z(3) x(4) ; les trois précédences vécues sont conservées.
- Distance : si les rangs voisins se ressemblent (dispersion des θ_j étroite) et que la mémoire est bruitée, les éléments
  éloignés se comparent mieux. Toute estimation bruitée de position en fait autant (§19) : l'effet seul ne prouve rien.

**Ce qui n'est pas déductible, donc l'objet de l'essai.** Avec **les mêmes réglages et la même règle** : le critère de
distance du Cahier (borne basse > 0) **et** le cycle conservé, la couture se faisant en ligne, paires présentées au
hasard, en dimension finie. Points durs : l'accumulation des erreurs d'alignement ; quand un élément retrouvé est le même
rang ou une seconde occurrence (c'est ce qui distingue chaîne et cycle).
**Témoins** : score unique par élément (réussit la chaîne, échoue au cycle) ; table avec recherche de chemin (l'inverse).

**Tension à garder** : le Cahier dit qu'une relation composée n'est jamais écrite ; la suite cousue en écrit une, comme
adoptée (§26). Aucune révision avant résultat.

## 33. Couture de fragments sur E5 : négatif (2027-01-01, exploratoire)

`scripts/couture_E5.py`, `tests/test_couture_E5.py` (3 contrôles verts : en grande dimension et rangs nets, chaîne
reconstruite, cycle conservé, chaînes étrangères non reliées), `docs/results/couture_E5.json`. 200 mondes par réglage,
n de 64 à 1024, dispersion des phases w de 0,15 à 2 (w petit : places voisines ressemblantes).

**Aucun réglage ne tient le critère de distance et le cycle.** À n = 256 :

| w | gain à distance [borne basse] | cycle | chaînes étrangères reliées | places (7 attendues) |
|---|---|---|---|---|
| 0,15 | +0,055 [+0,033] | 0,49 | 22 % | 24,6 |
| 0,30 | +0,038 [+0,024] | 0,51 | 16 % | 18,4 |
| 0,60 | +0,001 [−0,006] | 0,55 | 4 % | 10,2 |
| 1,00 | 0,000 | 0,56 | 0 % | 7,3 |
| 2,00 | −0,001 [−0,007] | 1,00 | 0 % | 7,0 |

Rangs nets et petite dimension : l'effet s'inverse (−0,10 à n = 64), les erreurs s'accumulant le long de la suite cousue.

**Cause du cycle perdu, à la main.** Profil moyen d'une occurrence : K(Δ) = sin(wΔ)/(wΔ). Deux occurrences du même
élément à la distance 3 donnent un seul pic si 2K(1,5) > 1 + K(3) : c'est le cas à w = 0,6 (1,74 contre 1,54) et à w = 1
(1,33 contre 1,05), non à w = 2 (0,09 contre 0,95). Un même w règle la ressemblance des voisins, qui devrait produire la
distance, et la séparation des occurrences, que demande le cycle. La dimension n'y change rien (n = 1024 : même chose).

**Instrument.** Dans le flou, mes règles de couture (présence au-dessus de 0,5, voisinage à 0,5 près) fabriquent des
doublons et de faux raccords : le gain à distance des w petits n'est pas lisible. L'idée de coudre n'est pas réfutée ; cette
réalisation, avec une seule finesse de rang, l'est.

**Remarque sur le critère E5.** Lire d'abord la paire vécue, puis seulement la suite cousue pour ce qui ne l'a pas été
(perçu avant adopté), conserverait le cycle par construction. Une table des paires vécues complétée par une note bruitée par
élément (§19) devrait donc passer aussi (non essayé) : le critère « distance avec cycle conservé » discrimine moins que prévu au §15, puisque le
cycle n'interroge que des paires vécues. À revoir avant toute nouvelle série.

## 34. Ce qui différencie deux occurrences (2027-01-01, B. Virfollet ; hypothèse)

À l'instant où il associe (Kairos), l'esprit ajoute des éléments extérieurs à la suite : l'étudiant note, écoute, se fait
un « film ». Deux occurrences d'un même élément ne sont alors pas identiques ; le jouet du §33 les confond.

**À la main.** Ajouter un contexte dans la **même somme** ne suffit pas : interrogée avec x seul, la suite
r¹⊙(x + c₁) + r⁴⊙(x + c₄) donne le même profil K(p − 1) + K(p − 4) qu'avant. Il faut que chaque instant reste une **trace
propre** : on retrouve d'abord les occurrences, puis on situe chacune avec son contenu entier. Son profil est alors
K(p − 1) + ρ·K(p − 4), ρ étant la part commune aux deux occurrences : un pic près de sa place si ρ est petit.

**Arbitrage attendu.** ρ = 1 : les occurrences se fondent. ρ = 0 : rien n'est reconnu comme le même, donc rien ne se coud
(terra incognita, §27). La couture vivrait entre les deux. À essayer, avec les critères du §33 inchangés.

## 35. Nouveauté, découpage et cohérence réunis (2027-01-01 ; proposition de B. Virfollet, examinée à la main)

**Traduction en règle.** Une suite ne contient jamais deux fois le même élément. Une paire vécue dont l'ordre est
**compatible** avec une suite connue s'y coud (ou la confirme) ; si elle le **contredit**, c'est la surprise : elle ouvre
une suite à part (§30.3). Fragments réunis seulement si leurs ordres sont compatibles (cohérence).

**Cycle x → y → z → x.** « x y z » se coud ; « z x » contredit l'ordre et reste à part. Aucune suite ne porte deux
occurrences : **la fusion des pics du §33 ne peut plus se produire**, quelle que soit la finesse des rangs. La règle de
voisinage à 0,5 disparaît au profit d'un test d'ordre.

**Arbitrage.** Pour « z avant x ? », les deux suites répondent en sens contraire : la paire **vécue** l'emporte sur la
relation **composée** (perçu avant adopté, §33), ou l'écart le plus petit.

**Ce qui reste ouvert.**
- L'effet de distance exige toujours des places incertaines ; sans bruit, tout est exact.
- Sous le bruit, le test d'ordre peut se tromper et ouvrir des suites à tort.
- « La cohérence donne plus de poids » : ici, seulement compatible ou non ; un poids gradué reste à définir.
- Le cycle est conservé par la priorité au vécu : le critère E5 reste peu discriminant (§33).

### 35.1 Version de B. Virfollet : tout se garde, le poids et l'oubli départagent

« x y z » se coud aussi à « z x » et forme un symbole s = x y z x, adopté, accessible par l'imagination. Peu utile et non
revécu, il s'oublie vite devant les paires vécues. **Remplace** la règle « jamais deux fois le même élément » et la
priorité posée au vécu : la priorité vient des poids (trace vécue forte, symbole composé faible). Les pics de x dans s
restent fondus s'il n'y a qu'une somme : interrogé par s seul, on hésite ; les paires vécues répondent d'abord. Cohérent
avec le §19 (trace rapide, résidu) et le §28 (répéter entretient).

## 36. Question située : « depuis c, x ou y d'abord ? » (2027-01-01, B. Virfollet)

La question d'ordre demande un contexte, qui fixe le point de départ valable dans la suite ; les deux sens d'un cycle ne
se contredisent plus. Essai (`scripts/couture_E5_contexte.py`) : paires vécues gardées telles quelles (répondent d'abord) et
suites cousues ; sinon lecture en avant depuis le contexte, avec un pas vécu quand rien n'est devant. Chaîne de 9,
distances 2 contre 3-4 sans voisinage avec le contexte. Le cycle à trois est tenu par construction : le critère porte sur
un **cycle à quatre** (depuis a, c avant d), jamais vécu. Critères fixés avant lancement : borne basse du gain à distance
> 0 **et** cycle à quatre > 0,9 **et** chaînes sans lien < 0,05, au même réglage.

**Résultat (200 mondes par réglage, `docs/results/couture_E5_contexte.json`) : aucun réglage ne tient
les trois conditions.** Rangs nets : cycle à quatre 1,00 (n ≥ 128, w = 2), distance nulle. Rangs flous, n = 1024,
w = 0,15 : distance +0,041 [+0,020], chaînes étrangères 0 %, mais cycle à quatre 0,46 et 16 places pour 9. Cause
probable, comme au §33 : les deux places d'un élément répété se brouillent dans le flou.

## 37. Souvenirs séparés, chaque occurrence avec son contexte (2027-01-01 ; essai, réglages fixés avant lancement)

Chaque place posée garde sa trace : contenu √ρ·x + √(1−ρ)·c, c contexte tiré au hasard à cet instant. Interrogé par x,
on retrouve les traces qui lui ressemblent (ressemblance > 0,3), puis chacune est située par son contenu entier, à son
seul meilleur rang. Mêmes règles de couture, même lecture et **mêmes trois conditions** qu'au §36. Balayage :
ρ ∈ {0,1 ; 0,25 ; 0,5 ; 0,75 ; 1} (1 = occurrences identiques, contrôle), n ∈ {128, 256, 1024}, mêmes w.

**Résultat (75 réglages, 200 mondes, `docs/results/couture_E5_souvenirs.json`) : aucun réglage admis ; le contexte aide.**
En rangs flous, le cycle à quatre composé monte quand les occurrences se différencient, la distance étant conservée :

| ρ (part commune) | 1 | 0,75 | 0,5 | 0,25 | 0,1 |
|---|---|---|---|---|---|
| n = 1024, w = 0,15 : cycle à quatre | 0,45 | 0,41 | 0,43 | 0,60 | 0,74 |
| gain à distance | +0,042 | +0,041 | +0,030 | +0,041 | +0,048 |

Le plus proche des trois conditions : n = 128, w = 0,6, ρ = 0,25 (distance +0,016 [+0,008], cycle 0,84, liens 0,00) ; choisi
après coup parmi 75, donc optimiste. **Reste non isolé** : en rangs flous la chaîne porte 11 à 20 places pour 9, y compris
sans liens étrangers. Cause à chercher dans la couture (test d'ordre sous flou ?) avant tout nouveau réglage.

## 38. D'où viennent les places en trop (2027-01-01, diagnostic, `scripts/diag_couture_places.py`)

Chaîne de 9, 200 mondes, le contenu réel des suites tenu à côté. Ajouts fautifs par chaîne :

| n, w, ρ | places | ordre jugé contraire à tort | élément non retrouvé | autres | rang lu à plus de 0,5 du vrai |
|---|---|---|---|---|---|
| 128, 0,6, 0,25 | 10,4 | 1,35 | 0,04 | 0,03 | 16 % |
| 256, 0,3, 0,25 | 12,0 | 2,95 | 0,01 | 0,09 | 31 % |
| 1024, 0,15, 0,1 | 15,3 | 3,37 | 2,85 | 1,05 | 35 % |
| 1024, 0,15, 1 | 14,9 | 5,78 | 0 | 0,14 | 41 % |
| 1024, 2,0, 0,25 | 9,0 | 0 | 0 | 0 | 0 % |

**Cause principale établie : le test d'ordre.** Dans le flou, le profil est presque plat (w = 0,15 : K(1) = 0,996), le rang
lu est faux, et le mécanisme prend son erreur de lecture pour une surprise. **Seconde cause, à ρ = 0,1** : mon seuil de
reconnaissance (0,3) touche la ressemblance attendue (√0,1 = 0,316) ; le 0,74 du §37 à ρ = 0,1 en est entaché.

**Le même bruit de rang produit l'effet de distance et les fausses surprises.** Piste (à la main d'abord) : l'attention à
l'écriture, paramètre à part (§30) : des rangs portés par des composantes lentes et rapides, la couture lisant les rapides,
la réponse d'instinct les lentes. Un seul code, deux lectures : à confronter à la règle d'unité du Cahier (§1).

## 39. Deux sortes de rangs, une attention à l'écriture (2027-01-01)

**À la main.** Les composantes ne se mélangent jamais (la somme se fait composante par composante) : des rangs rapides et
lents ne se gênent pas, ils coûtent seulement de la dimension. Coudre en lisant les rapides donne donc la structure exacte
des rangs nets (§38 : 9 places). Répondre en lisant les lents, deux occurrences distantes de Δ, de parts 1 et ρ, donnent
sans bruit un seul pic déplacé de ρΔ/(1+ρ) : 0,8 rang pour Δ = 4 et ρ = 0,25 ; 2 rangs pour ρ = 1. **Ouvert** : sous le
bruit des rangs lents, le cycle à quatre composé tient-il avec l'effet de distance ?

**Essai, fixé avant lancement** (`scripts/couture_E5_attention.py`) : moitié des composantes rapides (w = 2), moitié
lentes (w ∈ {0,15 ; 0,3 ; 0,6}) ; ρ ∈ {0,25 ; 0,5 ; 1} (0,1 écarté : seuil de reconnaissance, §38) ; n ∈ {256, 1024,
2048} ; mêmes trois conditions qu'au §36.

**Résultat (27 réglages, `docs/results/couture_E5_attention.json`) : aucun admis.** La structure est exacte partout (9 places,
aucun lien étranger) : la couture attentive corrige le §38. Restent deux régimes disjoints : distance quand la réponse est
floue (n = 1024, w = 0,15, ρ = 0,25 : +0,074, cycle à quatre 0,53) ; cycle à quatre quand elle est plus nette (n = 2048,
w = 0,6, ρ = 0,25 : 0,97, distance nulle, réponses au plafond). À noter : un gain d'exactitude ne peut pas se voir quand les
distances courtes sont déjà à 1,00. **Question ouverte** : le critère doit-il exiger les deux du même mode de réponse ?

## 40. L'attention, continuum propre à l'individu et modulé par le risque (2027-01-01, B. Virfollet ; hypothèse)

Réglage de base individuel ; la sensation de risque (amygdale, surrénales) le pousse vers un maximum d'urgence. Le niveau
n'est alors plus choisi après coup pour réussir un test : il est fixé par la personne et son état, et tous les effets
doivent se déplacer ensemble (TODO, « calme puis pression »).

**À la main : mélanger les deux profils ne fait pas un continuum.** Lire (1 − a)·lent + a·rapide : la courbure du pic
croît comme w², soit (2/0,15)² ≈ 180 fois plus pour les rapides ; dès a ≈ 0,006 elles fixent le rang lu (sans bruit).
Il faut un autre porteur du continu, par exemple le nombre de composantes lues, ou le temps passé à dérouler.

**À trancher** : netteté de la lecture et nombre de pas déroulés sont deux grandeurs. L'urgence peut accroître la première
et réduire la seconde.

## 41. L'attention est le nombre de pas ; la netteté vient de l'étude (2027-01-01, B. Virfollet ; hypothèse)

L'attention n'est pas la netteté : c'est le **nombre de pas** qu'on déroule (la chute, où le temps paraît ralentir ;
Chronos et Kairos). La netteté vient du nombre de pas **passés à étudier** la chose.

**Dans le modèle.** Netteté : les répétitions devraient réduire le bruit des rangs (traces cumulées, erreur en 1/√N) ;
**absent du code**, une paire revue ne renforce rien. Attention : pas de rappel enchaînés avant de répondre. Lecture
directe : la distance aide ; déroulement : le nombre de pas croît avec la distance. Le cycle à quatre déroulé sur les
paires vécues est juste **par construction** ; ouvert : quand le système décide de dérouler, sans seuil posé.

**Littérature (résumés de recherche, texte intégral à lire).** Stetson, Fiesta et Eagleman 2007 (PLoS ONE, chute libre de
31 m) : pas de résolution perceptive accrue, durée de sa propre chute jugée 36 % plus longue après coup ; lecture des
auteurs : mémoire plus dense. N'écarte pas des pas d'association plus nombreux. Friedman 1983 (mois de l'année) : une
liste verbale que l'on déroule et une représentation analogique, selon la question.

## 42. La surprise relie Kairos, attention et nombre de pas (2027-01-01, B. Virfollet ; hypothèse)

La surprise accélère l'horloge intérieure ; en urgence tout surprend, le filtre d'attention laisse passer davantage, à la
recherche de ce qui peut aider. Coûteux, donc bref : accumulation de déchets, et blocage de ce qui demande un régime
stationnaire (recherche de cycles).

**Forme.** Pas par instant = base individuelle + gain × surprise, sur une réserve qui s'épuise et se reconstitue. Reprend
ω = κ·s (§10.13), non plus pour séparer E1 mais pour compter les pas ; rejoint D5.

**À la main.** Un événement périodique en Chronos n'est périodique en Kairos que si le débit est constant :
t_K = ∫ω dt. Un débit qui suit la surprise brouille la période. Boucle : tant que la surprise dure, le cycle ne se trouve
pas ; tant qu'il n'est pas trouvé, la surprise dure (à rapprocher de la boucle sur la nouveauté, §31).

**Littérature (résumés, à lire).** Wiehler et al. 2022 (Current Biology) : après une journée de travail exigeant, plus de
glutamate dans le cortex préfrontal latéral et choix plus immédiats ; ne montre pas de destruction de neurones.
Easterbrook 1959 : l'activation resserre le champ des indices (discuté). Débit et largeur seraient deux grandeurs.

## 43. Le filtre en urgence : un double effet de K_ana (2027-01-01, B. Virfollet ; manuscrit §5 et §6)

Quand K_ana monte, l'individu tombe dans un fonctionnement déterministe et écarte les contextes complexes. Manuscrit,
§5 : très élevé, le système se fige en catégories, « tranche avant que les possibles aient interagi, et ne retient que ce
qui était déjà là » (courbe en cloche, strate 3) ; §6 : les termes hors diagonaux s'annulent.

**Dans le modèle.** Déterministe : aucun pas, réponse par le vécu direct. Contextes écartés : à rapprocher de ρ → 1
(occurrences confondues), où le cycle à quatre composé tombe (§37, n = 1024, w = 0,15 : 0,60 à ρ = 0,25, 0,45 à ρ = 1,
gain à distance inchangé). Analogie seulement : ρ y est fixé à l'écriture, aucun filtrage à la réponse n'a été essayé.

**À vérifier.** La note du §5 renvoie à Aston-Jones et Cohen 2005 ; de mémoire, un tonus noradrénergique élevé y
accompagne l'**exploration** (dispersion), le mode phasique l'exploitation. Et la formule scalaire −iλK_ana ne change pas
les probabilités relatives (§20) : le texte décrit l'effet, la formule ne l'exprime pas encore.

## 44. Règle unique : surprise, K_ana, pas, réserve (2027-01-01 ; à la main puis essai)

**Règle.** K = min(1, K₀ + gain × surprise récente), K₀ propre à l'individu. K agit à la réponse, de deux façons : pas
disponibles N = (1 − K)·N₀, pris sur une réserve qui se reconstitue ; part de contexte lue = 1 − K. Répondre : **deux
coups d'œil** directs (deux moitiés des composantes lentes) ; s'ils s'accordent, c'est la réponse, sans pas ; sinon on
déroule les paires vécues, au plus N pas. L'hésitation vient du désaccord, sans seuil posé.

**Divergence avec le §42, à trancher.** Là, la surprise multiplie les battements ; ici, K élevé les retire au déroulement.
Lecture retenue : les battements de l'urgence vont à la perception, non au déroulement. La perception n'est pas modélisée.

**Déductible.** Déroulement sur des paires vécues exactes (*approximation numérique provisoire*) : juste dès que N suffit,
et son coût croît avec la distance. N = 0 : lecture directe seule. **Ouvert** : les deux coups d'œil s'accordent-ils à
tort (pics fondus du cycle), et que devient la distance, en exactitude et en pas ?

**Essai, fixé avant lancement** (`scripts/couture_E5_pas.py`) : N₀ = 8, K ∈ {0 ; 0,25 ; 0,5 ; 0,75 ; 1}, n ∈ {1024,
2048}, w lent ∈ {0,15 ; 0,3 ; 0,6}, ρ ∈ {0,25 ; 0,5}. Prédictions : quand K monte, le cycle à quatre tombe et l'effet de
distance passe des pas (les proches en demandent plus) à l'exactitude. Critères : cycle à quatre > 0,9, liens < 0,05,
et distance en exactitude **ou** en pas (borne basse > 0), au même réglage ; les deux mesures sont données. K est ici un
état imposé : surprise et réserve n'agissent que sur une suite de questions, non codée.

## 45. Deux nettetés, et les fausses certitudes (2027-01-01, précision de B. Virfollet)

**Netteté d'échantillonnage** : plus de battements du Kairos entre deux événements du monde (fréquence de coupure plus
haute), donc **plus de traces distinctes**. C'est elle que visait la netteté liée aux pas. À ne pas confondre avec la
**netteté de rappel**, ou le renforcement d'une trace déjà écrite (§41). La première n'est ni dans le code ni dans l'essai
du §44, où la finesse des traces est fixée à l'écriture et K n'agit qu'à la réponse.

**Mesure ajoutée avant lancement** (descriptive, mécanisme inchangé) : la fausse certitude, deux coups d'œil accordés sur
la mauvaise réponse, donc aucun déroulement. Question : est-ce elle qui fait tomber le cycle à quatre quand K monte ?
**À la main** : « depuis a, c ou d » se déroule en 2 pas ; le budget (8, 6, 4, 2, 0) ne le limite qu'à K = 1. De 0 à
0,75, seul le contexte pesé agit sur le cycle.

## 46. Résultats de la règle à pas (2027-01-01, exploratoire, `docs/results/couture_E5_pas.json`)

60 réglages, 200 mondes ; moyennes par K (cycle à quatre composé) :

| K | juste | fausse certitude | certitude juste | gain à distance, exactitude (d2 / d3-4) | pas (d2 / d3-4) |
|---|---|---|---|---|---|
| 0 | 0,86 | 0,14 | 0,38 | 0,98 / 0,99 | 0,37 / 0,18 |
| 0,25 | 0,83 | 0,17 | 0,35 | 0,98 / 0,98 | 0,37 / 0,19 |
| 0,5 | 0,80 | 0,20 | 0,30 | 0,96 / 0,98 | 0,37 / 0,20 |
| 0,75 | 0,75 | 0,25 | 0,22 | 0,92 / 0,95 | 0,29 / 0,21 |
| 1 | 0,43 | 0,24 | 0,11 | 0,82 / 0,85 | 0 / 0 |

De K = 0 à 0,75, **toute** la perte sur le cycle est de la fausse certitude (le déroulement, sur paires exactes, ne se
trompe pas). La chute à K = 1 vient du retrait des pas, la fausse certitude ne montant plus. À K = 0, ρ = 0,25 donne 0,09 de
fausses certitudes contre 0,20 à ρ = 0,5 ; l'écart disparaît quand K monte.

**Deux réglages admis sur 60** (n = 2048, w = 0,3, ρ = 0,25, K = 0 et 0,25 : cycle 0,95 et 0,91, aucun lien étranger),
**par les pas seulement** (gain +0,05 [+0,02] et +0,06 [+0,03] pas), exactitude au plafond. Effet très petit, choisi parmi
60, graines jetables ; avec le critère du §36 (exactitude), aucun. Non citable, pas de validation.

## 47. Netteté d'échantillonnage, à la main (2027-01-01 ; aucun code)

Entre deux événements du monde, le Kairos bat m fois ; chaque battement dépose une trace, élément √ρ et contexte du
battement. Deux contextes d'un même épisode se ressemblent de γ, deux épisodes sont indépendants. σ = ρ + (1 − ρ)γ.

### 47.1 Lecture A : m traces à la **même place** du monde

Interrogée par son contenu, une trace voit à sa place la masse 1 + (m − 1)σ, et à l'autre occurrence du même élément
(distante de D) la masse mρ. En rangs flous, le pic se déplace de f·D, f = mρ / (1 + (m − 1)σ + mρ).
m = 1 : ρ/(1 + ρ). m grand : ρ/(σ + ρ), **jamais moins qu'à m = 1** (γ = 1 : égal ; γ = 0 : 1/2, fusion complète).
**Plus de traces à la même place ne réduit pas le biais qui fait les fausses certitudes** ; cela n'ajoute aucune
dimension, et ne moyenne que le bruit des contextes. Écartée sur le papier.

### 47.2 Lecture B : chaque battement a **sa propre place**

Un intervalle du monde occupe m rangs : le temps se dilate (la chute au ralenti). Deux éléments à D intervalles sont à
mD rangs : c'est, pour la séparation, des vitesses w multipliées par m. Conséquences déductibles :
- les fausses certitudes tombent quand w·m atteint le régime net (w = 2 au §39 : m ≈ 13 pour w = 0,15), et l'effet de
  distance quitte alors l'exactitude ;
- **la liste des paires vécues devient inutile** dans ce régime : le successeur se lit à la place suivante dans la suite,
  et la suite d'un élément final se reprend à son autre occurrence (recherche sur les éléments : commodité restante) ;
- en rangs flous (w·m petit), le successeur est illisible : sans liste, on ne peut pas dérouler ;
- dérouler coûte mD battements : le temps **croît** avec la distance, à l'inverse de la lecture directe ;
- un débit m variable déforme les durées sans changer l'ordre (rejoint le §42 : la période demande un débit constant).

**Coût.** 9 éléments font 9m traces dans n composantes : le bruit d'une trace seule croît comme √(9m/2n) ; lire
ensemble les m traces d'un élément le compense en partie (estimation, non établie).

### 47.3 Ce qui reste ouvert, et le régime d'essai

En surcapacité (n = 2048) rien ne se voit. En régime chargé (n = 64 à 256) : gain de séparation contre coût de charge,
d'où une **courbe en U des fausses certitudes selon m**, minimum attendu vers m ≈ π/w. Son existence et sa place ne se
déduisent pas : c'est l'objet d'un essai, avec les témoins « m = 1 » et « vitesses w·m sans traces supplémentaires ».

### 47.4 Auto-réglage proposé

Signal déjà présent, sans seuil : après avoir écrit, deux coups d'œil relisent le dernier pas. Désaccord : m monte de 1.
Accord : m baisse de 1 avec probabilité q (le prix de l'énergie, propre à l'individu). À l'équilibre, le taux
d'hésitation vaut q/(1 + q). **Angle mort** : une fausse certitude ne produit aucun désaccord ; seule la surprise du
monde (l'événement suivant contredit la lecture) peut alors faire monter m. Réserve d'énergie : plafond sur m.

## 48. Comparer par sous-échantillonnage (2027-01-01, B. Virfollet ; à la main)

On écrit finement (m battements par événement) et l'on **compare au grain que l'on choisit** : un pas de lecture de k
rangs. D'abord gros, puis plus fin seulement si l'on ne départage pas.

**À la main, rangs exacts et grille placée au hasard.** Deux éléments à d rangs tombent dans la même case avec la
probabilité max(0, 1 − d/k). Sans affiner (urgence) : erreur (1/2)·max(0, 1 − d/k), donc effet de distance en
**exactitude**. En divisant k par deux jusqu'à départager : réponse juste, et d'autant plus de niveaux que les éléments
sont proches (≈ log₂(k₀/d)), donc effet de distance en **temps**, dans le sens observé. Une seule mémoire, sans liste ;
l'ordre vécu reste dans les rangs fins, donc le cycle aussi.

**Porteur possible.** Les composantes lentes sont un grain gros, les rapides un grain fin (§39) : lecture successive, non
mélange (§40). **Risque** : au grain gros, deux occurrences confondues donnent un accord faux, donc aucun affinage.

**Déductible** avec des rangs exacts ; **ouvert** sous charge et bruit : l'effet en temps tient-il avec peu de fausses
certitudes ? Témoin : lecture toujours fine, au même budget de battements.

## 49. Apparier à deux grains pour construire des suites neuves (2027-01-01, B. Virfollet ; hypothèse)

« x y z » s'apparie à « x a b c y d e f z » : la première est l'**ossature** de la seconde (ici régulière, un rang sur 4).

**À la main.** Avec les phases, changer de grain revient à tourner la suite courte de r^(kp) au lieu de r^p : la résonance
avec la longue compte les ancres retrouvées (3 au bon k, peu ailleurs). Les rangs flous **tolèrent** des écarts
irréguliers, d'environ 1/w : ici le flou sert.

**Ce que cela permet.** Les ancres communes autorisent à remplir les intervalles d'une ossature avec les segments d'une
autre : « x a b c y » et « y p q z » donnent « x a b c y p q z », jamais vécue : **adoptée** (§26), jouable en imagination,
de poids faible tant qu'elle n'est pas vécue (§35.1). L'ossature devient un symbole du niveau au-dessus.

**Risques.** Explosion des combinaisons, bridée par l'oubli et la surprise ; une ancre reconnue hors de son contexte
raccorde à tort. **Ouvert** : ancres à intervalles réguliers (mesure) ou seulement dans le même ordre ?

## 50. Improviser : un cadre choisi, puis des intervalles remplis (2027-01-01, récit de B. Virfollet au piano)

Avant de jouer : un ensemble de notes (d'où les gammes possibles) et un accompagnement à 3 ou 4 temps. Puis les
intervalles se comblent d'une progression assez régulière pour que l'oreille s'habitue, par la pédale ou un motif répété
sur les notes de base. Cas particulier, très régulier : une boîte à jouets en regard de la vie.

**Lecture pour le modèle.**
- Le cadre est **choisi d'avance** : il restreint les candidats (contexte), il n'est pas apparié après coup.
- Deux sortes d'ancres : la **mesure**, à intervalles réguliers (le grain k) ; la **progression**, dans un ordre.
- La mesure est le régime stationnaire du §42 : débit constant, sans quoi rien de périodique ne se trouve.
- Motif répété : l'invariant ; ce qui le remplit : le variable (§29).
- Le joueur règle la surprise **de l'écoute qu'il imagine**, ni nulle ni totale : le réglage du §47.4, en production.

Dans la vie, le cadre est partiel et la mesure n'est pas donnée : il faut les trouver.

## 51. Comparaison à deux grains en mémoire chargée (2027-01-01 ; essai, fixé avant lancement)

Suite de 9 éléments **écrite d'avance** (la couture est hors de l'essai), m battements par événement (m places par
élément), contextes omis (aucun élément répété). Vitesses réparties également par octave sur 5 octaves, de 2 à 1/16 (mon
choix : assez de composantes lentes pour un grain gros). **Grain k** : lire les composantes de vitesse ≤ π/k sur une grille
de pas k, décalée au hasard. Comparer x et y : à chaque grain, deux coups d'œil (deux moitiés) ; s'ils donnent le même
ordre, c'est la réponse ; sinon on affine, k = 16, 8, 4, 2, 1. Aucun départage : sans préférence. Coût : places
parcourues × composantes lues. Témoin : lecture fine seule (k = 1). Urgence : nombre de grains permis limité.
n ∈ {64, 128, 256, 512}, m ∈ {1, 2, 4, 8}, 500 mondes.

**Critères, au même réglage** : exactitude > 0,9 et au moins celle du témoin − 0,02, pour un coût moindre ; fausses
certitudes < 0,05 ; plus de grains pour les proches (d ≤ 2) que pour les éloignés (d ≥ 4), borne basse > 0.
**À la main** : sans bruit, les trois sont acquis ; la seule question est la charge.

## 52. Résultat de la comparaison à deux grains (2027-01-01, exploratoire, `docs/results/comparaison_deux_grains.json`)

**Témoin corrigé après un premier lancement** : la lecture fine n'avait qu'un essai contre cinq ; ajouté « fine, jusqu'à
cinq essais » (`fin5`), seul témoin à armes égales. Les critères sont relus contre lui.

- **Exactitude** : à grains ≤ fine×5 partout. Écart de 0,02 à 0,05 en forte charge (n = 64 ; n = 128, m = 1), nul à partir
  de n = 256. Fausses certitudes voisines (0,05 contre 0,04 à n = 64, m = 4).
- **Coût** (places × composantes) : de 1,6 à 26 fois moindre. La mesure favorise le grain gros **par construction** ; ce qui
  ne se déduisait pas est que l'exactitude tienne.
- **Temps** : plus de grains pour les proches (déductible à la main, §48) : observé.
- **Urgence** (un à trois grains permis) : effet de distance en exactitude (m = 4, n = 128, un grain : proches 0,57, loin
  0,88). À m = 1 le grain 16 ne départage rien (hasard), comme attendu.
- **Courbe en U selon m** (§47.3, prédite) : présente en forte charge (n = 64 : 0,87, 0,92, 0,93, 0,87 pour m = 1, 2, 4, 8).

Portée : suite écrite d'avance, éléments distincts (ni couture ni cycle), vitesses par octaves et mesure du coût choisies
par moi, graines jetables. Montré : comparer du gros au fin atteint à quelques points près la lecture fine répétée, à
moindre coût, et donne les deux formes de l'effet de distance.

## 53. La comparaison à deux grains sur la couture (2027-01-01 ; essai, fixé avant lancement)

Couture et traces du §39, avec m battements par événement (chaque trace occupe m places) et les vitesses par octave du
§51 ; la couture lit toutes les composantes. Répondre « depuis c, x ou y d'abord ? » : du gros au fin (k = 16 … 1), deux
coups d'œil par grain ; sans accord, sans préférence. Deux variantes : **sans liste**, et avec le déroulement des paires
vécues (8 pas) en secours. Témoin : fine, cinq essais. n ∈ {256, 512, 1024}, m ∈ {1, 2, 4}, ρ ∈ {0,25 ; 0,5}, 200 mondes.

**Critères, au même réglage et sans liste** : cycle à quatre > 0,9 ; fausses certitudes < 0,05 ; liens étrangers < 0,05 ;
exactitude au moins celle du témoin − 0,02, à moindre coût ; distance en grains (borne basse > 0). La variante avec liste
est donnée à part. **Contrôle de l'instrument** : la chaîne doit compter 9 places.

Avant lancement, le contrôle a révélé une faute : au grain gros, un élément dans la même case que le contexte était tenu
pour « pas devant », et l'autre l'emportait avec assurance. Corrigé : ce grain ne départage pas, on affine.

## 54. Résultat sur la couture (2027-01-01, exploratoire, `docs/results/couture_E5_grains.json`)

**18 réglages, aucun admis, sur un seul critère** : cycle à quatre 0,875 au plus, sans liste (seuil 0,9). Tous les autres
sont tenus partout : fausses certitudes ≤ 0,010, liens étrangers 0, exactitude à 0,012 au plus du témoin à cinq essais
(0,96), coût 1,3 à 5 fois moindre, plus de grains pour les proches (borne basse +0,14 à +0,24), chaîne de 9 places.

**Le plafond est structurel** : 0,875 = (3 + 0,5)/4. Dans la suite « a b c d a », depuis d il n'y a que a devant ; b et c
restent sans réponse. La lecture fine plafonne de même. Avec la liste en secours : 1,00, par construction.

**Règle manquante, écrite au §47.2 avant l'essai et omise du §53** : reprendre la suite à l'autre occurrence de son dernier
élément. Son effet est déductible (structure exacte) : à ajouter comme règle vérifiée par test, non comme un résultat ; elle
demande de reconnaître le dernier élément (recherche sur les éléments, approximation). Non essayés sur la couture :
l'urgence (grains limités) et la charge forte (n ≥ 256 ici).

## 55. Reprise par l'autre occurrence, et urgence (2027-01-01 ; essai, fixé avant lancement)

**Reprise** (§47.2) : rien devant le contexte, on lit le dernier élément de la suite (recherche sur les éléments,
approximation) et l'on repart de sa première occurrence s'il en a une avant ; deux éléments dans la dernière case : à
affiner. Effet déduit sur le cycle à quatre : 1,00 en structure exacte (contrôle).

**Urgence** : seuls les j premiers grains (j = 1, 2, 3, 5) ; faute d'accord, sans préférence. Témoin : lecture fine, j
essais (plus chère à chaque j). Mêmes 18 réglages, sans liste, mondes neufs.

**Questions ouvertes et critères** : sous urgence, les fausses certitudes restent-elles < 0,05 à chaque j, y compris sur le
cycle ? L'effet de distance passe-t-il dans l'exactitude (éloignés − proches, borne basse > 0, à j = 1, 2 ou 3) ? À
j = 5 : les critères du §53, cycle à quatre compris.

## 56. Résultats : reprise et urgence (2027-01-01, exploratoire, `docs/results/couture_E5_urgence.json`)

**15 réglages sur 18 admis** ; les trois écartés (m = 1) le sont sur le coût seul, égal à celui du témoin.

- **Cycle à quatre** avec tous les grains : 0,96 à 1,00 (reprise : effet déduit à la main, règle ajoutée après le §54).
- **Urgence** : fausses certitudes < 1 % à chaque j ; le système **hésite**, il ne se trompe pas. La distance passe dans
  l'exactitude (m = 4, deux grains : proches 0,90, éloignés 0,94 ; m = 2, trois grains : 0,91 contre 0,96), les
  hésitations valant 0,5. Cycle composé perdu avant les grains fins (m = 4 : 0,50, 0,55, 0,91 à j = 1, 2, 3).
- **Le témoin contredit l'avantage en urgence** : une seule lecture fine donne 0,99 à 1,00. À **nombre d'essais égal**,
  lire fin d'emblée est meilleur ; le gros grain d'abord ne gagne que si l'urgence limite la **dépense** (coût total 2,1
  et 5,6 fois moindre à m = 2 et 4, égal à m = 1). Mémoire peu chargée ici.

Portée : E5 seul ; une même mémoire donne chaîne, cycle composé sans liste, aucun lien étranger et l'effet de distance
(en grains ; en exactitude sous urgence). E1 non essayé sur cette mémoire : l'unité demandée par le Cahier n'est pas établie.

## 57. E1 sur la mémoire (2027-01-01) : la mémoire cousue ne le peut pas, et le critère laisse passer le vide

**57.1 À la main.** La couture garde une place par élément et ne retient aucune répétition : aucune fréquence, donc **E1 est
impossible** sur cette mémoire. Il faut que chaque instant vécu reste une trace (§34, §35.1), la suite cousue étant un
symbole adopté bâti dessus.

**57.2 Lecture essayée : rappels comparés** (`scripts/explo_rappels_compares_E1.py`, calcul exact, mondes 30001-30200). Un
rappel par candidat jusqu'à ce qu'un seul soit vu. Pour α ≤ 0,5, E1 et garde-fou passent à la lettre (α = 0 : 0,594 / 0,551
et 0,707 / 0,803). **Passage vide** : « F et B » n'est jamais préféré en majorité ; sur les divergents, P(oui) = 0,15 où
« non » est attendu et 0,34 où « oui » l'est.

**57.3 La règle du §14 fait de même.** Séparé par réponse attendue (oui / non), sur les divergents :

| α | E1 | garde-fou |
|---|---|---|
| 0,2 | 0,03 / 1,00 | 0,84 / 0,84 |
| 0,5 | 0,19 / 1,00 | 0,56 / 0,56 |
| 0,75 | 0,48 / 1,00 | 0,30 / 0,30 |
| 1 | 1,00 / 1,00 | 0,00 / 0,00 |

Les succès de E1 du §14 sont de cette sorte (ceux du §22 reposaient sur la même règle, non revérifiés case par case ; §32.1
de même, une règle à un rappel) : le seuil sur la **moyenne** cibles-témoins est franchi en
répondant presque toujours « non ». Aucun α de cette famille ne dépasse 0,5 dans toutes les cases.

**Proposition, non appliquée** (un critère qu'un témoin satisfait sans l'effet est à redéfinir) : exiger la borne basse
> 0,50 **séparément** là où « oui » est attendu et là où « non » l'est, pour E1 comme pour son garde-fou.

**La tension de fond.** E1 demande la confirmation, le garde-fou la probabilité, avec la même règle. Les candidats de E1
sont emboîtés (« F et B », « B »), ceux du garde-fou non : « comparer ce qui diffère » donnerait les deux, mais c'est un
aiguillage selon la forme, que le Cahier compte comme contrôle.

## 58. Point d'architecture : E5, E1 et le garde-fou (2027-01-01 ; aucun code, Cahier inchangé)

### 58.1 État des lieux
- **E5, la part « distance et cycle »** : couture, une trace par occurrence, comparaison du gros au fin, reprise :
  15/18 réglages (§56), exploratoire, suite cousue en vitesses par octaves. Réserves : les **origines** (Cahier §8), seconde
  moitié de E5, n'ont pas été essayées ; en urgence, une seule lecture fine fait aussi bien ou mieux à essais égaux.
- **E1** : le critère (moyenne cibles-témoins) laisse passer un « non » quasi constant ; la suite cousue seule ne garde pas
  les fréquences.

### 58.2 Ce qui converge
Une couche de traces (une par instant vécu) et des suites adoptées bâties dessus (§34, §35.1). La même mémoire se
rappelle dans **deux sens** : de la description vers le candidat (P(X | v) : probabilité), du candidat vers la
description (P(v | X) : ressemblance).

**À la main.** Comparer P(v | F et B) à P(v | B) revient exactement à comparer P(F | B, v) à P(F | B) : le rappel **depuis
le candidat** donne la référence de E1 (la confirmation), sans taux de base ni α. Sur des fréquences exactes, toutes les
cases de E1 passent : c'est un contrôle, non un résultat. La même lecture échoue au garde-fou actuel sur les divergents
(c'est α = 1).

### 58.3 Ce qui résiste
- Aucun α ne tient E1 et le garde-fou case par case (§57).
- Le garde-fou est posé dans les mêmes conditions que E1 : un changement de régime selon la question est un aiguillage.
- Rien ne relie encore le grain de lecture des positions (E5) au sens du rappel (E1) : le rapprochement est une analogie.
- Unité (Cahier §1) : deux couches et deux sens, une seule mémoire et les mêmes paramètres à montrer.

### 58.4 Observation qui porte sur le garde-fou
Tversky et Kahneman 1983 (p. 298-299, texte extrait et lu) : corrélation entre les rangs moyens de probabilité et de
ressemblance de huit énoncés, **0,96** (Bill) et **0,98** (Linda), énoncés non emboîtés compris. Dans ce cadre (portraits,
format standard, sans fréquences apprises), les sujets ne suivent pas la probabilité là où le garde-fou l'exige. Limite :
ce ne sont pas des fréquences apprises par flux.

### 58.5 Options
| | Contenu | Force | Faiblesse | Risque ad hoc |
|---|---|---|---|---|
| A | une règle, deux régimes : urgence = ressemblance (E1), temps = comptage (garde-fou), réglés par l'attention | relie aux pas et à K | E1 et garde-fou sont posés au même régime : il échoue, ou bien la question choisit le régime | élevé |
| B | critère E1 case par case (oui / non attendus) | supprime le passage vide | seul, ne rend rien admissible | faible |
| C | défaut : rappel depuis le candidat ; comptage par pas quand le format ou le temps l'appellent (E4) ; garde-fou revu | une règle par défaut, sans paramètre ; conforme à 58.4 ; E4 en découle | E1 devient déductible sur fréquences exactes ; le garde-fou perd sa fonction et il en faut un autre | moyen : réviser une exigence après échec |

**Recommandation : B, puis C.** Le contenu non déductible passe alors à ceci : avec une mémoire apprise du flux, bornée,
**la même** mémoire et les mêmes réglages donnent-ils E1 (rappel depuis le candidat), E4 (comptage quand on a des pas) et
E5 ? Garde-fou de remplacement à définir sur une observation, non sur la commodité : par exemple, le passage à l'inclusion
respectée quand le comptage est permis (E4, déjà au Cahier).

## 59. Protocole conjoint E1 + E4 + E5, posé à la main (2027-01-01 ; aucun code)

**Mémoire.** Une **trace** par instant vécu : des éléments (vecteurs de phases), chacun à une place, et le contexte. Une
scène de E1 = éléments à la même place ; une paire de E5 = deux places successives. Seuls des éléments à places différentes
sont cousus en suites (§53, reprise §55). Capacité C comptée en places, partagée entre traces et suites ; quand elle est
pleine, une trace tirée au hasard est remplacée. Un seul flux par monde, scènes et paires mêlées.

**Lectures.**
- **E1** (standard) : pour chaque candidat (« F et B », « B »), on réveille des traces qui le contiennent et on regarde si
  la description v y est ; le plus de v l'emporte ; égalité : on continue, puis au hasard.
- **E4** (fréquences) : parmi les traces contenant v, on compte B, puis F et B.
- **E5** : comparaison du gros au fin avec reprise (§55).

**Passage à la main.** 12 scènes. 6 contiennent B, dont 1 contient v ; parmi elles, 3 contiennent F, dont celle qui
contient v. « F et B » : 1/3 ; « B » : 1/6 → **oui**. Référence : P(F | B, v) = 1/1 > P(F | B) = 3/6 → oui. En fréquences,
sur les traces contenant v : F et B ≤ B, **par construction**.

**Ce qui est déductible.**
- E4 est un **contrôle** pour ce système (Cahier, E4) ; le choix du sens de rappel par le format est un aiguillage déclaré.
  Le garde-fou de E1 ne mord donc pas ici.
- E1 sur mémoire illimitée et comparaison exacte : 1,00 partout (identité de Bayes). Mémoire bornée : un estimateur bruité
  mais orienté dépasse 0,50 ; attendu dès que quelques traces contiennent v (prédiction, non calculée).
- E1 ne lit que les traces, E5 que les suites. Avec la seule capacité en commun, le test conjoint **juxtapose** deux essais.

**Couplage proposé.** La même règle de lecture : **m battements = m places examinées** par trace. En E5, m places par
événement ; en E1, m des trois attributs de v comparés par trace réveillée. À m = 3, comparaison exacte ; à m = 1, elle se
réduit aux fréquences attribut par attribut, qui diffèrent de la référence dès que les attributs dépendent. Question
ouverte : existe-t-il un m (et un C) qui tienne E1 et E5 ? La part E1 à mémoire illimitée se **calcule** avant tout code.

**Critères, séparés.**
| Effet | Réussite | Statut |
|---|---|---|
| E1 | quatre scores, borne basse > 0,50, au moins 100 items chacun | critère |
| E4 | erreur d'inclusion sur les cibles réduite d'au moins moitié | contrôle |
| E5 chaîne, cycle, sans lien | chaîne ≥ 80 %, trois précédences du cycle, aucune préférence sans lien | contrôles |
| E5 distance | différence (d = 3, 4 moins d = 2), borne basse > 0, cycle conservé | critère |
| E5 origines | non essayé | manquant |

Réglage admis : les trois effets avec le **même** (C, m). Graines neuves (60001 et suivantes). Exploratoire.

## 60. Une seule réserve de traces, une seule lecture (2027-01-01, exploratoire)

E4 réussi par construction en comptant les mêmes traces : propriété du modèle (l'inclusion y est respectée), non une
faiblesse du Cahier. Le problème ouvert est l'unification.

**Mécanisme.** Une réserve ; une trace = des éléments à des places. Scène : tous à la même place. Paire vécue : deux places.
La couture **écrit dans la même réserve** une trace plus longue. Lecture unique, pour deux candidats à départager :
réveiller les traces qui contiennent les éléments du candidat ; dans chacune, examiner m places et dire si la condition
tient (E1 : la description y est ; E5 : l'ordre demandé) ; tant qu'elles ne départagent pas, continuer.

**Passage à la main.** Réserve : six scènes (présence de a, b, c de la description v) et les paires x y, y z.

| trace | contient | a b c |
|---|---|---|
| 1 | F, B | 1 1 1 |
| 2 | F, B | 1 1 0 |
| 3 | F, B | 0 0 1 |
| 4 | B | 1 0 0 |
| 5 | B | 0 1 0 |
| 6 | B | 0 0 0 |

| m | « F et B » | « B » | réponse | « oui » avec une trace par candidat |
|---|---|---|---|---|
| 1 | 2/3 | 4/9 | oui | 0,71 |
| 2 | 4/9 | 2/9 | oui | 0,74 |
| 3 | 1/3 | 1/6 | oui | 0,71 |

E5, « x avant z ? » : avant couture, aucune trace ne contient x et z, donc hésitation. La couture de x y et y z écrit
x y z ; le même réveil la trouve et les places donnent x avant z.

**Calcul exact sur E1** (`scripts/explo_m_places_E1.py`, mondes 30001-30200, mémoire illimitée) : les quatre scores
dépassent 0,50 pour m = 1, 2, 3, avec une trace par candidat (0,52 à 0,70) comme à la limite de nombreuses traces (0,71 à
1,00). Témoins (B ignoré, « F et B » évoqué, P(F | v) > 0,5, toujours oui) : chacun a un score au plus égal à 0,24.

**Portée.** Montré : l'examen partiel de la description garde E1. Conditions : fréquences exactes, réveil par le candidat
gratuit et entier, m appliqué à la description seule. Non testé : mémoire bornée et partagée ; E5 avec la couture écrite
comme trace (les essais §54-§56 avaient des suites à part, et m = 1, 2, 4, non 3) ; un monde où les mêmes éléments sont à
la fois co-présents et successifs. E1 passant à tout m, ce paramètre ne départage rien : l'unification se joue sur la
réserve commune.

## 61. Oubli périodique et essai de la réserve unique (2027-01-01, prévisions avant essai)

**Revu.** Une scène qui résonne presque entièrement avec une trace (même contenu) la renforce de 1 au lieu d'en écrire
une autre ; une paire déjà présente dans le bon ordre renforce la suite qui la porte. La force est tenue **par trace**
(une suite cousue s'efface ou reste d'un bloc).

**Oubli.** Tous les T instants, chaque force est divisée par deux ; sous 0,3, la trace est supprimée. Une trace vue une
fois survit à un oubli, pas à deux. Règle locale, aucune capacité globale.

**À la main.** Un état de scène de probabilité p par instant est attendu p·T fois par période : les scènes fréquentes
restent avec une force proche de leur fréquence, les rares disparaissent. Avec p moyen ≈ 0,5/256 et T = 50, il reste de
l'ordre de cinquante scènes. Chaque paire vécue (13 paires, 3,8 % chacune) revient assez pour que les suites tiennent.

**Monde.** 16 éléments (8 attributs à deux valeurs), les mêmes pour E1 et E5. Un instant sur deux est une scène (les 8
valeurs d'un état), l'autre une paire : chaîne sur les 8 valeurs positives, cycle à quatre sur 4 valeurs négatives, deux
chaînes courtes sans lien sur les 4 autres.

**Prévisions.** E1 passe, sauf peut-être à petit T ; E5 se comporte comme au §56. **Le couplage est faible** : une scène
ne témoigne pas d'un ordre (une seule place), une suite ne témoigne pas d'une présence commune (une place par élément).
Avec un oubli par trace, E1 et E5 ne partagent que le format, la lecture, T et m. Issue largement prévisible ; l'essai
vérifie l'instrument et l'effet de T.

## 62. Ranger les traces dans une mémoire associative (2027-01-01, à la main ; calcul exact d'appui)

**L'obstacle.** Une mémoire auto ou hétéro-associative à synapses entre deux éléments (W = Σ f · s s†) ne retient que des
comptes **par paires**. La lecture de E1 demande P(v_i | F et B) : trois éléments. Avec la superposition linéaire, deux
mondes de mêmes paires donnent le même W, quelle que soit la dimension. Calcul exact (mondes 30001-30200), scores div
oui / div non / conv oui / conv non :

| statistiques disponibles | scores |
|---|---|
| paires, rappels additionnés | 0,80 / **0,09** / 0,94 / **0,37** |
| paires, combinées en produit | **0,38** / **0,19** / 0,90 / 0,83 |
| triplets (F, B, v_i), m = 1 | 0,72 / 0,71 / 0,81 / 0,77 |

Portée : deux combinaisons de paires essayées ; qu'aucune règle sur les paires ne passe n'est pas démontré.

**Mécanisme proposé.** Des cellules de **conjonction** : chacune reçoit k entrées et ne répond que si toutes sont
présentes. Sa synapse : +1 à chaque réponse, multipliée par γ à chaque oubli, coupée sous le seuil. Revu et oubli sont
alors la même règle locale, sans recherche de la trace identique. L'ordre nécessaire est |candidat| + m : **k = 3** pour
E1 à m = 1. La lecture est un rappel : présenter F et B, laisser les deux valeurs d'un attribut en compétition ; la
gagnante, tirée selon les forces, vaut un battement.

**À la main** (scènes du §60). Cellules (F, B, a=1) : 2, (F, B, a=0) : 1, donc 2/3 ; de même b et c. Cellules (B, a=1) : 3,
(B, a=0) : 3, donc 1/2 ; b 1/2, c 1/3 ; moyenne 4/9. « F et B » l'emporte.

**Ordre (E5).** La synapse devient complexe : le module est la force, la phase la place relative (0 : ensemble ; θ : après).
C'est la mémoire hermitienne des §18-§22, avec une seule règle d'écriture et d'oubli ; E1 lit les modules de conjonctions
d'ordre 3, E5 les phases des paires par rappel itéré. Acquis (§19, §22, exploratoire) : effet de distance et cycle, avec
vecteur propre exact (approximation globale). Non essayé : le rappel itéré à sa place, le cycle à quatre sans liste.

**Coût.** 8 attributs : 448 cellules pour tous les triplets. En général le nombre croît comme le cube ; un câblage tiré au
hasard en laisse manquer, et le système hésite sur ces triplets. Rapprochement avec l'expansion du gyrus denté puis CA3
(Marr 1971) et les mémoires associatives denses (Krotov et Hopfield 2016) : références de mémoire, à vérifier.

## 63. Résultats : réserve unique avec oubli (2027-01-01, exploratoire, `docs/results/reserve_unique.json`)

`scripts/reserve_unique.py`, 30 mondes (60001-60030), 3000 instants, n = 512, mêmes 16 éléments pour E1 et E5.

| T (traces de scène gardées) | 50 (24) | 200 (61) | 800 (125) | sans oubli (147) |
|---|---|---|---|---|
| m = 1, borne basse la plus faible : une trace / beaucoup | 0,46 / 0,51 | 0,49 / 0,54 | **0,52** / 0,63 | **0,52** / 0,63 |
| m = 2 | 0,44 / 0,51 | 0,48 / 0,55 | **0,53** / 0,66 | **0,53** / 0,67 |
| m = 3 | 0,45 / 0,49 | 0,44 / 0,53 | 0,50 / 0,63 | **0,51** / 0,65 |

- **E1** : à la limite de nombreuses traces, 11 réglages sur 12 passent les quatre scores ; avec une trace par candidat,
  5 sur 12, tous à T ≥ 800, avec une marge faible (0,51 à 0,53).
- **E5** : aux 12 réglages, cycle à quatre 0,99 à 1,00, exactitude 1,00, aucun lien étranger, fausses certitudes < 1 %.
  L'effet de distance apparaît **seulement sous urgence** (j = 2 ou 3) ; avec tous les grains, l'exactitude sature. Témoin
  de lecture fine non relancé.
- Lecture des scènes sans erreur ; 4 suites (chaîne, cycle, deux courtes).

**Prévisions (§61).** Tenues : E1 souffre aux petits T ; E5 ne dépend pas de T. Le couplage reste faible comme attendu.

**Portée.** Montré : une même réserve, avec oubli, donne E1 et E5 aux mêmes réglages (m = 1 ou 2, T ≥ 800, une trace par
candidat). Conditions : scènes et suites ne témoignent pas l'une pour l'autre ; à T = 800 l'oubli retire peu (125 traces
contre 147). Non testé : mémoire associative (§62), origines de E5, témoins à armes égales, mondes plus grands.

## 64. Rappel pas à pas pour l'ordre, à la main (2027-01-01 ; avant tout balayage)

**Synapse.** Une cellule de paire porte w = c + i·(après − avant) : la partie réelle compte la présence commune, la partie
imaginaire le **solde** d'ordre. Écrire avec un déphasage de π/2 garde les deux comptes séparés : les scènes ne tirent pas
la phase de l'ordre (avec un autre angle, trois comptes tiendraient dans deux réels). Le rappel d'ordre lit le signe de la
partie imaginaire ; son angle de rotation θ est un paramètre **de lecture**, distinct de l'écriture.

**Rappel local.** Le contexte est tenu à la phase 0. À chaque pas, chaque élément additionne son état et les messages de
ses voisins (tournés de +θ vers l'aval, −θ vers l'amont), puis garde la phase seule. « x avant y » : x de plus petite
phase ; un seul atteint : lui ; aucun : hésitation.

**Cycle à quatre a → b → c → d → a, depuis a, θ = 0,85.** Pas 1 : b = 0,85 ; d = −0,85. Pas 2 : c reçoit 1,70 de b et
−1,70 de d, de somme réelle négative : c = π. Ensuite b reçoit 0,85 de a et π − 0,85 de c : b = π/2 ; de même d = 3π/2.
Depuis a : c (π) avant d (3π/2). Juste, et par symétrie depuis les quatre contextes.

**Bornes** (vérifiées par un calcul de quelques lignes, non commité).
- Cycle de N : juste si π/N < θ < 3π/N ; au-dessous, b, c, d retombent sur la phase 0 ou π et la lecture s'abstient ou
  confond.
- Chaîne de L : phases exactes k·θ, ordre conservé si θ < 2π/(L − 1).
- Cycle à 4 et chaîne de 8 ensemble : 0,785 < θ < 0,898. Chaîne de 9 : aucun θ unique. Il faudrait plusieurs vitesses
  de lecture.

**Effet de distance : un confondant.** Avec j pas, seuls les éléments à moins de j du contexte sont atteints. Dans les
questions « depuis le début », les paires éloignées ont un x plus proche (d = 2 : x à 2-5 ; d = 4 : x à 2-3). À j = 3 :
proches 0,75, éloignés 0,90, **sans qu'aucune distance soit comparée**. Le critère E5 tel qu'écrit peut donc passer par la
position ; il faut comparer à x égal. Non vérifié : si l'effet du §56 en dépend.

**Câblage.** L'ordre n'emploie que des paires (N²). Les triplets de E1 peuvent être recrutés à la première co-activation et
coupés par l'oubli : leur nombre est borné par le vécu (56 par scène de 8 éléments), non par N³. Non essayé.

## 65. Contrôle à x égal, séquences imbriquées, croissance des cellules (2027-01-01)

**Contrôle du confondant sur le §56** (`scripts/controle_x_egal_E5.py`, mêmes mondes et tirages ; écart au §56 : 1e-15).
Réglages où la distance passe, sur toutes les questions / à x = 2 ou 3 seulement : j = 1 : 6 / 6 ; j = 2 : 12 / 12 ;
j = 3 : 13 / 13 (sur 18). **L'effet du §56 tient à x égal** : il ne vient pas de la position. Le confondant du §64 vise le
rappel pas à pas, non la comparaison par grains.

**Séquences imbriquées** (proposé par Bertrand ; à la main, non codé). Des suites d'au plus quatre places, chacune devenant
un symbole placé dans une suite supérieure. Neuf éléments : S1 = (a b c), S2 = (d e f), S3 = (g h i), T = (S1 S2 S3).
Avec θ = π/2, une seule vitesse suffit : suites de 4 au plus (θ < 2π/3) et cycle de 4 (π/4 < θ < 3π/4). « b avant h ? » se
lit dans T (S1 avant S3) ; « e avant f ? » dans S2. La limite de quatre vient du tour de phase. Ouvert : qui ferme une
suite (quatre places, pause, surprise), le lien d'appartenance, et l'effet d'une frontière à distance égale.

**Croissance des cellules** (proposition, non essayée). Création à la première co-activation ; renfort à chaque retour ;
coupure par l'oubli ; un groupe souvent renforcé devient un symbole, qui compte pour un élément dans de nouvelles
conjonctions (la profondeur croît, l'ordre des cellules reste 3). Borne : avec s éléments actifs par instant, γ = 0,5 et
seuil 0,3, la force totale après un oubli est au plus C(s,3)·T, donc les cellules vivantes sont au plus
C(s,3)·T/0,3, plus C(s,3)·T créées avant l'oubli suivant : environ 4,3·T·C(s,3), **indépendamment de la taille du monde**.
s = 8 : 56 triplets par instant ; s = 4 : 4. L'attention (s petit) et les symboles limitent la croissance ; leur effet sur
E1 n'est pas mesuré.

## 66. Rappel à une vitesse sur suites imbriquées : codé (2027-01-01)

`scripts/rappel_imbrique.py`, `tests/test_rappel_imbrique.py`. **Règle de formation**, paire par paire, sans liste : deux
membres libres font une suite ; un membre libre rejoint la suite de l'autre s'il reste une place, sinon il en ouvre une
neuve, reliée au niveau au-dessus ; deux suites fusionnent si elles tiennent à quatre, sinon elles sont reliées au-dessus.
**Lecture** : on compare au premier niveau commun, depuis le membre qui contient le contexte, θ = π/2.

**Contrôles** (issue démontrable : chaque suite est un segment d'un seul tenant) : chaînes de 3 à 40, tous ordres de vécu
tirés, toutes paires justes ; cycle à quatre juste depuis tout contexte ; chaînes étrangères sans réponse.

**Nombre de pas limité** (chaîne de 8, 300 ordres). Un seul pas suffit presque : 0,99 / 1,00 (proches / éloignés), aussi à
x égal. **Pas d'effet de distance** : l'imbrication rapproche tout, et seuls les pas du niveau de comparaison sont
comptés (monter et descendre sont gratuits, choix de cet essai). Effet de frontière à d = 1 et un pas : même suite 0,89,
suites différentes 0,99.

**Portée.** Montré : des suites de quatre, une vitesse, une règle locale de formation composent des chaînes longues et le
cycle. Non représenté : vecteurs bruités, oubli, présence commune (E1), coût du changement de niveau. L'effet de distance
de E5, obtenu par les grains (§56, §65), **n'est pas** reproduit par ce rappel.

## 67. Effet de comparaison et coût d'accès : deux grandeurs (2027-01-01, à la main, aucun code)

**Définitions.** Deux positions x < y, distance d = y − x, suites de quatre. h : niveau où elles se rejoignent ; δ :
écart **à ce niveau** (1 à 3), seul vu par la comparaison.
- **Comparaison** C(δ) : plus l'écart est grand, plus c'est sûr et rapide ; vient du bruit ou du grain.
- **Accès** c·(h − 1) : changer de niveau coûte ; vient de l'arbre.

**Pourquoi le §66 sature.** D'abord parce que les phases y sont exactes : C n'existe pas. Facturer l'accès seul ne
donnerait que l'effet inverse.

**Somme** (16 éléments, quatre suites alignées sur le début ; C = 1/δ, choix d'illustration) :

| d | 1 | 2 | 3 | 4 | 8 | 12 |
|---|---|---|---|---|---|---|
| part de paires à cheval (h = 2) | 0,20 | 0,43 | 0,69 | 1 | 1 | 1 |
| C moyen | 1 | 0,71 | 0,79 | 1 | 0,50 | 0,33 |
| total, c = 0 | 1 | 0,71 | 0,79 | 1 | 0,50 | 0,33 |
| total, c = 0,5 | 1,10 | 0,93 | 1,14 | 1,50 | 1,00 | 0,83 |

La courbe **n'est monotone dans aucun cas** : à chaque frontière, δ retombe à 1. Le pire est d = 4 (juste au-delà d'une
suite), quel que soit c ≥ 0. « Très loin = plus long » demande un niveau de plus (64 éléments) ; la dent de scie se
répète alors à chaque échelle.

**Critère E5 actuel** (chaîne de 7, suites (a b c d)(e f g), paires intérieures) : C moyen 0,83 à d = 2, 1 à d = 3 et 4 :
**inversé**, même sans facturer l'accès. Le signe dépend de la place des frontières ; autres découpages non calculés.

**Seconde architecture.** La place portée par des phases à plusieurs vitesses (lentes : grossier ; rapides : fin), comme
aux §48-§56 : comparaison fonction de d, sans arbre ni frontière. **Les deux se départagent** : « d = 3 dans la même
suite » contre « d = 4 entre suites voisines » ; l'arbre rend le second plus difficile, les vitesses le premier.

**Pour le banc.** Ranger les mesures par (h, δ) et non par d ; deux courbes : sûreté à temps libre (comparaison) et nombre
de pas (accès) ; sous urgence les pas manquants deviennent des hésitations, à rapporter à part. Le critère du Cahier
mêlerait les deux sur un arbre : révision à discuter, non faite.

**Littérature.** Klahr, Chase et Lovelace (1983) modélisent la récitation de l'alphabet par des groupes avec points
d'entrée ; connu ici par des sources secondaires seulement, et il s'agit de récupération, non de comparaison.

## 68. Deux solutions face aux critères (2027-01-01 ; fixé avant lancement)

**A, plusieurs vitesses** : une suite plate, place portée par des phases de vitesses différentes. **B, arbre** : suites de
quatre au plus (formation du §66). **Même lecteur** des deux côtés (gros grain au fin, §51 : vecteurs de n composantes, m
places par élément) ; B compare au niveau commun. Suites **écrites d'avance** : seule la comparaison est à l'épreuve ; cycle
et absence de lien ont été essayés ailleurs (§56, §66). B emploie plusieurs vecteurs : témoin **A à mémoire égale**
(n × nombre de suites de B).

**Critères.** (1) E5 distance, chaîne de 7, paires intérieures : exactitude d = 3 et 4 moins d = 2, borne basse > 0 sur les
mondes, à j = 1, 2, 3 grains ; B avec suites (abcd)(efg) puis formées dans un ordre tiré. (2) Exactitude à temps libre
≥ 0,8. (3) Contraste, chaîne de 16 : exactitude et grains à « d = 4 entre suites voisines » moins « d = 3 dans la même
suite ». Accès de B : h − 1 pas, facturés ou non, rapportés à part.

**Prévisions.** A passe (1) ; B l'inverse (§67). Contraste : B négatif, A positif.

## 69. Résultats : l'arbre inverse l'effet de distance (2027-01-01, exploratoire)

`scripts/deux_solutions_distance.py`, `docs/results/deux_solutions_distance.json` : 9 réglages (n = 64, 128, 256 ;
m = 1, 2, 4), 500 mondes, graine 68000.

| | A (vitesses) | A à mémoire égale | B (arbre aligné) | B (arbre formé) |
|---|---|---|---|---|
| exactitude à temps libre (plus faible) | 0,93 | 1,00 | 0,99 | 0,98 |
| distance > 0 à un j au moins | **9/9** | **9/9** | 0/9 | 0/9 |
| distance inversée (borne haute < 0) | 0/9 | 0/9 | **9/9** | **9/9** |

**Contraste** (« d = 4 suites voisines » moins « d = 3 même suite », j = 2) : positif pour A aux 9 réglages, négatif pour B
aux 9 ; en grains, B en dépense plus à d = 4 (3,7 contre 2,3 à n = 128, m = 2), A moins. Facturer l'accès aggrave B.

**Prévisions (§68)** : toutes tenues. **Conclusion face au Cahier** : sur le critère de distance, A est admissible, B ne
l'est pas avec ce lecteur. **Portée** : suites écrites d'avance ; cycle et absence de lien non repassés ici ; distance jugée
à un j parmi trois, comme au §55 (saturation possible aux autres).

**Lecture (interprétation, non un résultat).** L'imbrication reste possible sans symboles discrets : les vitesses lentes
portent le grossier, les rapides le fin. Les symboles gardent leur intérêt pour limiter les conjonctions (§65), non pour
porter l'ordre comparé.

## 70. Cellules de conjonction : schéma et formules (2027-01-02 ; à la main, aucun code)

```
        un instant vécu
   scène {F, B, a=1, ...}          paire « u puis v »
            |                              |
            v                              v
  +---------------- CELLULES DE CONJONCTION (long terme) ----------------+
  |  présence f : [F,B,a=1]  [F,B,a=0]  [B,a=1] ...   succession g : [u>v] |
  |  créée à la 1re co-activation ; +1 à chaque retour ;                   |
  |  x gamma tous les T ; coupée sous tau                                  |
  +-----------+------------------------------------------+----------------+
              | lit f                                    | lit g
              v                                          v
   E1 : a=1 et a=0 en compétition             rappel depuis le contexte,
   « F et B » contre « B »                     un pas par lien : z_v = r ⊙ z_u
                                                         |
                                                         v
                                              lecteur du gros grain au fin
                                              « x avant y ? »
```

**Écriture** (une seule règle) : pour toute cellule dont les entrées sont actives, f ← f + 1 (ensemble) ou g ← g + 1 (à la
suite). Tous les T instants : f, g ← γ·f, γ·g ; cellule coupée sous τ. En notation hermitienne, le lien entre u et v est
W = f·1 + g(u>v)·r + g(v>u)·r̄, avec r = e^{iθ} (n vitesses fixes) : le **module** est la force vécue, la **phase** le
décalage. Les registres f et g restent séparés : plusieurs vitesses ne permettent pas de les démêler d'une somme.

**E1.** P(a_i | X) = f(X, a_i) / [f(X, a_i) + f(X, non a_i)], X = {F, B} ou {B}. Un attribut i tiré ; un tirage par
candidat ; on répond quand un seul concorde. Cellules d'ordre 3 au plus : **m = 1**.

**E5.** Contexte tenu à z = 1 ; z_v ← N( Σ_u g(u>v) · r ⊙ z_u ), N ramenant chaque composante au module 1. Rappel **vers
l'aval seulement** : z_e = r^k à k liens du contexte, pour chaîne et cycle, sans la contrainte du §64. Lecture : aux grains
k = 16, 8, 4, 2, 1, composantes |θ| ≤ π/k, p̂(e) = argmax_p Re Σ_j z_ej e^{-ipθ_j}, deux moitiés qui doivent
s'accorder ; même case : on affine.

**Déductible.** Chaîne et cycle : exacts. C'est le parcours d'une table de successions (§15), les phases comptant les pas ;
l'effet de distance vient de la grille du lecteur. Avec un budget de pas de rappel, la position redevient un confondant
(§64) : comparer à x égal.

**Manque : E4.** « Parmi ceux qui ont v, combien sont B ? » porte sur les trois attributs de v : cellules d'ordre 4 et 5.
Les traces du §59 le donnaient par construction ; les cellules d'ordre 3 **le perdent** (l'inclusion ne tient qu'attribut
par attribut).

## 71. Formation des symboles (2027-01-02 ; à la main, aucun code)

**Règle.** Une cellule de conjonction [a, b, c] existe déjà ; quand sa force atteint σ, **sa réponse devient un élément**
s_v, utilisable comme entrée d'autres cellules. Elle disparaît avec sa cellule (force sous τ < σ). Rien d'autre n'est
ajouté.

**Passage à la main** (σ = 3, sans oubli). v = (a, b, c).

| instant | scène | f(v) | f(s_v) | f(s_v,B) | f(s_v,F,B) |
|---|---|---|---|---|---|
| 1 | v, F, B | 1 | | | |
| 2 | v, B | 2 | | | |
| 3 | v, F, B | 3 : s_v créé | | | |
| 4 | v, F, B | 4 | 1 | 1 | 1 |
| 5 | non v, B | 4 | 1 | 1 | 1 |
| 6 | v, non B | 5 | 2 | 1 | 1 |
| 7 | v, B | 6 | 3 | 2 | 1 |
| 8 | v, F, B | 7 | 4 | 3 | 2 |

E4, « sur 100 ayant v » : B = 75, F et B = 50 (sur tout le vécu : 86 et 57 ; peu de cas). L'inclusion tient.

**Trois conditions, déduites.**
1. **Le symbole s'ajoute, il ne remplace pas** ses membres : sinon les cellules (F, B, a) perdent justement les instants
   de v.
2. **Pas de compétition entre symboles** selon leur force : s_v se tairait quand un groupe plus fort est présent, ce qui
   peut dépendre de F ou B ; les comptes seraient biaisés. Tout symbole présent répond.
3. **Comparer des comptes de même âge.** f(s_v,B)/f(s_v) est juste ; f(F,B,s_v)/f(F,B) ne l'est pas (ici 2/4 au lieu
   de 4/4), le dénominateur étant plus ancien. E1 reste donc lu attribut par attribut (m = 1) ; le biais s'efface après
   plusieurs oublis.

**Conséquence.** Avec la condition 2, les symboles sont des cellules à cinq entrées **réservées aux descriptions
familières**. La seule économie vient de σ : dans un petit monde où presque tout triplet revient, elle est faible ; elle
n'apparaît que si beaucoup de combinaisons sont rares. Non mesuré sur notre banc.

**Prévision testable.** Inclusion respectée pour les descriptions familières ; hésitation ou erreur d'inclusion pour les
rares, qui n'ont pas de symbole.

## 72. Combien de descriptions deviennent familières (2027-01-02 ; mesure)

`scripts/mesure_symboles_familiers.py`, `docs/results/mesure_symboles_familiers.json` : 200 mondes du banc (60001-60200),
3000 instants dont la moitié de scènes, γ = 0,5, τ = 0,3. Descriptions ayant un symbole à la fin, sur 448, et entre
parenthèses la part des questions du banc qu'elles couvrent.

| σ | T = 50 | T = 200 | T = 800 | sans oubli |
|---|---|---|---|---|
| 3 | 352 (0,77) | 426 (0,95) | 439 (0,98) | 443 (0,99) |
| 10 | 197 (0,40) | 356 (0,78) | 412 (0,92) | 432 (0,96) |
| 20 | 50 (0,08) | 254 (0,53) | 371 (0,81) | 413 (0,92) |
| 40 | 1 (0,00) | 120 (0,22) | 298 (0,64) | 375 (0,83) |

- **Prévision du §71 tenue** : aux réglages où E1 réussissait (T ≥ 800, §63) et à σ petit, presque toute description a
  son symbole ; les symboles reviennent alors à la table complète d'ordre 5.
- Un σ élevé économise en proportion de ce qu'il perd : à T = 800, σ = 40 garde 67 % des descriptions et 64 % des
  questions.
- Les questions du banc portent sur des descriptions un peu plus rares que le vécu (part couverte inférieure).
- Pour éprouver « inclusion respectée si familière, non si rare » : T = 200, σ = 20 (environ la moitié de chaque).

## 73. Cellules et symboles codés : E1 et E5 ensemble (2027-01-02 ; prévisions avant essai)

Cellules de présence d'ordre 1 à 3, cellules de succession entre paires, symboles dès σ (§70-§71). Un seul flux (une scène
un instant sur deux, une paire sinon), un seul oubli. E1 à m = 1 ; E5 rappel vers l'aval et lecture par grains (n = 256,
m = 1) ; E4 par les symboles, **en contrôle**. 200 mondes (graine 70001), T = 50, 200, 800, sans oubli ; σ = 3 et 20.

**Prévisions.** E1 passe aux quatre scores dès T = 200 (les cellules, marginales fréquentes, souffrent moins de l'oubli
que les traces du §63), avec une marge faible à un tirage par candidat. E5 passe (phases exactes, effet venu de la grille).
E4 : aucune violation d'inclusion ; la part de questions couvertes suit le §72.

## 74. Résultats : cellules et symboles (2027-01-02, exploratoire, `docs/results/cellules_conjonction.json`)

`scripts/cellules_conjonction.py` (4 contrôles verts, dont l'égalité avec le calcul exact du §60 à m = 1) ; 200 mondes.

| | T = 50 | T = 200 | T = 800 | sans oubli |
|---|---|---|---|---|
| E1, un tirage par candidat : borne basse la plus faible | 0,49 | **0,52** | **0,52** | **0,53** |
| E1, beaucoup de tirages | 0,58 | 0,66 | 0,70 | 0,70 |
| E5 : chaîne / cycle à 4 / liens étrangers | 0,99 / 1,00 / 0 | 1,00 / 1,00 / 0 | 1,00 / 1,00 / 0 | 1,00 / 1,00 / 0 |
| E4 : questions couvertes, σ = 3 / 20 (violations : 0) | 0,78 / 0,08 | 0,95 / 0,56 | 0,98 / 0,84 | 0,99 / 0,93 |
| cellules de présence vivantes (sur 576) | 528 | 566 | 574 | 575 |

E5, distance (d = 3, 4 moins d = 2), borne basse : +0,05 à deux grains, +0,19 à trois, aux quatre T ; à x égal +0,04 et
+0,19 ; rien à un grain.

**Prévisions (§73).** Tenues : E1 dès T = 200 avec marge faible (les traces du §63 demandaient T ≥ 800), E5 partout, aucune
violation d'inclusion.

**Portée.** Montré : un flux, une règle d'écriture et un oubli donnent E1 et E5 aux mêmes réglages (T ≥ 200), E4 en
contrôle. Conditions : présence (f) et succession (g) sont deux jeux de cellules qui ne se lisent pas l'un l'autre : seule
la période T leur est commune ; la force des paires n'intervient pas dans le rappel ; la mémoire n'est pas bornée à cette
taille de monde (575 cellules sur 576). Non testé : E5 origines, E2, témoins à armes égales, monde plus grand, bruit.

## 75. Oubli propre à chaque cellule : une seule loi (2027-01-02 ; à la main, aucun code)

**Exigence** (Bertrand) : une loi unie plutôt qu'un agrégat de rustines.

**L'obstacle.** Si chaque cellule oublie à son rythme, les comptes comparés n'ont plus le même âge (§71) : les
proportions de E1 sont faussées et l'inclusion de E4 peut être violée. L'oubli doit donc appartenir au **parent** : la
cellule-contexte X dont les concurrentes sont les suites possibles.

**La loi.** Une cellule ne compte plus : elle **estime** w = P(y au décalage Δ | X). À chaque activation de X, pour chacune
de ses suites y (x = 1 si y est là, 0 sinon) :

```
δ = x − w                     surprise
w ← w + α·δ                   apprendre et oublier : (1 − α) est l'oubli
α = d² / v                    part systématique de la surprise
d ← d + η (δ − d)             moyenne de la surprise, signée
v ← v + η (δ² − v)            moyenne de son carré
```

α est tenu **par parent** : α = Σ_y d_y² / Σ_y v_y sur ses suites y. Δ = 0 : présence ; Δ = 1 : succession. f, g, T, γ sont
remplacés ; restent η et un seuil de suppression. Le temps d'oubli est celui de X, non une horloge extérieure (Kairos).

**Déduit.** Mêmes α et mêmes instants pour les suites d'un parent : si x_FB ≤ x_B alors w_FB ≤ w_B reste vrai (E4). Monde
stable : d tend vers un bruit de moyenne nulle, d²/v ≈ η/(2 − η), fenêtre longue. Changement : d garde son signe, α monte.

**À la main** (η = 0,5 pour l'illustration).

| cas | x | δ | d | v | α | w |
|---|---|---|---|---|---|---|
| changement, départ w = 0,2, d = 0, v = 0,16 | 1 | 0,80 | 0,40 | 0,40 | 0,40 | 0,52 |
| | 1 | 0,48 | 0,44 | 0,32 | 0,61 | 0,81 |
| | 1 | 0,19 | 0,31 | 0,18 | 0,56 | 0,92 |
| alternance, départ w = 0,5, d = 0, v = 0,25 | 1 | 0,50 | 0,25 | 0,25 | 0,25 | 0,63 |
| | 0 | −0,63 | −0,19 | 0,32 | 0,11 | 0,56 |

Avec un taux fixe de 0,1, le changement donnerait 0,28 ; 0,35 ; 0,42.

**Pourquoi pas α = |δ|** (Pearce et Hall, de mémoire) : à p = 0,5, |δ| vaut toujours 0,5 ; le hasard serait pris pour un
changement, avec une fenêtre de deux cas. D'où la part **systématique**. Parentés de mémoire, à vérifier : règle de
Rescorla-Wagner, signal de suivi de Trigg et Leach.

**Hypothèses, non posées.** La même δ pourrait décider des symboles (garder une suite seulement si elle prédit autrement
que son parent plus court) et de m (désaccord). Ouvert : démarrage d'une cellule neuve, seuil de suppression.

## 76. La loi d'apprentissage : critères écrits avant l'essai (2027-01-02)

Loi du §75, avec α = max(1/n, part systématique), n = activations du parent : 1/n est le taux d'une moyenne simple au
démarrage (sans cela une cellule neuve apprend au rythme η). Δ = 0 : parents d'ordre 1 à 3, suites = éléments et paires
(F, B) ; Δ = 1 : parent = élément précédent ; lien de rappel si w > 0,1. Sans suppression de cellules ni symboles.

**Petit monde** (un parent, une suite oui/non, p = 0,8 puis 0,2) : comportement attendu, α faible à monde stable, haut au
changement.

**Banc** (8 attributs ; 3000 instants, puis le monde change, 3000 instants). η **et** le taux fixe des témoins sont
choisis sur les mondes 72001-72010, avec le même nombre d'essais (5), sur la même somme d'erreurs ; puis gelés. Évaluation
sur les mondes 73001-73100.
1. **E1** (avant le changement) : quatre scores, borne basse > 0,50, un tirage par candidat.
2. **E5** (avant le changement) : chaîne ≥ 0,8, cycle, aucun lien étranger, distance à x égal > 0 à 2 ou 3 grains.
3. **Apprentissage** : erreur (monde stable + après changement) inférieure à celle du meilleur taux fixe **et** du
   comptage sans oubli, écart apparié à borne basse > 0. C'est la question ouverte.
4. **E4**, contrôle : aucune violation d'inclusion.

Prévisions : 1, 2 et 4 tenus ; 3 incertain.

## 77. Résultats : la loi unique sur le petit monde (2027-01-02, exploratoire, `docs/results/loi_surprise.json`)

`scripts/loi_surprise.py` (3 contrôles verts, dont la table du §75). Gelés sur 72001-72010 : η = 0,01 ; témoin à taux
fixe α₀ = 0,02 (tous deux à l'intérieur de leur grille). Évaluation : mondes 73001-73100.

| | loi à la surprise | taux fixe | comptage |
|---|---|---|---|
| erreur, monde stable | 0,0165 | 0,0264 | **0,0120** |
| erreur moyenne après le changement | **0,0293** | 0,0369 | 0,1295 |
| somme (critère 3) | **0,0458** | 0,0633 | 0,1415 |

1. **E1** : tenu (bornes basses 0,52 ; 0,53 ; 0,56 ; 0,53). **2. E5** : chaîne et cycle 1,00, aucun lien étranger,
   distance à x égal +0,06 à deux grains, +0,22 à trois. **3. Apprentissage** : tenu, écart au taux fixe +0,0175 (borne
   basse +0,0168), au comptage +0,096 (+0,093). **4. E4** : aucune violation.

**Comportement** (petit monde, η = 0,01) : α = 0,004 à monde stable, 0,064 cinquante instants après le changement, puis
0,004. Sur le banc, 300 instants après le changement l'écart au taux fixe est petit (0,079 contre 0,083) ; à 3000 il est
de 0,017 contre 0,028.

**Ce que les critères ne voient pas.** E1 est **le même** pour les trois règles (à la troisième décimale) : un bruit
d'estimation sans biais se moyenne dans un tirage par candidat. E5 aussi : ses liens sont certains. Seul le critère 3
distingue les règles.

**Portée.** Montré : un taux appris par cellule-parent fait mieux que le meilleur taux fixe dans les deux phases.
Conditions : un changement brutal unique de la présence ; η choisi par nous ; plancher 1/n au démarrage. Non testé :
changement de la succession, changements lents ou répétés, suppression de cellules, symboles, m, monde plus grand.

## 78. Monde plus grand, η gelé : critères écrits avant l'essai (2027-01-02)

**Monde.** 32 attributs (64 éléments), 3 à 8 causes, 16 paires dépendantes par cause ; vérités calculées exactement.
**Un instant tient 8 éléments** (comme sur le petit monde), tirés au hasard : l'attention est limitée. Chaîne de 32, cycle
à 4, deux chaînes courtes. Changement de monde au milieu.

**Gelé** : η = 0,01, témoin à taux fixe 0,02, seuil de lien 0,1. Aucun réglage nouveau. Mondes 74001-74050.

**Deux régimes** : R1, 3000 instants par phase (comme sur le petit monde) ; R2, 54000 (chaque paire d'attributs est alors
observée aussi souvent qu'avant : 8·7 / (32·31) = 1/18).

**Critères** : ceux du §76 (E1 quatre scores ; E5 ; erreur stable + après changement inférieure au taux fixe et au
comptage). E4 n'est pas repassé (vrai par construction).

**Prévisions.** R2 : tout tient, comme au §77. R1 : un parent n'a qu'une vingtaine d'activations par phase, moins que la
constante de temps 1/η ; **la loi se comporte presque comme un comptage et le critère 3 échoue** ; E1 incertain ; E5 tient.

## 79. Résultats : la loi sur le monde plus grand (2027-01-02, exploratoire, `docs/results/monde_grand.json`)

`scripts/monde_grand.py` (2 contrôles verts : lois exactes contre tirages, indices des parents). 50 mondes, réglages gelés.

| | 3000 instants (R1) | | | 54000 instants (R2) | | |
|---|---|---|---|---|---|---|
| | surprise | fixe | comptage | surprise | fixe | comptage |
| activations d'un parent F-B par phase | 19 | | | 342 | | |
| erreur, monde stable | 0,1609 | 0,1623 | 0,1609 | 0,0406 | 0,0768 | 0,0354 |
| erreur après changement | 0,2272 | 0,2249 | 0,2303 | 0,0798 | 0,0870 | 0,1675 |
| E1, borne basse la plus faible | 0,40 | 0,40 | 0,40 | 0,52 | 0,52 | 0,52 |

E5, aux deux régimes et pour les trois règles : chaîne de 32 et cycle 1,00, aucun lien étranger, distance > 0 à deux et
trois grains.

**R2 : critères tenus** avec η gelé. Somme des erreurs : écart au taux fixe +0,043 (borne basse +0,043), au comptage
+0,082 (+0,080). **R1 : critères 1 et 3 non tenus.** Écart au taux fixe −0,0009 (le témoin fait un peu mieux), au comptage
+0,0031. Prévisions du §78 : tenues (E1 y était annoncé incertain).

**Cause de l'échec de E1 à R1** (`scripts/diag_monde_grand_E1.py`, **après résultats**, ne change pas le verdict). Une
suite jamais vue comptait pour 0 dans la moyenne de E1 : 13 % des attributs du côté F-B, 0,04 % du côté B, d'où un biais
vers « non ». En ne moyennant que sur les attributs vus, et en hésitant quand rien n'est vu d'un côté (4 % des items), les
quatre bornes passent : 0,505 ; 0,554 ; 0,527 ; 0,541. « Jamais vu » n'est pas « vu absent » : défaut de la lecture, non
de la loi. Sans effet sur le petit monde. Non repassé pour les témoins ni pour R2.

**Critère 3 à R1** : vingt activations sont moins que la constante de temps 1/η = 100 ; le taux vaut alors presque 1/n et
la loi se confond avec le comptage. Limite des données, prévue.

**Portée.** Montré : les réglages du petit monde, sans retouche, valent sur un monde quatre fois plus grand dès que chaque
paire est observée autant qu'avant. Conditions : un changement brutal ; aucune suppression de cellules (mémoire non
bornée) ; parents d'ordre 1 et 2 ; 8 éléments par instant tirés au hasard. Non testé : mémoire bornée, attention dirigée
par la surprise, symboles, changement de la succession.
