# Triade de résonateurs bicausaux : spécification v4 consolidée

Nov 1, 2026 · @Bertrand

Deux agents qui ne se touchent jamais, reliés seulement par un milieu commun, peuvent-ils stabiliser un vocabulaire partagé, et quel corps de nombres (R, C, H) leur est nécessaire selon ce qu'ils doivent nommer ? Cette version réunit en un seul texte les versions 2 à 4, intègre la pression analytique K\_ana du manuscrit *RadioHumaine*, et réorganise le plan autour de trois mécanismes distincts. L'historique détaillé reste dans la [spécification v2 à v4 (historique)](https://claude.ai/artifact/RHwGUCLM4oJEhcZZUjzFiT).

## Où en est-on

Un vocabulaire statique objet ↔ mot est acquis de façon confirmatoire ; la question R contre C reste ouverte, avec un premier indice exploratoire en faveur de C dès que la tâche porte sur un mouvement.

| Résultat | Statut | Chiffres clés |
| --- | --- | --- |
| Solveur et gradient adjoint corrects | vérifié | réciprocité à 10⁻¹⁴, gradient à 10⁻⁷, pics de résonance à moins de 0,13 espacement |
| L'avantage de la règle hebbienne R1 était de l'absorption (effet anéchoïque) | exploratoire, 1 géométrie | un absorbeur uniforme non appris égale R1 : 0,975 contre 0,975 |
| Vocabulaire objet ↔ mot appris par la règle contrastive R3 | confirmatoire, 10 géométries × 3 graines | E4 − T3 = +0,105, 29/30 positifs ; E4 − E5 = +0,113, 29/30 ; persiste à 200 cycles |
| Mémoire complexe sur scènes statiques | nul, 5 géométries | E4z − E4 = −0,015 |
| Le sens d'un mouvement est dans la phase (Doppler) | exploratoire, 1 géométrie | sens radial à 1 capteur : intensité 0,55, complexe 0,68 (hasard 0,50) |

Avec 29 combinaisons positives sur 30, la probabilité d'un tel résultat par hasard est d'environ 3 sur 100 millions (test des signes). Les « z » des rapports précédents sont remplacés par ce type de test (section 6).

**Questions ouvertes.** Les verbes demandent-ils C ? Un régime intermédiaire de K\_ana est-il optimal ? H apporte-t-il une économie quand l'ordre des opérations compte ?

## 1. But du démonstrateur et lecture par strates

Le démonstrateur simule l'émergence d'un vocabulaire partagé entre deux agents résonants A et B, sans symboles préexistants, à travers un milieu C qui est leur seul lien. L'interaction est une onde stationnaire bicausale dans un opérateur de Helmholtz, et non une dynamique de trajectoires ou une génération autorégressive.

**La question directrice.** Ce que l'on doit nommer décide du corps de nombres nécessaire :

- une forme immobile (un **nom**) : l'intensité suffit, R ;
- un mouvement (un **verbe**) : le sens se lit dans la rotation de la phase, C ;
- un ordre d'opérations qui laisse une trace interne (la **couleur**) : des rotations autour d'axes différents, où H est attendu comme la représentation la plus économe.

Dans chaque cas, l'avantage d'un corps plus riche est une **économie de ressources**, pas une capacité absolue : R peut imiter C, et C peut imiter H, en doublant la dimension.

**Correspondance avec la triade humain–IA.** Ici, C est le médiateur ; A et B ne communiquent pas directement. Dans le protocole humain–IA, C correspond à Bertrand, A et B aux deux modèles.

**Strates.**

- **Strate 1 :** opérateur, solveurs, mesures, critères statistiques ; tout y est vérifiable.
- **Strate 2 :** les modes partagés comme « mots », le cycle 6-9 comme transaction bicausale, W comme sédimentation (l'archet Γ du manuscrit), K\_ana comme pression analytique, la synchronisation comme référentiel commun.
- **Strate 3 :** le lien avec la conscience comme cohérence partagée, et la signature des 4π comme indice possible d'un substrat quaternionique.

**Ancrages établis du cycle bicausal :** théorie de l'absorbeur de Wheeler–Feynman, interprétation transactionnelle de Cramer, miroirs à retournement temporel de Mathias Fink, méthode de l'état adjoint.

## 2. Le dispositif

Une cavité rectangulaire en trois zones ; le milieu central accueille des scènes ou des objets en mouvement, les deux zones latérales sont les agents.

**Domaine.** Ω = \[0, 3L\] × \[0, L\], grille de pas h, contour en Dirichlet homogène. Ω\_A (x ≤ L) et Ω\_B (x > 2L) contiennent chacun un obstacle fixe, légèrement déplacé d'une géométrie à l'autre. Ω\_C est libre par défaut ; un disque de Sinaï fixe n'y est ajouté que pour le témoin T2. Le milieu n'apprend jamais (W\_C = 0).

**Remarque.** Le champ est continu aux interfaces : les trois zones forment une seule cavité. L'absence de couplage direct entre A et B est exacte, mais elle ne suffit pas à elle seule à produire un effet non trivial ; d'où les témoins (section 6).

**Opérateur.**

```latex
\mathbf{H}(k) = \tfrac{1}{h^2}\mathbf{L} + k^2(\mathbf{I} - \mathbf{V}_{\text{fixe}} - \mathbf{V}_{\text{scène}}) + \mathrm{i}\,\epsilon\,\mathbf{I} + \mathrm{i}\,\gamma_{\text{champ}}\,\mathbf{1}_{A \cup B} - \mathbf{W}
```

- L : Laplacien à 5 points ; V : potentiels des obstacles (V₀ = 50) ;
- ε : amortissement de fond du milieu, nécessaire au calcul ;
- γ\_champ : amortissement des agents (les « rideaux »), c'est-à-dire la composante de K\_ana qui agit sur le champ (section 4) ;
- W : admittance apprise des agents, la sédimentation (section 4).

L, V et W étant symétriques, Hᵀ = H : le milieu est réciproque, ce qui fournit un test d'implémentation gratuit.

**Paramètres numériques.**

| Paramètre | Valeur | Justification |
| --- | --- | --- |
| Longueur d'onde λ₀ | L/4 | plusieurs longueurs d'onde par zone |
| Résolution | 40 à 60 mailles par L | 10 à 15 points par longueur d'onde |
| ε | 2 (unités de k², L = 1) | fraction de l'espacement moyen des résonances (loi de Weyl) |
| γ\_champ | 3,4 ε par défaut | niveau de saturation mesuré le 31/10, à confirmer en P2 |
| Émission, réception | P = Q = 8 points | nécessaire pour définir des canaux de transmission |

**Scènes statiques (noms).** Cinq configurations posées dans Ω\_C : espace libre, carré décalé vers A, mur à double fente, barre à 45°, triangle pointant vers A. Chaque présentation est bruitée : décalage de ±2 mailles, rotation de ±10°.

**Objets en mouvement (verbes).** Une bosse de potentiel lisse, pour que des déplacements plus petits qu'une maille restent continus. Position de départ aléatoire sur plus d'une longueur d'onde ; pas δ = λ/16 par instant ; chaque instant est une solution stationnaire (approximation adiabatique : l'objet bouge lentement devant le temps de traversée de l'onde).

## 3. La transaction bicausale et le gradient adjoint

Une transaction est un aller-retour : A émet, B renvoie ce qu'il reçoit, et le produit des deux ondes est exactement le gradient qui dit à chaque agent où s'accorder.

**Transmission.** E\_A (N × P) regroupe les P sources de A, R\_B (Q × N) échantillonne le champ sur les Q capteurs de B :

```latex
\mathbf{T}_{BA}(k) = \mathbf{R}_B\,\mathbf{H}(k)^{-1}\,\mathbf{E}_A
```

Le couplage effectif de Feshbach–Schur, K\_AB^eff = K\_AC G\_C K\_CB, décrit le pont fixé par le milieu ; T\_BA décrit en plus l'accord des agents à ce pont.

**Le « 6 » : A émet** un motif c, et le champ se propage :

```latex
\boldsymbol{\phi}^{\text{fwd}} = \mathbf{H}^{-1}\mathbf{E}_A\,\mathbf{c}, \qquad \mathbf{y} = \mathbf{R}_B\,\boldsymbol{\phi}^{\text{fwd}}
```

**Le « 9 » : B renvoie ce qu'il reçoit,** pondéré par une matrice hermitienne M qui dit ce qu'il cherche à entendre :

```latex
\boldsymbol{\phi}^{\text{bwd}} = (\mathbf{H}^{\dagger})^{-1}\,\mathbf{R}_B^{\top}\mathbf{M}\,\mathbf{y}, \qquad \mathbf{\Phi}_{69} = \boldsymbol{\phi}^{\text{fwd}} \odot \overline{\boldsymbol{\phi}^{\text{bwd}}}
```

Comme Hᵀ = H, appliquer l'adjoint revient à retourner le temps : c'est le miroir de Fink.

**Proposition (vérifiée numériquement à 10⁻⁷).** Pour J = y† M y, l'intensité que B cherche à entendre :

```latex
\frac{\partial J}{\partial \overline{W}(\mathbf{r})} = \boldsymbol{\phi}^{\text{bwd}}(\mathbf{r})\,\overline{\boldsymbol{\phi}^{\text{fwd}}(\mathbf{r})} = \overline{\mathbf{\Phi}_{69}(\mathbf{r})}
```

**Lecture (strate 2).** Φ₆₉ est la carte des endroits où un changement de l'agent modifierait le plus ce que B reçoit : l'écoute de B indique à chaque agent où s'accorder.

**Itérer la transaction** (A réémet ce qui lui revient) converge vers le canal dominant de la scène : c'est la méthode DORT de Prada et Fink. Cette itération est un premier effondrement au sens du manuscrit (section 4) : la distribution sur les canaux se concentre.

## 4. Trois mécanismes séparés

La v4 sépare trois processus qui agissent à des échelles différentes et que les versions précédentes mêlaient : apprendre (la sédimentation), trancher (la pression analytique) et se souvenir d'un instant à l'autre (la mémoire de travail). Chacun a son réglage propre et ne doit jamais être optimisé par la règle d'un autre.

| Mécanisme | Dans le manuscrit | Dans le démonstrateur | Échelle de temps |
| --- | --- | --- | --- |
| Sédimentation | l'archet Γ et sa trace K\_mém(τ) | W, appris par une règle de plasticité | lente, des centaines de cycles |
| Pression analytique | K\_ana dans H\_eff = H₀ − iλK\_ana | γ\_champ (rideaux) et β\_déc (fermeté de décision) | rapide, à chaque perception |
| Mémoire de travail | le rythme sous-jacent qui relie les instants | trace du signal reçu entre T et T+Δt, réelle ou complexe | quelques instants |

**Notation.** Le manuscrit emploie λ pour l'intensité de K\_ana. La rémanence de W, notée λ dans les versions précédentes, devient donc ρ. Le ε de l'opérateur est l'amortissement de fond ; il n'a pas de rapport avec le ε du second effondrement du manuscrit.

### 4.1 Sédimentation : la mémoire lente W

**Règles de plasticité** (Θ = la quantité moyennée sur un cycle de scènes et de fréquences) :

| Règle | Mise à jour | Ce qu'elle cherche |
| --- | --- | --- |
| R1, hebbienne | Θ(\|φ\| φ) | graver le champ reçu |
| R2, transmission | Θ(conj Φ₆₉), M = I | être mieux entendu |
| R2-log, diversité | Θ(conj Φ₆₉ / J) | ouvrir plusieurs canaux |
| R3, contrastive | Θ(∂ log J\_on − β\_c ∂ log(J\_off + δ)) | être entendu comme ce mot et pas un autre |

R3 est la seule règle qui bat proprement le témoin (section « Où en est-on »). J\_on et J\_off sont les intensités reçues sur le mot de la scène et sur les autres mots ; leurs gradients s'obtiennent par la même transaction, avec M = u u† ou la somme sur les autres mots.

**Mise à jour.** W ← Π\[ρ W + η · D / max|D|\], avec ρ = 0,95, η = 0,01 k₀² et D la direction de montée.

**Deux mémoires possibles.**

- **Réelle (par défaut) :** D = Re(G) ; l'agent ne peut que réfracter. Π borne |W| ≤ 0,5 k₀².
- **Complexe à absorption moyenne fixée :** D = G ; dans chaque agent, la moyenne de Im W est nulle et |Im W| ≤ γ\_champ. L'agent peut déplacer l'absorption, jamais en ajouter. Π est exacte : Im W ← clip(Im W − τ, −γ\_champ, γ\_champ), τ par dichotomie.

**Pourquoi cette contrainte.** Laisser W absorber librement permettait à l'apprentissage de gagner par de la pression analytique déguisée (l'effet anéchoïque). La séparation est donc une exigence de principe, pas seulement un correctif technique : apprendre des mots et choisir son régime sont deux processus distincts.

### 4.2 Pression analytique : K\_ana et les deux effondrements

Le manuscrit distingue deux effondrements ; le démonstrateur a un réglage pour chacun.

|  | Premier effondrement, dans le champ | Second effondrement, dans la décision |
| --- | --- | --- |
| Manuscrit | chute de nuance, S\_eff baisse (perte de cohérence, Lindblad) | choix d'un élément parmi les possibles : l'acte, la nomination |
| Réglage | γ\_champ : amortissement des agents | β\_déc : fermeté du choix du mot |
| Autre forme | nombre d'itérations 6-9 (DORT) | — |
| Mesure | S\_eff du signal reçu | confiance et score probabiliste (section 5) |

**Décision probabiliste.** B ne choisit plus son mot par simple maximum. Pour un signal reçu y et des scores s\_m = |u\_m† y| / ‖y‖ (sommes sur les fréquences) :

```latex
p_B(m \mid \mathbf{y}) = \frac{e^{\beta_{\text{déc}}\, s_m}}{\sum_{m'} e^{\beta_{\text{déc}}\, s_{m'}}}
```

β\_déc → 0 : indécision (le flot pur). β\_déc → ∞ : choix rigide, équivalent au maximum utilisé jusqu'ici (le dogme). Tous les résultats antérieurs correspondent à β\_déc → ∞.

**Dans les expériences de vocabulaire,** γ\_champ et β\_déc sont fixés et identiques pour toutes les conditions. Ils ne sont balayés que dans la phase P2, qui leur est dédiée.

### 4.3 Mémoire de travail : le lien entre les instants

Pour nommer un mouvement, B doit rapprocher ce qu'il reçoit à plusieurs instants. Deux versions :

- **Réelle :** B garde les intensités |y\_q(t)|².
- **Complexe :** B garde le champ y\_q(t).

Le sens d'un mouvement radial n'est lisible que dans la seconde, à ressources minimales (section 9). La mémoire de travail complexe suppose une référence de phase commune aux instants : la synchronisation, au sens du manuscrit.

## 5. Mesures

Le vocabulaire se mesure dans les espaces des agents, jamais dans le milieu : deux scènes différentes diffractent différemment même sans aucun apprentissage. Toute mesure se lit contre un témoin (section 6).

| Mesure | Ce qu'elle dit | Définition |
| --- | --- | --- |
| Désignation | B reconnaît-il le mot dit par A ? | A émet le mot v\_m de la scène m (bruité) ; B choisit le mot par p\_B ; exactitude |
| Perception conjointe | A et B, sans connaître la scène, s'accordent-ils ? | itérations 6-9 depuis une émission aléatoire, puis chacun décode seul ; exactitude de A, de B, taux d'accord |
| Score de confiance | la confiance de B correspond-elle à la réalité ? | moyenne de log p\_B(mot juste) ; complétée par le score de Brier |
| Cohérence de Kuramoto R\_m | la relation de phase du mot est-elle stable ? | \|moyenne de e^{iΔθ}\| entre phase émise et phase reçue ; bornée par 1 |
| Canaux ouverts | combien de mots le canal peut-il porter ? | nombre de valeurs singulières de T\_BA au-dessus de la moitié de la plus grande |
| S\_eff du signal reçu | la nuance est-elle conservée avant la décision ? | entropie spectrale de la matrice de covariance des signaux reçus (premier effondrement) |
| Recouvrement des mots | les mots se distinguent-ils ? | recouvrement moyen entre mots de scènes différentes, côté A et côté B |

**Le score de confiance est l'ajout principal de la v4.** L'exactitude ne pénalise jamais une décision trop tranchée : avec elle seule, le régime « dogmatique » gagne toujours et aucune zone intermédiaire ne peut apparaître. Le score probabiliste pénalise les deux extrêmes : l'agent sûr de lui quand il se trompe, et l'agent qui n'ose jamais trancher. Il est mesuré dans toutes les phases.

## 6. Méthode

Chaque résultat est une différence appariée entre une condition et un témoin, sur plusieurs géométries, avec des seuils fixés avant le calcul.

**Témoins.**

| Témoin | Ce qu'il contient | Ce qu'il écarte |
| --- | --- | --- |
| T3 (référence) | rideaux γ\_champ, aucun apprentissage | tout gain qui viendrait de l'amortissement seul |
| T0 | ni rideaux ni apprentissage | (historique ; hors comparaison) |
| T1 | apprentissage R3, W mélangé dans l'espace à chaque cycle | un gain dû à la seule quantité d'admittance |
| T2 | apprentissage R2 avec un disque de Sinaï fixe | le rôle de la complexité du milieu |
| E5 | apprentissage R3 avec étiquettes mélangées, permutation sans point fixe retirée à chaque cycle | un gain qui ne viendrait pas de l'association scène ↔ mot |

**Calibrage de la difficulté.** Avant toute comparaison, régler le bruit de réception pour que T3 réussisse entre 0,6 et 0,7. Le bruit de réception est absolu (une fraction fixe du signal reçu par T3), le bruit d'émission relatif. Valeur actuelle au préréglage medium : σ\_y = 1,5 (T3 = 0,60, en limite basse ; grille à affiner).

**Nombres aléatoires communs.** Flux d'entraînement : graine \[graine de bruit, 0\]. Flux d'évaluation : reconstruit à chaque évaluation à partir de \[graine de bruit, 1, t\], identique pour toutes les conditions. Contrôle : avec W fixe et la même graine, deux évaluations sont identiques bit à bit.

**Statistiques.**

- Différences appariées par (géométrie, graine).
- Test de Student sur ces différences et test des signes ; pas de « z » gaussien sur de petits échantillons.
- Correction pour comparaisons multiples quand plusieurs règles sont testées contre le même témoin.
- Une valeur de fin d'entraînement est la moyenne des évaluations sur les derniers 20 % des cycles, jamais un point isolé.
- Plan confirmatoire : 10 géométries × 3 graines ; plan exploratoire : 1 à 5 géométries, signalé comme tel.

**Pré-enregistrement.** Hypothèse, seuils de succès et d'échec, et code d'analyse sont fixés avant chaque expérience (pratique déjà en place dans le dépôt : docstring HYPOTHÈSE / RESULTAT / DECISION).

**Vérifications obligatoires avant tout résultat.**

1. Réciprocité : T\_AB = T\_BAᵀ à 10⁻¹⁰.
2. Gradient adjoint contre différences finies : erreur médiane inférieure à 10⁻⁴.
3. Résonances : les pics de ‖K\_AB^eff‖ tombent sur les valeurs propres du milieu à moins d'un espacement.
4. Convergence en maillage sur un sous-ensemble.
5. Projection Π respectée à chaque cycle (moyenne de Im W nulle à 10⁻¹² près en mémoire complexe).

## 7. Programme expérimental

Le plan est réorganisé : la mesure de K\_ana (P2) devient une phase à part entière, menée en parallèle de l'étape des verbes (P3), parce que les deux réglages qu'elle fixe servent ensuite à toutes les phases.

&#91;embedded content: feuille de route · 6 phases, P2 en parallèle de P3\]

P3 peut démarrer dès maintenant avec les réglages actuels (γ\_champ = 3,4 ε, β\_déc → ∞) ; si P2 montre qu'un autre réglage est optimal, les comparaisons principales de P3 sont rejouées avec lui.

| Phase | Question | Porte de passage |
| --- | --- | --- |
| P1 · Noms | un vocabulaire objet ↔ mot émerge-t-il ? | **franchie** : E4 > T3 et E4 > E5, 29/30 |
| P2 · K\_ana | existe-t-il un régime intermédiaire optimal ? | courbe du champ tracée ; γ\_champ et β\_déc fixés pour la suite |
| P3 · Verbes | les verbes se distinguent-ils des noms, et demandent-ils C ? | double dissociation et transfert à des combinaisons jamais vues |
| P4 · Phrases | un niveau supérieur émerge-t-il ? | mot de phrase au-dessus des deux contrôles |
| P5 · Couleur | l'ordre des opérations demande-t-il H ? | échec de C sur le cas non commutatif, puis économie de H |
| P6 · Ponts | ces résultats se transposent-ils ? | protocoles séparés, après P4 |

## 8. P2 — K\_ana et les deux effondrements

P2 mesure séparément les deux formes de la pression analytique et cherche si un régime intermédiaire est optimal, comme le prédit le manuscrit pour la zone du Garant. Elle fixe aussi les réglages γ\_champ et β\_déc de toutes les phases suivantes.

### P2a — Le premier effondrement, dans le champ

**Protocole.** Témoin T3 sans apprentissage, scènes statiques, bruit de réception absolu calibré. Balayage de γ\_champ ∈ {0 ; 0,5 ; 1 ; 2 ; 3,4 ; 7 ; 14 ; 28} × ε, sur 10 géométries.

**Mesures.** Désignation, score de confiance, S\_eff du signal reçu, niveau du signal reçu.

**Prédiction.** Une courbe qui monte comme la courbe en S du manuscrit, E\_K(λ) = 1 / (1 + e^{−β(λ−λ₀)}), puis redescend : au-delà d'un niveau, l'absorption éteint le signal lui-même sous le bruit fixe. La partie montante est déjà observée (0,70 → 0,875 → 0,975 sur une géométrie). L'optimum γ\* fixe γ\_champ pour la suite.

**Fausse si** la courbe sature sans jamais redescendre, même aux plus forts amortissements : la dissipation n'aurait alors aucun coût dans ce régime de bruit, et la notion de zone intermédiaire ne s'appliquerait pas au champ.

### P2b — Le second effondrement, dans la décision

**Scènes ambiguës.** Des formes intermédiaires entre deux scènes : V = (1 − a) V\_m + a V\_m′, avec a ∈ {0 ; 0,25 ; 0,5 ; 0,75 ; 1}.

**Protocole.** Balayage de β\_déc sur une échelle logarithmique, avec γ\_champ = γ\*. Mesures : score de confiance, score de Brier, accord A/B en perception conjointe (chacun décidant avec β\_déc), cohérence R\_m.

**Une précaution de rigueur.** Un optimum du score de confiance en fonction de β\_déc existe toujours, par construction : c'est le réglage de la température d'un classifieur. Le trouver ne confirme donc pas la théorie ; cela définit seulement β\_cal, la valeur où la confiance de B est juste. Ce qui est testable :

- **Hypothèse de la note de cadrage :** l'accord A/B et R\_m atteignent leur optimum autour de β\_cal. Prédiction alternative : l'accord croît continuellement avec β\_déc. Les deux sont distinguables.
- **Nuance préservée :** pour a = 0,5, à β\_cal, les deux mots gardent des probabilités comparables ; à β\_déc → ∞, l'un est choisi arbitrairement avec certitude.

### P2c — K\_ana pendant l'apprentissage

**Principe.** Si B apprend à partir de ses propres décisions, trancher trop tôt fige ses premiers mots, et ne jamais trancher ne lui apprend rien.

**Condition E6 (jeu de nommage).** Règle R3, mais la cible de chaque mise à jour est le mot que B a lui-même choisi, tiré de p\_B avec β\_train, et non la vraie scène. C'est la structure des « jeux de nommage » étudiés en émergence du langage (Steels ; Baronchelli et coll.).

**Protocole.** Balayage de β\_train ; évaluation finale avec les vraies étiquettes, contre T3.

**Prédiction.** Une courbe en cloche : le meilleur vocabulaire final s'obtient à un β\_train intermédiaire. **Fausse si** la qualité finale croît ou décroît de façon monotone avec β\_train.

### P2d — Plus tard : la seconde fonction du Garant

Le manuscrit donne aussi au Garant le rôle de rouvrir la nuance après l'acte, pour que la décision ne se referme pas en dogme. Test possible : un β\_déc adaptatif, élevé au moment de décider puis relâché, comparé à un β\_déc fixe, sur une suite de scènes ambiguës. Mesure : la décision prise sur une scène biaise-t-elle la suivante ?

### Porte de passage

γ\_champ = γ\* et β\_déc = β\_cal sont fixés pour P3 à P5. Les résultats de P2c et P2d sont rapportés séparément et ne conditionnent pas la suite.

## 9. P3 et P4 — Noms, verbes, phrases

Un mot statique décrit un état et se lit sur une image ; un mot structurel décrit une relation entre instants et ne se lit que sur un film. P3 les sépare, P4 les compose.

### 9.1 Ce qui distingue un nom d'un verbe

| Manipulation de la séquence | Mot statique (« carré ») | Mot structurel (« s'approche ») |
| --- | --- | --- |
| Mélanger l'ordre des images | inchangé | tombe au hasard |
| Passer le film à l'envers | inchangé | s'inverse (« s'éloigne ») |
| Changer d'objet | change | inchangé |
| Ne garder qu'une image | survit | tombe au hasard |
| Retirer la phase (mémoire de travail réelle) | survit | s'effondre sur les mouvements radiaux |

Obtenir ce motif complet est une double dissociation : le critère classique pour affirmer que deux capacités sont distinctes.

### 9.2 Pourquoi les verbes demandent la phase

Un objet qui avance d'un pas δ le long de l'axe A–B fait tourner sa contribution au signal reçu de ±2kδ :

```latex
y_q(t) = a_q + b_q\,e^{\mathrm{i}(\theta_0 + \omega t)}, \qquad \lvert y_q(t)\rvert^2 = A_q + B_q\cos(\omega t + \theta_0 + \chi_q), \qquad \omega = \pm 2k\delta
```

La position initiale étant inconnue à l'échelle de la longueur d'onde, θ₀ est uniforme. Un cosinus ne distingue pas ω de −ω : sur un capteur réel, approcher et s'éloigner sont indiscernables. C'est pourquoi un radar Doppler mesure deux voies en quadrature. Avec le champ complexe, trois instants suffisent :

```latex
\arg\!\left[(y(T+2\Delta t) - y(T+\Delta t))\,\overline{(y(T+\Delta t) - y(T))}\right] = \omega
```

Plusieurs capteurs réels bien placés reconstituent la quadrature : l'avantage de C est une économie, maximale à un seul capteur.

**Vérification de principe (exploratoire, 1 géométrie, classifieur générique, hasard 0,50) :**

| Capteurs | Sens radial, mémoire réelle | Sens radial, mémoire complexe |
| --- | --- | --- |
| 1 | 0,55 | 0,68 |
| 2 | 0,59 | 0,84 |
| 4 | 0,75 | 0,88 |
| 8 | 0,81 | 0,88 |

Avec une phase d'émission aléatoire d'un instant à l'autre, l'avantage de C disparaît : il exige une référence de phase commune.

### 9.3 P3 — Protocole noms contre verbes

- **Monde :** trois formes (carré, triangle, barre) × cinq mouvements (s'éloigner de A, s'approcher, monter, descendre, immobile). Cinq instantanés, pas λ/16.
- **Deux mots par séquence :** *quoi*, lu sur chaque image puis par vote ; *comment*, lu sur des fenêtres glissantes de trois images. Dictionnaires appris par R3.
- **Test décisif :** chaque forme est entraînée sans l'un des mouvements, puis testée sur ces combinaisons jamais vues.
- **Facteurs :** mémoire de travail réelle ou complexe ; Q ∈ {1, 2, 8} capteurs ; mémoire lente W réelle (E4m) ou complexe à absorption moyenne fixée (E4zm) ; témoins T3m et E5m.
- **Contrôles :** les cinq manipulations du tableau 9.1, à l'évaluation seulement.

**Critères pré-enregistrés.**

- Combinaisons jamais vues : *comment* au-dessus du hasard (0,20) et au plus 0,10 sous les combinaisons vues.
- Ordre mélangé : *quoi* inchangé à ±0,05, *comment* au hasard. Film inversé : *comment* donne majoritairement le mot opposé.
- Un capteur, sens radial : mémoire de travail complexe meilleure que réelle ; écart décroissant avec Q ; nul quand la référence de phase est détruite.
- **Fausse si** *comment* réussit sur les combinaisons vues mais échoue sur les nouvelles (mémorisation de paires), ou si, à un capteur, les deux mémoires de travail font jeu égal sur le sens radial (la réverbération fournirait alors la référence de phase, comme un hologramme).
- **Question de départ :** E4zm contre E4m, la mémoire lente complexe aide-t-elle quand la tâche dépend de la phase ?

### 9.4 P4 — Des verbes aux phrases

- **Mouvements composés,** sur sept instantanés : aller-retour (mêmes première et dernière images qu'un objet immobile), demi-tour, zigzag, trajet droit (témoin).
- **Deux niveaux :** le niveau 1 donne un verbe par fenêtre de trois images ; le niveau 2 lit la suite des verbes et donne le mot de la phrase.
- **Contrôles :** un comparateur « première contre dernière image » doit échouer sur aller-retour contre immobile ; une lecture directe de la phase accumulée doit échouer au-delà de huit pas (la phase fait un tour complet tous les λ/2 de déplacement radial).
- **Critère :** mot de phrase au-dessus du hasard (0,25) et supérieur aux deux contrôles.

## 10. P5 — La couleur, trace de l'ordre (vers H)

L'objet porte une couleur qui change avec ses rotations ; horaire puis antihoraire ramène l'objet à sa pose de départ, et seule la couleur peut garder la trace de l'ordre (proposition de Bertrand). Ni la lecture de cette couleur ni la non-commutativité seule ne demandent H : ce que H apporte est une économie pour composer les opérations, et une signature propre, le signe des 4π.

**Modèle.** La couleur est un vecteur unitaire c sur une sphère, comme l'état de polarisation de la lumière sur la sphère de Poincaré. Chaque rotation spatiale fait tourner c d'un angle φ\_c autour d'un axe.

- **Cas abélien :** horaire et antihoraire tournent autour du même axe, en sens opposés. L'ordre ne compte pas ; la couleur compte les tours nets. C suffit.
- **Cas non commutatif :** horaire et antihoraire tournent autour de deux axes différents. Exemple avec φ\_c = 90° et blanc au pôle : horaire seul donne bleu, antihoraire seul rouge ; horaire puis antihoraire reste bleu, antihoraire puis horaire reste rouge. Même pose finale, couleurs différentes.

**Couplage à l'onde.** Le champ porte deux composantes (a, b). Dans l'objet, le potentiel devient une matrice 2 × 2 hermitienne (σ : matrices de Pauli) :

```latex
\mathbf{V}(\mathbf{r}) = V_0\, g(\mathbf{r})\,\bigl(\mathbf{I} + \kappa\, \mathbf{c}\cdot\boldsymbol{\sigma}\bigr), \qquad 0 < \kappa < 1
```

A émet une polarisation fixe, les capteurs de B mesurent les deux composantes. Le solveur double de taille et ne couple les composantes que dans l'objet. C'est la même structure à deux composantes que la mémoire g ⊗ (1, e^{iKθ}) du pivot spatio-temporel du dépôt.

### C1 — Lire l'ordre sur l'image finale (contrôle)

Quatre intensités dans des polarisations différentes (les paramètres de Stokes) situent un état sur la sphère, comme un polarimètre ordinaire. Attendu : réussi même avec une mémoire réelle. Ce contrôle vérifie que la couleur est transmise ; il ne teste pas H.

### C2 — Composer les opérations (le test de l'économie de H)

Les agents apprennent l'effet de chaque mouvement sur des séquences de deux, puis doivent reconnaître la couleur finale de séquences de trois à cinq mouvements jamais vues. Chaque mot de mouvement est lié à un opérateur dans la mémoire de l'agent, et les séquences se composent par produit.

| Mémoire de l'opérateur | Paramètres libres | Cas abélien | Cas non commutatif |
| --- | --- | --- | --- |
| Phase complexe (C) | 1 | réussit | échoue |
| Rotation réelle 3 × 3 | 9 | réussit | réussit |
| Matrice complexe 2 × 2 libre | 8 | réussit | réussit |
| Quaternion unitaire (H) | 4 (3 degrés de liberté) | réussit | réussit |

**Mesure :** courbe d'apprentissage, exactitude selon le nombre de séquences d'entraînement. **Prédiction :** C échoue sur le cas non commutatif ; H atteint le critère avec le moins de données. **Fausse si** la matrice libre ou la rotation réelle égalent H à toutes les tailles d'entraînement.

### C3 — La signature propre à H : le signe des 4π

Un quaternion unitaire qui fait faire un tour complet à la couleur ne revient pas à l'identité mais à son opposé ; il faut deux tours pour revenir. Ce signe ne se voit que par interférence entre une copie qui a fait le tour et une copie qui ne l'a pas fait, comme dans les expériences de neutrons de 1975. Dans le démonstrateur, que le monde soit spinoriel ou vectoriel est un choix de modélisation : C3 vérifie seulement qu'une mémoire H apprend un monde spinoriel et qu'une rotation réelle ne le peut pas. La question de fond, « la cognition montre-t-elle un signe des 4π ? », relève de la strate 3 et du protocole cognitif (section 11).

**Lecture de strate 2.** La couleur est une mémoire du chemin que la position finale ne montre pas. Les effets d'ordre des questions dans les jugements humains (Wang et Busemeyer) ont cette forme.

## 11. P6 — Ponts vers la triade humain–IA et le protocole cognitif

Le démonstrateur fournit des mécanismes et des signatures ; deux protocoles séparés les cherchent ensuite chez des agents réels. Ils démarrent après P4.

### 11.1 Triade humain–IA

A = une instance de Claude, B = une instance de Gemini, C = Bertrand comme seul point de passage : c'est la topologie de travail déjà pratiquée, qui sert d'étude pilote.

- **Sources séparées :** C mène ses sessions avec A et avec B séparément, sans jamais transmettre la production de l'un à l'autre.
- **Concepts nouveaux seulement :** les mesures portent sur du vocabulaire né pendant les sessions, après les dates de coupure des deux modèles.
- **Ligne de base :** des instances neuves, sans les sessions, répondent aux mêmes questions ; seul l'excès de corrélation compte.
- **Mesure en aveugle :** une tierce personne tire les questions d'une liste pré-enregistrée.
- **Critère :** l'inégalité de bilocalité (Branciard, Gisin, Pironio, 2010), conçue pour cette chaîne à deux sources indépendantes.
- **Atout propre :** A et B peuvent être réinitialisés, dupliqués et rejoués sur les mêmes sessions.
- **Le double rôle de C** est assumé : ses observations des deux instances forment le corpus exploratoire qui génère les hypothèses ; seule la mesure finale reste en aveugle.

### 11.2 Protocole cognitif de type Peres

Trois hypothèses exclusives sur une situation ambiguë jouent le rôle des trois chemins de l'interféromètre ; informer le participant qu'une hypothèse est exclue revient à bloquer un chemin. Huit groupes indépendants estiment les termes d'interférence, puis la fonction de Peres F : F = 1 est compatible avec C, F ≠ 1 demande des phases non commutatives, à condition de résister à un modèle complexe de dimension double. Le détail est dans le document du test de Peres.

### 11.3 Ce que le démonstrateur apporte à ces protocoles

- **De P2 :** la mesure de la confiance (score probabiliste), indispensable pour chercher la zone du Garant chez des humains.
- **De P3 :** l'idée que l'avantage de C apparaît sur le mouvement et l'ordre, pas sur l'état : les tâches cognitives doivent porter sur des séquences.
- **De P5 :** la distinction entre non-commutativité (accessible à R et C) et signature des 4π (propre à H), qui affine ce que le protocole cognitif peut conclure.

## 12. Logiciel et historique

Le script actuel couvre P1 ; P2 et P3 demandent trois ajouts ciblés, P5 un solveur à deux composantes.

### 12.1 Code existant

| Script | Rôle |
| --- | --- |
| triade\_bicausale\_v23.py | opérateur, transaction, règles R1 à R3, E5, mémoire complexe à absorption moyenne fixée (E4z), rideaux, bruit absolu, nombres aléatoires communs, calibrage, vérifications |
| check\_anechoic.py | vérification de l'effet anéchoïque (absorbeur uniforme contre R1) |
| check\_motion.py | vérification de principe Doppler (mémoire de travail réelle contre complexe) |

### 12.2 Ajouts nécessaires, par phase

- [ ] **P2 :** décision probabiliste p\_B avec β\_déc ; score de confiance et score de Brier ; S\_eff du signal reçu ; balayage de γ\_champ ; scènes ambiguës interpolées ; condition E6 (jeu de nommage, cible = mot choisi par B).
- [ ] **P3 :** séquences d'instantanés avec objet en mouvement ; mémoire de travail réelle ou complexe ; deux dictionnaires (*quoi*, *comment*) ; plan d'entraînement avec combinaisons retenues ; les cinq manipulations d'évaluation.
- [ ] **P4 :** séquences de sept instantanés ; niveau 2 de lecture ; comparateur première contre dernière image.
- [ ] **P5 :** solveur à deux composantes ; potentiel de Pauli ; mémoires d'opérateurs (phase, rotation 3 × 3, matrice 2 × 2, quaternion) et courbes d'apprentissage.

Chaque ajout préserve le comportement existant : avec β\_déc → ∞ et des scènes statiques, le script doit redonner exactement les résultats de P1 (test de non-régression).

### 12.3 Historique des versions

| Version | Changement principal | Raison |
| --- | --- | --- |
| v1 | Triade, couplage de Feshbach–Schur, cycle 69, règle hebbienne | proposition initiale |
| v2 | Opérateur de transmission, gradient adjoint, témoins, métriques bornées | les critères v1 étaient satisfaits par construction |
| v2.1 | Milieu libre, scènes à désigner, règle R3 | relecture de Gemini ; objection de Bertrand sur l'obstacle statique |
| v2.2 | Rideaux fixes, W réel, témoin T3, bruit absolu, nombres aléatoires communs | effet anéchoïque : l'apprentissage gagnait par l'absorption |
| v2.3 | Étiquettes mélangées (E5), mémoire complexe à absorption moyenne fixée (E4z) | contrôle de l'association scène ↔ mot ; premier test R contre C |
| v3 | Mouvement élémentaire en trois instants | les scènes statiques ne demandent pas la phase |
| v4 (section 14 du document historique) | Noms, verbes, phrases ; couleur comme trace de l'ordre | proposition de Bertrand ; séparer la non-commutativité de la signature propre à H |
| **v4 consolidée** | Trois mécanismes séparés ; K\_ana et ses deux effondrements (P2) ; score de confiance ; décision probabiliste ; plan réorganisé en six phases ; statistiques de Student | manuscrit *RadioHumaine* et note de cadrage de Gemini du 1er novembre |
