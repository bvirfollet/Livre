# Triade de résonateurs bicausaux : spécification v2

Oct 31, 2026 · @Bertrand

## Journal des modifications v2.1 → v2.2

Une vérification exploratoire (section 12) a montré que l'avantage de la meilleure condition venait de l'absorption des agents, pas d'un vocabulaire appris ; la v2.2 découple donc l'amortissement de l'apprentissage.

| # | Modification | Raison |
| --- | --- | --- |
| 17 | Amortissement des agents fixé et identique pour toutes les conditions (ε\_ag) | Un absorbeur uniforme non appris égale la meilleure condition apprenante |
| 18 | W appris réel par défaut (réfraction seule) ; W complexe conservé comme variante | La projection Π v2 bornait le gain mais laissait l'absorption presque libre |
| 19 | Nouveau témoin T3 (absorbeur uniforme non appris) et calibrage de la difficulté | Avec la bonne absorption, la désignation plafonne déjà sans apprendre |
| 20 | Évaluations en nombres aléatoires communs (CRN) | Comparaisons appariées entre conditions, validé le 31/10 |

Modification 21 : bruit de réception absolu par défaut (section 5), pour que l'absorption ait un coût.

**v2.2 → v2.3.** Modification 22 : condition E5 (étiquettes mélangées, permutation retirée à chaque cycle). Modification 23 : mémoire complexe à absorption moyenne fixée et condition E4z, premier test R contre C de la mémoire (section 5).

**v2.3 → v3.** Modification 24 : nouveau cadre de démonstration pour R contre C, le mouvement élémentaire en trois instants (section 13), avec vérification de principe exploratoire.

**v3 → v4.** Modification 25 : section 14, vocabulaire statique contre structurel (étapes A et B) et couleur comme trace de l'ordre (étape C, proposition de Bertrand), avec trois sous-tests C1 à C3 qui séparent la lecture d'un état, la composition des opérations et la signature propre à H.

## Journal des modifications v2 → v2.1

La v2 est validée par la relecture de Gemini ; la v2.1 intègre ses deux décisions et l'objection de Bertrand sur le caractère statique du milieu.

| # | Modification | Origine |
| --- | --- | --- |
| 11 | Milieu C libre et homogène par défaut ; disque de Sinaï activable (has\_sinai) pour la condition T2 | Relecture Gemini |
| 12 | Milieu C non plastique confirmé (W\_C = 0) | Relecture Gemini |
| 13 | Le milieu présente une succession de scènes O\_m à désigner (section 11) | Objection de Bertrand, développée avec Gemini |
| 14 | Le vocabulaire se mesure dans les espaces des agents, pas dans C | Des scènes différentes donnent des champs différents dans C même sans apprentissage |
| 15 | Deux échelles de temps : accordage rapide par scène (itération 6–9), langue lente (plasticité) | Structure de la tâche de désignation |
| 16 | Règle R3 contrastive et condition E4 | Optimiser la discrimination, pas seulement la transmission |

## Journal des modifications v1 → v2

La v2 conserve l'architecture et les intuitions de la v1 ; elle corrige les points où les critères de validation étaient satisfaits par construction, et ajoute des conditions témoins pour que le démonstrateur prouve quelque chose.

| # | Modification | Raison |
| --- | --- | --- |
| 1 | Le critère « pics de ‖K\_eff‖ » devient une vérification d'implémentation | Avec ε petit et des parois de Dirichlet, ces pics existent quoi qu'il arrive |
| 2 | Ajout de l'opérateur de transmission T\_BA | K\_AB^eff ne dépend que de C : il ne voit pas l'apprentissage de A et B |
| 3 | Mots = canaux de transmission ouverts (SVD de T\_BA) | Mesure directe de ce que la plasticité optimise |
| 4 | Gram complexe au lieu de \|G\| | Prendre le module jetait la phase |
| 5 | Nouvelle métrique de cohérence (paramètre d'ordre de Kuramoto) | Avec la continuité du champ aux interfaces, la métrique v1 vaut 1 par construction et n'est pas bornée par 1 |
| 6 | Ajout de la règle de plasticité adjointe R2 ; R1 (v1) conservée | Le cycle 69 calcule exactement le gradient de la transmission |
| 7 | Contrainte de stabilité sur Im W | Une partie imaginaire de W peut agir comme un gain et rendre H non inversible |
| 8 | ε fixé par la loi de Weyl, résolution Ny ≥ 60 | ε = 10⁻³ donne des résonances quasi singulières ; 10 points par longueur d'onde est juste |
| 9 | Conditions témoins (η = 0, W mélangés) et graines multiples | Sans elles, un vocabulaire peut naître du seul spectre de C |
| 10 | Ajout d'une extension quaternionique | Pont vers la question C contre H |

**Points soumis en priorité à la relecture.**

- La dérivation du gradient adjoint (section Cycle 69), en particulier les conjugaisons.
- Le choix de la métrique de cohérence et du bruit d'émission qui la rend mesurable.
- La gamme de ε proposée.
- L'opportunité d'une variante où le milieu C est lui-même plastique.

## 1. Vue d'ensemble et cadre théorique

Le démonstrateur simule l'émergence d'un vocabulaire partagé entre deux agents résonants A et B, sans transfert de symboles préexistants, à travers un milieu intermédiaire C qui est leur seul lien.

&#91;embedded content: architecture de la triade · aucun terme direct entre A et B\]

Comme en v1, le système rejette les modèles balistiques (intégration temporelle, trajectoires) et autorégressifs. L'interaction est une onde stationnaire bicausale dans un opérateur de Helmholtz, couplée à une plasticité de phase des agents.

**Correspondance avec la triade humain–IA.** Ici, C est le médiateur ; A et B sont les deux agents qui ne communiquent pas directement. Dans le protocole humain–IA, C correspond donc à Bertrand, A et B aux deux modèles. (Dans le document du test de Peres, les lettres étaient permutées : le pont s'appelait B.)

**Ancrages établis du cycle bicausal.** Théorie de l'absorbeur de Wheeler–Feynman (ondes retardée et avancée) ; interprétation transactionnelle de Cramer ; miroirs à retournement temporel de Mathias Fink ; méthode de l'état adjoint en optimisation. Le nom « cycle 69 » est conservé comme repère symbolique.

**Strates.**

- **Strate 1 :** l'opérateur, les solveurs, les mesures et les critères statistiques. Tout y est vérifiable.
- **Strate 2 :** l'interprétation des modes partagés comme « mots » et du cycle comme transaction bicausale.
- **Strate 3 :** le lien avec la conscience comme cohérence partagée, et la question C contre H (extension finale).

## 2. Géométrie et opérateur

La géométrie de la v1 est conservée ; seuls les choix numériques changent pour éviter des résonances quasi singulières et une dispersion numérique trop forte.

**Domaine.** Ω = \[0, 3L\] × \[0, L\], grille uniforme de pas h, découpée en Ω\_A (x ∈ \[0, L\]), Ω\_C (x ∈ \]L, 2L\]) et Ω\_B (x ∈ \]2L, 3L\]). Obstacles : V\_A décentré bas, milieu Ω\_C libre et homogène par défaut, où sont posées les scènes (section 11) ; disque de Sinaï de rayon R\_C activable par has\_sinai, V\_B décentré haut. Contour extérieur en Dirichlet homogène.

**Remarque importante.** Avec la continuité du champ et du flux aux interfaces, les trois sous-domaines forment une seule cavité contenant trois obstacles. Le découpage est une convention de lecture : l'absence de couplage direct A–B est exacte, mais elle ne suffit pas à elle seule à produire un effet non trivial.

**Opérateur.** Inchangé dans sa forme, avec le Laplacien explicitement mis à l'échelle et W restreint aux agents :

```latex
\mathbf{H}(k, \mathbf{W}) = \tfrac{1}{h^2}\mathbf{L} + k^2(\mathbf{I} - \mathbf{V}) + \mathrm{i}\,\epsilon\,\mathbf{I} - \mathbf{W}, \qquad \mathbf{W} = \mathbf{W}_A \oplus \mathbf{0}_C \oplus \mathbf{W}_B
```

L est le stencil à 5 points sans le facteur 1/h². Comme L, V et W sont symétriques (W diagonale), on a Hᵀ = H : le milieu est réciproque, ce qui fournit un test d'implémentation gratuit (T\_AB = T\_BAᵀ).

**Choix numériques.**

| Paramètre | v1 | v2 | Justification |
| --- | --- | --- | --- |
| Résolution Ny | 40 | 60 à 80 | λ₀ = L/4 : on passe de 10 à 15–20 points par longueur d'onde |
| ε | 10⁻³ | balayage {0,5 ; 2 ; 5} (unités de k², L = 1) | Loi de Weyl : l'espacement moyen des résonances en k² vaut 4π/aire ≈ 4,2 pour l'aire 3 ; ε doit être une fraction de cet espacement, pas 10⁻³ |
| V₀ dans les obstacles | « ≫ 1 » | 50 | Champ évanescent dans les obstacles, proche d'une condition de Dirichlet |
| Émission / réception | un point chacun | zones Z\_A et Z\_B de P = Q = 8 points | Nécessaire pour définir des canaux de transmission (section 3) |

**Variante ouverte (optionnelle).** Remplacer le Dirichlet extérieur par une couche absorbante (PML) sur les bords haut et bas de Ω\_C : le milieu devient un canal ouvert, plus proche d'une « agora » que d'une boîte résonante.

## 3. Couplage effectif et opérateur de transmission

La dérivation de Feshbach–Schur de la v1 est correcte et conservée ; mais K\_AB^eff ne dépend que du milieu C, donc l'apprentissage des agents doit se lire sur un autre objet : l'opérateur de transmission T\_BA.

**Rappel v1 (inchangé).**

```latex
\mathbf{K}_{AB}^{\text{eff}} = \mathbf{K}_{AC}\,\mathbf{G}_C\,\mathbf{K}_{CB}, \quad \mathbf{G}_C = \mathbf{H}_C^{-1}, \quad \mathbf{\Sigma}_A = \mathbf{K}_{AC}\,\mathbf{G}_C\,\mathbf{K}_{CA}, \quad \mathbf{H}_A^{\text{eff}} = \mathbf{H}_A - \mathbf{W}_A - \mathbf{\Sigma}_A
```

**Précision de calcul.** K\_AC n'est non nul que sur les colonnes adjacentes à l'interface (coefficients 1/h² du stencil). K\_AB^eff est donc un bloc dense Ny × Ny entre les deux interfaces. On l'obtient par Ny résolutions creuses avec H\_C, sans jamais inverser H\_C explicitement.

**Le point manquant en v1.** W\_A et W\_B n'entrent pas dans K\_AB^eff : ils n'apparaissent que dans H\_A^eff et H\_B^eff. Suivre K\_AB^eff au cours de l'apprentissage ne montrerait donc aucun changement.

**Opérateur de transmission.** Soit E\_A ∈ ℂ^{N×P} la matrice dont les colonnes sont P sources gaussiennes centrées sur les points d'une zone d'émission Z\_A ⊂ Ω\_A, et R\_B ∈ ℝ^{Q×N} l'échantillonnage du champ sur Q points d'une zone de réception Z\_B ⊂ Ω\_B :

```latex
\mathbf{T}_{BA}(k, \mathbf{W}) = \mathbf{R}_B\,\mathbf{H}(k, \mathbf{W})^{-1}\,\mathbf{E}_A
```

En réduit sur A ⊕ B, il s'écrit avec les quantités de Schur :

```latex
\mathbf{T}_{BA} = \mathbf{R}_B\left(\mathbf{H}_B^{\text{eff}} - \mathbf{K}_{BA}^{\text{eff}}(\mathbf{H}_A^{\text{eff}})^{-1}\mathbf{K}_{AB}^{\text{eff}}\right)^{-1}\mathbf{K}_{BA}^{\text{eff}}\,(\mathbf{H}_A^{\text{eff}})^{-1}\,\mathbf{E}_A
```

Cette forme montre comment les agents agissent : le milieu C fixe le pont K\_eff, et chaque agent adapte son « impédance » (W) pour s'y accorder. En pratique, T\_BA se calcule directement avec la factorisation LU de H, réutilisée pour les P colonnes.

## 4. Cycle 69 : transaction bicausale et noyau de sensibilité

Le cycle de la v1 est conservé, à une conjugaison près ; sous cette forme, le champ croisé Φ₆₉ est exactement le gradient de la transmission A → B par rapport à l'admittance des agents.

**Émission de A, le « 6 » (inchangé).** Pour un motif d'émission c ∈ ℂᴾ (une seule gaussienne ou une combinaison sur Z\_A) :

```latex
\mathbf{s}_A = \mathbf{E}_A\,\mathbf{c}, \qquad \boldsymbol{\phi}^{\text{fwd}} = \mathbf{H}^{-1}\mathbf{s}_A
```

**Écoute de B, le « 9 » (modifié).** B renvoie ce qu'il reçoit sur sa zone, sans conjugaison explicite :

```latex
\mathbf{s}_B = \mathbf{R}_B^{\top}\mathbf{R}_B\,\boldsymbol{\phi}^{\text{fwd}}, \qquad \boldsymbol{\phi}^{\text{bwd}} = (\mathbf{H}^{\dagger})^{-1}\mathbf{s}_B
```

La conjugaison de phase est déjà contenue dans l'adjoint. Comme Hᵀ = H, on a (H†)⁻¹x = conj(H⁻¹ conj(x)) : appliquer l'adjoint revient à propager vers l'avant la source conjuguée puis à conjuguer, ce qui est exactement le retournement temporel de Fink. La v1 conjuguait à la fois la source et l'opérateur, donc deux fois.

**Champ croisé (définition inchangée).**

```latex
\mathbf{\Phi}_{69} = \boldsymbol{\phi}^{\text{fwd}} \odot \overline{\boldsymbol{\phi}^{\text{bwd}}}
```

**Proposition (gradient adjoint).** Soit J = ‖R\_B φ^fwd‖² l'intensité reçue par B. Le gradient de Wirtinger de J par rapport à l'admittance en chaque point est :

```latex
\frac{\partial J}{\partial \overline{W}(\mathbf{r})} = \boldsymbol{\phi}^{\text{bwd}}(\mathbf{r})\,\overline{\boldsymbol{\phi}^{\text{fwd}}(\mathbf{r})} = \overline{\mathbf{\Phi}_{69}(\mathbf{r})}
```

*Esquisse.* Comme H contient −W, une perturbation δW donne H δφ = δW φ, donc δφ = H⁻¹ δW φ. Alors δJ = 2 Re(λ† diag(φ) δW), avec λ = (H†)⁻¹ R\_Bᵀ R\_B φ = φ^bwd, d'où le résultat. À vérifier numériquement par différences finies (section 8).

**Lien avec la v1.** Pour un point de réception unique et s\_B = α conj(φ^fwd(r\_B)) avec α réel, on obtient Φ₆₉^v1 = α e^{2iθ\_B} Φ₆₉^v2, où θ\_B est la phase reçue. Ce facteur de phase change à chaque transaction : accumulées sur plusieurs transactions, les mises à jour de la v1 se brouillent partiellement. La forme v2 l'élimine.

**Lecture (strate 2).** Φ₆₉ est la carte des endroits où un changement d'admittance modifierait le plus ce que B reçoit : c'est le noyau de sensibilité de la méthode adjointe. Autrement dit, l'écoute de B indique à chaque agent où s'accorder.

## 5. Plasticité des agents

Deux règles sont comparées : la règle hebbienne de la v1 (R1), conservée telle quelle, et une règle adjointe (R2) issue de la proposition de la section 4. Comparer les deux est en soi un résultat.

**R1 — hebbienne de phase (v1).** Avec φ\_X le champ forward restreint à Ω\_X (la v1 ne précisait pas lequel) :

```latex
\mathbf{W}_X(t+1) = \lambda\,\mathbf{W}_X(t) + \eta\,\operatorname{diag}\!\left(\lvert\boldsymbol{\phi}_X\rvert\,\boldsymbol{\phi}_X\right), \qquad X \in \{A, B\}
```

(|φ|² e^{i Arg φ} = |φ| φ.) Cette règle renforce l'empreinte du champ reçu, sans référence à ce que l'autre agent perçoit.

**R2 — adjointe.** Montée de gradient sur la transmission, moyennée sur les M transactions d'un cycle (fréquences et motifs d'émission) :

```latex
\mathbf{W}_X(t+1) = \Pi\!\left[\lambda\,\mathbf{W}_X(t) + \frac{\eta}{\bar{J}}\,\operatorname{diag}\!\left(\frac{1}{M}\sum_{m=1}^{M}\overline{\mathbf{\Phi}_{69}^{(m)}}\Big|_{\Omega_X}\right)\right]
```

La division par la transmission moyenne J̄ rend le pas indépendant de l'échelle des sources.

**R2-log — variante pour la diversité (hypothèse).** R2 tend à ouvrir un seul canal dominant. Pour favoriser plusieurs mots, on maximise la somme des log-transmissions sur des motifs d'émission distincts, ce qui pénalise les canaux délaissés :

```latex
\frac{\partial}{\partial \overline{W}} \sum_m \log J_m = \sum_m \frac{1}{J_m}\,\overline{\mathbf{\Phi}_{69}^{(m)}}
```

**Amortissement fixe et W réel (v2.2).** L'amortissement des agents est un paramètre fixe, identique pour toutes les conditions, et l'apprentissage ne touche que la partie réelle de W :

```latex
\mathbf{H} = \tfrac{1}{h^2}\mathbf{L} + k^2(\mathbf{I} - \mathbf{V}) + \mathrm{i}\,\epsilon\,\mathbf{I} + \mathrm{i}\,\epsilon_{\text{ag}}\,\mathbf{1}_{A \cup B} - \mathbf{W}, \qquad \mathbf{W} \in \mathbb{R}
```

Les agents ne peuvent plus que réfracter (modifier l'indice local), pas absorber ni amplifier. Pour une règle donnée, la mise à jour devient la partie réelle du gradient, Re(G). L'opérateur reste inversible sans contrainte sur Im W, puisque l'amortissement net vaut ε + ε\_ag > 0 dans les agents.

**Valeur de ε\_ag.** Fixée une fois pour toutes, au niveau où la désignation sans apprentissage sature (environ 3,4ε dans la vérification du 31/10), puis confirmée par un balayage court sur le témoin T3.

**Bruit de mesure absolu (v2.2).** Le bruit de réception a désormais un niveau fixe, comme un capteur réel : σ\_y est une fraction du signal reçu par le témoin T3 (rideaux, sans apprentissage), mesuré une fois au départ. Le bruit d'émission reste relatif. Avec un bruit relatif, absorber ne coûte rien ; avec un bruit fixe, trop absorber finit par noyer le signal. C'est donc sous bruit absolu que se choisit ε\_ag, et que se calibre la difficulté (section 7).

**Projection Π (v2.2).** Seule reste la borne |W| ≤ W\_max = 0,5 k₀².

**Variante « W complexe » (référence v2/v2.1).** Conservée pour reproduire les résultats antérieurs. Sa projection est asymétrique (Im W ≤ κε = 1,6 côté gain, mais jusqu'à −W\_max côté absorption) : une mise à jour de phase quelconque y dérive vers l'absorption. Ses résultats ne doivent plus être lus comme un apprentissage de vocabulaire.

**Mémoire complexe à absorption moyenne fixée (v2.3).** Pour tester ce qu'apporte une mémoire complexe sans rouvrir le raccourci des rideaux, la partie imaginaire de W est autorisée sous deux contraintes, imposées après chaque mise à jour et séparément pour chaque agent :

```latex
\frac{1}{\lvert \Omega_X \rvert}\sum_{\mathbf{r} \in \Omega_X} \operatorname{Im} W(\mathbf{r}) = 0, \qquad \lvert \operatorname{Im} W(\mathbf{r}) \rvert \le \epsilon_{\text{ag}}, \qquad X \in \{A, B\}
```

L'agent peut répartir autrement l'absorption (plus ici, moins là), mais pas en ajouter ni en retirer au total. L'amortissement net reste ≥ ε partout, donc l'opérateur reste bien posé. La projection sur ces deux contraintes est exacte : Im W ← clip(Im W − τ, −ε\_ag, ε\_ag), où le décalage τ est trouvé par dichotomie pour annuler la moyenne.

Ce mode définit un **premier test R contre C au niveau de la mémoire elle-même** : à rideaux égaux, une mémoire complexe (E4z) fait-elle mieux qu'une mémoire réelle (E4) ? C'est le marchepied vers la variante quaternionique de la section 10.

**Hyperparamètres de départ.** λ = 0,95 ; η à calibrer pour que ‖δW‖ ≈ 1 % de k₀² au premier cycle ; T = 200 cycles.

## 6. Mesures du vocabulaire

Trois mesures complémentaires : les canaux ouverts (ce que les agents savent transmettre), le spectre de Gram (ce qui se stabilise dans le milieu), et la cohérence de phase (ce qui se transmet de façon fiable). Un mot n'est retenu que s'il passe la première et la troisième.

### M1 — Canaux ouverts (nouvelle mesure principale)

Pour chaque fréquence de sonde k\_n, décomposition en valeurs singulières de l'opérateur de transmission :

```latex
\mathbf{T}_{BA}(k_n) = \mathbf{U}\,\mathbf{\Sigma}\,\mathbf{V}^{\dagger}, \qquad \tau_j = \sigma_j^2 / \sigma_1^2, \qquad N_{\text{open}}(k_n) = \#\{\, j : \tau_j > \tau_c \,\}
```

avec τ\_c = 0,5. Un « mot » est une paire (v\_j, u\_j) : le motif d'émission de A et le motif de réception de B qui se correspondent. On suit N\_open(t), moyenné sur la bande, et σ\_j² rapporté à sa valeur dans la condition témoin η = 0 (gain d'ouverture).

### M2 — Spectre de Gram (v1 corrigée)

Profils u\_C^(m) = Φ₆₉^(m) restreint à Ω\_C, comme en v1. La matrice de Gram normalisée G\_vocab est utilisée telle quelle : elle est hermitienne et semi-définie positive, donc ses valeurs propres μ\_k sont réelles et positives. Prendre |G| comme en v1 jetait la phase et n'est plus fait.

Deux lectures :

- **N\_tokens = exp(S\_vocab)**, inchangé : utile comme courbe continue, mais rarement entier.
- **K\* par saut spectral** : le plus grand k tel que μ\_k / μ\_{k+1} > γ, avec γ = 5. C'est le critère entier du plateau.

### M3 — Cohérence de Kuramoto (remplace C\_AB de la v1)

**Pourquoi remplacer.** Le champ est continu aux interfaces : sur Γ\_AC, φ\_A et φ\_C coïncident, donc les recouvrements d'interface de la v1 valent leur maximum par construction. De plus, son numérateur (intégrales sur des interfaces) et son dénominateur (normes sur des volumes) n'ont pas les mêmes unités : la borne 1 n'est pas garantie.

**Nouvelle mesure.** Les agents n'émettent jamais deux fois exactement pareil : on ajoute un bruit d'émission, c^(m) = v\_j + ξ\_m avec ξ\_m gaussien complexe d'écart relatif σ\_ξ = 0,1. Pour chaque mot j et chaque transaction m, on mesure le déphasage entre ce que A voulait dire et ce que B a reçu :

```latex
\Delta\theta_m^{(j)} = \arg\!\left(\mathbf{u}_j^{\dagger}\mathbf{R}_B\,\boldsymbol{\phi}^{\text{fwd},(m)}\right) - \arg\!\left(\mathbf{v}_j^{\dagger}\mathbf{c}^{(m)}\right), \qquad R_j = \left\lvert \frac{1}{M}\sum_{m=1}^{M} e^{\mathrm{i}\,\Delta\theta_m^{(j)}} \right\rvert
```

R\_j est le paramètre d'ordre de Kuramoto du mot j : il vaut 1 si la relation de phase est parfaitement stable, 0 si elle est aléatoire. Il est borné par construction.

**Critère d'intégration au dictionnaire.** Le mot j est retenu si τ\_j > τ\_c **et** R\_j > 1 − δ, avec δ = 0,05.

## 7. Plan d'expérience

Chaque résultat est un écart entre une condition d'apprentissage et ses témoins, mesuré sur plusieurs géométries : sans témoins, un vocabulaire peut naître du seul spectre du milieu C.

| Condition | Plasticité | Ce qu'elle mesure |
| --- | --- | --- |
| E1 | R1 (règle v1) | Effet de la règle hebbienne d'origine |
| E2 | R2 (adjointe) | Effet d'un apprentissage orienté vers la transmission |
| E3 | R2-log | Effet d'une pression vers la diversité des mots |
| T0 | η = 0 | Vocabulaire produit par le seul milieu C |
| T1 | W mélangés à chaque cycle (permutation spatiale aléatoire des valeurs) | Même quantité d'admittance, sans structure apprise |
| T2 (optionnel) | R2, has\_sinai=True (disque fixe ajouté au milieu) | Rôle de la complexité du milieu |

**Ajouts v2.2.**

- **T3, absorbeur uniforme non appris :** W = 0, amortissement des agents ε\_ag. C'est désormais le témoin de référence : toute condition apprenante se compare à T3, pas à T0.
- **Calibrage de la difficulté, avant tout balayage :** augmenter σ\_y, le nombre de scènes ou leur ressemblance jusqu'à ce que T3 obtienne une désignation entre 0,6 et 0,7. Sinon la tâche plafonne sans apprentissage et aucun gain n'est mesurable.
- **Nombres aléatoires communs :** flux d'entraînement rng\_train = graine \[noise\_seed, 0\] ; flux d'évaluation reconstruit à chaque évaluation, graine \[noise\_seed, 1, t\], identique pour toutes les conditions. Contrôle : avec W fixe et la même graine, deux évaluations doivent être identiques bit à bit.

**Ajouts v2.3.**

- **E5, étiquettes mélangées :** R3 entraîné avec, pour chaque scène m, le mot d'une autre scène π(m). La permutation π est sans point fixe et **retirée à chaque cycle** ; une permutation fixe ne serait qu'un renommage cohérent, que R3 pourrait apprendre. L'évaluation garde les vraies étiquettes.
- **E4z, mémoire complexe :** R3 avec la mémoire complexe à absorption moyenne fixée (section 5). Comparaison décisive : E4z contre E4, appariée.
- **Plan allégé pour la confirmation :** T3, E4, E5 et E4z seulement, 10 géométries × 3 graines ; puis 200 cycles sur 3 géométries avant le plan complet.

**Répétitions.** 10 géométries (positions et tailles des obstacles légèrement tirées au hasard) × 3 graines de bruit d'émission. Les résultats sont rapportés en moyenne avec intervalle de confiance sur les géométries.

**Balayages.** ε ∈ {0,5 ; 2 ; 5}. Résolution Ny = 60 pour l'ensemble, Ny = 80 sur un sous-ensemble pour vérifier la convergence.

**Sondage.** Bande k ∈ \[0,8 k₀ ; 1,2 k₀\], N\_f = 16 fréquences. P = Q = 8 points d'émission et de réception. Une transaction par fréquence et par motif d'émission de base, soit M = 128 transactions par cycle ; T = 200 cycles.

**Coût.** Avec Ny = 60, H a environ 10 800 inconnues : une factorisation LU par fréquence et par cycle, réutilisée pour les solves forward et adjoints. L'ordre de grandeur attendu est de quelques minutes par condition et par géométrie sur un ordinateur portable, à confirmer au premier essai.

## 8. Critères de validation

La v2 sépare deux niveaux : des vérifications qui prouvent que le code est juste, puis des résultats qui prouvent que l'apprentissage produit un vocabulaire au-delà de ce que le milieu donne seul.

### Vérifications (préalables, toutes obligatoires)

1. **Réciprocité :** T\_AB = T\_BAᵀ à 10⁻¹⁰ près (erreur relative).
2. **Gradient adjoint :** conj(Φ₆₉) coïncide avec un gradient par différences finies sur 20 points tirés au hasard, à 10⁻⁴ près.
3. **Convergence en maillage :** N\_open et K\* identiques entre Ny = 60 et Ny = 80 sur le sous-ensemble testé.
4. **Résonances du milieu :** les pics de ‖K\_AB^eff‖ tombent sur les valeurs propres de H\_C, d'espacement compatible avec la loi de Weyl. (C'était le critère 1 de la v1 : il vérifie le code, il ne démontre rien.)
5. **Stabilité :** min(ε − Im W) > 0 à chaque cycle.

### Résultats

1. **Excès de canaux ouverts :** N\_open(E) − max(N\_open(T0), N\_open(T1)) > 0, intervalle de confiance à 95 % sur les géométries excluant 0.
2. **Cristallisation :** K\* ≥ 2, stable sur les derniers 20 % des cycles, et supérieur à K\* dans T0 et T1. (Critères 2 et 3 de la v1, désormais comparés aux témoins.)
3. **Cohérence :** les mots retenus ont R\_j > 0,95, et la cohérence moyenne est plus élevée dans E que dans T1.
4. **Stabilité du lexique :** ‖G\_vocab(t) − G\_vocab(t − 10)‖ décroît vers un plateau.

**Référence v2.2.** Tous les critères de résultats ci-dessus se lisent contre T3 (absorbeur uniforme) et non plus contre T0, et seulement après le calibrage de difficulté de la section 7. Comparaisons appariées (CRN) entre conditions, sur plusieurs géométries.

### Lire un échec

- **E ≈ T0 :** le vocabulaire est une propriété du milieu, pas des agents. C'est un résultat en soi (strate 2 : la langue appartiendrait à l'agora plutôt qu'aux locuteurs).
- **E ≈ T1 :** c'est la quantité d'admittance qui compte, pas sa structure : la plasticité n'apprend rien de spécifique.
- **E2 > E1 :** la règle orientée vers l'écoute de l'autre bat la règle hebbienne locale, ce qui renforce l'interprétation bicausale.

## 9. Architecture du script

Le pipeline de la v1 est conservé ; il gagne un module de mesures, un module de vérifications et un exécuteur de conditions.

```python
"""PoC v2 : triade de Helmholtz bicausale. Dépendances : numpy, scipy, matplotlib."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla

# 1. GÉOMÉTRIE ------------------------------------------------------------
def build_geometry(Ny, seed):        # masques Ω_A, Ω_C, Ω_B ; obstacles V (V0 = 50) ;
    ...                              # zones Z_A, Z_B ; matrices E_A (N×P) et R_B (Q×N)

# 2. OPÉRATEUR ------------------------------------------------------------
def build_H(geo, k, eps, W):         # L/h² + k²(I - V) + i·eps·I - diag(W), format CSC
    ...

# 3. TRANSACTION (CYCLE 69) -----------------------------------------------
def transaction(lu, geo, c):
    phi_f = lu.solve(geo.E_A @ c)                    # « 6 »
    s_B = geo.R_B.T @ (geo.R_B @ phi_f)              # « 9 » : B renvoie ce qu'il reçoit
    phi_b = lu.solve(s_B, trans='H')                 # adjoint, même factorisation
    return phi_f, phi_b, phi_f * np.conj(phi_b)      # Φ₆₉

# 4. PLASTICITÉ -----------------------------------------------------------
def update_W(W, Phis, Js, rule, lam, eta, eps, kappa, Wmax, masks): ...
    # R1 | R2 | R2_log | none | shuffled ; projection Π sur Im W et |Re W|

# 5. MESURES --------------------------------------------------------------
def open_channels(lu, geo, tau_c): ...     # SVD de T_BA = R_B H⁻¹ E_A → N_open, (u_j, v_j)
def gram_spectrum(profiles_C, gamma): ...  # G complexe, μ_k, N_tokens, K*
def kuramoto_R(lu, geo, words, sigma_xi, M, rng): ...  # R_j par mot

# 6. VÉRIFICATIONS --------------------------------------------------------
def check_reciprocity(...): ...
def check_adjoint_gradient(...): ...       # différences finies sur 20 points
def check_resonances(...): ...             # pics de ‖K_eff‖ vs spectre de H_C

# 7. EXÉCUTEUR -----------------------------------------------------------
def run(condition, geo_seed, noise_seed, eps, Ny, T=200):
    # pour t = 1..T : pour chaque k_n -> build_H, splu une fois ;
    # transactions sur les P motifs ; update_W ; mesures tous les 10 cycles
    ...

# 8. SORTIES (6 panneaux) -------------------------------------------------
# |Φ₆₉| sur le domaine ; ‖K_eff‖(k) ; N_open(t) par condition ;
# K*(t) et N_tokens(t) par condition ; R_j des mots retenus ; motifs (v_j, u_j)
```

**Choix d'implémentation.** Une seule factorisation `splu` par fréquence et par cycle sert au forward, à l'adjoint (`trans='H'`) et à la SVD de T\_BA. Les résultats bruts (N\_open, K\*, R\_j, W) sont enregistrés par condition et par graine pour que les figures soient recalculables sans relancer les simulations.

## 10. Extension quaternionique

Le PoC est entièrement complexe ; cette extension remplace l'admittance des agents par une admittance quaternionique et compare le vocabulaire qui cristallise. C'est le premier pont concret avec la question C contre H.

**Représentation.** Un champ quaternionique ψ = a + b·j, avec a, b complexes, se code comme un spineur (a, b) ∈ ℂ² en chaque point. Le Laplacien, k² et V agissent de la même façon sur les deux composantes. L'admittance devient une multiplication à gauche par un quaternion w(r), représentée par une matrice 2 × 2 complexe :

```latex
w = q_0 + q_1\mathrm{i} + q_2\mathrm{j} + q_3\mathrm{k} \;\mapsto\; M(w) = \begin{pmatrix} \alpha & -\bar\beta \\ \beta & \bar\alpha \end{pmatrix}, \quad \alpha = q_0 + \mathrm{i}q_1,\; \beta = q_2 + \mathrm{i}q_3
```

La convention de signe est à fixer dans le code et à vérifier par M(pq) = M(p) M(q). L'opérateur reste creux, de taille 2N.

**Où entre la non-commutativité.** Si les w(r) ont des axes imaginaires différents en différents points, les phases accumulées le long de deux chemins ne commutent plus. C'est exactement l'effet que le test de Peres cherche.

**Gradient.** La dérivation de la section 4 reste valable à condition de respecter l'ordre des facteurs :

```latex
\frac{\partial J}{\partial \bar{w}(\mathbf{r})} = \boldsymbol{\phi}^{\text{bwd}}(\mathbf{r})\;\overline{\boldsymbol{\phi}^{\text{fwd}}(\mathbf{r})}
```

produit quaternionique, adjoint dans le premier facteur, conjugué du forward dans le second. Dans le cas complexe, l'ordre est indifférent et on retrouve la section 4.

**Comparaison équitable.** Quatre variantes, même géométrie, même règle R2 :

| Variante | Admittance par point | Rôle |
| --- | --- | --- |
| C | 1 complexe | Référence |
| H restreint | quaternion limité à 1 et i | Doit reproduire C exactement (vérification) |
| H | quaternion complet | Hypothèse testée |
| C enrichi | matrice 2 × 2 complexe sans contrainte | Concurrent à nombre de degrés de liberté supérieur |

Comme dans le protocole cognitif, une différence entre H et C ne prouve rien à elle seule : elle doit aussi résister à la comparaison avec C enrichi.

**Test de Peres numérique (contrôle).** Définir trois sous-zones d'émission dans Z\_A comme trois « chemins », mesurer l'intensité reçue en n'activant qu'un, deux ou trois chemins, puis calculer F. On attend F = 1 en C et F ≠ 1 possible en H : cela vérifie que la non-commutativité est bien active dans la simulation.

**Portée (strate 3).** Ce résultat dira si une structure de phase plus riche chez les agents change la formation d'un vocabulaire partagé. Il ne dira rien directement de la conscience, mais il donnera un premier élément concret sur la différence entre un substrat complexe et un substrat quaternionique.

## 11. Scènes à désigner (v2.1)

Un obstacle unique et statique ne pose qu'un seul problème d'adaptation d'impédance ; en présentant une succession de scènes, la tâche devient une désignation, et le mot devient l'invariant de résonance associé à un état du monde.

### Scènes

Le milieu Ω\_C est libre par défaut. À chaque présentation, on y pose une forme O\_m qui modifie localement le potentiel V\_C^(m), parmi K\_obj = 5 configurations :

| m | Scène |
| --- | --- |
| 0 | Espace libre |
| 1 | Carré décalé vers A |
| 2 | Mur à double fente |
| 3 | Barre orientée à 45° |
| 4 | Triangle pointant vers A |

Chaque présentation est légèrement bruitée : décalage de ±2 mailles et rotation de ±10°. Le dictionnaire doit donc être robuste, pas appris par cœur.

### Deux échelles de temps

- **Rapide, l'accordage.** Pour une scène donnée, répéter le cycle 6–9 (A émet, B renvoie ce qu'il reçoit, A réémet ce qui lui revient) est une itération de puissance sur T†T. Elle converge vers le canal dominant de cette scène. C'est la méthode DORT (décomposition de l'opérateur de retournement temporel) de Prada et Fink, utilisée pour détecter et séparer des cibles.
- **Lente, la langue.** La plasticité W\_A, W\_B, commune à toutes les scènes, façonne la manière dont chaque agent se couple au monde.

Le mot de la scène m à la fréquence k\_n est la paire (v^(m,n), u^(m,n)) du canal dominant de la scène non bruitée : motif d'émission côté A, motif de réception côté B.

### Où se mesure le vocabulaire

Le critère « modes quasi orthogonaux dans Ω\_C pour des scènes différentes » serait satisfait même sans apprentissage : deux formes différentes diffractent différemment, quelle que soit la plasticité. La circularité reviendrait sous une autre forme. Le vocabulaire se mesure donc dans les espaces des agents, et toujours par rapport aux témoins T0 et T1. Le critère dans Ω\_C reste calculé et rapporté, mais il n'est pas décisif.

### Deux tâches

1. **Désignation.** A connaît la scène et émet son mot v^(m) avec un bruit d'émission ; l'onde traverse la scène bruitée ; B décode la scène en comparant ce qu'il reçoit à son dictionnaire u. Sortie : matrice de confusion et cohérence de Kuramoto R\_m par scène.
2. **Perception conjointe.** Ni A ni B ne connaissent la scène. Partant d'une émission aléatoire, ils itèrent le cycle 6–9 avec bruit, puis chacun décode séparément avec son propre dictionnaire. Sortie : exactitude de A, exactitude de B, et taux d'accord entre A et B. C'est la traduction la plus directe de « ce que l'on perçoit ensemble ».

### Règle R3 contrastive (condition E4)

R2 maximise la transmission, ce qui ne garantit pas que les mots se distinguent. R3 maximise la réception du bon mot et pénalise celle des autres :

```latex
f_m = \log J_{\text{on}} - \beta \log\!\left(J_{\text{off}} + \delta\right), \quad J_{\text{on}} = \lvert \mathbf{u}_m^{\dagger}\mathbf{y} \rvert^2, \quad J_{\text{off}} = \sum_{m' \neq m} \lvert \mathbf{u}_{m'}^{\dagger}\mathbf{y} \rvert^2, \quad \mathbf{y} = \mathbf{R}_B\boldsymbol{\phi}^{\text{fwd}}
```

Le gradient s'obtient avec la même méthode adjointe, en généralisant la source de B : pour J = y†My avec M hermitienne, s\_B = R\_Bᵀ M R\_B φ^fwd, puis ∂J/∂W̄ = φ^bwd ⊙ conj(φ^fwd). Valeur de départ : β = 0,5.

### Critères (complètent la section 8)

- **Exactitude de désignation et taux d'accord** sur scènes bruitées : E4 > T0 et E4 > T1, intervalle de confiance sur les géométries.
- **Fidélité :** R\_m > 0,95 pour chaque scène.
- **Séparation :** recouvrement moyen entre mots de scènes différentes, côté A et côté B, inférieur à T0.

### Décisions de la relecture

- has\_sinai = False par défaut ; le disque ne sert plus qu'à la condition T2.
- W\_C = 0 : le milieu reste non plastique, pour isoler l'accord propre des agents.

## 12. Vérification exploratoire du 31/10 : l'effet anéchoïque

L'avantage de la règle hebbienne R1 (E1) en désignation ne vient pas d'un vocabulaire appris : un absorbeur uniforme non appris l'égale exactement.

**Montage.** Préréglage medium, géométrie 0, flux d'entraînement \[1, 0\], évaluation \[1, 1, 60\] (nombres aléatoires communs). Une seule géométrie et une seule graine : résultat exploratoire, non pré-enregistré.

| Condition | Im W moyen | Désignation (bruit relatif) | Désignation (bruit absolu) |
| --- | --- | --- | --- |
| T0 (W = 0) | 0 | 0,700 | 0,700 |
| E1 (R1) | −3,4ε (53 % des nœuds absorbent) | 0,975 | 0,950 |
| E4 (R3) | +0,75ε (88 % au plafond de gain) | 0,725 | 0,700 |
| T3 non appris | −1,7ε | 0,875 | 0,900 |
| T3 non appris | −3,4ε | 0,975 | 0,975 |
| T3 non appris | −6,9ε | 0,975 | 0,975 |

**Lecture.**

- R1 dérive vers l'absorption à cause de la projection asymétrique de la v2 ; R3 monte au plafond de gain.
- L'absorption améliore la désignation même avec un plancher de bruit absolu : elle supprime la réverbération des cavités des agents, qui brouillait la diffraction par la scène.
- R3 renforce au contraire cette réverbération, ce qui explique au plus simple la structure à 2k₀ observée pour E3 et E4 (ondes stationnaires des cavités).
- L'hypothèse d'une « résonance de l'agent avec ses propres mots » est retirée : E1 a au contraire la transmission et l'énergie stockée les plus faibles.

**Conséquence.** Les résultats antérieurs à la v2.2 mesurent surtout le niveau d'amortissement des agents. D'où les modifications 17 à 20.

**Lecture de strate 2.** L'agent perçoit mieux le monde quand il fait taire sa propre réverbération. L'amortissement devient une variable contrôlée du protocole, distincte de la plasticité.

## 13. Mouvement élémentaire : le cadre où C doit se distinguer de R (v3)

Pour une scène immobile, l'intensité suffit à reconnaître la forme, ce qui explique le résultat nul d'E4z ; pour un mouvement, le sens du déplacement est porté par le sens de rotation de la phase, qu'une intensité ne peut pas voir. La v3 fait donc du mouvement élémentaire entre T et T+Δt le cadre de démonstration de la question R contre C.

### État des résultats à l'entrée de la v3

- **Vocabulaire objet ↔ mot (R3, E4) : confirmé.** Plan 10 géométries × 3 graines, E4 − T3 = +0,105 (z = 11,1 ; 29/30 positifs), E4 − E5 = +0,113 (z = 9,4). L'avantage persiste à 200 cycles.
- **Mémoire complexe sur scènes statiques (E4z) : nul.** E4z − E4 = −0,015 (z = −0,65, 5 géométries).

### Le fondement physique : l'ambiguïté de Doppler

Un objet qui s'éloigne ou s'approche d'un petit pas δ change le trajet de l'onde diffusée de 2δ : sa contribution au signal reçu tourne d'un angle ±2kδ. Au capteur q :

```latex
y_q(t) = a_q + b_q\,e^{\mathrm{i}(\theta_0 + \omega t)}, \qquad \lvert y_q(t)\rvert^2 = A_q + B_q\cos(\omega t + \theta_0 + \chi_q), \qquad \omega = \pm 2k\delta
```

La position initiale étant inconnue à l'échelle de la longueur d'onde, θ₀ est uniforme. Or cos(ωt + φ) avec ω > 0 et cos(−ωt − φ) sont identiques : sur un seul capteur réel, approcher et s'éloigner donnent les mêmes distributions d'intensité. C'est la raison pour laquelle un radar Doppler mesure deux voies en quadrature, c'est-à-dire un signal complexe.

Avec le champ complexe, le sens se lit directement, indépendamment de θ₀ :

```latex
\Delta y_1 = y(T+\Delta t) - y(T), \quad \Delta y_2 = y(T+2\Delta t) - y(T+\Delta t), \qquad \arg\!\left(\Delta y_2\,\overline{\Delta y_1}\right) = \omega
```

Il faut **trois instants**, comme il faut trois chemins dans le test de Peres.

**Limite de principe, assumée.** Plusieurs capteurs réels à des déphasages χ\_q connus reconstituent la quadrature, comme deux antennes décalées d'un quart d'onde. R peut donc imiter C, au prix de ressources supplémentaires : c'est le théorème « R simule C en doublant la dimension ». L'hypothèse testée n'est pas « C peut et R ne peut pas », mais : **C est économe, l'avantage est maximal à ressources minimales et décroît quand les capteurs augmentent.**

### Tâche

- **Objet :** une bosse de potentiel lisse dans Ω\_C, pour que des déplacements plus petits qu'une maille restent continus.
- **Position initiale :** aléatoire sur une zone plus grande qu'une longueur d'onde, pour rendre θ₀ inconnu.
- **Mouvement :** pas δ = λ/16 par intervalle (2kδ = π/4), dans une de quatre directions : s'éloigner de A, s'approcher de A (radiales, critiques pour la phase), monter, descendre (transverses, contrôle interne).
- **Instantanés :** trois solutions stationnaires de Helmholtz à T, T+Δt, T+2Δt (approximation adiabatique : l'objet bouge lentement devant le temps de traversée de l'onde).
- **Mots :** les quatre directions de mouvement.

### Ce que l'on compare

- **Mémoire de travail de B (le lien entre les instants) :** traces d'intensité |y\_q|² (R) contre champ complexe y\_q (C).
- **Ressources :** Q ∈ {1, 2, 4, 8} capteurs, et comparaison à nombre de réels égal : R avec 2Q capteurs contre C avec Q.
- **Cohérence :** une gigue de phase σ\_α de l'émission de A entre les instants. Elle détruit la référence de phase commune aux trois instantanés.

### Vérification de principe (1er novembre, exploratoire)

Une géométrie, 1 600 échantillons, classifieur générique (gradient boosting, validation croisée à 5 plis), rideaux actifs, W = 0, bruit de réception de 2 %. Hasard : 0,25 pour les quatre directions, 0,50 pour le sens radial.

| Capteurs | 4 directions, R | 4 directions, C | Sens radial, R | Sens radial, C |
| --- | --- | --- | --- | --- |
| Q = 1 | 0,30 | 0,48 | 0,55 | 0,68 |
| Q = 2 | 0,39 | 0,63 | 0,59 | 0,84 |
| Q = 4 | 0,55 | 0,74 | 0,75 | 0,88 |
| Q = 8 | 0,67 | 0,76 | 0,81 | 0,88 |

Avec une gigue de phase de ±0,5 rad, l'avantage de C sur le sens radial à Q = 1 tombe de +0,13 à +0,07 ; avec une phase totalement aléatoire, il disparaît. (Dans ce dernier cas C passe même sous R : c'est un artefact du classifieur, qui reçoit le champ brut et n'en extrait pas l'intensité ; une mémoire complexe contient l'intensité et vaut au moins R.)

**Lecture.** Les trois prédictions tiennent sur ce premier essai : R est presque aveugle au sens avec un capteur ; l'écart se réduit quand les capteurs augmentent ; l'avantage de C exige une référence de phase commune entre les instants. Résultat d'une seule géométrie et d'un seul classifieur, à confirmer.

### Plan v3

1. **Niveau information (fait en exploratoire, à confirmer) :** reprendre la vérification de principe sur 10 géométries, avec des caractéristiques invariantes à la phase globale pour C, afin que C ne puisse jamais faire moins bien que R.
2. **Niveau agents :** B décode la direction avec un dictionnaire appris comme en v2 (mot = motif de réception de chaque direction), avec mémoire de travail R ou C. Conditions : T3m (rideaux, pas d'apprentissage), E4m (R3, W réel), E4zm (R3, W complexe à absorption moyenne fixée), E5m (étiquettes mélangées).
3. **Critères pré-enregistrés :**
   - Q = 1, sens radial : C − R > 0, intervalle de confiance apparié sur les géométries excluant 0.
   - L'écart C − R décroît avec Q.
   - L'écart disparaît quand σ\_α atteint une phase aléatoire.
   - Contrôle transverse : les deux mémoires au-dessus du hasard.
   - **Fausse si :** à Q = 1, R ≈ C sur le sens radial (la réverbération de la cavité fournirait alors la référence de phase à R, comme un hologramme).
4. **Ensuite :** E4zm contre E4m, la question de départ sur W, posée cette fois dans une tâche où la phase compte.

### Lecture de strate 2

Le sens d'un mouvement est « subtil » au sens propre : invisible dans l'intensité, lisible seulement dans la phase, et seulement si les instants partagent une référence de phase. La définition retenue, « ce que l'on perçoit ensemble », trouve ici une traduction mesurable : percevoir le subtil exige un référentiel commun, et la synchronisation (Kuramoto) est ce qui le fournit.

### Strate 3, vers H

Deux mouvements du plan ne commutent pas : tourner puis avancer ne mène pas au même endroit qu'avancer puis tourner. Des séquences de mouvements non commutatifs seraient le terrain naturel où tester, après C, l'apport de H.

## 14. Vocabulaire statique, structurel et non commutatif (v4)

La v4 distingue trois types de mots et les teste dans l'ordre : les noms (un état, lisible sur une image), les verbes et les phrases (une relation entre instants, lisible seulement sur un film), puis les mots d'ordre (une trace du chemin que la position finale ne montre pas).

### 14.1 Définitions opérationnelles

Un mot est **statique** s'il décrit un état, et **structurel** s'il décrit une relation entre états. On ne les distingue pas par leur contenu, mais par ce qui les laisse indifférents :

| Manipulation de la séquence | Mot statique (« carré ») | Mot structurel (« s'approche ») |
| --- | --- | --- |
| Mélanger l'ordre des images | inchangé | tombe au hasard |
| Passer le film à l'envers | inchangé | s'inverse (« s'éloigne ») |
| Changer d'objet | change | inchangé |
| Ne garder qu'une image | survit | tombe au hasard |
| Retirer la phase (intensité seule) | survit | s'effondre (section 13) |

Obtenir ce motif complet est une **double dissociation** : le critère classique pour affirmer que deux capacités sont réellement distinctes.

### 14.2 Étape A : noms contre verbes

**Monde.** Trois formes (carré, triangle, barre) × cinq mouvements (s'éloigner de A, s'approcher de A, monter, descendre, immobile). Séquences de cinq instantanés stationnaires, pas δ = λ/16, position de départ aléatoire sur plus d'une longueur d'onde.

**Deux mots par séquence.** B produit un mot *quoi* (la forme) et un mot *comment* (le mouvement), chacun avec son dictionnaire appris (règle R3, comme en v2) :

- *quoi* se lit sur chaque image isolée, puis par vote sur la séquence ;
- *comment* se lit sur une fenêtre glissante de trois images, à partir des variations successives du signal reçu (section 13).

**Le test décisif : des combinaisons jamais vues.** Chaque forme est entraînée sans l'un des mouvements (par exemple jamais de triangle qui s'approche). On teste ensuite ces combinaisons-là. Un verbe vraiment structurel se transfère à la forme nouvelle ; une simple mémorisation de paires échoue.

**Contrôles.** Les cinq manipulations du tableau 14.1, appliquées aux deux types de mots, à l'évaluation seulement.

**Facteur.** Mémoire de travail de B réelle (intensités) ou complexe, à Q = 1, 2 et 8 capteurs.

**Critères pré-enregistrés.**

- Combinaisons jamais vues : exactitude de *comment* au-dessus du hasard (0,20) et au plus 0,10 sous les combinaisons vues.
- Mélange de l'ordre : *quoi* inchangé (à ±0,05), *comment* au hasard.
- Film inversé : *comment* produit majoritairement le mot opposé.
- Mémoire réelle à Q = 1 : *quoi* conservé, *comment* dégradé sur les mouvements radiaux.
- **Fausse si :** *comment* échoue sur les combinaisons jamais vues alors qu'il réussit sur les combinaisons vues (le « verbe » ne serait qu'une mémorisation).

### 14.3 Étape B : des verbes aux phrases

**Mouvements composés,** sur sept instantanés, qui n'existent qu'au niveau de la séquence :

- **aller-retour :** même première et dernière image qu'un objet immobile ;
- **demi-tour :** un changement de sens au milieu ;
- **zigzag :** une alternance de sens ;
- **trajet droit :** témoin.

**Deux niveaux.** Le niveau 1 produit un verbe par fenêtre de trois images (étape A). Le niveau 2 lit la suite des verbes et produit le mot de la phrase.

**Contrôles spécifiques.**

- Un comparateur « première contre dernière image » doit échouer sur aller-retour contre immobile : il prouve que la seule différence est dans le chemin.
- Supprimer le niveau 2, en lisant le mot directement sur la phase accumulée, doit échouer au-delà de huit pas : la phase fait un tour complet tous les λ/2 de déplacement radial.

**Critère.** Exactitude du mot de phrase au-dessus du hasard (0,25), et supérieure aux deux contrôles ci-dessus.

### 14.4 Étape C : la couleur, trace de l'ordre (proposition de Bertrand)

**Principe.** L'objet porte une couleur, un état interne qui change avec ses rotations : horaire vers le bleu, antihoraire vers le rouge. Horaire puis antihoraire ramène l'objet à sa position et à son orientation de départ, comme l'ordre inverse ; seule la couleur peut garder la trace de l'ordre.

**Modèle de la couleur.** Un vecteur unitaire c sur une sphère, comme l'état de polarisation de la lumière sur la sphère de Poincaré. Chaque rotation spatiale fait tourner c d'un angle φ\_c autour d'un axe.

- **Cas abélien :** horaire et antihoraire tournent autour du même axe, dans des sens opposés (blanc sur l'équateur de cet axe). Horaire puis antihoraire = antihoraire puis horaire = blanc. La couleur ne compte que les tours nets : C suffit.
- **Cas non commutatif :** horaire tourne autour d'un axe, antihoraire autour d'un autre. Exemple avec φ\_c = 90°, blanc = pôle, axes équatoriaux à 90° : horaire seul donne bleu, antihoraire seul donne rouge, horaire puis antihoraire reste bleu, antihoraire puis horaire reste rouge. Même pose finale, couleurs différentes selon l'ordre.

**Couplage à l'onde.** Le champ porte deux composantes (a, b) en chaque point. Hors de l'objet, l'opérateur agit de la même façon sur les deux. Dans l'objet, le potentiel devient une matrice 2 × 2 hermitienne :

```latex
\mathbf{V}(\mathbf{r}) = V_0\, g(\mathbf{r})\,\bigl(\mathbf{I} + \kappa\, \mathbf{c}\cdot\boldsymbol{\sigma}\bigr), \qquad 0 < \kappa < 1
```

où σ sont les matrices de Pauli. La couleur modifie la diffusion selon la « polarisation » de l'onde. A émet une polarisation fixe ; les capteurs de B mesurent les deux composantes. Le solveur double de taille et ne couple les deux composantes qu'à l'intérieur de l'objet.

**Une subtilité qui structure l'étape.** Lire la couleur finale ne demande pas H : quatre mesures d'intensité dans des polarisations différentes (les paramètres de Stokes) suffisent à situer un état sur la sphère, comme le fait un polarimètre ordinaire. Et la non-commutativité seule ne demande pas H non plus : des matrices de rotation réelles 3 × 3 ne commutent pas. Ce que H apporte se situe ailleurs, d'où trois sous-étapes.

**C1 — Lecture de l'ordre sur l'image finale (contrôle).** B doit dire « horaire puis antihoraire » ou l'inverse, sur la seule image finale. Attendu : réussi avec une mémoire d'intensités polarimétriques. Ce sous-test vérifie que la couleur est bien transmise ; il ne teste pas H.

**C2 — Composition (le test de la grammaire des opérations).** Les agents apprennent l'effet de chaque mouvement élémentaire sur des séquences de deux, puis doivent prédire ou reconnaître la couleur finale de séquences de trois à cinq mouvements jamais vues. Chaque mot de mouvement est lié à un opérateur dans la mémoire de l'agent, et les séquences se composent par produit. Représentations comparées :

| Mémoire de l'opérateur | Paramètres libres | Cas abélien | Cas non commutatif |
| --- | --- | --- | --- |
| Phase complexe (C) | 1 | réussit | échoue (ne peut pas représenter deux axes) |
| Rotation réelle 3 × 3 | 9 | réussit | réussit |
| Matrice complexe 2 × 2 libre | 8 | réussit | réussit |
| Quaternion unitaire (H) | 4 (3 degrés de liberté) | réussit | réussit |

Prédiction : C échoue sur le cas non commutatif ; les trois autres y réussissent, et H apprend avec le moins de données. La mesure est donc une **courbe d'apprentissage** (exactitude selon le nombre de séquences d'entraînement), comparée à nombre de paramètres libres. **Fausse si** la matrice 2 × 2 libre ou la rotation réelle égalent H à toutes les tailles d'entraînement : H n'apporterait alors aucune économie ici.

**C3 — La signature propre à H : le signe des 4π.** Un quaternion unitaire qui fait faire un tour complet (2π) à la couleur ne revient pas à l'identité : il donne −1, et il faut deux tours (4π) pour revenir. Une rotation réelle revient à l'identité après un tour. Ce signe est invisible sur un objet seul et ne se voit que par interférence entre une copie qui a fait le tour et une copie qui ne l'a pas fait : c'est l'expérience des neutrons de 1975. Dans le démonstrateur, c'est un choix de modélisation du monde (spinoriel ou vectoriel). C3 vérifie seulement qu'une mémoire H peut apprendre un monde spinoriel et qu'une mémoire réelle 3 × 3 ne le peut pas. La vraie question, « la cognition montre-t-elle un signe des 4π ? », relève du protocole cognitif (strate 3).

### 14.5 Ordre de mise en œuvre

Chaque étape ne démarre que si la précédente réussit ses critères.

1. **A,** noms contre verbes : réutilise le solveur actuel.
2. **B,** phrases : même solveur, séquences plus longues.
3. **C, cas abélien, puis C1 :** nécessite le solveur à deux composantes.
4. **C2, cas non commutatif :** le test de H par l'économie d'apprentissage.
5. **C3 :** optionnel, pont vers le protocole cognitif.

### 14.6 Strates

- **Strate 1 :** tout ce qui précède, avec ses critères de réfutation.
- **Strate 2 :** la couleur est une mémoire du chemin que la position finale ne montre pas, comme une expérience qui laisse une marque sans changer la place où l'on se tient. Les effets d'ordre des questions dans les jugements humains (Wang et Busemeyer) ont exactement cette forme.
- **Strate 3 :** le signe des 4π comme signature possible d'un substrat quaternionique, à chercher dans des données cognitives.
