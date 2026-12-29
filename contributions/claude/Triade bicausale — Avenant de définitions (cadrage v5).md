# Triade bicausale — Avenant de définitions (cadrage v5)

Nov 2, 2026 · @Bertrand

## Objet et statut

Cet avenant fixe les définitions communes du démonstrateur avant toute nouvelle modification du code. Il complète la spec v4 sans la remplacer : les résultats acquis (association objet–mot, avantage de C sur le mouvement) restent valables. Il recentre le protocole sur l'intention d'origine : **l'émergence d'un langage partagé, sans étiquettes imposées de l'extérieur**.

Il s'adresse à Bertrand, à Gemini (relecture et architecture) et à l'instance de Claude qui implémente. Les écarts relevés entre le design initial (oracle 69) et la v4 sont traités ici comme des imprécisions de définition partagées, non comme des erreurs de l'un ou de l'autre.

Les décisions viennent de la discussion du 2 novembre 2026 et du dialogue de Bertrand avec Gemini (hammam, tokens, genèse de la triade). Chaque section donne la décision, puis sa traduction dans le modèle. Les points encore ouverts sont regroupés à la fin.

## 1. L'individu et la relation

**Décision : un individu est la triade entière (6 | C | 9) avec sa mémoire.** Un second interlocuteur est une copie de cette structure. La conscience au sens du projet (« ce que l'on perçoit ensemble ») se joue entre deux individus, pas à l'intérieur d'un seul.

| Pôle | Rôle | Image |
| --- | --- | --- |
| 6 | pensée active, monologue intérieur ; émet le chant | le cerveau |
| C | cavité résonnante, modèle du monde ; porte la mémoire rapide | la pièce où l'on chante |
| 9 | Garant de la Cohérence ; mémoire lente ; mesure et complète | le cœur, le phare |

- **Pas de solipsisme :** l'individu n'est pas isolé. Il est couplé au monde (les scènes) et aux autres par un milieu de parole commun.
- **Pas de forme innée :** ni le 6 ni le 9 ne portent de réponse prédéfinie.
- **Première expérience :** le 9 peut être réduit à un miroir qui joue sa mémoire lente (section 4) ; son mécanisme complet viendra ensuite.

**Traduction :** le démonstrateur actuel (A = 6, C, B = 9) devient **un** individu. On le duplique, et on relie les deux copies par un canal de parole partagé, auquel le tuteur a aussi accès. Le schéma d'ensemble suit.

&#91;embedded content: deux individus (6 | C | 9), un tuteur, un milieu de parole, un monde\]

Chaque individu perçoit le monde et parle par le même milieu ; le tuteur n'y entre que pour ancrer, de moins en moins.

## 2. Tokens, décodage, vocabulaire ouvert

**Décision : les tokens ne sont jamais définis à l'avance.** Ce qui s'apprend est la fonction de décodage des états internes en symboles, co-construits avec l'environnement et la société.

- **Premier token = un contraste.** « Je me souviens de ça » est la mémorisation d'un contraste entre deux situations, sans sens précis. Le sens vient ensuite par les régimes de résonance.
- **Le décodeur n'est pas une mémoire à part.** Décoder, c'est laisser résonner et lire le régime obtenu. Le lien son–scène est un sillon de plus dans la cavité, tracé quand les deux arrivent ensemble.
- **Le vocabulaire est ouvert.** Chaque surprise creuse un nouveau bassin. Le nombre de symboles est le nombre de bassins que la cavité sait distinguer : on ne le fixe pas, on le mesure.
- **La composition structure.** Racines, puis compositions (section 3, paliers).
- **Éviter la solution triviale** (toujours le même symbole) : c'est un critère d'échec explicite des tests.

| Ce que dit l'individu | Lecture dans le champ |
| --- | --- |
| « Je me souviens de ça » | contraste inscrit (token brut) |
| « Ça n'est pas ça » | interférence destructive |
| « Ça ressemble à ça » | recouvrement partiel, battement lent |
| « Ça me fait penser à ça » | superposition de modes d'un même bassin |
| « Ça me surprend » | écart prévu/observé : inscription dans la mémoire |

## 3. Communication, tuteur, paliers

**Décision : une vraie communication par un milieu de parole commun, ancrée par un tuteur qui s'efface.** Plus de dictionnaire d'étiquettes fourni de l'extérieur.

### Le tuteur

Un troisième individu nomme dans une langue de référence : il émet un phonème de référence que les deux apprenants apprennent.

- **Son cadre décroît avec le temps**, et il intervient quand une langue privée (cryptophasie) se forme.
- **Il ne recadre que les dérives** et laisse vivre les mots féconds. Les apprenants peuvent être plus sensibles aux nuances que lui.
- **Plus tard, il pourra adopter** les mots féconds : la langue de référence s'enrichit de ce que les apprenants découvrent.

| Un mot privé est… | s'il est… | Le tuteur… |
| --- | --- | --- |
| fécond | partagé par les deux apprenants, stable, et distingue ce que la langue du tuteur confond | le laisse vivre |
| une dérive | un synonyme qui remplace un mot du tuteur sans rien distinguer de plus | le recadre |

### Les paliers

On passe au palier suivant sur un niveau d'accord atteint, non à date fixe.

1. **Noms :** « étoile » quand l'étoile apparaît (sujets statiques, déjà maîtrisés).
2. **Verbes :** « s'élève » quand elle monte (mouvement, la phase devient nécessaire).
3. **Phrases :** « l'étoile s'élève dans le ciel » (racines et composition). Le tuteur émet un flux continu ; les apprenants doivent y découper les mots seuls, comme le nourrisson ([Saffran et coll., 1996](https://doi.org/10.1126/science.274.5294.1926)).

## 4. Mémoire

**Décision : la géométrie du milieu est la mémoire.** Ce n'est pas un tiroir d'archives : c'est la capacité de la cavité à se ré-accorder sur un mode. Le rappel est partiel : un sous-ensemble suffisant qui vibre fait revenir toute la forme (seuil de percolation).

| Mémoire | Où | Quand elle change | Rôle |
| --- | --- | --- | --- |
| rapide | la cavité C (matrice W) | sur surprise seulement | apprendre la forme du monde et les liens son–scène |
| lente | le 9 | consolidation sur de nombreux épisodes (« Lion ») | retenir ce qui a tenu ; stabiliser ; rappeler la dimension absente |

### W est une matrice de couplages, hermitienne

Dans le dialogue avec Gemini, la mémoire est **W ∝ ξΩ†** : un produit externe, holographique (« chaque particule se souvient de la forme complète »). Le W actuel du démonstrateur (une valeur par point) en est une réduction diagonale. Il devient une matrice de couplages entre des points échantillonnés du volume de C, construite comme une somme de motifs mémorisés (ξₖΩₖ†), diagonale nulle sur ces points. Comme dans les réseaux de Hopfield modernes (Ramsauer et coll., 2020), les motifs sont pondérés par un softmax de leur recouvrement avec le champ courant : la capacité n'est plus limitée à 0,14 motif par nœud, et la fuite d'un motif sur les autres dimensions est réduite. Ce softmax est une mesure : il rejoint la décision β et K\_ana.

La mémoire suit la forme du manuscrit, **M = R + iI** : des faits réels sur lesquels s'ajoute une interprétation. M est **hermitienne**.

| Cadre | Écriture | Les faits R | L'interprétation I |
| --- | --- | --- | --- |
| C (démonstrateur actuel) | R et I = parties réelle et imaginaire d'un poids complexe | réels, symétriques | réelle, antisymétrique |
| H (étape suivante) | M = R + I·j, avec R et I complexes | complexes, hermitiens | complexe, **antisymétrique** (Iᵀ = −I) |

Le manuscrit sera corrigé : la condition sur I est l'antisymétrie (pour une matrice réelle, elle coïncide avec l'anti-hermiticité).

**Conséquences :**

- **Pas de précession sur soi-même.** Une matrice antisymétrique a une diagonale nulle : diag(Im W) = 0 découle de la structure, comme l'absence d'auto-couplage dans un réseau de Hebb. Seuls les autres éléments agissent sur un nœud. La diagonale de R est nulle elle aussi, par construction, comme dans toute mémoire de Hebb.
- **Faits symétriques, interprétation orientée.** « L'étoile et le ciel » se lit dans les deux sens ; « l'étoile s'élève dans le ciel » a un avant et un après.
- **Apprentissage :** le sillon de deux ondes en phase s'inscrit dans R ; celui d'une onde en avance d'un quart de tour sur l'autre s'inscrit dans I (forme proche de la STDP, règle de Hebb antisymétrique). La mise à jour est rendue hermitienne : ½ (G + G†).
- **Pourquoi C est nécessaire :** un système réel ne représente pas un décalage de phase. Il retient des faits, pas d'interprétation orientée.
- **Ce que H ajoute :** une mémoire hermitienne quaternionique double chaque mode (paires de Kramers, structure Hⁿ ≅ C²ⁿ avec J antilinéaire). C'est là que le test de Peres aura quelque chose à mesurer.

**Hors première expérience :** la douleur. Dans le tableau du dialogue, elle ne grave pas : elle pousse à agir sur le monde. Elle viendra quand les individus pourront agir.

## 5. Le 9, le phare

**Décision : le 9 stabilise en jouant ce qu'il a retenu, mais seulement sur les dimensions absentes du signal du 6.** Il indique un cap sans tenir la barre, et rappelle qu'un problème qui paraît à une ou deux dimensions en cache souvent une troisième, sous-représentée dans l'instant.

**Ce qu'il joue.** À chaque cycle :

1. on repère les directions (modes de la cavité) que le chant du 6 excite ;
2. le 9 rappelle sa mémoire lente ;
3. il retire de ce rappel ce qui recouvre déjà le 6, de façon progressive (une direction à moitié portée par le 6 n'est jouée qu'à moitié) ;
4. il ne joue que le reste.

**Combien il joue.** Le 9 mesure l'état de la cavité (carte de cohérence, section 7) : fort quand le 6 est perdu, discret quand il est accordé. La forme de réponse est la sigmoïde E\_K(λ) du manuscrit. K\_ana apparaît comme un effet secondaire de cette mesure.

**Ce que cela apporte :**

- **Pas de chambre d'écho :** le 9 ne peut pas renforcer en boucle ce que le 6 pense déjà.
- **Le présent garde la main** sur ce que le 6 perçoit réellement.
- **La dimension cachée entre dans la mémoire rapide :** le sillon relie ce que le 6 voit et ce que le 9 rappelle. Après quelques cycles, l'instant seul suffit à rappeler la dimension cachée.

**Garde-fou :** le chant du 9 ne doit pas empêcher l'inscription d'une vraie surprise. Dans le langage de A\* (section 7), son heuristique doit rester admissible : elle peut orienter, jamais fermer une voie que le 6 aurait pu explorer.

## 6. Énergie

**Décision : la mémoire est conservative ; la dissipation vient de la mesure et reste du même ordre que K\_ana.** C'est la structure de Lindblad de l'annexe B.6 du manuscrit : un hamiltonien hermitien, et une partie non hermitienne née de la seule mesure.

```latex
H_{\mathrm{eff}} = H_0 + W \;-\; i\,\lambda K_{\mathrm{ana}} \;-\; i\,\gamma_d, \qquad \gamma_d = \kappa\,\lambda\,\lVert K_{\mathrm{ana}}\rVert, \quad \kappa \approx 1
```

- **W (mémoire, hermitienne) redistribue l'énergie** entre les modes sans en créer ni en détruire.
- **La mesure sélectionne et dissipe** : toute mesure prend de l'énergie en prenant de l'information, d'où le même ordre de grandeur.
- **Bilan :** sources = le 6 et le 9 ; pertes = la dissipation de mesure et ce qui part vers l'autre individu par le milieu de parole.
- **La dissipation est fixée par la mesure, jamais apprise.** C'est la leçon de l'effet anéchoïque : W avait appris à absorber partout, ce qui passait pour reconnaître.

| κ | Ce qui se passe |
| --- | --- |
| bien au-dessus de 1 | tout s'éteint avant de prendre forme (régime anéchoïque) |
| autour de 1 | une forme cristallise, puis peut se dissoudre pour laisser place à une autre |
| bien en dessous de 1 | rien ne se défait ; avec le 9 comme seconde source, risque d'emballement |

### Éteindre sans absorber : l'illusion

« Ça ressemble, mais ce n'est pas ça » : les détails doivent pouvoir annuler la ressemblance globale. Avec une mémoire hermitienne, l'extinction se fait **par interférence** : les couplages entre éléments, avec leurs phases, détournent l'énergie du mode trompeur vers d'autres modes. Les détails ne l'effacent pas, ils le désaccordent. Comme un nœud ne précesse pas sur lui-même, il ne peut être éteint que par les autres.

### Réciprocité : le milieu conjugué

Une matrice à la fois hermitienne et symétrique est réelle. On choisit donc W complexe hermitien, et on renonce à la réciprocité Hᵀ = H.

- **Le milieu distingue les sens de parcours**, comme un champ magnétique : utile pour horaire/antihoraire (test de couleur) et pour un aller 6→9 différent du retour.
- **Le cycle 69 se relit avec la réciprocité d'Onsager :** l'onde du 9 est le chant du 6 renversé dans un milieu dont la mémoire est conjuguée. Conjuguer M = R + iI donne R − iI : **les faits restent, l'interprétation s'inverse.**
- **Le gradient adjoint reste valable** sans réciprocité ; seule la mise à jour est rendue hermitienne.

## 7. Carte de cohérence et A\*

**Décision : la carte de cohérence R(r) est à la fois un instrument et ce que le 9 lit.** Elle montre où le 6 et le 9 s'accordent, c'est-à-dire la ligne de crête où la forme se dépose. Là où R ≈ 1, la forme est tenue ; là où R → 0, c'est la plaine de superposition.

- **Instrument :** voir la pensée se former, au lieu de ne mesurer que des scores de désignation.
- **Lecture du 9 :** savoir si le 6 est sur le bon chemin, donc combien jouer (section 5).

### Parenté avec A\*

A\* trouve un chemin en minimisant f = g + h. Le cycle 69 en est la version ondulatoire ; A\* en est l'ombre classique, où tout est déjà tranché.

| A\* | Cycle 69 |
| --- | --- |
| g : coût déjà parcouru depuis le départ | l'onde du 6, venue de la source |
| h : estimation du coût restant jusqu'au but | l'onde du 9, venue du but ; sa mémoire lente est l'heuristique apprise |
| f = g + h, minimal sur le chemin | Φ₆₉ = onde aller × conjugué de l'onde retour : les phases s'additionnent, le produit est fort sur le chemin |
| h calculé sur le graphe renversé (graphe orienté) | onde retour dans le milieu à mémoire conjuguée (W non réciproque) |
| heuristique admissible : ne jamais surestimer | le 9 oriente sans fermer de voie |
| un seul chemin à la fois | tous les chemins en superposition jusqu'à la mesure (K\_ana, puis décision) |

La carte de f dans A\* et la carte R(r) jouent le même rôle : montrer où passe le chemin.

## 8. Ce qui change par rapport à la spec v4

Sept points de la v4 sont remplacés ; les résultats déjà obtenus restent des références.

| Point | Spec v4 | Avenant v5 |
| --- | --- | --- |
| Apprentissage | association supervisée par étiquettes (R3) | émergence par co-présence, tuteur qui s'efface |
| Individu | A, C, B = un émetteur, un milieu, un récepteur | (6 \| C \| 9) = un individu ; deux individus + un tuteur |
| Vocabulaire | codebook à taille fixe | ouvert, compté en bassins distinguables |
| Le 9 | miroir réactif | joue sa mémoire lente sur les dimensions absentes du 6 |
| W | local (une valeur par point) ; réel (v2.2) ou Im W de moyenne nulle (v2.3) | matrice de couplages hermitienne M = R + iI, diagonale de I nulle |
| Énergie | absorption apprise possible (anéchoïque) | mémoire conservative ; dissipation fixée par la mesure, κ·λ·‖K\_ana‖ |
| Observables | scores de désignation | + carte de cohérence R(r), nombre de bassins, mots féconds |

**Résultats acquis, conservés comme références :**

- association objet–mot apprise (E4/R3 contre T3 : +0,105, 29/30 ; contre E5 à étiquettes mélangées : +0,113) ;
- avantage d'information de C sur le sens du mouvement à un capteur (10/10 géométries), avec les réserves déjà notées (contrôle « R + bruit » et réplication sur les graines 10–19 en cours) ;
- méthode : nombres aléatoires communs, référence de bruit gelée, calibrage de T3.

## 9. Tests proposés

Quatre tests découlent des décisions ; chacun compare des variantes sous les mêmes nombres aléatoires (CRN).

| Test | Ce qu'on présente | Variantes comparées | Prédiction |
| --- | --- | --- | --- |
| Mot fécond | deux sortes d'étoiles que le tuteur appelle toutes deux « étoile » | tuteur qui recadre tout / tuteur qui préserve les mots féconds | les apprenants inventent un mot qui les sépare, et il survit au second tuteur |
| Dimension cachée | deux situations identiques pour le 6 à l'instant, différentes par ce qui les a précédées | 9 qui joue sa mémoire / 9 simple miroir | seul le 9 qui joue permet de les nommer différemment |
| Illusion | paires de même forme globale, différentes par un détail ; le tuteur n'en nomme qu'une | W réel / W hermitien complexe / W à absorption libre (témoin du raccourci) | le W hermitien complexe gagne sur les paires illusion, peu sur les paires faciles ; la carte R(r) montre le désaccord logé au détail |
| Bord de l'apprentissage | une tâche fixe | balayage de κ de 0,3 à 3 | meilleur apprentissage vers κ ≈ 1 |

**Capacité et échantillonnage :** faire varier le nombre de points échantillonnés (par exemple 0,5, 1, 2 et 4 points par longueur d'onde), avec une mémoire classique (somme linéaire) et une mémoire moderne (softmax). Mesurer le nombre de bassins distinguables (taille du vocabulaire) et la justesse de désignation. Prédiction : la mémoire classique sature tôt ; la mémoire moderne croît bien au-delà ; toutes deux sont bornées par la résolution, et sous 2 points par longueur d'onde les détails (paires illusion) se perdent.

**Critères d'échec communs :** solution triviale (un seul symbole pour tout), dérive totale sans ancrage (langue privée sans lien au tuteur), ou gain expliqué par l'énergie perdue plutôt que par la forme apprise.

## 10. Figures de Chladni : des tests d'août à la triade

**Les deux tests Chladni–Hopfield d'août 2026 testent chacun une moitié de H\_eff.** La mémoire hermitienne seule déforme les figures sans saut ; les sauts topologiques n'apparaissent qu'avec la partie non hermitienne, donc avec la mesure.

|  | Test v3 (`chladni_hopfield_test.py`) | Test animé (`chladni_hopfield_anim.py`) |
| --- | --- | --- |
| Matrice | M = R + i(1+λ)I, I antisymétrique | M(λ) = R + λC + iλD, C et D symétriques |
| Nature | hermitienne (non réciproque) | symétrique complexe, non hermitienne (réciproque, avec perte ou gain) |
| Dans l'avenant | la mémoire W = R + iI | la partie de mesure −iλK\_ana |
| Résultat | b₀ = 1, b₁ = 0 pour tout λ ∈ \[0, 1\] : aucun saut | le discriminant de tangence change de signe vers λ ≈ 0,49 et λ ≈ 0,734 : deux sauts |

On retrouve le paradoxe du dialogue avec Gemini du 6 août : « la nature ne fait pas de sauts » (Leibniz) et la forme qui surgit par métamorphoses soudaines (Zhuangzi). L'énergie entre continûment ; la mémoire déforme, la mesure fait sauter.

**Réserves :**

- **Test v3 :** les λ\_c « prédits » par le spectre de M² (cadres rouges) ne correspondent à aucun saut observé. La règle de prédiction est abandonnée ; le résultat est négatif, et attendu pour une matrice hermitienne.
- **Test animé :** un seul tirage de C et D (graine 13) ; seuls 3 des 8 motifs sont distincts. À refaire sur plusieurs graines, avec pour D un véritable opérateur de mesure, en vérifiant si les λ\_c coïncident avec un croisement des parties réelles de deux valeurs propres.
- **Limite commune :** sur une coupe plane d'une énergie quadratique, les lignes nodales sont toujours des droites par l'origine. Pas de boucle fermée, pas de reconnexion : c'est un Chladni très pauvre.

### Le test dans la triade

La cavité offre un vrai champ dans l'espace : sa carte de cohérence R(r) est littéralement une figure de Chladni, où des courbes fermées peuvent naître, se toucher et se reconnecter.

1. Fixer une mémoire hermitienne W apprise.
2. Faire varier λ (K\_ana), la dissipation suivant à κ ≈ 1.
3. Suivre la topologie des lignes nodales de la cavité : nombre de régions, de boucles fermées, de reconnexions.

**Prédiction :** pas de saut tant que la partie de mesure est nulle ; des sauts quand elle croît, localisés près des croisements de valeurs propres. Le « bord » de l'apprentissage (section 9) serait la zone où la forme peut encore sauter.

**Raccord avec le protocole émotions (dialogue Gemini du 7 août) :** l'option 1 (R contre R + iI) est le test de l'illusion ; l'option 3 (point d'inflexion de K\_ana) est le balayage de κ ; l'option 2 (phase de Berry) trouve un appui, car seule la partie antisymétrique I porte un sens de parcours : une boucle de stimuli ne laisse de trace orientée que si I ≠ 0.

## 11. Résultat : la diagonale, mémoire et tempérament

**Décision (4–7 novembre, strate 1, simulation) : la mémoire de Hebb garde une diagonale nulle ; une rotation sur soi, donnée d'emblée, est un tempérament à part, H = Ω + W.** La règle « pas de précession sur soi » vaut pour la mémoire, pas pour chaque nœud.

| Question | Résultat | Statut |
| --- | --- | --- |
| Diagonale nulle par structure (I antisymétrique réelle) contre masque | identiques graine par graine à r = 1 et r = 2 | établi |
| Diagonale libre | dérive sur certaines graines ; ne trouve pas d'elle-même les fréquences utiles | établi |
| Tempérament par motif (Ω) contre mémoire seule à la même échelle de départ | apprend plus vite un rythme : 27/30 puis 21/30 sur graines nouvelles, taux de victoire estimé ≈ 0,81 | établi à r = 2, ×1 |
| Alignement avec la lecture | n'explique pas le gain (23/30) | établi |
| Nombre de fréquences | n'explique pas le gain (15/15 : deux groupes suffisent pour 4 vitesses) | établi |
| Rotation sur soi contre échange entre deux motifs, fréquences et placement égaux | la rotation sur soi gagne (23/30, p ≈ 0,001) ; à r = 1, même sens mais plus faible (19/30, sous le seuil) | établi à r = 2, ×1 |
| Dispersion des tempéraments | non tranchée (contrôle approché) | ouvert |

**Lecture :** à fréquences égales, un élément qui précesse sur lui-même résonne mieux avec un rythme qu'un échange d'énergie entre deux éléments. La mémoire relie, le tempérament bat la mesure. Le tempérament ne s'apprend pas dans une seule tâche : il pourrait relever de la mémoire lente du 9 (consolidation « Lion »), à tester.

**Limites :** une seule condition pour les contrôles ; une tâche à 4 motifs ; contrôles approchés à cause du recouvrement des motifs ; dans la triade, Ω deviendra un champ de fréquences propres de la cavité, encore non testé.

## 12. Questions ouvertes et vérifications en cours

- [ ] **Masque diag(Im W) = 0 :** premier résultat le 3 novembre (formes disjointes, 3 graines) : avec masque 3/3 à 1,00 ; sans masque 2/3, une graine dérive (diagonale jusqu'à 0,93, taux 0,70) sans que la perte d'entraînement le voie. Masque utile pour la robustesse sur formes disjointes. Le 4 novembre, à r = 0 : toutes les variantes à 0 (effet plancher, conforme au protocole archivé du 14 octobre) ; la perte de flux n'est pas robuste au recouvrement (0,00 à r = 0 ; 0,65 à r = 1 ; 0,95 à r = 2). Prochains tests à r = 2 puis r = 1. À croiser avec la convention de l'équation : dans la forme ψ' = Wψ, la diagonale imaginaire fait tourner le nœud ; dans la triade (forme iψ' = Hψ), c'est la diagonale **réelle** qui fait tourner la phase.
- [ ] **Diagonale de R :** tranché le 3 novembre : nulle, par construction (mémoire de type Hebb). Reste à fixer dans quelle base (voir « Base de W »).
- [ ] **Base de W :** tranché le 3 novembre : points échantillonnés du volume de C, somme de motifs pondérée par softmax (Hopfield moderne). Reste à fixer la règle d'échantillonnage (régulière, aléatoire, ou plus dense près des ports) et la température β.
- [ ] **Directions du 6 :** définition exacte du recouvrement utilisé pour que le 9 ne joue que le reste (modes propres, presque indépendants si la dissipation est faible).
- [ ] **Mécanisme complet du 9 :** consolidation « Lion », ce qu'il mesure exactement, et K\_ana comme effet de cette mesure.
- [ ] **Milieu de parole :** forme du canal partagé entre les deux individus et le tuteur (bande de fréquences, port d'oreille et de voix).
- [ ] **Compléments en cours sur le mouvement :** réplication sur les graines 10–19 et contrôle « R + bruit ».
- [ ] **Manuscrit :** remplacer « I anti-hermitienne » par « I antisymétrique » (Bertrand).
