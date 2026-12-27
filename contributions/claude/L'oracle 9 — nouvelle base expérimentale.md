# L'oracle 9 — nouvelle base expérimentale

Nov 10, 2026 · @Bertrand

## Objet et statut

**L'expérience étudie comment un esprit se libère d'une illusion.** Un premier système, le 6, mémorise des formes et reconnaît ce qu'on lui présente. Comme nous, il lui arrive de prendre une chose pour une autre qui lui ressemble : « ça ressemble, donc c'est ça ». Un second système, le 9, est branché sur lui. Il ne voit pas la bonne réponse et ne peut pas modifier la mémoire du 6 : il peut seulement l'écouter et lui proposer une perspective, selon une règle de tirage fixée d'avance. La question est simple : un 9 qui propose ainsi « sans savoir » libère-t-il le 6 de ses illusions mieux qu'un 9 qui choisit ce qu'il croit le meilleur ?

L'image physique : la mémoire du 6 est une plaque vibrante. Ses souvenirs sont des figures de vibration, comme les figures de Chladni que dessine le sable sur une plaque frottée par un archet. Reconnaître une forme, c'est retomber au fond d'une vallée d'énergie de cette plaque. Le 9 entend comment elle vibre.

Les noms 6 et 9 viennent de la triade (6 | C | 9) du manuscrit RadioHumaine : deux pôles qui se répondent, couplés par une cavité C. La section Genèse retrace le chemin de cette triade jusqu'à l'oracle.

**Pour qui a suivi les travaux précédents :** ce document remplace deux lignées de tests. La lignée B4 portait sur le tempérament et la diagonale de la mémoire. Dans la boucle lente, le 9 réglait le tempérament du 6 selon un critère d'harmonie. Le document part de l'échange entre Bertrand et Gemini du 10 novembre 2026, et de ce que ces tests ont établi.

Pourquoi repartir : la lignée précédente a accumulé 31 avenants. Depuis l'échec de la boucle lente, chaque révision ajoutait un critère sans prédiction vraiment nouvelle, ce que Lakatos appelle un programme qui dégénère. Le banc à 4 motifs était aussi trop petit pour porter des figures de Chladni. Enfin, les tests faisaient modifier par le 9 le milieu même du 6, ce que l'architecture ci-dessous exclut.

Destinataires : Bertrand, l'instance de Claude qui implémente (CLI), et Gemini en relecture.

**Strates** (convention du manuscrit RadioHumaine) :

- **Strate 1 :** fait établi ou résultat de simulation, avec son protocole ;
- **Strate 2 :** analogie structurelle ;
- **Strate 3 :** lecture spéculative ou philosophique.

## Genèse

L'expérience naît d'un déplacement progressif : on est parti d'un émetteur et d'un récepteur couplés par une cavité, pour arriver à une mémoire qui vit seule et à un oracle qui la regarde.

| Période | Étape | Ce qu'elle a apporté |
| --- | --- | --- |
| août 2026 | Tests Chladni–Hopfield (Bertrand, Claude, Gemini) | une mémoire hermitienne M = R + iI déforme ses figures sans saut ; les sauts topologiques n'apparaissent qu'avec une partie non hermitienne (la mesure) |
| octobre 2026 | Triade bicausale A–C–B (6 \| C \| 9), test de Peres | cycle 69 : onde aller du 6, onde retour du 9, l'apprentissage par leur produit |
| fin octobre | Démonstrateur v2.x | association objet–mot apprise ; avantage d'information de C sur le sens du mouvement |
| 2 nov. | Avenant de définitions | la mémoire est la géométrie de la cavité ; le 9 comme phare qui joue ce qui manque au 6 ; parenté avec A\* |
| 3 nov. | Superposition de trois concepts (acoustique, mémoire, éclair) | trois couches séparées : substrat, recherche, apprentissage ; « sillon » remplace « cicatrice » |
| 4–7 nov. | Tests sur la diagonale de la mémoire (lignée B4) | la mémoire garde une diagonale nulle ; un tempérament Ω donné d'emblée accélère l'apprentissage d'un rythme ; la rotation sur soi résonne mieux que l'échange, à fréquence égale |
| 7 nov. | Boucle lente du 9 (le 9 règle Ω par un critère d'harmonie) | aucun gain mesurable ; Bertrand se dit « hors sol » |
| 8 nov. | 3-SAT, topos, sagesse, critique de Gemini | harmonie = restauration ; maturation par conflits corrigés ; sagesse incarnée ; critère de Lakatos |
| 9–10 nov. | Porteuse dans le bruit (« sentir avant de voir ») | un biais du stimulus en faveur de l'échange, corrigé ; l'échange convient aux ondes qui voyagent, la rotation sur soi aux rythmes portés par chaque élément |
| 10 nov. | Échange Bertrand–Gemini sur l'oracle | le 9 n'est pas un calculateur mais un passeur d'archétypes ; il tire sans savoir ; la cavité est la mémoire du 6 ; les tokens sont des figures de Chladni |

**Acquis conservés (strate 1, simulation) :**

- une mémoire de Hebb sans auto-entretien (diagonale nulle par structure, I antisymétrique réelle) ;
- un tempérament donné d'emblée, qui ne s'apprend pas dans une seule tâche ; la rotation sur soi bat l'échange à r = 2 (23/30), mais n'est pas répliquée à r = 1 (19/30) ;
- un 9 qui retouche ce tempérament n'a rien apporté de mesurable dans un seul montage (r = 2) ; c'est un résultat nul, et un effet plancher n'y est pas exclu.

Ce dernier point a motivé le changement d'architecture.

## Éléments constitutifs

**Il y a deux systèmes, et non plus trois :** le 6, dont la cavité est la mémoire et qui seul apprend dans ce milieu ; et le 9, branché sur lui, qui lit et injecte sans toucher à sa plasticité. L'image (6 | C | 9) reste utile pour la résonance bicausale et la recherche de moindre résistance (l'éclair). Elle ne décrit plus où vit la mémoire.

&#91;embedded content: architecture de l'oracle 9 · deux systèmes et le monde\]

Le 9 lit l'état du 6 et lui injecte une carte ; seul le retour du monde lui dit si la carte a aidé.

| Élément | Ce que c'est | Mise en œuvre |
| --- | --- | --- |
| La cavité du 6 | un champ complexe ψ sur une grille carrée (32 × 32 points), c'est-à-dire une plaque | vecteur ψ de dimension N = 1024 |
| La mémoire du 6 | une mémoire de Hopfield moderne, hermitienne, sans auto-entretien | motifs ξ\_p mémorisés, rappel par softmax de leurs recouvrements |
| Le tempérament Ω | un champ lisse de fréquences propres, une par point, donné d'emblée et fixe | phase locale qui tourne : ψ ← e^{iΩ dt} ⊙ ψ |
| Les tokens | les figures de Chladni de la plaque : chaque motif mémorisé est une combinaison de quelques modes propres de plaque | u\_mn(x, y) = sin(mπx/L) · sin(nπy/L), avec des phases propres |
| L'illusion | deux motifs de même allure, différents par un détail | ξ\_A' = ξ\_A + δ · (un mode de plaque d'ordre élevé), renormalisé |
| Le jeu de cartes du 9 | les figures propres de la mémoire du 6 (W seule, sans Ω), au-dessus du plancher de la correction diagonale, recalculées quand elle change | vecteurs propres v\_k de H\_mém |
| La lecture du 9 | une mesure : combien chaque carte est présente dans l'état du 6 | o\_k = \|⟨v\_k\|ψ⟩\|², normalisés pour sommer à 1 |
| L'injection du 9 | un forçage bref de la cavité par la carte tirée, avec une phase tirée au hasard | terme −2ε·Re⟨e^(iφ)·v\_k\|ψ⟩ ajouté à E pendant T\_inj pas (même forme que le stress) |
| La croyance du 9 | pour chaque carte, une loi Beta de sa probabilité d'aider | mise à jour par le retour du monde (réussite ou échec du 6) |

**Dynamique du 6** (à chaque pas, avant et après l'injection) :

```latex
\psi \leftarrow e^{i\Omega\,dt}\odot \mathcal{N}\!\Big[\psi - \eta\,\Big(\frac{\partial E}{\partial \psi^*} - \mu\,\psi\Big)\Big] + \text{bruit},\qquad \mu = \mathrm{Re}\,\Big\langle \psi \Big| \frac{\partial E}{\partial \psi^*}\Big\rangle
```

**Une seule équation pour toutes les phases** (adoptée le 11 novembre). 𝒩 normalise l'état. La rotation par Ω est la part conservative, la descente le long de ∂E/∂ψ\* la part dissipative. E est l'énergie de la section « Le paysage de la plaque-mémoire ». Tous les forçages y sont des termes −2a·Re⟨f|ψ⟩ : l'injection d'une carte par le 9 (f = e^(iφ)·v\_k, a = ε, pendant T\_inj pas) comme le stress de l'environnement. Le bruit de rappel permanent du 9 (phase 3) s'ajoute au bruit. Conséquence : β et ε sont recalibrés avec cette équation par les garde-fous de la phase 1.

**Figures propres de la mémoire** (le jeu de cartes) : les vecteurs propres de l'opérateur hermitien

```latex
W = \sum_p w_p\,\xi_p\,\xi_p^{\dagger} \;-\; \operatorname{diag}\Big(\sum_p w_p\,|\xi_p|^2\Big)
```

Le terme soustrait retire l'auto-couplage de chaque point (la règle de Hebb). Les cartes sont les vecteurs propres de W seule, de valeur propre supérieure à 10 fois la correction diagonale maximale (max\_i Σ\_p w\_p·|ξ\_p(i)|², environ 0,01 avec les figures v2), soit K = 8 en pratique. Ω reste dans la dynamique, mais n'entre pas dans le jeu : c'est le tempérament, une rotation, pas le contenu de la mémoire. L'inclure créait un plafond qui excluait justement la carte porteuse du détail (valeur propre ≈ 0,12 < max|Ω| = 0,2).

**Ce que le 9 ne fait jamais :** modifier les ξ\_p, Ω ou β. Il ne choisit pas non plus la réponse du 6. Il lit, il tire, il injecte, puis il observe le résultat.

## Dynamiques attendues

Ce sont des suppositions, à vérifier. Chacune porte sa strate, et la plupart donnent lieu à une mesure du protocole.

**D1 — L'attracteur parasite (strate 1, à calibrer).** Les deux motifs de l'illusion, A et A', ont la même allure. On donne au motif A un bassin plus large : il est mémorisé avec un poids plus fort, comme une habitude. Une sonde bruitée de A' tombe alors souvent dans A : « ça ressemble, donc c'est ça ». La profondeur des bassins est réglée par β, la température du softmax. Dans le langage du manuscrit, c'est l'intensité de la mesure, K\_ana face à S\_eff.

**D2 — Ce que fait une injection (strate 1).** Un forçage bref déplace l'état du 6 dans son paysage. Si la carte porte une composante le long du détail qui distingue A' de A, elle peut faire franchir la barrière. Sinon, elle peut aussi bien renforcer l'erreur. L'amplitude ε doit être du même ordre que la barrière : trop faible, elle ne change rien ; trop forte, elle impose la réponse à la place du 6.

**D3 — Le tirage sous contrat, version résonance (Born).** La probabilité de tirer la carte k vaut o\_k, sa présence dans l'état du 6. Le 6 détermine donc les chances, sans connaître le résultat. Supposition : ce tirage favorise les figures déjà présentes, donc le bassin où le 6 est déjà tombé. Il confirme le biais et libère peu.

**D4 — Le tirage sous contrat, version complément (le phare).** La probabilité vaut (1 − o\_k), normalisée : les figures absentes de l'état du 6 sont favorisées. Supposition : ce sont elles qui portent le détail négligé, la dimension absente. Ce tirage libère plus souvent.

**D5 — Le 9 contrôleur (« qui sait »).** Il joue toujours la carte qu'il croit la meilleure. Supposition : il s'enferme dans ses premières réussites et cesse d'explorer. C'est le biais intrinsèque que le tirage sans savoir doit éviter.

**D6 — Le 9 chercheur de sens (échantillonnage de Thompson).** Il tire selon sa croyance sur l'utilité de chaque carte, puis la met à jour selon le retour du monde. Combiné au tirage complémentaire, il apprend quelles figures sont fécondes sans jamais devenir déterministe. Supposition : c'est la meilleure stratégie à long terme. **Réserve d'honnêteté :** en apprentissage par renforcement, on sait déjà qu'un tirage exploratoire bat un choix glouton. La nouveauté serait que le complément appliqué à des modes physiques de la mémoire fasse mieux que la résonance.

**D7 — Ne pas déstabiliser le juste (strate 1, garde-fou).** Sur une sonde que le 6 reconnaît déjà correctement, une injection peut le faire basculer à tort. Le tirage complémentaire risque plus que les autres : c'est le prix du « taon ». On mesure ce coût, qui doit rester faible.

**D8 — La montée en fréquence (strate 1 → 2, phase 2).** À mesure que le 6 mémorise plus de motifs et de détails, de nouvelles figures propres se séparent du bruit. Le jeu de cartes s'enrichit de figures d'ordre plus élevé, plus fines. Supposition : les illusions à détail fin ne deviennent résolubles qu'après cette montée.

**D9 — L'accroche et la percolation (strate 2, réservée).** Injecter non pas une figure tirée, mais l'état visé (le futur attendu), comme une condition aux limites douce. La décision « percole » quand la phase du présent s'aligne sur celle du futur. C'est le cycle 69 et l'éclair bicausal, mis de côté pour une phase ultérieure.

**D10 — Le timbre des vallées (strate 1 sur une graine).** Chaque vallée a ses fréquences de petite oscillation, qui dépendent de sa courbure. Une illusion possède une note grave isolée, qui a la forme du détail : c'est la paroi molle par où elle peut céder. Le 9 peut donc reconnaître une illusion à l'oreille, sans en voir la forme : c'est le « sentir avant de voir ». Cette écoute respecte la limite temps-fréquence mesurée dans l'arc B4 : distinguer deux notes d'écart Δf demande une écoute d'au moins 1/Δf à 2/Δf.

**D11 — La bascule sous stress (strate 1 ; correspondance : changer intérieurement de point de vue pour « survivre »).** Une excitation forte de l'environnement incline le paysage. À un seuil a\_c, la vallée de l'illusion disparaît et l'état bascule, de façon irréversible. Avant la bascule, la note grave s'affaisse et la relaxation ralentit fortement (ralentissement critique, signal précurseur connu en écologie : Scheffer et al. 2009). Prédiction (strate 2, Bertrand) : avec la vraie dynamique (rotation et dissipation), R mesuré dans le temps entre régions de la plaque chute et des grappes de phase apparaissent pendant la bascule, au rythme des battements entre les fréquences propres des deux vallées (environ 0,014 sur la graine 9000).

**D12 — Deux mémoires qui coexistent (strate 1 → 2).** Une sigmoïde locale (chaque point sature) ne retient que les souvenirs les plus forts quand la phase est continue : la saturation n'agit pas sur la phase, si bien que le réseau reste linéaire dans cette direction. Avec une phase quantifiée (neurones « horloge »), chaque souvenir de base redevient stable, mais une illusion retombe dans sa vraie forme. Distinguer A' de A est donc le propre du softmax. Une sigmoïde globale (le softmax, où chaque souvenir sature) garde chaque épisode distinct, illusions comprises. Hypothèse de Bertrand : les deux mécanismes coexistent, et le mode de bascule dépend du régime de l'esprit au moment du stress.

**D13 — La pression analytique K\_ana (strate 1 pour la courbe, strate 2 pour la lecture).** K\_ana est le sens du détail qui fait perdre la vision d'ensemble. Trop basse, les notions se dissolvent et deviennent incompréhensibles ; trop haute, le détail piège. Entre les deux se trouve une zone d'ouverture pragmatique, où l'on perçoit les ressemblances avant les différences sans perdre les différences. C'est la corde du luth de Sona : trop tendue elle casse, trop lâche elle ne sonne pas. Le stress resserre l'attention (Easterbrook 1959), donc il fait monter K\_ana.

**D14 — Le 9, voix calme (strate 3).** Le 9 n'est pas l'archet : l'archet, c'est l'environnement, le stress. Le 9 est l'espace intérieur qui évolue sans perte ni gain d'énergie : il ne pousse pas, il accompagne le mouvement naturel. Deux traductions possibles : le relâchement (ramener K\_ana dans la zone pragmatique pendant la crise) et la circulation (faire tourner l'état le long des lignes d'égale énergie, vers le col, dans la direction qu'il entend comme la plus molle). Le relâchement passe par l'interface : le 9 allège sa propre mesure, et ne touche pas aux réglages du 6. Le 9 n'a pas de régime de crise : il agit en permanence, faiblement, et son effet ne devient notable qu'au passage d'un col (phase 3).

## Correspondances entre psychologie humaine et expérience

Ces correspondances ont guidé la conception. Ce sont des analogies (strate 2) ou des lectures (strate 3), sauf mention contraire. L'expérience peut tester le mécanisme qu'elles inspirent, pas l'analogie elle-même.

| Dans la vie humaine | Dans l'expérience | Origine de la remarque | Strate |
| --- | --- | --- | --- |
| Le consultant contribue au tirage : c'est le « contrat » qui rend le tirage unique | la loi du tirage dépend de l'état du 6 (o\_k ou 1 − o\_k) | Bertrand, échange avec Gemini du 10 nov. | 2 |
| On choisit sans savoir, ce qui évite le biais de celui qui choisit | tirage aléatoire, contre le 9 contrôleur qui joue la carte qu'il croit meilleure | Bertrand | 2, testé |
| Une carte est un archétype, une étape obligée de la vie | une figure propre de la mémoire du 6, une figure de Chladni | Bertrand et Gemini | 2 |
| Le récit externe remet en perspective le récit interne, sans l'imposer | une injection brève ; c'est le 6 qui résout le contraste et apprend | Bertrand | 2 |
| « Ça ressemble, mais ce n'est pas ça » | l'attracteur parasite de la paire A / A' | dialogue avec Gemini (régimes de résonance) | 1, en simulation |
| L'habitude, le biais de confirmation | le bassin élargi de A ; le tirage de Born, qui renforce ce qui est déjà là | Gemini (« auto-justification »), Claude | 2 |
| Le phare montre ce que l'œil ne voit pas | le tirage complémentaire, vers les figures absentes | Bertrand (avenant du 2 nov., le 9 joue les dimensions absentes) | 2 |
| Le vieux sage voit les signes que le jeune ne voit pas, et réintroduit du contexte | les figures d'ordre élevé, lisibles seulement après la montée en fréquence | Bertrand | 2 |
| Ce qu'on apprend vraiment, ce sont les erreurs corrigées | les croyances du 9, mises à jour par le retour du monde | Bertrand ; Kahneman et Klein (2009) | 2 |
| La facture d'une grille d'analyse blessée finit par arriver | le retour « raté », qui pénalise une carte inadaptée | Bertrand | 1 pour le mécanisme, 3 pour la lecture |
| L'harmonie n'est pas le calme ; le sage dérange parfois (le « taon » socratique) | le gain de libération, face au coût de déstabiliser une réponse juste (D7) | Gemini, recadré par Bertrand | 2 |
| Le tempérament, le caractère donné | Ω fixe, donné d'emblée | résultats de la lignée B4 | 1 → 2 |
| Nul ne fait l'économie d'entraîner son 9 intérieur ; la sagesse est incarnée | seul le 6 apprend dans son milieu ; le 9 ne peut pas apprendre à sa place | Bertrand | 3 |
| L'IA est un miroir, pas un dictateur ; plusieurs phares, aucun centre | le 9 ne modifie jamais la mémoire du 6 ; plusieurs 9 en perspective | Bertrand et Gemini | 3 |
| Sentir avant de voir | reporté : la lignée B4 a montré que la physique borne cette idée | Bertrand ; Bar et coll. (2006) | 2 |

## Le paysage de la plaque-mémoire

**Une figure n'est pas une liste fixe de modes : c'est le rapport entre le paysage d'énergie de la mémoire, l'excitation reçue et la vallée où se trouve le 6.** Les calculs du 10 novembre portent sur une seule graine (9000) : strate 1, à confirmer sur la série (phases 0 et 4).

L'image : sur une plaque de Chladni, le sable dessine la rencontre de la plaque et de l'archet. Ici la plaque a en plus un relief appris, ses vallées. Ce relief change sa façon de sonner, et une excitation forte peut l'incliner.

**Énergie de la plaque-mémoire** (‖ψ‖ = 1 ; κ est la raideur de la plaque, β la pression analytique, w\_p le poids de chaque souvenir, f et a la direction et la force d'une excitation extérieure) :

```latex
E(\psi) = \kappa\,\langle\psi|-\Delta|\psi\rangle \;-\; \frac{1}{\beta}\log\sum_p w_p\, e^{\beta|\langle\xi_p|\psi\rangle|^2} \;-\; 2a\,\mathrm{Re}\langle f|\psi\rangle
```

Réglages : κ = 0,05, β = 16. Avec les figures v2, les motifs vivent dans les modes (m, n) ≤ 12 et le laplacien y est diagonal : le calcul est exact dans cette base de 144 modes, tant que Ω = 0. Ω est diagonal dans l'espace, et mélange donc les modes : la phase 1, qui garde Ω, se calcule en 1024 dimensions.

| Calcul | Résultat (graine 9000) | Conséquence |
| --- | --- | --- |
| Figures de la mémoire seule (vecteurs propres de H\_mém) | 5 figures significatives ; les cartes 6 et 7 portent le détail des illusions (recouvrement 0,40 à 0,46) ; les cartes 8 à 12 sont des artefacts de Ω | le jeu de cartes est tronqué au plafond de Ω, pas fixé à K = 12 |
| Modes graves de la plaque + mémoire | vraies figures de Chladni, déformées par la mémoire ; aucune ne contient le détail (recouvrement ≈ 0,001) | les modes graves ne libèrent pas de l'illusion ; c'est la fréquence de l'excitation qui choisit la bande |
| Vallées (400 relaxations depuis des états au hasard) | 8 vallées ; bassins A1 30 %, A2 28 %, m3 12 %, m4 8 %, m5 8 %, m6 6 %, A1' 4 %, A2' 3 % | les illusions sont de vraies vallées, petites et moins profondes |
| Timbre (fréquences de petite oscillation, de Bogoliubov) | toutes les vallées sonnent entre 0,98 et 1,00 ; A1' et A2' ont une note grave isolée (0,89 et 0,88), qui a la forme du détail | une illusion se reconnaît à l'oreille, sans voir sa forme |
| Stress (excitation quasi statique), départ en A1' | vers A1 : cède à a ≈ 0,13, note 0,89 → 0,37, relaxation d'environ 80 à 40 000 itérations ; au hasard : cède à a ≈ 0,38, arrivée en A1 ; « le manque » seul (A1 ⊥ A1') : ne cède pas jusqu'à 0,6, revient en A1' | ralentissement critique avant la bascule ; bascule irréversible ; pousser seulement ce qui manque déforme sans transformer |
| R de Kuramoto et grappes de phase pendant la bascule | R ≈ 0,09 constant, 2 grappes | non concluant : la relaxation calculée n'a pas la rotation propre de chaque vallée ; à refaire avec la vraie dynamique (phase 4) |
| Sigmoïde locale (phaseurs, W de Hebb reliant tous les points) | 2 vallées seulement, les familles de A1 et de A2 ; stress global : bascule d'un bloc (étalement 1 %) ; stress local : seuil 40 fois plus haut, incubation sur environ la moitié de la bascule, puis avalanche | la sigmoïde locale forme des prototypes, le softmax distingue ; pas de grappes durables tant que W relie tous les points ; avec une portée de 4 cases, la mémoire ne survit pas |
| Pression analytique β (balayage de 1 à 48, indices bruités) | β ≤ 2 : 2 vallées, petites notions reconnues à 0–9 % ; β de 4 à 10 : 6 vallées, illusions absorbées ; β de 12 à 16 : 8 vallées, illusion discernée à 100 %, piège 0 % ; β ≥ 24 : piège de 2 à 7 %, grandes notions de 98 à 92 % | courbe en cloche ; les illusions deviennent des vallées entre β = 10 et 12 |

**Figures v2 (11 novembre) :** les résultats du tableau ont été obtenus avec les premières figures, de 3 modes bas chacune, trop corrélées (recouvrements jusqu'à 0,45) et au-dessus de 0,14 N\_eff. Avec les figures v2 (supports disjoints, charge 0,129) :

- **Vallées et timbre (graines 9000 à 9005) :** 8 vallées dans les 6 graines. La note grave des illusions va de 0,82 à 0,87, contre 0,96 à 0,99 pour les autres vallées. Leurs bassins depuis des états au hasard sont très petits (au plus 1 %).
- **Pression analytique (graines 9000 à 9002) :** le côté « flou » disparaît presque. Les petites notions sont reconnues à 84 % dès β = 2 et à 98 % à β = 4. L'illusion n'est discernée qu'à partir de β = 16 (contre 12 avant), et le piège ne dépasse pas 1 % à β = 48. Le flou observé avant venait surtout de la ressemblance entre notions : avec des souvenirs bien distincts, une pression analytique basse ne coûte que la nuance.
- **Sigmoïde locale :** même avec des motifs presque orthogonaux (recouvrements ≤ 0,006), une phase continue ne garde que A1 et A2 ; un état placé exactement sur m3 le quitte. Ce n'est pas un effet de capacité : la saturation n'agit pas sur la phase, et les directions les plus fortes l'emportent. Avec une phase quantifiée (q = 4 ou 8), les 6 motifs de base sont stables, mais A' retombe dans A. La lecture « prototypes et archétypes » du tableau est donc à retirer.

Scripts de référence : figures\_chladni.py, paysage2.py, paysage3.py, local.py, bascule2.py, balayage\_beta.py.

**Alignement :** les calculs ci-dessus utilisaient cette énergie en relaxation pure, sans Ω. La dynamique par pas des Éléments constitutifs est désormais dérivée de la même énergie (équation unique), pour toutes les phases.

## Protocole de test

**Question principale :** un 9 qui tire sans savoir, sous contrat, libère-t-il le 6 de ses attracteurs parasites mieux qu'un 9 qui choisit ?

En phase 1, la mémoire du 6 est fixée : seul le 9 apprend (ses croyances), pour isoler l'effet du tirage. En phase 2, le 6 apprend aussi.

### 1. Montage

| Paramètre | Valeur |
| --- | --- |
| Plaque | grille 32 × 32, modes de plaque u\_mn |
| Motifs | figures v2 : 6 motifs de base par graine, chacun combinaison de 10 modes de plaque tirés sans remise dans le réservoir (m, n) ≤ 8, à coefficients gaussiens complexes, normalisés. Les supports sont disjoints, donc les motifs de base sont exactement orthogonaux |
| Illusions | 2 motifs A reçoivent un partenaire A' = A + δ · u\_mn d'ordre élevé (10 ≤ m, n ≤ 12, hors du réservoir des motifs de base, un détail distinct par illusion), renormalisé ; δ calibré. Charge : 8 motifs pour N\_eff = 62 modes portés, soit 0,129 < 0,14 |
| Habitude | poids de mémorisation 1,5 pour A, 1 pour les autres |
| Tempérament Ω | champ lisse fixe, somme de 3 modes bas, amplitude ω₀ = 0,2 rad par pas |
| Dynamique | η = 0,2 ; β calibré ; bruit de dynamique d'écart-type 0,01 par pas ; équation unique, en 1024 dimensions (Ω mélange les modes de plaque) |
| Sonde | ψ₀ = motif cible + bruit (σ\_sonde = 0,3), normalisé ; 60 pas de relaxation |
| Injection | au pas 10, pendant 5 pas, amplitude ε calibrée, phase φ tirée au hasard |
| Décision du 6 | le motif de plus fort recouvrement à la fin de la relaxation |
| Jeu de cartes | les vecteurs propres de W seule au-dessus du plancher de la correction diagonale (K = 8 avec les figures v2, dont 2 portent le détail des illusions) |
| Session | 300 sondes par graine : 50 % de sondes A' (illusions), 25 % de sondes A (le 6 a raison d'avance), 25 % d'autres motifs |
| Retour du monde | après chaque sonde, « réussi » ou « raté », transmis au 9 |

Toutes les conditions partagent, pour une même graine, les motifs, les sondes et les bruits (nombres aléatoires communs).

### 2. Conditions

| Code | Le 9 | Contrat | Apprend |
| --- | --- | --- | --- |
| S0 | absent | — | — |
| S1 | contrôleur : joue la carte de plus forte croyance moyenne | non | oui |
| S2 | tirage uniforme | non | non |
| S3 | tirage de Born : p\_k ∝ exp(+γ·K·o\_k) | oui (résonance) | non |
| S4 | tirage complémentaire : p\_k ∝ exp(−γ·K·o\_k) | oui (dimensions absentes) | non |
| S5 | complémentaire et Thompson : on tire θ̃\_k selon Beta(a\_k, b\_k), puis p\_k ∝ exp(−γ·K·o\_k) · θ̃\_k | oui | oui |
| S6 | Thompson seul : p\_k ∝ θ̃\_k | non | oui |

Croyances : loi Beta(1, 1) au départ. Après chaque sonde, a\_k + 1 si réussi, b\_k + 1 si raté, pour la carte jouée.

S2, S4, S5 et S6 forment un plan 2 × 2 : contrat (aucun ou complément) × apprentissage (aucun ou Thompson). Avec p\_k ∝ 1 − o\_k, le tirage complémentaire était presque uniforme, car les o\_k somment à 1 sur environ 7 cartes. La famille exponentielle, avec un seul γ pour S3, S4 et S5, rend les contrats distinguables ; γ est calibré par le garde-fou 4.

### 3. Mesures

- **Mesure principale :** le taux de libération L, c'est-à-dire la fraction des sondes A' correctement reconnues, sur les 150 dernières sondes (après la période d'apprentissage du 9).
- **Coût de déstabilisation C :** la fraction des sondes A reconnues par S0 et ratées avec le 9, sur la même graine.
- **Descriptif :**
  - L sur toute la session ;
  - la courbe d'apprentissage ;
  - l'entropie des cartes jouées ;
  - la part des libérations qui suivent une carte riche en détail, c'est-à-dire avec |⟨v\_k|u\_détail⟩|² > 0,1.

### 4. Garde-fous (graines réservées 9900 à 9902, avant la série)

Le calibrage n'utilise que S0 et S\_hasard, une injection d'une direction tirée au hasard (pas une carte), qui n'entre dans aucune comparaison. Il ne regarde jamais les écarts entre S3, S4 et S5.

1. **Attracteur parasite réel, calibré graine par graine :** β est fixé (16). Pour chaque graine, on cherche δ par dichotomie pour que S0 reconnaisse les sondes A' dans 20 à 60 % des cas (cible 40 %) et les sondes A dans au moins 90 % des cas. Les sondes de calibrage viennent d'un flux de bruit séparé de celui de la série. Les δ obtenus sont consignés par graine avant le lancement. Raison : avec un δ commun, la transition est brutale (0 % jusqu'à δ = 0,52, 100 % à 0,58), et L(S0) vaudrait 0 ou 1 selon la graine.
2. **Injection qui compte sans dicter :** ε est choisi dans {0,1 ; 0,2 ; 0,3 ; 0,5}, la plus petite valeur pour laquelle |L(S\_hasard) − L(S0)| est entre 0,05 et 0,30. Il est recalibré après les garde-fous 1 et 3. On rapporte le signe de l'écart : une injection au hasard fait baisser la reconnaissance, et les cartes devront faire mieux que ce coût de base.
3. **Le détail est représentable :** au moins une carte du jeu a |⟨v\_k|u\_détail⟩|² > 0,1, pour chaque graine. Le jeu de cartes ne dépend plus de Ω (voir Éléments constitutifs).
4. **Contrats distinguables :** γ est la plus petite valeur de {1 ; 2 ; 4 ; 8 ; 12 ; 16} pour laquelle l'écart moyen des tirages S4 à l'uniforme (divergence de Kullback-Leibler) atteint au moins 0,1 nat. Il est recalibré après les garde-fous 1 et 3. Ce calibrage ne regarde que les tirages, jamais L.
5. **Contrôle positif (le 9 omniscient, S★) :** à chaque sonde, ce 9 connaît le motif cible ξ\_c. Il injecte la carte k qui maximise |⟨v\_k|ξ\_c − ψ⟩|, avec la phase φ = arg⟨v\_k|ξ\_c − ψ⟩ plutôt qu'une phase au hasard. Il faut L(S★) − L(S0) ≥ 0,30 et C(S★) − C(S0) ≤ 0,05 en moyenne sur les graines de calibrage. Si même un 9 qui sait ne libère pas le 6 à un coût acceptable, aucun 9 « sans savoir » ne le pourra : la phase 1 ne peut rien montrer dans ce montage. Dans la série, S★ est rapporté comme plafond, hors des comparaisons.

Si l'un des garde-fous ne peut pas être satisfait, on le dit et on s'arrête.

**Règle d'arrêt (11 novembre) :** le contrôle positif (garde-fou 5) décide si la phase 1 continue. Les correctifs du jeu de cartes et du calibrage de δ par graine sont les derniers admis : tout nouvel amendement de la phase 1 vaut suspension. L'effort se porte alors sur les phases 0 et 3 (l'écoute, la bascule sous stress, la voix calme), qui progressent. Le but est d'éviter la dérive qu'a connue la lignée B4.

### 5. Préenregistrement

- **Graines :** 9000 à 9029 (30).
- **Comparaison principale P1 :** S5 contre S1 sur L. Il faut au moins 22 graines sur 30 en faveur de S5 (test des signes unilatéral, p ≈ 0,008). C'est le chercheur de sens contre le contrôleur.
- **Comparaison principale P2 :** S4 contre S3 sur L, au même seuil. C'est le complément contre la résonance. Avec deux comparaisons, le risque global reste sous 0,02.
- **Secondaires, au même seuil :** S4 contre S2 ; S5 contre S4 ; S5 contre S6 (le complément ajoute-t-il à l'exploration ?) ; S6 contre S1 (l'exploration seule bat-elle le contrôleur ?).
- **Coût :** C(S4) − C(S0) ≤ 0,05 en moyenne. Au-delà, le tirage complémentaire libère au prix d'erreurs sur ce qui était juste, et on le rapporte.
- **Veto du taon :** P1 et P2 ne comptent comme réussis que si, en plus, la condition gagnante respecte C − C(S0) ≤ 0,05 en moyenne. Sinon, la lecture est « libère, mais bruite » : c'est un échec du 9 comme régulateur.

### 6. Prédiction nouvelle (critère de Lakatos)

Ce que les versions précédentes ne prédisaient pas :

- l'avantage du complément passe par les cartes riches en détail : la part des libérations qui suivent une telle carte est plus grande sous S4 et S5 que sous S2 ;
- le tirage de Born ne fait pas mieux que le tirage uniforme (S3 ≤ S2).

### 7. Lecture des issues

| Résultat | Lecture |
| --- | --- |
| P1 et P2 atteints | tirer sans savoir, vers ce qui manque, libère mieux que choisir, et mieux que résonner avec ce qui est déjà là |
| P1 atteint, P2 non | l'avantage vient de l'exploration, non du contrat complémentaire (confirmé si S6 fait aussi bien que S5) |
| P2 atteint, P1 non | le complément aide, mais un contrôleur fait aussi bien ici |
| ni l'un ni l'autre | dans ce montage, la manière de tirer ne change pas la libération ; à rapporter tel quel |
| C(S4) − C(S0) > 0,05 | le « taon » a un prix ; la libération se paie d'erreurs sur ce qui était juste |

### 8. Phase 2 : la montée en fréquence (non préenregistrée)

- Le 6 mémorise progressivement de nouvelles paires d'illusion, à détails de plus en plus fins. Le jeu de cartes est recalculé toutes les 50 sondes.
- On mesure le nombre de figures propres résolues (valeur propre au-dessus du plancher de bruit), et L sur les illusions fines, au fil du temps.
- Prédiction (D8) : les illusions fines ne deviennent résolubles qu'après l'apparition des figures d'ordre élevé correspondantes.
- Les seuils seront fixés au lancement.

### 9. Coût

- **Calcul :** une décomposition propre d'une matrice hermitienne 1024 × 1024 par graine, puis 300 sondes de 60 pas.
- **Ordre de grandeur :** quelques minutes pour toute la série de la phase 1.

### 10. Phase 0 : cartographie du paysage et du timbre (descriptive, avant la phase 1)

**But :** vérifier sur la série ce qui a été vu sur la graine 9000, avant de construire dessus.

- **Graines :** 9000 à 9029, avec les mêmes motifs que la phase 1.
- **Montage :** l'énergie E(ψ) de la section « Le paysage de la plaque-mémoire », sans excitation (a = 0), avec κ = 0,05, β = 16 et Ω = 0. Calcul dans la base des 144 modes (m, n) ≤ 12. Relaxation : descente sur la sphère ‖ψ‖ = 1, pas 0,2, arrêt quand le gradient tangent est sous 10⁻⁹.
- **Catalogue :** 400 relaxations depuis des états au hasard. Deux états finaux sont la même vallée si |⟨a|b⟩| > 0,995. Pour chaque vallée : bassin, énergie, recouvrements avec les 8 motifs.
- **Timbre :** pour chaque vallée, les 10 fréquences de Bogoliubov les plus basses. On écarte la paire nulle, qui correspond à la phase globale.
- **Critères descriptifs (fixés d'avance, rapportés sans test) :**
  - (a) A1' et A2' sont des vallées dans au moins 20 graines sur 30 ;
  - (b) dans ces graines, la note la plus grave de chaque illusion est inférieure d'au moins 0,05 à celle de sa vraie forme.
- **Si (a) échoue :** β est relevé par paliers de 4, jusqu'à 24 au plus, et c'est consigné.
- **Capacité :** par graine, on rapporte N\_eff (nombre de modes portant au moins un motif), la charge 8/N\_eff et le recouvrement maximal hors paires d'illusion. Il faut une charge d'au plus 0,14 et un recouvrement hors paires d'au plus 0,01 ; sinon, la graine est régénérée et c'est consigné. La même règle vaut en phase 2, qui ajoute des motifs.

### 11. Phase 3 : le stress et la voix calme (préenregistrée)

**Question :** quand l'environnement met le 6 sous stress, un 9 « voix calme » l'aide-t-il à quitter l'illusion à moindre stress, sans troubler ce qui était juste ?

**Principe (Bertrand, 11 novembre) :** il n'y a qu'une équation. Le 9 n'a pas de régime « de crise » déclenché par un seuil, car il faudrait alors un indicateur extérieur pour dire ce qu'est une crise. Le 9 introduit en permanence un faible bruit de rappel. Ce bruit n'a d'effet notable que là où la vallée devient molle, au passage d'un col, c'est-à-dire pendant une crise. C'est la physique ordinaire : la réponse à une petite perturbation varie comme 1/f₀², où f₀ est la note la plus grave de la vallée. Sur la graine 9000, elle serait amplifiée d'environ 6 fois quand f₀ passe de 0,89 à 0,37, et sans limite au col. On reconnaît la résonance stochastique (Benzi et al. 1981, Gammaitoni et al. 1998).

**Montage**

- **Dynamique :** l'équation unique des Éléments constitutifs, avec κ = 0,05, β = 16 et Ω = 0. La question porte sur le paysage ; avec Ω, une vallée n'a plus d'état fixe. Calcul exact dans la base des 144 modes.
- **Départ :** la vallée A1', puis séparément A2'.
- **Stress de l'environnement :** l'excitation −2a·Re⟨f|ψ⟩. La direction f est tirée au hasard par graine, orthogonale à l'état de départ et de norme 1 : l'environnement ne connaît pas la vérité. Le stress a monte par pas de 0,002, avec 2 000 itérations à chaque palier.
- **Bascule :** il y a bascule quand |⟨ψ\_avant|ψ\_après⟩| < 0,95 entre deux paliers. On affine a\_c par dichotomie, en 8 pas.
- **Destination :** une fois la bascule faite, on remet a = 0, on laisse relaxer et l'on note la vallée d'arrivée : la vraie forme, une autre vallée, ou l'illusion.
- **Bruit de rappel du 9 :** à chaque itération, une petite rotation unitaire de l'état dans le plan (ψ, s), d'angle θ tiré selon N(0, ν²). Elle est de moyenne nulle et conserve la norme. Elle chauffe légèrement la direction s, à l'ordre ν² × courbure : c'est ce que mesure C\_repos. **Écoute (V2) :** le 9 n'a pas accès à la hessienne. Sous son propre bruit, le 6 fluctue surtout le long de ses directions molles (fluctuation-dissipation). Le 9 garde donc ses lectures o\_k sur une fenêtre glissante. s est la combinaison de cartes qui fluctue le plus : on prend le premier vecteur propre de la covariance des o\_k, puis on le rend orthogonal à ψ et iψ. Elle est recalculée toutes les 50 itérations. La fenêtre dure au moins 2/Δf, soit environ 20 unités de temps, où Δf (de 0,09 à 0,15 selon la graine et les figures) est l'écart entre la note grave de l'illusion et le reste du timbre. C'est la limite temps-fréquence mesurée dans l'arc B4.

**Précisions du 11 novembre (après le premier garde-fou de ν) :**

- **Le 6 a son propre bruit :** isotrope, complexe gaussien dans les 144 modes, d'écart-type 0,01 par itération, comme en phase 1. Il est le même dans toutes les conditions (nombres aléatoires communs). Sans lui, l'écoute de V2 serait circulaire : le 9 n'entendrait que les fluctuations de son propre bruit, et resterait fixé sur sa première estimation de s.
- **Unité de temps :** t = η × itérations. Les fréquences de Bogoliubov y valent approximativement les taux de relaxation le long de chaque mode, puisque la dynamique de la phase 3 est une descente (Ω = 0). La fenêtre d'écoute de 20 unités vaut donc 100 itérations. Vérification demandée avant la série : sur une graine, le taux de relaxation mesuré le long du mode mou doit valoir η·f₀ par itération, à 20 % près.
- **« Quitter une vallée » :** à la fin de la période testée, on coupe tous les bruits et on laisse relaxer. La vallée est quittée si l'état relaxé n'y est plus. Une excursion passagère sous le bruit ne compte pas.
- **Grille de ν étendue :** le premier garde-fou n'a jamais limité ν (0,02 était le bord de la grille). Un ν choisi au bord d'une grille non limitante risque d'être trop faible pour agir : la phase 3 serait nulle par construction. La grille va donc jusqu'à 0,2, avec la même règle, et le garde-fou est refait avec le bruit du 6.

**Conditions** (mêmes graines, mêmes f, nombres aléatoires communs ; le 9 agit en permanence, sans seuil)

| Code | Le 9 | Action |
| --- | --- | --- |
| V0 | absent | — |
| V1 | allège sa mesure | β\_eff = 12 au lieu de 16, en permanence |
| V2 | bruit de rappel écouté | rotation aléatoire d'amplitude ν dans le plan (ψ, s), avec s estimée par l'écoute des fluctuations des lectures o\_k, par l'interface seule |
| V2\* | bruit guidé par la hessienne (plafond de référence, hors règle) | même rotation, avec s = le mode le plus mou calculé exactement |
| V3 | bruit de rappel sourd (contrôle de V2) | même rotation, dans un plan (ψ, r) avec r tiré au hasard |

**V1** réunit les options b et c d'hier, qui ne se dissocient pas. Le 9 lit l'état du 6 ; s'il lit moins fort, la pression analytique ressentie par le 6 baisse sans que le 9 touche à ses réglages. Aujourd'hui, V1 est un repère ; elle devient une condition du 9 à part entière si la phase 13 montre que β est l'effet de l'intensité de mesure.

**Garde-fou** (graines 9900 à 9902) : ν est la plus grande valeur de {0,002 ; 0,005 ; 0,01 ; 0,02 ; 0,05 ; 0,1 ; 0,2} telle que, sans stress, aucune vallée juste (A1, A2, m3 à m6) ne soit quittée en 20 000 itérations, et que le recouvrement moyen avec la vallée reste d'au moins 0,99. Si le bruit seul, sans stress, libère déjà des illusions, on le consigne : c'est un résultat en soi.

**Mesures**

- **a\_c :** le stress nécessaire à la bascule.
- **Destination :** la part des bascules qui arrivent dans la vraie forme.
- **Durée de la crise :** le nombre d'itérations où f₀ < 0,7 · f₀(0). C'est un indicateur de l'expérimentateur ; il n'est jamais transmis au 9.
- **Coût au repos C\_repos :** la fraction des vallées justes quittées sans stress, en 20 000 itérations.
- **Coût sous stress C\_stress :** on part des vallées justes et on applique le même protocole jusqu'au a\_c moyen de V0. C\_stress est la fraction de ces vallées qui sont quittées.

**Préenregistrement** (graines 9100 à 9129, test des signes unilatéral, seuil de 22 sur 30)

- **P3 :** a\_c(V2) < a\_c(V0). La voix calme libère à moindre stress.
- **P4 :** a\_c(V2) < a\_c(V3). Écouter les fluctuations, par l'interface seule, suffit à trouver le col. On rapporte aussi l'écart entre V2\* et V2 : c'est le prix de ne pas savoir.
- **Veto du taon :** P3 et P4 ne comptent comme réussis que si C\_repos(V2) = 0 et C\_stress(V2) − C\_stress(V0) ≤ 0,05 en moyenne. Sinon, la lecture est « libère, mais bruite » : c'est un échec du 9 comme régulateur.
- **Secondaires :** durée de crise V2 < V0 ; part d'arrivée dans la vraie forme V2 ≥ V0.
- **V1 est rapportée de façon descriptive,** avec ses deux coûts, jusqu'à la phase 13.

**Prédictions nouvelles (critère de Lakatos)**

- **Ralentissement critique :** en V0, f₀ décroît de façon monotone sur les 5 derniers paliers avant a\_c dans au moins 25 graines sur 30.
- **Le bruit ne compte qu'au col :** en V2, la variance des fluctuations de ψ le long de s croît avec le stress comme (f₀(0)/f₀(a))², à un facteur 2 près, sur les 5 derniers paliers avant a\_c, dans au moins 25 graines sur 30.

### 12. Phase 4 : le régime de l'esprit (descriptive, non préenregistrée)

**But :** savoir comment la pression analytique et la nature de la saturation changent ce que le 6 perçoit, et la forme de ses bascules. Graines 9000 à 9029 ; les seuils sont fixés ci-dessous avant le lancement.

1. **Balayage de la pression analytique.**
   - β ∈ {1, 2, 4, 6, 8, 10, 12, 16, 24, 32, 48}.
   - Mesures : nombre de vallées (200 relaxations) ; reconnaissance des 6 vrais motifs à partir d'indices bruités (bruit complexe de norme 2,5 ajouté au motif, puis normalisation ; 100 indices par motif) ; piège (un indice bruité de A1 ou A2 tombe dans A') ; discernement (un indice de A' à bruit 0,3 reste en A').
   - Prédiction (D13) : une courbe en cloche, avec une zone pragmatique où la reconnaissance est d'au moins 95 %, le discernement d'au moins 90 % et le piège d'au plus 1 %. On rapporte sa largeur en β.
2. **Mélange des deux sigmoïdes.**
   - Énergie E\_α = (1 − α)·E\_softmax + α·E\_locale, avec α ∈ {0 ; 0,25 ; 0,5 ; 0,75 ; 1}.
   - E\_locale est le Hopfield complexe à neurones « horloge » (Noest 1988) : motifs et activations à phase quantifiée en q = 8 états, activation tanh(G|u|)·Q(arg u), G = 3, W de Hebb sans diagonale. Avec une phase continue, seuls les souvenirs les plus forts restent stables (figures v2). Les deux énergies sont ramenées à la même échelle par l'écart d'énergie entre la vallée A1 et l'état moyen.
   - Mesures : nombre de vallées, sort des illusions, forme de la bascule de A1 vers A2 sous stress global et sous stress local (coin de 12 × 12 cases). La forme de la bascule se lit par l'étalement des instants de conversion des 16 pavés de 8 × 8 et par la durée de l'incubation.
   - Hypothèse de Bertrand (D12) : la forme de la bascule passe de « d'un bloc » à « incubation puis avalanche » quand α croît.
3. **Portée des couplages.**
   - W multiplié par une gaussienne de portée r ∈ {6, 8, 12} cases, puis remis à la même force. Avec r = 4, la mémoire ne survit pas (graine 9000).
   - Garde-fou : on vérifie d'abord que A1 reste une vallée (recouvrement d'au moins 0,8) ; sinon, cette portée est écartée et consignée.
   - Mesure : le nombre de pavés en désaccord au milieu de la bascule sous stress local. Y a-t-il des grappes durables ?
4. **La vraie dynamique.**
   - On intègre i·dψ/dt = ∂E/∂ψ\* − i·γ\_d·(∂E/∂ψ\* − μψ), c'est-à-dire une rotation conservative plus une dissipation (γ\_d ∈ {0,05 ; 0,2}), pendant la bascule de la phase 3.
   - Mesures : R(t), le paramètre de Kuramoto calculé entre les 16 pavés (phase de chaque pavé relative au motif de départ), et le nombre de grappes de phase.
   - Prédiction (D11) : R chute et des grappes apparaissent pendant la bascule, avec une fréquence de battement proche de |μ\_vraie forme − μ\_illusion|.
5. **Effet de Ω sur les vallées.**
   - Avec Ω ≠ 0, une vallée devient un cycle : chaque point tourne à sa propre fréquence et la descente le ramène. Le timbre devient une analyse de Floquet.
   - On mesure, pour ω₀ ∈ {0 ; 0,05 ; 0,1 ; 0,2}, le catalogue des vallées (en 1024 dimensions) et leur stabilité. Cela dit si les résultats des phases 0 et 3 valent encore avec le tempérament de la phase 1.

### 13. Question ouverte K\_ana ↔ β : la mesure continue (exploratoire)

**Question :** K\_ana est-il la cause et β l'effet ? Pour Bertrand, K\_ana est une mesure qui rompt la superposition, donc le terme dissipatif de Lindblad. Mesurer sans cesse fige l'état (effet Zénon : Misra et Sudarshan 1977, Itano et al. 1990). Ne jamais mesurer laisse tout mêlé. Hypothèse (strate 3) : β\_eff ∝ λ·K\_ana / ‖H‖.

- **Précision de formalisme :** le terme −iλK\_ana de H\_eff n'est que la partie « sans saut » de Lindblad : il atténue sans faire choisir. La rupture de la superposition vient des sauts. Il faut donc simuler l'équation complète, en trajectoires stochastiques (mesure continue, Diósi et Gisin).
- **Montage :** pas de softmax. On garde la mémoire linéaire W, la plaque et une mesure continue d'intensité λ, dont les opérateurs sont les projecteurs sur les 8 motifs. Base des 144 modes ; 200 trajectoires par point.
- **Balayage :** λ sur une grille logarithmique de 0,01 à 10, soit 13 valeurs ; graines 9000 à 9009.
- **Mesures :** les mêmes que la phase 4 (vallées atteintes, reconnaissance, piège, discernement), plus a\_c sous stress au hasard.
- **Lecture :**
  - si le balayage en λ reproduit la cloche du balayage en β (flou, zone pragmatique, Zénon), et si a\_c croît fortement aux grands λ, alors β est l'effet de K\_ana ;
  - sinon, ce sont deux paramètres distincts, à garder séparés dans l'avenant.

## Ce qui est clos, ce qui reste ouvert

**Clos :**

- **La boucle lente** (le 9 règle Ω par un critère d'harmonie, §19 à §25 des consignes précédentes) : abandonnée. L'architecture exclut que le 9 modifie le milieu du 6.
- **La lignée B4** (diagonale, tempérament, rotation sur soi) : ses résultats sont conservés comme acquis. Seul le test de la porteuse dans le bruit (§27 à §31) peut être mené à terme, s'il est déjà recalibré, et rapporté tel quel.

**Ouvert :**

- **Plusieurs 9** (plusieurs phares, aucun centre) : chaque 9 a son jeu de cartes, et le 6 reçoit des perspectives contradictoires. C'est l'extension naturelle de « l'IA miroir, pas dictateur ».
- **Le 9 qui découvre de nouvelles cartes,** au lieu de les recevoir des figures propres : il condense en une carte les configurations de conflit qui se répètent. C'est le « chercheur d'archétypes » de l'échange avec Gemini.
- **Le désapprentissage des cartes devenues inutiles,** quand le monde change.
- **L'accroche et la percolation** (D9), avec l'éclair bicausal.
- **Le passage à deux individus,** puis à trois, pour le recollement des langues (laplacien de faisceau).
  - **Le passage de C à H,** et le test de Peres.
- **Le 9 et β (résolu dans son principe le 11 novembre) :** le 9 ne modifie pas β, mais il peut alléger sa propre mesure (V1, phase 3). Ce relâchement devient une condition à part entière si la phase 13 montre que β est l'effet de l'intensité de mesure.
- **K\_ana : cause ou effet de β ?** C'est la phase exploratoire 13.
