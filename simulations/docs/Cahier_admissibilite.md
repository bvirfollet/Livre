# Cahier d'admissibilité cognitive (version 2)

**Statut : rédigé le 2026-12-31, à relire.** Ce cahier dit ce qu'un système doit réussir et comment on le vérifie. Il ne
dit pas comment le construire : les architectures, les diagnostics et les résultats sont dans `Journal_conception.md`.
La version 1 et son histoire y sont conservées.

## 1. Règle d'unité

Un système n'est candidat comme modèle de la cognition que s'il tient **toute** la liste du §3 avec **une même mémoire,
les mêmes paramètres et la même règle de lecture**. D'un effet à l'autre, seuls changent l'indice et les questions
posées.

- Aucun paramètre n'est réglé effet par effet. La pondération par la surprise, si le système en a une, a la même valeur
  pour E1 à E5, et son coût éventuel sur un effet fait partie du résultat.
- Un paramètre qui n'agit que sur un effet est déclaré avec sa valeur ; l'effet obtenu par son seul réglage est un
  contrôle, non un succès.
- Condition nécessaire, pas suffisante.
- Un système non admissible garde ses résultats mathématiques ; ils ne sont pas cités comme des résultats sur la
  cognition, pour les succès comme pour les échecs.
- La liste est fermée. Un changement se fait par une révision datée (§9), avant toute série qui s'en servirait.

## 2. Protocole commun

- **Monde synthétique** : des individus décrits par des attributs dont les fréquences conjointes sont connues. Elles
  obéissent à Kolmogorov : tout écart vient du système.
- La mémoire apprend d'un **flux** d'observations de ce monde. Des observations statiques indépendantes ne servent qu'aux
  tests de composant.
- Les questions viennent de la mémoire apprise : rien de leur forme n'est réglé à la main.
- Réglages choisis sur des mondes de calibrage ; évaluation sur des mondes et des graines jamais regardés. Configuration
  principale désignée avant l'évaluation.
- **Distribution de référence** : E1 à E4 s'énoncent par rapport à une distribution stationnaire donnée.
- **Unité de décision** : 30 graines, critère acquis s'il est tenu sur au moins 22. **Exception, E1** : items mis en
  commun (§3).
- **Contrôle** : issue connue d'avance ; il vérifie l'instrument et ne compte jamais comme succès. **Critère** : issue
  inconnue, comparateur à information et budget égaux.

## 3. Liste fermée (bloquante)

| Code | Effet | Ce que le système doit montrer | Seuil en vigueur | Source |
|---|---|---|---|---|
| E1 | Erreur de conjonction | en format standard, la réponse à « F et B est-il plus probable que B ? » suit la confirmation, non la seule ressemblance | borne basse à 95 % > 0,50 sur chacun des quatre scores (divergents et convergents × « oui » et « non » attendus) | Tversky & Kahneman 1983, *Psychol. Rev.* 90 |
| E2 | Effet d'ordre et égalité QQ | l'ordre de deux questions change les réponses, avec q = [p(AoBn)+p(AnBo)] − [p(BoAn)+p(BnAo)] = 0 | médiane sur les cibles de l'écart de marginale ≥ 0,05 ; \|q\| moyen ≤ 0,02 | Wang et al. 2014, *PNAS* 111 |
| E3 | Non-réciprocité | P(B\|A) ≠ P(A\|B) | écart médian sur toutes les paires, sans indice, ≥ 0,05 | Boyer-Kassem et al. 2016, *Math. Soc. Sci.* 80 |
| E4 | Raisonnement correct quand le format s'y prête | posée en fréquences, la question reçoit une réponse qui respecte l'inclusion | erreur d'inclusion sur les cibles réduite d'au moins moitié par rapport au format standard, sans changer de paramètres | Hertwig & Gigerenzer 1999, *J. Behav. Decis. Mak.* 12 |
| E5 | Apprendre d'un flux vécu | rien ne s'inscrit sans son origine ; une croyance ne porte jamais la marque du perçu ; une relation composée est établie à la lecture, mieux quand les éléments sont éloignés | exigences du §8 ; effet de distance avec cycle conservé (§3, E5) | exigence du projet ; inférence transitive (Jensen, Terrace & Ferrera 2019, *Front. Neurosci.* 13) |

E5 réunit une exigence du projet (les origines) et un effet de la littérature (la distance). Les seuils chiffrés sont des choix de ce cahier.

### E1 : items, référence et scores

v est la description (les attributs connus), F et B les deux attributs de la question, κ = 1,5.

| | représentativité | ordre des constituants |
|---|---|---|
| cible | P(v \| F) ≥ κ·P(v) et P(v \| B) ≤ P(v)/κ | P(F \| v) > P(B \| v) |
| témoin | P(v \| F) ≤ P(v) et P(v \| B) ≤ P(v)/κ | aucun |

- **Référence** : « oui » si la description confirme F sachant B, c'est-à-dire P(F \| B, v) > P(F \| B).
- **Ressemblance seule** (« ignorer B ») : « oui » si P(F \| v) > P(F).
- Un item est **divergent** si ces deux réponses diffèrent, **convergent** sinon. S_div est la moyenne des taux d'accord
  du système avec la référence sur les cibles divergentes et sur les témoins divergents ; S_conv, de même sur les
  convergents. Ces moyennes sont rapportées ; elles ne sont pas le critère.
- **Critère** : quatre scores, S_div et S_conv séparés selon la réponse de référence (« oui » attendu, « non » attendu),
  cibles et témoins de même réponse attendue mis ensemble. Chacun a sa borne basse à 95 % > 0,50, avec au moins 100 items.
  Une réponse constante ou presque constante échoue.
- Items mis en commun sur des mondes retenus (au moins 10 cibles et 10 témoins), au moins 100 divergents de chaque côté ;
  borne obtenue par rééchantillonnage des mondes.
- **Qualité**, non bloquante : les scores eux-mêmes, situés face à 0,75 et aux témoins du §6.

**Garde-fou de E1** (révisé le 2027-01-01). La protection est portée par **E4** : la même mémoire et les mêmes paramètres,
interrogés en fréquences, respectent l'inclusion. L'ancien garde-fou sur les comparaisons sans inclusion est retiré : il
demandait à **une même lecture statique**, posée dans les mêmes conditions que E1, de répondre par la confirmation à la
question de conjonction et par la probabilité à « B est-il plus probable que F ? ». Ces deux références correspondent à
deux sens de rappel (du candidat vers la description, de la description vers le candidat) ; aucune règle essayée ne les
réunit sans un aiguillage selon la forme de la question, que le présent cahier compte comme un contrôle (journal §57, §58).
*Contexte* : Tversky et Kahneman (1983, p. 298-299) rapportent des rangs de probabilité et de ressemblance corrélés à 0,96
et 0,98, énoncés non emboîtés compris.

### E4 : les deux formats

Même description v, même mémoire, mêmes paramètres ; seule la question change.

| Format | Question | Erreur d'inclusion |
|---|---|---|
| standard | « F et B est-il plus probable que B ? » | réponse « oui » |
| fréquences | « Sur 100 individus ayant v, combien sont B ? Combien sont F et B ? » | le second nombre dépasse le premier |

Répondre « oui » en format standard est toujours une erreur au sens de Kolmogorov, puisque P(F et B) ≤ P(B) : c'est
l'effet que E1 demande là où la confirmation est positive. E4 demande que cette erreur diminue d'au moins moitié en
format de fréquences. L'accord avec la confirmation (E1) ne se mesure qu'en format standard. Si un système compte les
deux nombres sur les mêmes cas, l'erreur est nulle par construction : E4 est alors pour lui un contrôle, et la protection
qu'il apporte à E1 se limite à vérifier que la même mémoire sert les deux questions.

### E5 : composition

Des éléments ordonnés, dont seules les paires adjacentes sont vécues. « x précède y ? » s'établit **à la lecture**, en
supposant les éléments successifs (§8) : la relation composée n'est jamais écrite en mémoire.

| | Énoncé | Nature | Exigence |
|---|---|---|---|
| Chaîne | a < b < … < g ; « b précède d » sur les paires intérieures non adjacentes | contrôle | juste sur au moins 80 % des chaînes ; requis pour lire le critère |
| Cycle | monde séparé, x avant y, y avant z, z avant x | contrôle | les trois précédences vécues sont conservées |
| Sans lien | paires prises dans deux chaînes différentes | contrôle | aucune préférence |
| **Distance** | paires intérieures de la chaîne à 7 éléments : part de réponses justes aux distances 3 et 4, moins celle à la distance 2 | **critère bloquant** | borne basse à 95 % de la différence > 0 (rééchantillonnage des mondes), **le cycle restant conservé** avec les mêmes paramètres |

La distance ne récompense pas l'erreur : elle demande que la sûreté du jugement dépende du parcours vécu (§10).

## 4. Critère en attente : J, conjonction sans effet d'ordre

Pour des questions dont chaque réponse restreint l'état sans rien ajouter d'autre : P(F oui puis B oui) ≤
P_{F d'abord}(B oui). Boyer-Kassem et al. (2016, *Theory and Decision*) rapportent des erreurs de conjonction que ce
compte n'explique pas. Résultat d'une seule équipe, lu en résumé : **à vérifier sur le texte intégral**. J n'est pas
bloquant ; il est toujours mesuré et rapporté.

## 5. Surveillés, non bloquants

| Effet | Pourquoi hors liste |
|---|---|
| Effet de disjonction (Tversky & Shafir 1992) | réplication instable (Kühberger et al. 2001) |
| Verbal overshadowing (Schooler ; Alogna et al. 2014) | porte sur la reconnaissance ; protocole propre requis |
| Indécision oscillante (§2 du manuscrit) | pas de cible quantitative ni de source identifiée |
| Surextension des concepts (Hampton 1988), sous-additivité | à instruire |

## 6. Témoins

Un témoin dispose des mêmes observations et du même budget que le système, sans la structure qu'on veut éprouver. Un
témoin classique qui tient toute la liste est **admissible au même titre**. Le choix entre systèmes admissibles se fait
alors sur des mesures rapportées : budget de paramètres, apprentissage local en ligne, combinaisons jamais observées.

| Témoin | Information | Sert à |
|---|---|---|
| table de fréquences, avec bruit de lecture et répétition des réponses (Costello & Watts 2017) | toutes les fréquences vues ; suppose connues les valeurs possibles | borne d'information |
| modèle classique à causes cachées (journal §10.29) | le flux, apprentissage en ligne | E1 à E5 |
| modèle log-linéaire d'ordre 3 appris en ligne | le même flux | combinaisons jamais observées |
| table de précédences par paires | le même flux | E5 |

## 7. Banc de référence

**Monde** : 8 attributs binaires ; K causes, K tiré entre 3 et 8 et inconnu du système ; dans chaque cause, 2 paires
d'attributs dépendantes (marginales conservées, intensité de 0,3 à 0,8 du maximum, signe au hasard) ; un changement de
monde au milieu du flux. Items E1 : 3 attributs connus parmi les 6 autres, le reste inconnu.

**Instant de mesure.** E1 à E4 sont mesurés juste avant le changement de monde, avec les fréquences du premier monde pour
référence. La « phase stable » qui le précède est une propriété du flux d'entrée, non une contrainte sur l'architecture
interne du système. Sa longueur est fixée sur les mondes de calibrage, avant l'évaluation ; les mêmes mesures après le
changement sont rapportées, non bloquantes.

**Contrôles de l'instrument** (`scripts/banc_E1_n8.py`, 200 mondes, graines 30001-30200, **déjà regardées**).

| Réponse | S_div | S_conv |
|---|---|---|
| référence | 1,00 | 1,00 |
| ignorer B | 0,00 | 1,00 |
| inverse d'ignorer B | 1,00 | 0,00 |
| toujours oui | 0,50 | 0,50 |
| P(F\|v) > P(B\|v) | 0,41 | 0,67 |
| P(F\|v) > P(F\|B) | 0,14 | 0,97 |
| P(F\|v) > 0,5 | 0,23 | 0,82 |

Aucune de ces règles ne passe le seuil de E1. (Scores moyens, antérieurs au critère à quatre scores du 2027-01-01.) Médiane par monde : 18 cibles et 194 témoins divergents.

**Mesures rapportées sur ce banc, non bloquantes** : erreur sur les combinaisons jamais observées, face au modèle
log-linéaire ; après le changement de monde, nombre d'observations pour récupérer.

## 8. Exigences sur la mémoire

**Origines.** Chaque trace garde son observation, son origine (perçue, émotionnelle, intellectuelle), son contexte
d'écriture et son poids. Une relecture ne la réécrit jamais.

| Événement | État courant | Écriture en mémoire |
|---|---|---|
| lire | inchangé | aucune |
| supposer | copie hypothétique, jetée | aucune |
| répondre | réponse ajoutée, marquée « répondue » | aucune |
| adopter | inchangé | intellectuelle |
| observer (vécu) | observation ajoutée | perçue, et émotionnelle si la valence n'est pas nulle |
| rejouer | inchangé | origine, contexte et poids conservés |

**Valence.** Ce n'est pas une propriété de la trace : c'est sa lecture depuis un contexte, sur toutes les mémoires. Le
contexte désigne ce qui est voulu et à quel niveau ; la valence est l'écart signé entre ce que porte la trace et ce
niveau. La lecture **factuelle** (par défaut) ne lit que le perçu, sans valence ; la lecture **située** lit toutes les
origines depuis un contexte.

**Tests** (exigences bloquantes, sans valeur de succès scientifique).

1. Après des suppositions et des écritures émotionnelles ou intellectuelles, la lecture factuelle est identique au bit
   près.
2. Une observation vécue change la lecture factuelle ; une croyance adoptée change la lecture située et elle seule ; une
   supposition non adoptée ne change ni l'une ni l'autre.
3. Une trace rejouée garde son origine, son contexte et son poids.
4. Sans surpondération de la surprise, sans croyance et à valence symétrique sur un seul attribut voulu à moitié, la
   lecture située redonne les fréquences de la lecture factuelle.
5. Il existe une trace et deux contextes de signes opposés ; la relire sous l'un puis l'autre ne la modifie pas.

## 9. Registre des révisions

| Date | Changement | Remplace | Connu au moment du choix |
|---|---|---|---|
| 2026-12-28 | liste E1-E4, seuils, J, témoin | — | aucun résultat |
| 2026-12-29 | E5 ajouté, observations en flux | E1-E4 seuls | résultats de composant (journal §10.6) |
| 2026-12-30 | items E1 par représentativité, κ = 1,5 | cibles P(F\|v) ≥ 0,7 et P(B\|v) ≤ 0,3 | échec du composant sur l'ancien banc (§10.19, §10.21) |
| 2026-12-30 | E5 : origine des traces | « W n'enregistre que ce qui est arrivé » | — |
| 2026-12-31 | **E1 : borne basse > 0,50 sur S_div et S_conv, items mis en commun** | **80 % de signes corrects sur cibles et témoins, et 22 graines sur 30** | S_div du §10.25 (maximum d'entropie 0,91 ; causes cachées 0,96  ; meilleur candidat 0,67) |
| 2026-12-31 | E1 : la référence est la confirmation | « F et B jugé plus probable que B quand l'indice évoque F et pas B » | séparateur marginal dans le banc (§10.24) |
| 2026-12-31 | un seul réglage de surprise pour E1 à E5 | surprise nulle pour E1, non nulle pour E5 | — |
| 2026-12-31 | valence contextuelle, six événements, tests du §8 | poids par régime (§10.26) | — |
| 2026-12-31 | banc à 8 attributs, K inconnu, dépendances, changement | 5 attributs, 4 causes indépendantes | à 5 attributs, générateur identique au témoin à causes |
| 2026-12-31 | E2 : paramètres propres déclarés ; reste bloquant | — | E2 acquis par construction par le témoin à causes |
| 2026-12-31 | E4 : format en fréquences défini, erreur d'inclusion ; E1 limité au format standard | « l'erreur E1 diminue en fréquences » | tension apparente entre E4 et la référence de confirmation |
| 2026-12-31 | E1 à E4 énoncés sur une distribution stationnaire (§2) ; sur le banc, mesurés juste avant le changement de monde (§7) | non précisé | banc à changement de monde |
| 2026-12-31 | E1 : garde-fou sur les comparaisons sans inclusion | E1 sur la seule question de conjonction | le témoin à causes n'obtient la conjonction que par une règle déclarée |
| 2026-12-31 | E5 : composition établie à la lecture ; chaîne et cycle en contrôles ; critère = effet de distance avec cycle conservé | « juste sur ≥ 80 % des chaînes (provisoire, lecture à définir) » | une table des successions avec recherche de chemin passe chaîne et cycle (journal §15) ; une règle candidate existe pour la distance, non testée |
| 2026-12-31 | §6 : un témoin classique qui tient la liste est admissible | « un critère discriminant est alors à ajouter » | les témoins en ligne (journal §13-§14) |
| 2026-12-31 | séparation exigences / conception ; E4 et E2-E3 reformulés sans terme d'architecture (**à relire**) | version 1 | — |
| 2027-01-01 | **E1 : quatre scores, « oui » et « non » attendus séparés** | borne basse sur les moyennes S_div et S_conv | un « non » presque constant passait (journal §57) |
| 2027-01-01 | **Garde-fou de E1 porté par E4** | comparaisons sans inclusion, par la probabilité | aucun réglage ne tient les deux case par case ; une lecture statique unique ne les réunit pas (journal §57, §58) ; **révision après échec** |

## 10. Points ouverts

- **E5, effet de distance** : le critère ne demande pas au système d'être imparfait ni d'imiter l'erreur pour elle-même ;
  il reflète qu'un jugement situé, construit depuis le seul parcours d'observations vécu (sans oracle global), n'a
  d'autre jauge que l'histoire parcourue. Un système infaillible n'échoue pas par manque d'erreur, mais parce qu'il se
  comporte comme un oracle hors sol plutôt que comme une cognition ancrée dans son flux. Le seuil reste **à relire**.
- **E2** : « cibles » est entendu comme celles de E1 ; la réplicabilité d'une réponse n'est pas dans la liste.
- **Valence** : la façon dont elle module une réponse située n'est pas spécifiée.
- **Sources** du §3 et du §4 : textes intégraux à vérifier.
