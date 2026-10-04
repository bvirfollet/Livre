# Annexe — Formalisation de l'isomorphisme Chladni–Hopfield complexe

## A.1 Deux objets distincts : structure et dynamique

Avant d'entrer dans la formalisation, il est nécessaire de distinguer deux
niveaux de description qui coexistent dans le manuscrit et qui servent des
objectifs conceptuels différents.

**La matrice de poids M = R + iI** est une description *structurelle* de ce
qu'est un réseau cognitif complexe. La partie réelle $R$ encode les faits
mémorisés — les associations stables entre concepts, issues de l'expérience.
La partie imaginaire $I$ encode l'*interprétation du réel* — la façon dont
le réseau colore, relie et donne sens aux faits stockés. Cette décomposition
n'est pas une convention mathématique arbitraire : elle reflète une ontologie
de la mémoire dans laquelle le fait brut et son interprétation sont coprésents
dans chaque souvenir, mais de nature différente.

$M$ est une définition *statique* de la structure du réseau. Elle ne dépend
d'aucun paramètre temporel ou dissipatif — elle décrit ce qu'est le réseau,
pas comment il évolue.

**L'opérateur effectif $H_\text{eff} = H_0 - i\lambda K_\text{ana}$** est une
description *dynamique* de comment le réseau évolue dans le temps. Dans le
cas d'un réseau à nœuds hermitiens, l'évolution hamiltonienne pure $H_0$
maintient le système en superposition quantique — le régime de la pensée
analogique, des associations libres, de l'intrication conceptuelle. Le terme
dissipatif $-i\lambda K_\text{ana}$ module progressivement cette évolution
vers un régime classique linéaire — la pensée causale, séquentielle,
déterministe. $K_\text{ana}$ est ainsi le paramètre de la *transition cognitive
quantique→classique*, et $\lambda$ en mesure l'intensité à un instant donné.

Ces deux objets décrivent deux aspects complémentaires de la cognition :
M dit *ce que le réseau est*, $H_\text{eff}$ dit *comment il pense*.
L'isomorphisme Chladni–Hopfield développé dans cette annexe concerne
principalement le premier niveau — la structure de M et les formes stables
qu'elle engendre.

**Note sur les simulations numériques :** dans les scripts d'exploration
associés à cette annexe, un paramètre de déformation $\alpha$ a été introduit
pour faire varier continûment la matrice $M$ et observer le mouvement des
surfaces nodales. Ce paramètre est un artifice de simulation sans signification
physique propre — il ne doit pas être confondu avec le $\lambda$ de $H_\text{eff}$.
La définition canonique reste $M = R + iI$.

---

## A.2 Convention et structure du réseau

Le réseau de Hopfield complexe est défini par la matrice de poids

$$M = R + iI$$

où $R$ et $I$ sont des matrices réelles symétriques de dimension $N \times N$.
Les nœuds du réseau sont des vecteurs d'état *réels* $s \in \mathbb{R}^N$,
tandis que la matrice de poids $M$ est *complexe symétrique* (au sens
$M^T = M$, non hermitienne en général).

Cette convention — nœuds réels, liens complexes — est la plus naturelle
pour l'analogie Chladni : le champ de déplacement d'une plaque physique
$\phi(\mathbf{x})$ est réel, et ses lignes nodales sont des zéros d'une
fonction réelle. Les surfaces nodales du réseau vivent dans le même type
d'espace.

Pour $s \in \mathbb{R}^N$, la fonction d'énergie se décompose exactement :

$$E(s) = -\tfrac{1}{2}\, s^T M\, s
= \underbrace{-\tfrac{1}{2}\, s^T R\, s}_{\text{Re}(E)}
\;+\; i\underbrace{\left(-\tfrac{1}{2}\, s^T I\, s\right)}_{\text{Im}(E)}$$

La **surface nodale** est définie par $\{\,s : \text{Re}(E(s)) = 0\,\}$ —
l'analogue direct des lignes nodales de Chladni. La partie imaginaire,
portée par $I$, rend les vecteurs propres de $M$ complexes : c'est elle
qui introduit la rotation de phase des modes et la richesse géométrique
des discriminants de tangence.

---

## A.3 L'isomorphisme formel

La correspondance entre la dynamique d'une plaque de Chladni et le paysage
énergétique d'un réseau de Hopfield complexe est la suivante :

| Plaque de Chladni | Réseau de Hopfield complexe |
|---|---|
| Fréquence d'excitation $\omega$ | Paramètre de déformation $\alpha$ (simulation) |
| Mode propre $\phi_{mn}(\mathbf{x})$ | Vecteur propre $\mathbf{e}_k$ de $M$ |
| Figure de Chladni — lignes nodales $\phi_{mn} = 0$ | Surface nodale $\text{Re}(E_k) = 0$ |
| Équation de Kirchhoff $\nabla^4 \phi = \kappa^4 \phi$ | Équation aux vp $M\mathbf{e}_k = \mu_k \mathbf{e}_k$ |
| Point de selle — dégénérescence de deux modes | Tangence de deux coniques nodales |
| Saut topologique à $\omega_c$ | Zéro du discriminant $\det(Q_i + tQ_j) = 0$ |
| Géométrie de la plaque | Structure de $I$ — l'interprétation du réel |
| Tenseur de friction $\Gamma$ | Terme dissipatif $-i\lambda K_\text{ana}$ dans $H_\text{eff}$ |

**Résultat central :** les sauts topologiques des surfaces nodales sont gouvernés
par la condition de tangence

$$\det\bigl(Q_i + t \cdot Q_j\bigr) = 0
\quad \text{pour } t \in \mathbb{R}$$

où $Q_k$ est la matrice $2\times 2$ de la forme quadratique $\text{Re}(E_k)$
dans le sous-espace naturel des modes $i$ et $j$. Cette condition dépend des
**vecteurs propres** $\mathbf{e}_k$ — la *forme* des modes — et non seulement
des valeurs propres $\mu_k$ — leur *fréquence*. C'est l'analogue exact du fait
que le saut topologique d'une figure de Chladni dépend de la géométrie de la
figure, pas uniquement de la fréquence d'excitation.

---

## A.4 Deux types d'événements topologiques

L'analyse numérique pour $N=4$ (6 paires de modes) révèle deux types
d'événements distincts :

**Type I — Tangence** (zéros du discriminant)
Les surfaces nodales de deux modes se touchent puis se séparent
orthogonalement. C'est un saut topologique strict — le nombre de composantes
connexes change discontinûment. Dans le cadre cognitif, c'est le *moment du
choix* : le réseau bascule entre deux attracteurs, deux interprétations
incompatibles du même stimulus.

**Type II — Réorientation** (inflexions majeures, sans passage par zéro)
Le sous-espace naturel des deux modes pivote brusquement sans que la
topologie des surfaces nodales change. Dans le cadre cognitif, c'est une
*reconfiguration de contexte* : le cadre interprétatif se déplace sans
que l'attracteur dominant change. Sur une plaque physique, cela
correspondrait à une rotation de la figure de Chladni sans modification
du nombre de ses lignes.

---

## A.5 Universalité des modes de résonance et archétypes

La conséquence théorique la plus significative de cet isomorphisme
concerne l'*universalité* des modes de résonance cognitifs.

Sur une plaque de Chladni, les figures qui apparaissent ne dépendent que
de deux paramètres : la géométrie de la plaque et le mode d'excitation.
Elles ne dépendent pas du *contenu* de la vibration — un archet de violon
et une voix humaine peuvent produire la même figure si leur fréquence
coïncide avec un mode propre de la plaque.

Dans le réseau de Hopfield complexe, les surfaces nodales — et donc les
attracteurs, les frontières entre bassins, les moments du choix — dépendent
de deux paramètres analogues : la *taille du réseau* $N$ et la *structure
de $I$* (la façon dont le réseau interprète le réel). Elles ne dépendent
pas du contenu spécifique des mémoires stockées dans $R$.

**Les archétypes psychologiques, dans cette lecture, sont les figures de
Chladni du réseau cognitif humain.** Ils émergent spontanément dès que le
réseau acquiert une composante interprétative non nulle ($I \neq 0$), ils
sont déterminés par la structure du réseau plutôt que par son contenu, et
ils ont une universalité de fait — non pas parce qu'ils seraient innés au
sens génétique, mais parce qu'ils sont les modes propres d'une architecture
cognitive partagée.

Cette universalité est de même nature que celle des modes propres d'un
instrument de musique : la forme des harmoniques d'un violon n'est pas
inscrite dans le bois, elle émerge de la géométrie de l'instrument. De même,
les modes de résonance cognitifs ne sont pas inscrits dans les souvenirs
individuels — ils émergent de la géométrie du réseau qui les héberge.

---

## A.6 Q_i et Q_j : une analogie par l'expérience humaine

$Q_k$ est la matrice de la forme quadratique de $\text{Re}(E_k)$ dans le
plan des deux modes considérés. Elle encode la *courbure locale* du paysage
énergétique du mode $k$ — sa façon d'organiser l'espace des états autour
de lui, de définir ce qui est proche et ce qui est lointain, central ou
périphérique.

Une analogie humaine directe : $Q_k$ est la **grille de lecture du monde**
d'un individu ou d'un état intérieur. Deux personnes qui regardent la même
situation ont chacune leur propre $Q_k$ — leur propre façon de courber
l'espace des significations, de percevoir ce qui est essentiel et ce qui est
accessoire.

La valeur du discriminant $\det(Q_i + tQ_j)$ décrit alors la *relation
géométrique entre deux grilles de lecture* :

**disc > 0 — grilles sécantes**
Les deux interprétations ont des zones de recouvrement réel. Un terrain
commun existe. La conversation peut avoir lieu, les perspectives peuvent
se nourrir mutuellement sans se confondre.

**disc = 0 — grilles tangentes (point de tangence)**
Il n'existe plus qu'un seul point de contact — un instant de compréhension
mutuelle maximale mais fragile. Tout peut basculer : vers la fusion des
perspectives, ou vers leur séparation définitive. C'est le $\lambda_c$
de l'échange humain — le moment suspendu où une conversation peut tout
changer ou se refermer définitivement.

**disc < 0 — grilles disjointes**
Les deux grilles de lecture ne se touchent plus. Chaque interprétation
vit dans son propre espace sans intersection possible. L'incompréhension
n'est pas un malentendu corrigible — c'est une incompatibilité géométrique.

Ce que cette analogie révèle, c'est que la capacité de deux individus à
communiquer ne dépend pas primarily de leur niveau de connaissance ou
d'expérience — les valeurs propres $\mu_k$, les "fréquences" — mais de la
*forme* de leur pensée, de la géométrie de leur façon d'interpréter le réel
— les vecteurs propres $\mathbf{e}_k$. Deux personnes très différentes en
termes de culture peuvent se comprendre instantanément si leurs $Q_k$ sont
géométriquement compatibles. Deux personnes au même niveau de formation
peuvent rester imperméables l'une à l'autre si leurs formes de pensée sont
orthogonales.

Le résultat central de cette annexe — que les sauts topologiques dépendent
des vecteurs propres plutôt que des valeurs propres — a donc une traduction
humaine immédiate : ce qui détermine les moments de basculement dans une
relation, une conversation, une rencontre, c'est la géométrie des pensées
en présence, pas leur contenu.

---

## A.7 Cohérence avec les autres niveaux du cadre

L'isomorphisme Chladni–Hopfield s'articule avec les deux autres niveaux
formels du manuscrit de la façon suivante :

**Niveau M = R + iI (structure)**
Les modes propres de $M$ sont les résonances naturelles de la mémoire
complexe. Les surfaces nodales délimitent les domaines d'attraction —
les *territoires sémantiques* stables du réseau. Les archétypes
correspondent aux modes de basse fréquence (grandes figures nodales,
peu de lignes de séparation).

**Niveau $H_\text{eff}$ (dynamique)**
Le paramètre $\lambda K_\text{ana}$ module la profondeur des attracteurs
identifiés au niveau précédent. Un $\lambda$ élevé aplatit le paysage
énergétique (pensée quantique, superposition entre attracteurs), un $\lambda$
faible le creuse (pensée classique, engagement dans un attracteur unique).
Les sauts topologiques de Type I correspondent aux bifurcations de la
courbe en S de $S_\text{eff}(\lambda)$ décrite au §5.

**Niveau BERT hermitien (implémentation)**
Les têtes d'attention d'un transformeur hermitien constituent une
réalisation du même cadre dans un espace de grande dimension. Les modes
propres de la matrice d'attention sont l'analogue des modes propres de $M$ ;
la convergence des résultats empiriques sur BERT hermitien avec les
prédictions du manuscrit indique que l'isomorphisme Chladni–Hopfield
capture une structure effective et non un artefact du modèle de
petite dimension.
