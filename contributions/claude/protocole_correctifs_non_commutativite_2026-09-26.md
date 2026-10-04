# Protocole de correction méthodologique — réponse à la contribution Gémini du 26/09

Document écrit **avant tout codage**, à la demande explicite de Bertrand, pour recoupement avec Gémini. Rien de ce qui suit n'est implémenté ; c'est une proposition de protocole à valider.

## 0. Position de départ

La contribution de Gémini identifie 4 angles morts. J'accepte les points 1 et 4 sans réserve, j'accepte le point 3 sur le fond mais je corrige une imprécision dans sa formulation, et j'accepte le point 2 partiellement — avec une proposition de test qui tranche la question plutôt que de simplement relabelliser. Le rôle que je dois tenir dans ce projet (garant épistémologique) m'oblige à vérifier une affirmation de Gémini avant de la reprendre telle quelle, même quand la conclusion générale de la critique est juste — c'est fait au point 3.

---

## 1. Effet d'ordre opérationnel — correction acceptée, avec un point non résolu

**Diagnostic de Gémini, confirmé** : le test `run_order_effect_validation.py` évalue `P(A→B)=‖Π_BΠ_Az₀‖²` à `Δτ=0`. Deux projecteurs orthogonaux quelconques ne commutent presque jamais dans `R^N` ou `C^N` dès que leurs bases propres diffèrent — c'est un fait d'algèbre linéaire triviale, indépendant de toute physique. Le résultat obtenu (écart similaire, voire plus petit, côté hermitien) ne réfute donc rien : il ne teste rien de pertinent. **Je l'avais moi-même signalé à Bertrand dans le tour précédent, avant de recevoir cette contribution** — les deux diagnostics convergent indépendamment, ce qui renforce la confiance dans le correctif proposé plutôt que de le rendre suspect.

**Correctif proposé** :
```
P(A→B; Δτ) = ‖Π_B · U(Δτ) · Π_A z₀‖²,   U(Δτ) = exp(-i W_total Δτ)
P(B→A; Δτ) = ‖Π_A · U(Δτ) · Π_B z₀‖²
```
`W_total = W_att + W_ffn` (le même opérateur déjà utilisé dans `run_kana_validation_trained.py`), `Y=1` par convention (comme dans tous les scripts précédents du projet — pas de nouveau paramètre cosmétique).

**Point que je n'ai pas vu résolu dans la contribution de Gémini, à trancher avant de coder** : quelle grille de `Δτ` ? Choisir une seule valeur arbitraire reproduirait le même défaut de fond (un choix non motivé). Proposition : balayer une grille de `Δτ` couvrant plusieurs périodes de battement naturelles du spectre de `W_total` (même logique que `DT_TOTAL`/`N_SUBSTEPS` dans `run_kana_validation_trained.py`), et rapporter `P(A→B;Δτ)` et `P(B→A;Δτ)` comme fonctions de `Δτ` — pas un seul chiffre — pour éviter de sélectionner après coup le `Δτ` qui « marche ».

**Réserve non résolue, à soumettre à Gémini** : la construction `exp(-iWΔτ)` suppose une dynamique unitaire cohérente (`K_ana=0`) — exactement le régime que Bertrand a mis en pause en attendant le mécanisme de transmission synaptique événementielle. Est-ce cohérent de tester l'effet d'ordre dans un régime dont on a par ailleurs décidé de reporter l'exploration ? Je pense que oui (ce test est indépendant du mécanisme de transmission inter-couches, il porte sur une seule couche), mais je préfère le signaler explicitly plutôt que de trancher seul.

**Point additionnel que je soulève, non traité par Gémini** : la comparaison « vs `bert-tiny` classique » perd une partie de son sens pour cette version corrigée. `HermitianBertLayer` a un générateur `W` et une notion de `Y` **par construction** — c'est natif à l'architecture. Le `bert-tiny` classique n'a **aucune dynamique unitaire dans son fonctionnement réel** — lui appliquer `exp(-iWΔτ)` serait un artifice mathématique complètement étranger à ce que le réseau classique fait réellement. Une comparaison resterait possible **comme contrôle mathématique pur** (deux matrices réelles quelconques soumises à la même construction formelle), mais elle ne testerait plus « est-ce que le BERT classique montre un effet d'ordre dans son propre fonctionnement » (question qui n'a pas de sens pour lui) — seulement « cette construction est-elle générique à n'importe quelle paire de matrices entraînées ». Je propose de le présenter comme tel si on le fait, pas comme une comparaison d'architectures à égalité.

**Coût** : nul en entraînement (pas de gradient, juste diagonalisations + exponentielles de matrices déjà utilisées) — peut être fait en premier, sans risque financier.

---

## 2. Couplage `V=K`/`W₂=W₁ᵀ` — accepté partiellement, avec un test qui tranche plutôt qu'une relecture

**Ce que Gémini reproche** : avoir qualifié le gain de performance de « régularisation implicite, mécanisme non élucidé » alors que les poids pré-entraînés ont une inertie considérable (20 époques ne suffisent pas à un déplacement géométrique visible), et que la fonction du terme n'est peut-être pas de faire converger `V` vers `K` mais de stabiliser une dynamique non normale déjà identifiée le 2026-09-20 (l'assemblage complet n'était pas automatiquement monotone par composition).

**Accord partiel** : le fait numérique que j'ai rapporté (`‖V-K‖` quasi inchangé) reste correct et n'est pas remis en cause — ce qui est en jeu, c'est l'interprétation. Une force de rappel peut stabiliser une dynamique de gradient **sans que les poids atteignent la cible** (cas connu en optimisation régularisée, ex. weight decay) — l'hypothèse de Gémini est donc plausible, mais telle qu'énoncée elle n'est pas encore **distinguée** de « pure régularisation générique sans rapport avec la normalité » : les deux hypothèses prédisent le même résultat observé (gain de performance, poids peu bougés) si on ne mesure que `‖V-K‖`.

**Test proposé pour trancher, plutôt que d'accepter la relecture sur la base de sa seule plausibilité** : mesurer un indicateur de non-normalité de l'opérateur composite (`‖W_totalW_total† - W_total†W_total‖_F`, ou le ratio valeur singulière max / rayon spectral — indicateur standard de croissance transitoire non normale) à intervalles réguliers pendant le bootstrap et le fine-tuning, **avec et sans** `gamma_hopfield`. Si l'hypothèse de Gémini est juste, cet indicateur doit être mesurablement plus bas (dynamique plus stable) avec le couplage actif, même si `‖V-K‖` ne bouge pas. Si l'indicateur ne diffère pas non plus, l'hypothèse de la stabilisation non normale n'est pas mieux soutenue que « régularisation générique » — un résultat honnête dans les deux cas.

**Seuil à fixer avant de lancer** (à discuter) : réduction relative d'au moins X% de l'indicateur de non-normalité moyen sur l'entraînement, X à convenir — proposition initiale 20%, sans engagement.

**Coût** : faible — ce diagnostic peut être ajouté comme mesure supplémentaire à un entraînement déjà prévu (point 4 ci-dessous), pas besoin d'un run dédié séparé.

---

## 3. Signal `a_rel(t)` — accord sur le fond, correction d'une imprécision de la contribution

**Ce que Gémini avance, à vérifier avant de reprendre** : *« a_rel est une accélération (dérivée seconde d'énergie via Ehrenfest, `d⟨W_att⟩/dt`) »*. **Cette phrase se contredit elle-même** — `d⟨W_att⟩/dt` est une **dérivée première** de la valeur moyenne de `W_att` (ce qui est exactement ce que j'avais démontré et vérifié numériquement le 2026-09-22, à 0,000000% d'erreur), pas une dérivée seconde, et `⟨W_att⟩` n'est pas « l'énergie » du système (l'énergie serait plutôt liée à `⟨W_total⟩`). Je corrige cette formulation avant de la propager dans la suite du travail — ce n'est pas un point mineur, « accélération » et « vitesse » n'ont pas la même interprétation physique pour la suite du raisonnement (rectification d'enveloppe, notamment).

**Ce qui reste vrai malgré cette imprécision, et que j'accepte pleinement** : `a_rel(t)` est une quantité **signée**, qui oscille naturellement autour de zéro dans un système quasi périodique — appliquer une loi de puissance scalaire brute (`K0·a_rel(t)^γ`, ou même `K0·|a_rel(t)|^γ` tel que je l'avais fait) sans traitement d'enveloppe revient à réagir au bruit d'oscillation plutôt qu'à une intensification réelle du couplage. C'est bien une erreur de traitement du signal, indépendante de la question dérivée première/seconde.

**Correctif proposé** : remplacer `|a_rel(t)|` brut par une **enveloppe** — une moyenne quadratique glissante (RMS) sur une fenêtre couvrant plusieurs périodes d'oscillation rapide déjà caractérisées (période la plus rapide mesurée : `~0,255`, cf. session du 2026-09-22), analogue à une démodulation d'enveloppe en traitement du signal. `λ_saut(t) = K0 · enveloppe(t)^γ`, l'enveloppe ne réagissant qu'à une intensification réelle du régime oscillatoire, pas à chaque passage par zéro.

**Reste ouvert** : ce signal reste de toute façon rattaché au volet `K_ana` en pause — je ne propose pas de le tester maintenant, seulement de corriger la spécification pour quand ce volet reprendra (après le mécanisme de transmission synaptique, point 3 de Gémini également, cf. ci-dessous).

**Coût** : nul dans l'immédiat (pas de run prévu tant que le volet `K_ana` reste en pause).

---

## 4. Tête de classification aveugle à la partie imaginaire — accepté, hypothèse forte et directement testable

**Diagnostic de Gémini, que je n'avais pas soulevé moi-même et qui me semble le point le plus solide de la contribution** : `ClassificationHead` ne lit que `out_real[:,0,:]` — la partie imaginaire ne reçoit donc, pendant tout le fine-tuning SST-2, **aucun signal de tâche direct**. Elle n'est entraînée que par le bootstrap (`L_état`/`L_attention`, eux-mêmes très majoritairement portés par la fidélité au maître réel) et, si actif, par le couplage Hopfield. Rien ne pousse la partie imaginaire à devenir *utile* pour la tâche elle-même. C'est une explication mécanique directe, et plus économique, de la sous-performance à faible échantillon que toutes les pistes explorées jusqu'ici (biais d'ordre, notamment, qu'on vient d'écarter).

**Correctif proposé** : tête de classification lisant **les deux parties** — proposition la plus simple : concaténer `[out_real[:,0,:], out_imag[:,0,:]]` avant le pooler (double la dimension d'entrée du pooler, `2×D_MODEL→D_MODEL`, changement d'architecture minimal, pas de nouvelle hypothèse physique). Alternative plus « hermitienne » : lire le module `|z|=√(re²+im²)` par dimension — je n'ai pas de préférence tranchée, à discuter.

**Protocole de test** : rejouer le protocole multi-seed déjà existant (mêmes graines `BACKBONE_SEEDS`/`HEAD_SEEDS`, même seuil de Welch pré-enregistré) avec cette seule modification, **isolée du couplage Hopfield** dans un premier temps (pour ne pas mélanger deux corrections dans un seul run et perdre l'attribution causale) — donc un run supplémentaire, pas une modification du run déjà fait. Si le temps/budget le permet ensuite, tester la combinaison des deux correctifs (tête bicanale + couplage Hopfield) dans un second temps seulement.

**Coût** : un run multi-seed complet (~35-40 min mesuré précédemment) — le plus coûteux des quatre corrections. Je propose de le faire **en dernier**, après les points 1 et 3 (gratuits) et après avoir décidé du sort du point 2 (qui peut être mesuré gratuitement en piggyback sur ce même run, cf. ci-dessus).

---

## Séquencement proposé, par coût croissant

1. **Effet d'ordre corrigé avec évolution unitaire** (point 1) — gratuit, aucun entraînement. À faire en premier.
2. **Correction de la spécification `a_rel`/enveloppe** (point 3) — gratuit, documentation seulement, pas de run tant que `K_ana` reste en pause.
3. **Un seul run multi-seed** avec tête bicanale (point 4) **et** diagnostic de non-normalité activé en parallèle (point 2, piggyback gratuit sur ce même run) — un seul coût de calcul pour trancher deux questions à la fois, sans mélanger les corrections elles-mêmes dans l'architecture testée.
4. Selon le résultat de 3 : éventuellement un run combiné tête bicanale + couplage Hopfield, seulement si les deux se montrent bénéfiques séparément.

---

## Addendum — remarque de Bertrand (2026-09-26, après feu vert sur le rang 1/sous-espace dégénéré) : il manque la relaxation

**Constat de Bertrand, juste** : le correctif du point 1 (validé par Gémini, cf. ci-dessus) fait toujours évoluer `Π_Az₀` sous `U(Δτ)=exp(-iW_totalΔτ)` — une évolution **unitaire pure**, `K_ana=0` implicite. Rien ne force le système à réellement « payer » l'effondrement de `A` avant que `B` ne soit mesuré : la cohérence de phase reste intégralement disponible tout du long. Ce n'est donc toujours pas un test de l'effet d'ordre *tel qu'il apparaîtrait dans un système qui a réellement décohéré* — c'est une interférence pure, pas un effet d'ordre au sens de la mesure physique.

**Proposition de Bertrand, à protocoliser** : moduler `K_ana` pendant l'intervalle de relaxation entre les deux mesures, et tracer `ΔP(K_ana)=|P(A→B)-P(B→A)|` en fonction de `K_ana`. Prédiction issue de la théorie des systèmes quantiques ouverts (Lindblad/trajectoires quantiques) : `ΔP` devrait être nul à `K_ana=0` (interférence pure, réversible, pas d'« effet d'ordre » au sens cognitif — juste des oscillations de Rabi), passer par un maximum à `K_ana` modéré (le régime où la brisure de symétrie sur `A` est actée mais où une susceptibilité de phase résiduelle permet encore à `B→A` d'explorer un bassin différent), puis retomber vers zéro à `K_ana≫1` (gel de Zénon classique — la dissipation détruit l'interférence si vite que les probabilités deviennent de simples fréquences classiques, `P(A→B)=P(B|A)P(A)=P(B→A)`). Si cette forme en cloche est observée, c'est un test de falsifiabilité direct de la thèse du manuscrit (la non-commutativité cognitive est une propriété de l'interstice quantique/dissipatif, pas du régime classique).

**Construction proposée, en réutilisant l'infrastructure déjà bâtie et validée dans ce projet** (pas de nouveau formalisme de dissipateur de Lindblad à coder — le harnais de trajectoires quantiques à sauts de Poisson existe déjà, cf. `run_n_basin_endogenous_kana.py`, `run_kana_validation_trained.py`) :

1. `z₀` → projection exacte sur `A` (`Π_Az₀`, collapse de Born déjà acté, comme avant).
2. **Relaxation** : évolution par petits pas `U(dt_small)=exp(-iW_total·dt_small)`, avec à chaque pas une probabilité `1-exp(-K_ana·dt_small)` de subir un événement de collapse (tirage de Born, projection sur une base de mesure de l'environnement — **point ouvert, à trancher avant de coder**, cf. ci-dessous), pendant une durée totale `Δτ_relax` (elle-même à fixer — un multiple de `1/K_ana` pour rester cohérent avec l'échelle physique du problème, pas une constante fixe indépendante de `K_ana`).
3. Mesure de `B` (recouvrement avec `u_max`) sur l'état final.
4. Répéter sur `M` trajectoires, moyenner → `P(A→B; K_ana)`. Même chose pour `B→A`.
5. Balayer `K_ana` sur une grille pré-enregistrée (proposition : `{0, 0.5, 1, 2, 5, 10}`, cohérent avec les grilles déjà utilisées dans les scripts `K_ana` précédents).

**Points tranchés par Bertrand (2026-09-26), avant tout codage** :
- **Base de mesure de l'environnement pendant la relaxation** : base propre de `W_total`, sans hésiter — représente la dérive/relaxation naturelle du paysage sans induire d'effet Zénon artificiel sur `A`/`B` elles-mêmes.
- **`Δτ_relax`** : **fixe** (`2,0`, l'ordre d'une période de battement), identique pour toutes les valeurs de `K_ana` — correction méthodologique impérative de Bertrand : le faire varier en `5/K_ana` confondrait le temps d'évolution unitaire et le taux de dissipation. C'est ce temps fixe qui laisse `K_ana·Δτ` balayer naturellement du sous-critique (`≪1`) au sur-critique (`≫1`).
- **`M=200`** trajectoires par point de grille — validé tel quel.

**Implémenté** : `scripts/run_order_effect_kana_sweep.py`. Test de bon fonctionnement à petite échelle effectué avant le run complet (coût confirmé raisonnable, ~14s pour une passe très réduite) — run complet (`N_SENTENCES=3`, grille `K_ana∈{0; 0,5; 1; 2; 5; 10}`, `M=200`) lancé, résultat à suivre.

---

**Rien n'est lancé.** J'attends votre retour et celui de Gémini sur ce document avant tout codage.
