# Diagonale de W : tester l'utilité des fréquences propres

Référence : avenant de définitions (cadrage v5), sections 4 et 11. Fait suite aux tests du 4 novembre sur le masque diag(Im W) = 0 (r = 0, 1, 2).

## 1. Pourquoi ce nouveau test

**Ce qui est acquis :**
- asym_r (I réelle antisymétrique) donne la diagonale nulle par structure, sans masque ni perte de performance. Elle est identique au masque graine par graine, à r = 2 et à r = 1.
- asym_c est exclue, car elle n'est pas conservative.
- La diagonale libre dérive sur certaines graines, et la perte d'entraînement ne le voit pas.

**La limite de ces tests :** la tâche ABCD est statique. Rien n'y gagne à ce qu'un nœud tourne sur lui-même. Elle ne peut donc que **pénaliser** une diagonale non nulle, jamais la **récompenser**. On a mesuré le coût de la diagonale, pas son utilité possible.

**L'hypothèse :** dans la convention d'un réseau d'oscillateurs (ψ' = Wψ), la partie imaginaire de la diagonale est la **fréquence propre** de chaque nœud. Chez Kuramoto, la diversité des fréquences propres est ce qui rend la synchronisation sélective, partielle et à seuil. Sans elle, il n'y a ni accord en fréquence ni transition.

**Avant tout :** vérifier la convention du script, et le noter dans le compte rendu. Avec ψ' = Wψ, la précession est portée par Im(diag). Avec iψ' = Hψ, elle est portée par Re(diag). La suite parle de la diagonale **qui fait tourner la phase**, quelle que soit la convention.

## 2. La forme à tester : séparer la diagonale de la mémoire

Ne pas libérer la diagonale de W. L'écrire à part :

**H = Ω + W**

- **Ω, diagonale :** les fréquences propres, le « tempérament » de chaque nœud. Elle est bornée (|ω_i| ≤ ω_max) et n'apprend que lentement, ou pas du tout. Elle pourra plus tard relever de la mémoire lente du 9.
- **W, la mémoire de Hebb :** R symétrique réelle à diagonale nulle, et I antisymétrique réelle (asym_r). La diagonale est nulle par structure.

On garde ainsi la règle de Hebb (une mémoire ne s'auto-entretient pas), et chaque nœud reçoit son propre rythme.

## 3. Les variantes

Les cinq variantes utilisent les mêmes graines.

| Code | Diagonale qui fait tourner la phase | Rôle |
| --- | --- | --- |
| V0 masque | Ω = 0 | référence actuelle |
| V1 libre | diagonale imaginaire pure dans W, non bornée, au taux normal (définition des tests du 4 novembre) | témoin de dérive |
| V2 Ω fixe | Ω tirée une fois, dispersion σ_ω, gelée | effet de la seule diversité |
| V2u Ω uniforme | ω_k = ω̄ identique pour les 4 motifs, ω̄ tiré dans la même plage, gelée | contrôle de dispersion (section 11.3) |
| V3 Ω lente | Ω initialisée comme V2, pas d'apprentissage 10 à 100 fois plus petit que W, bornée | effet d'un tempérament appris |

## 4. Les tests

### Test A — non-régression sur ABCD

- **Montage :** reprendre ABCD à r = 2,0 et r = 1,0, avec le même script.
- **Prédiction :** V2 et V3 sont égales à V0, ou légèrement moins bonnes ; V1 dérive sur certaines graines.
- **Échec de l'hypothèse :** V2 ou V3 très en dessous de V0. Ω coûte alors trop cher sur les tâches statiques.

### Test B — le rythme (test principal, version 2)

**Correction de la version 1, d'après la relecture de l'instance CLI.** Le test du sens de rotation ne départageait rien. Le sens est une information d'**ordre**, et l'ordre est déjà porté par la partie antisymétrique I : inverser le sens revient à changer le signe de I. V0 devait donc réussir. Un tempérament apporte un **rythme**, pas une orientation. Le test doit porter sur une information temporelle, non ordinale.

- **Montage B1, deux vitesses :** la même séquence de 4 positions, présentée à deux périodes différentes (rapport 1,5). Le réseau étiquette « lente » ou « rapide ».
- **Montage B2, période juste :** un motif ne doit être reconnu que s'il est présenté à la période P*. Les périodes 0,67·P* et 1,5·P* doivent être rejetées.
- **Contrôles obligatoires :**
    - **même durée totale et même énergie injectée :** la version rapide répète la séquence plus de fois, et les amplitudes sont normalisées. Sinon, la durée ou l'énergie suffit à répondre ;
    - **intervalles mélangés :** même période moyenne, mais des intervalles tirés au hasard. Le taux doit chuter.
- **Prédiction, prudente :** une matrice I antisymétrique réelle a déjà des valeurs propres imaginaires, donc des modes collectifs qui oscillent. V0 a donc lui aussi des fréquences internes, mais apprises et collectives. Le test répond ainsi à une question précise : **les fréquences collectives apprises suffisent-elles, ou faut-il une dispersion de fréquences propres par nœud ?**
    - **si V2/V3 battent V0 :** la dispersion des tempéraments sert à sélectionner un rythme ;
    - **si V0 égale V2/V3 :** les modes de I suffisent, et Ω n'est pas nécessaire pour cette tâche.
- **Ancien test de rotation :** retiré (voir section 10). La lecture par puissance moyenne ne contient aucune information d'ordre, et l'ordre porté par I est déjà établi sur ABCD.

### Test C — la sélectivité en fréquence (accord)

- **Montage :** exciter le réseau par un signal à la fréquence ω_ext, sans apprentissage. Balayer ω_ext et l'amplitude du forçage, et mesurer la fraction de nœuds verrouillés (une différence de phase stable avec le forçage).
- **Prédiction :**
    - V0 : tous les nœuds répondent de la même façon, sans sélectivité ;
    - V2 : on voit des zones d'accrochage en forme de langues (langues d'Arnold), où seuls les nœuds accordés se verrouillent.
- **Sortie :** une carte de la fraction verrouillée en fonction de ω_ext et de l'amplitude.

### Test D — la transition de Kuramoto

- **Montage :** sans apprentissage, faire varier un couplage global K et mesurer le paramètre d'ordre R(K) = |moyenne des e^{iθ}|.
- **Prédiction :**
    - V0 : R est proche de 1 dès que K est petit, sans transition ;
    - V2 : transition nette à un seuil K_c qui croît avec σ_ω.
- **Lien avec le manuscrit :** relever K_c et la pente de la courbe en S au point d'inflexion. On pourra comparer avec λ₀ (courbe en S de S_eff).

**Note sur C et D :** ces tests valident l'outil (Ω fait-il ce que la physique de Kuramoto prévoit ?), pas l'utilité de Ω pour le projet. L'utilité ne se mesure qu'en A et en B.

## 5. Seuils fixés avant le lancement

| Test | Critère de réussite pour V2/V3 |
| --- | --- |
| A (non-régression) | baisse moyenne ≤ 0,05 par rapport à V0, et aucune graine sous 0,70 |

Avec 8 graines positives sur 10, p ≈ 0,055 : ce n'est pas suffisant, et le résultat est déclaré « non concluant ». Les seuils du test B sont ceux de la section 9.5 (4 classes).

## 6. Méthode

- **Graines :**
    - au moins 10 graines appariées par variante (mêmes graines d'initialisation **et** de données) ;
    - varier aussi les graines des données : les 4 graines d'asym_r donnaient des résultats identiques, ce qui empêche d'estimer sa variance ;
    - **proposition de perturbation des formes, réglée par la graine de données :**
        - un décalage de ±1 case en position ;
        - une échelle de ±10 % ;
        - un bruit d'amplitude de 5 % à l'entrée ;
        - pour B, une gigue de ±5 % sur les instants de présentation.

      Ces perturbations sont à valider d'abord sur V0 : elles ne doivent pas faire tomber ABCD à r = 2 sous 0,85. Sinon, les réduire.
- **Statistique :** un test des signes, ou un test de Student apparié, sur les différences par graine entre V2/V3 et V0.
- **Suivi pendant l'entraînement :** relever le critère d'évaluation (taux ABCD, ou taux de sens pour B) sur un petit lot gelé, en plus de la perte. Deux fois déjà, la perte n'a pas vu l'échec.
- **Diagnostics à archiver :** |ω_i| maximal, auto-couplage de W, écart à l'hermiticité, et divergences éventuelles de la perte.
- **Ordre conseillé :** C et D d'abord (rapides, sans apprentissage : ils vérifient que Ω fait ce qu'on croit), puis A, puis B.

## 7. Ce que l'on conclura

| Résultat | Conclusion |
| --- | --- |
| Ω gagne sur B, égalité sur A | adopter H = Ω + W : la mémoire à diagonale nulle et le tempérament à part |
| Ω gagne sur B et coûte sur A | garder Ω avec une dispersion plus faible, et chercher le compromis σ_ω |
| Ω ne gagne nulle part (V0 égale V2/V3 en B) | les modes collectifs de I suffisent : la diagonale nulle était la bonne idée, et on peut la clore |
| V1 égale V3 sans dériver | la borne et le taux lent ne sont pas nécessaires (c'est tout ce qui distingue V1 de V3) |

## 8. Tâche indépendante, à faire aussi

À r = 1,0, identifier les paires de lettres que le réseau confond dans ABCD. On saura si le palier de 0,65 vient de la perte de flux (fuites entre motifs qui se recouvrent) ou de l'évaluation.

## 9. Avenant v3 (4 novembre, soir) : définitions pour coder le test B

Fait suite au compte rendu C/D de l'instance CLI. C et D passent tous leurs critères (K_c/σ ≈ 1,6, conforme à Kuramoto) : l'outil Ω est validé. Les points ci-dessous remplacent la partie « Test B » de la section 4 là où ils diffèrent.

### 9.1 Classes : dépasser le budget de fréquences de V0

- Une I réelle antisymétrique 4 × 4 n'a que deux fréquences collectives (±iω₁, ±iω₂). Deux classes ne départagent donc rien.
- **Test principal B4 :** la même séquence A→B→C→D en boucle, à **4 vitesses** (périodes en progression géométrique de raison q, fixée au 9.2). Quatre classes équilibrées, hasard = 0,25.
- **Témoin B2v :** 2 vitesses. V0 doit y réussir ; c'est la confirmation de la logique du budget.
- L'ancienne tâche « période juste contre deux rejetées » est abandonnée (déséquilibrée).

### 9.2 Garde-fou de faisabilité (avant tout apprentissage)

- Mesurer la largeur de résonance des modes de V0, sans apprentissage : réponse en puissance en fonction de la période de forçage, et facteur de qualité Q.
- Choisir q pour que deux périodes voisines soient séparées d'au moins deux demi-largeurs de résonance.
- Si c'est impossible avec le terme −z, remplacer −z par −γz avec γ réduit **pour toutes les variantes à l'identique**, jusqu'à Q ≥ 5. Consigner γ et Q.

### 9.3 Lecture de l'étiquette

- **Observable :** pour chaque motif mémorisé k, la puissance moyenne projetée P_k = ⟨|⟨ξ_k|z(t)⟩|²⟩, moyennée sur une fenêtre fixe après un transitoire (fenêtres identiques pour toutes les variantes, à fixer avant le lancement).
- **Classifieur :** une couche linéaire 4 → 4 (P → logits des classes), apprise conjointement. Elle est la même pour toutes les variantes, pour que la capacité de lecture soit identique : seule la dynamique diffère.
- Ne pas lire les nœuds un par un. Sinon V2 gagnerait par la seule richesse des caractéristiques (effet réservoir), et non par l'accord.

### 9.4 Apprentissage

- **Perte :** entropie croisée sur les logits.
- **Variables apprises :**
    - V0 et V2 : les coefficients a de la mémoire (R, I) et le classifieur ; Ω gelée pour V2 ;
    - V3 : en plus, Ω, avec un pas 20 fois plus petit et la borne |ω_i| ≤ ω_max ;
    - V1 : la diagonale libre dans W.
- **Budget :** le même nombre d'époques pour tous (200 proposé), sans arrêt anticipé. Relever l'exactitude équilibrée sur un lot gelé toutes les 10 époques.

### 9.5 Seuils (adaptés à 4 classes, fixés avant le lancement)

| Test | Critère |
| --- | --- |
| B4 : V2/V3 battent V0 | exactitude équilibrée moyenne ≥ 0,70, écart à V0 ≥ 0,15, au moins 9 graines positives sur 10 (test des signes unilatéral, p ≈ 0,011) |
| B4 : égalité | \|écart\| < 0,05 sur la moyenne : les modes collectifs de I suffisent |
| B2v témoin | V0 ≥ 0,85 |
| Contrôle « intervalles mélangés » | toutes variantes ≤ 0,35 sur B4 |
| A (non-régression) | inchangé : baisse moyenne ≤ 0,05, aucune graine sous 0,70 |

Tout autre cas est déclaré « non concluant ». On utilise 10 graines appariées (initialisation et données), avec les perturbations de la section 6.

### 9.6 Archivage

Les résultats C/D et leur script sont à archiver dans le dépôt (scripts/ et docs/results/, commit `experiment(...)`), avec la mention qu'il s'agit d'oscillateurs de Stuart-Landau en champ moyen, et non de la mémoire apprise.

## 10. Avenant v4 : forme de Ω et paramètres fixés avant le lancement

Fait suite à la relecture de l'instance CLI.

### 10.1 Ω par motif (option i)

Une Ω diagonale par pixel n'agit sur un motif que par une moyenne pondérée des ω_i, d'environ σ_ω/√(taille du motif) : le test conclurait « Ω inutile » pour une raison d'échelle. On teste donc la question directe : **chaque motif a-t-il son propre rythme ?**

- **Forme :** Ω = Σ_k i·ω_k |ξ_k⟩⟨ξ_k|, avec ω_k réel. C'est une rotation pure, anti-hermitienne, donc conservative ; elle n'amplifie rien.
- **Correction (v5) :** dans la paramétrisation H = Σ a_ts ξ_t ξ_s†, Ω est exactement une diagonale imaginaire pure de a (a_kk = iω_k). La « séparation » de Ω et de W est donc une comptabilité, pas une différence de structure. V1, V2 et V3 ont toutes une diagonale imaginaire pure (anti-hermitienne). Ce qui les distingue : V1 n'est ni bornée ni ralentie ; V2 est bornée et gelée ; V3 est bornée et lente. Voir section 11.
- **L'option ii** (Ω par pixel, lisse par forme) est reportée à la triade, où les nœuds sont des points de la cavité.

### 10.2 Paramètres

| Paramètre | Valeur ou règle |
| --- | --- |
| Période de base T₀ et raison q | fixées par le garde-fou 9.2 : plus petite raison géométrique séparant deux périodes voisines d'au moins deux demi-largeurs de résonance, avec q ≤ 1,5 ; si c'est impossible, réduire γ |
| ω_k pour V2 et V3 | tirage stratifié en échelle logarithmique (section 11.4), dans [0,5·ω_min ; 2·ω_max], où ω_min et ω_max sont les fréquences des stimuli. Jamais réglés sur les fréquences des stimuli, ce serait tricher |
| ω_max (borne) | 2 × la plus haute fréquence de stimulus |
| Entrée du stimulus | forçage additif A·ξ_{s(t)} pendant la moitié de chaque pas de la séquence |
| Normalisation | A choisi pour que l'énergie injectée par essai soit la même à toutes les vitesses |
| Durée d'un essai | 8 périodes de la séquence la plus lente, pour toutes les vitesses |
| Transitoire et fenêtre | 25 % premiers rejetés ; moyenne de P_k sur les 75 % restants |
| Exemples par graine | 200 essais d'apprentissage (50 par classe) et 200 de test, avec les perturbations de la section 6 ; erreur type ≈ 0,03 |
| Taux d'apprentissage | ceux d'ABCD pour a et le classifieur ; Ω (V3) à 1/20 de celui de a. À consigner |
| Initialisation de a | aléatoire, même graine pour toutes les variantes. Une seconde série partant de la mémoire ABCD est optionnelle |

### 10.3 Dynamique de A et de B

Si le garde-fou réduit γ pour B, la dynamique de B diffère de celle d'A (−z). C'est à consigner. Il faut aussi relancer A avec le γ de B, pour vérifier la non-régression dans la même dynamique.

### 10.4 Rappel d'interprétation

Avec 4 projections P_k, V0 n'est pas limité à 2 classes par construction. « V0 échoue sur B4 » est une prédiction, pas un fait. Si V0 réussit B4, le résultat est informatif : les modes collectifs de I suffisent, et Ω n'est pas nécessaire.

## 11. Avenant v5 : ce que teste vraiment B, faisabilité, contrôle de dispersion

### 11.1 Ce que teste B

V2 et V3 sont des variantes à **diagonale imaginaire non nulle** (a_kk = iω_k), bornée. Le test B répond donc directement à la question de départ : **une diagonale imaginaire non nulle, contrainte, apporte-t-elle une propriété utile ?** Le masque de diagonale nulle (V0) y est opposé à des diagonales imaginaires contraintes (V2, V3) et à la diagonale libre (V1).

### 11.2 Garde-fou de faisabilité, version corrigée

La largeur de résonance d'un a aléatoire de norme ~0,1 est fixée par γ seul, et ne dit rien. On procède dans l'autre sens :

1. **γ est fixé à partir des stimuli :** γ = ω_min / 10, ce qui donne Q ≈ ω/2γ ≥ 5 à la plus basse fréquence.
2. **La borne de norme de a doit permettre aux fréquences de I d'atteindre ω_max.** Sinon, l'augmenter pour toutes les variantes, et la consigner.
3. **Preuve de faisabilité par un oracle :** construire à la main un a tel que les fréquences de λ·H, restreint à l'espace des motifs (matrice de Gram incluse), valent deux des fréquences de stimulus. Consigner l'écart avec les fréquences de a, et vérifier que la lecture P_k sépare ces deux vitesses. L'oracle n'est pas une variante, il prouve seulement que V0 peut physiquement résonner. Si l'oracle échoue, on corrige γ ou q avant tout apprentissage.

### 11.3 Contrôle de dispersion V2u

V2 est un banc de filtres accordé à la plage des stimuli. Une victoire de V2 montrerait que Ω peut servir, pas que la **dispersion** est nécessaire.

- **V2u :** même forme que V2, mais ω_k = ω̄ identique pour les 4 motifs, avec ω̄ tiré dans la même plage (même graine).

| Résultat | Conclusion |
| --- | --- |
| V2 > V2u > V0 | la diversité des rythmes compte, au-delà d'une seule fréquence ajoutée |
| V2 ≈ V2u > V0 | une seule fréquence supplémentaire suffit ; la dispersion n'est pas nécessaire |
| V2 ≈ V2u ≈ V0 | les modes collectifs de I suffisent |

Les seuils de la 9.5 s'appliquent à V2 contre V2u comme à V2 contre V0.

### 11.4 Points mineurs

- **Échelle d'initialisation de a et λ :** celles d'ABCD (0,1 et 2, à confirmer et consigner).
- **Variance due au tirage des ω_k :** tirage stratifié, avec un ω_k par quart de la bande (en échelle logarithmique), tiré au hasard dans son quart et attribué au hasard aux motifs. La variance attendue reste large ; la rapporter graine par graine.

### 11.5 Comparaisons multiples

Quatre comparaisons sont prévues (V2 et V3 contre V0, puis contre V2u), chacune au seuil de 9 graines sur 10 (p ≈ 0,011). Sans correction, la probabilité d'au moins un faux positif est d'environ 0,043, sous 0,05. Le seuil est conservé ; le point est consigné dans le compte rendu.

## 12. Avenant v6 (après le garde-fou du 4 novembre) : la question devient l'efficacité

### 12.1 Ce que le garde-fou a montré

- **G2 et G3 passent :** l'oracle à 2 fréquences atteint 1,00. Les témoins sans mémoire restent proches du hasard (0,33–0,34), donc la tâche exige bien une résonance.
- **G1 échoue tel qu'il était écrit.** Deux pics séparés d'une seule largeur se mélangent à mi-hauteur. Sur pics isolés, Q mesuré est conforme à la théorie (4,86 et 8,42 contre 5,0 et 8,6). **Amendement après coup, accepté et à consigner comme tel :** Q se mesure sur pics isolés.
- **Écart de dynamique, à consigner :** B est simulé sans W_hebb (z' = −γz + λH(a)z + A·ξ_s), car (−1 + W_hebb) a un mode croissant sur le sous-espace des motifs (+0,27 à r = 2 ; +0,57 à r = 1). Toutes les variantes de B partagent cette dynamique. Le mode croissant de la dynamique d'A est à noter comme un point à comprendre à part.
- **Paramètres retenus :** γ = ω_min/10, q = 1,2, λ = 2.

### 12.2 B4 sature : on change de question

Deux fréquences collectives suffisent à séparer 4 vitesses (et jusqu'à 12 classes à 0,82). Un écart de 0,15 en exactitude finale est donc inatteignable, et B4 finirait en « égalité » sans information.

Ce que Ω peut réellement apporter, c'est un **tempérament donné d'emblée**. Pour résonner, V0 doit faire passer ‖a‖ de 0,1 à environ 7–10, alors que V2 dispose de fréquences dès le départ. La question devient : **un tempérament accélère-t-il l'apprentissage d'un rythme ?**

| Test | Mesure | Critère (fixé avant le lancement) |
| --- | --- | --- |
| B4, témoin de saturation | exactitude équilibrée finale | V0 ≥ 0,85, ce qui prouve que l'optimisation atteint l'échelle de l'oracle ; sinon, revoir la borne de norme ou le taux avant toute conclusion |
| B4-eff, test principal | nombre d'époques pour atteindre 0,85 sur le lot gelé (relevé toutes les 5 époques) | V2 (ou V3) atteint 0,85 en au plus la moitié des époques de V0, sur au moins 9 graines sur 10 |
| B4-données | exactitude après 50 époques avec 25 exemples par classe | écart V2 − V0 ≥ 0,15, au moins 9 graines sur 10 |
| Contrôle V2u | mêmes mesures | si V2 ≈ V2u, c'est la présence d'une fréquence initiale qui compte, pas sa dispersion |

- Même initialisation (0,1), même taux et même borne de norme (≥ 12) pour toutes les variantes. Rapporter ‖a‖ final.
- Une graine qui n'atteint jamais 0,85 compte comme « 200 époques » (censure à droite).

### 12.3 Pour plus tard : une tâche où deux fréquences ne suffisent pas

La **polyrythmie** : deux séquences superposées, sur deux paires de motifs, à deux vitesses différentes, et le réseau doit nommer les deux. Il faut au moins quatre fréquences simultanées, et la limite de V0 devient alors structurelle. À ne lancer que si B4-eff montre un effet.

### 12.4 Archivage

Le script du garde-fou dépend des modules chiraux d'une autre branche. Le commiter sur cette branche, ou y fusionner les modules d'abord ; décision à Bertrand.

## 13. Avenant v7 : contrôle d'échelle, robustesse au taux, normalisation

### 13.1 Contrôle V0L : la bonne échelle sans tempérament

Si V2 apprend plus vite, il faut savoir si c'est le **tempérament par motif** ou seulement le **point de départ à la bonne échelle**.

- **V0L :** même forme que V0 (diagonale nulle), a antisymétrique aléatoire. Il est mis à l'échelle pour que les fréquences de λ·H, restreint à l'espace des motifs, tombent dans la même bande que celles de V2, soit [0,5·ω_min ; 2·ω_max]. On égale la bande de fréquences, et pas seulement la norme.
- **Comparaison principale de B4-eff : V2 contre V0L** (et non plus V2 contre V0).

| Résultat | Conclusion |
| --- | --- |
| V2 > V0L | l'accord des fréquences par motif compte |
| V2 ≈ V0L > V0 | c'est l'échelle de départ qui compte ; l'argument « Ω » tombe |
| V0L ≈ V0 | l'échelle de départ ne compte pas non plus |

### 13.2 Robustesse au taux d'apprentissage

Le nombre d'époques de V0 dépend en grande partie de distance / taux, ce qui rendrait l'avantage de V2 presque tautologique.

- B4-eff et B4-données sont rapportés à trois taux : ×0,5, ×1 et ×2 du taux de référence.
- **On ne conclut que si le sens du résultat (et le seuil de 9 graines sur 10) tient aux trois taux.** Cette exigence sert aussi de garde-fou face aux comparaisons multiples, devenues plus nombreuses.

### 13.3 Normalisation des ω_k

La fréquence effective est λ·ω_k, modifiée par la matrice de Gram. On initialise donc a_kk = iω_k/λ, et on vérifie sur les valeurs propres de λ·H que les fréquences tombent dans la bande voulue. À consigner.

### 13.4 Variantes de B4-eff, récapitulatif

V0 (référence), V0L (échelle sans tempérament), V1 (diagonale libre), V2 (tempérament dispersé, gelé), V2u (tempérament uniforme, gelé), V3 (tempérament dispersé, lent) ; chacune à 3 taux et sur 10 graines appariées.

### 13.5 Archivage

Toujours ouvert (section 12.4) : décision à Bertrand.

## 14. Avenant v8 : validation des écarts et feu vert

- **Borne de norme à 40 : validée.** La bande de fréquences visée l'exige, à cause de la matrice de Gram. Elle s'applique à toutes les variantes ; rapporter ‖a‖ final.
- **V2u : validé comme contrôle approché.** La matrice de Gram étale les fréquences même avec quatre ω égaux (≈ 5,1 à 9,5). V2u devient « une échelle de fréquence unique, étalée seulement par le recouvrement ». La comparaison V2 contre V2u est donc plus faible ; elle est plus nette à r = 2 qu'à r = 1. La comparaison principale reste **V2 contre V0L**.
- **Résolution de la mesure d'efficacité.** Sur la graine d'essai, V0L et V2 atteignent 0,85 dès le premier relevé utile (10 époques) : l'écart serait masqué par le pas de mesure.
    - Relever le lot gelé **à chaque époque** pendant les 30 premières, puis toutes les 5.
    - Ajouter une mesure secondaire, fixée avant le lancement : l'aire sous la courbe d'exactitude sur les 60 premières époques. Comparaison V2 contre V0L, au même seuil de 9 graines sur 10.
- **Instabilité de V0 (0,81 → 0,26 → 0,93) :** relever la courbe complète ; les trois taux diront si c'est un effet du taux.
- **Préenregistrement :** commiter le harnais et ce fichier **avant** de lancer la série, pour figer les critères. Puis lancer les 180 exécutions.
- **Ajouts de la revue du harnais (5 novembre) :**
    - seul le taux de la mémoire (P, d) varie avec le facteur ×0,5/×1/×2 ; le classifieur garde 0,05, pour que la comparaison porte sur la mémoire ;
    - mesure secondaire supplémentaire : passage **stable** à 0,85 (3 relevés consécutifs), car un premier passage peut être un accident (cf. V0 : 0,81 → 0,26 → 0,93) ;
    - fréquences finales de λ·aG archivées, pour voir si V0 apprend à s'accorder ;
    - alerte si la norme initiale de V0L dépasse la borne.

## 15. Avenant v10 (6 novembre) : définition du taux, série à refaire, confirmation

### 15.1 Définition du taux

**Le facteur ×0,5/×1/×2 s'applique à la mémoire (P, d) seulement ; le classifieur garde 0,05** (section 14, ajouts de la revue). La série du 5 novembre appliquait le facteur aussi au classifieur.

- **À ×1 :** les deux définitions coïncident. Les résultats restent valides : r = 1 et r = 2, contrôle mélangé, dégénérescence de V1.
- **À ×0,5 et ×2 :** les résultats sont à refaire. Le seul 9/10 obtenu pour V2 contre V0L (auc60, ×2, r = 2) dépendait de cette définition.

### 15.2 Série à refaire

- Taux ×0,5 et ×2, à r = 1 et r = 2, avec les 6 variantes et V1b à la place de V1. On utilise 10 graines, soit environ 4 × 60 exécutions.
- **Harnais :** le script revu (section 14), auquel on ajoute V1b (d initial = 0,01 × N(0,1), appris au taux de a, non borné).
- Rapporter les deux jeux de résultats (ancien et nouveau), le passage stable à 0,85 et les fréquences finales.
- Cette série n'est pas préenregistrée au sens strict, puisque les anciens résultats ont été vus. Elle est consignée comme avenant.

### 15.3 Test de confirmation V2 contre V0L (préenregistré ici, avant tout lancement)

- **Condition unique :** r = 2, taux ×1. Elle n'est pas affectée par la question de définition.
- **Comparaison :** V2 contre V0L seulement, sur 30 graines nouvelles, **graines 1000 à 1029**, données comprises.
    - Ne pas prendre 100 à 129 : le harnais tire les données aux graines 100 + s, 200 + s et 300 + s. Avec s = 100 à 129, l'apprentissage réutiliserait les lots de validation des séries déjà vues (200–209), et la validation leurs lots de test (300–309).
    - Commande : `python exp_B4_efficacite.py --variants V2 V0L --seeds $(seq 1000 1029) --lr-factors 1.0 --r 2.0 --out docs/results/B4_confirmation_V2_V0L_r2_lr1.json`
- **Mesure principale :** les époques jusqu'à 0,85, en passage stable (3 relevés consécutifs). **Mesure secondaire :** auc60.
- **Critère :** test des signes unilatéral, p < 0,01 sur la mesure principale (au moins 22 graines sur 30 en faveur de V2, égalités exclues et rapportées).
- **Conclusion :**
    - critère atteint : le tempérament par motif apporte un gain au-delà de l'échelle de départ ;
    - critère non atteint : on retient que c'est l'échelle de départ qui compte, et la question est close.

### 15.4 Note sur le contrôle mélangé

Le mélange conserve la période moyenne, donc le nombre d'impulsions par essai, qui diffère d'une classe à l'autre. Le taux résiduel (0,65–0,72) s'explique sans doute par ce comptage. Le contrôle sépare la résonance du comptage, pas le rythme du hasard. À écrire dans le compte rendu.

## 16. Avenant v11 (6 novembre, soir) : après la confirmation, séparer trois explications

### 16.1 Résultat acquis

Confirmation préenregistrée (r = 2, ×1, graines 1000 à 1029) : **V2 bat V0L sur 27 graines sur 30** (p ≈ 4 × 10⁻⁶), seuil 22. Conclusion selon le §15.3 : le tempérament par motif apporte un gain au-delà de l'échelle de départ. V2 y parvient avec une mémoire trois fois plus faible (‖a‖ ≈ 3,1 contre 9,7).

### 16.2 Ce que la confirmation ne sépare pas

V2 diffère de V0L sur trois points à la fois :

1. **Alignement avec la lecture :** les fréquences de V2 sont diagonales dans la base des motifs, celle de la lecture P_k. Celles de V0L portent sur des modes mélangés par une rotation aléatoire O.
2. **Nombre de fréquences distinctes :** 4 pour V2, 2 pour V0L.
3. **Tempérament propre à chaque motif,** au sens du projet.

L'hypothèse (3) n'est établie que si (1) et (2) sont écartées.

### 16.3 Deux contrôles (préenregistrés ici)

| Variante | Définition | Question |
| --- | --- | --- |
| V0La | comme V0L, mais O = identité : les deux paires de fréquences portent sur les paires de motifs (0,1) et (2,3) | l'alignement avec la lecture explique-t-il le gain ? |
| V2-2 | comme V2, mais deux fréquences seulement : ω₀ = ω₁ et ω₂ = ω₃, tirées par strates sur deux moitiés de la bande | le nombre de fréquences explique-t-il le gain ? |

- **Condition :** r = 2, ×1, graines 2000 à 2029 (données nouvelles).
- **Comparaisons :** V2 contre V0La, et V2 contre V2-2.
- **Mesure principale :** passage stable à 0,85. **Critère :** au moins 22 graines sur 30 pour chaque comparaison. Avec deux comparaisons, le risque d'un faux positif reste sous 0,02.

| Résultat | Conclusion |
| --- | --- |
| V2 > V0La et V2 > V2-2 | le gain tient à des fréquences propres à chaque motif, au-delà de l'alignement et du nombre |
| V2 ≈ V0La | le gain venait surtout de l'alignement avec la lecture |
| V2 ≈ V2-2 | le gain venait surtout du nombre de fréquences |

### 16.4 Ensuite

- Archiver tous les résultats (commit `experiment(triade)`), puis mettre à jour TODO.md et DevPlan.md.
- La polyrythmie (§12.3) est débloquée, mais elle passe après les contrôles du §16.3. Elle n'a de sens que si l'on sait d'où vient le gain.

### 16.5 Validation du codage (avant lancement)

- **V0La : validé.** Il a les mêmes fréquences initiales que V0L ; seule l'orientation change (O = identité).
- **V2-2 : validé comme contrôle approché, et consigné avant les résultats.** À cause du recouvrement des motifs, ses fréquences effectives ne sont pas exactement deux (graine 2000 : 4,72 / 6,14 / 7,87 / 11,85). Elles forment deux groupes resserrés plutôt que deux valeurs. Une construction exacte demanderait une base orthonormalisée, ce qui casserait l'alignement avec la lecture et mélangerait les deux questions. On garde donc l'approximation.
    - **Attribution des deux fréquences aux paires :** tirée au hasard par graine. C'est consigné.
    - **Interprétation :** si V2 ≈ V2-2, la conclusion sera « un petit nombre de groupes de fréquences suffit », et non « deux fréquences exactement ».
- **V0L inclus comme témoin** (30 exécutions de plus). Il réplique la confirmation sur des graines nouvelles et mesure directement l'effet de l'alignement.
    - **Comparaison secondaire, descriptive :** V0La contre V0L, rapportée sans seuil.
- **Série :** V2, V0L, V0La et V2-2, sur les graines 2000 à 2029, soit 120 exécutions.

## 17. Avenant v12 (7 novembre) : rotation sur soi ou échange entre deux motifs

### 17.1 Bilan des contrôles du §16

- **V2 contre V0La :** 23/30, critère atteint. L'alignement avec la lecture n'explique pas le gain.
- **V2 contre V2-2 :** 15/15. Le nombre de fréquences distinctes n'explique pas le gain ; deux groupes de fréquences suffisent pour 4 vitesses.
- **Témoin V2 contre V0L :** 21/30 (p = 0,012). Sur les deux séries indépendantes, cela fait 48 victoires sur 59 (égalités exclues), soit un taux d'environ 0,81. Le 27/30 de la confirmation était dans le haut de la fourchette, ce qui est attendu (régression vers la moyenne). Rapporter les deux séries, et l'estimation commune comme **estimation** et non comme nouveau test.

### 17.2 Ce qui reste à séparer

V0L et V0La ont eux aussi leurs fréquences **dans la bande utile**, par construction. Ce n'est donc pas « avoir des fréquences dans la bande » qui sépare V2 de V0L. Deux différences restent :

1. **La structure de la fréquence :**
    - dans V2 et V2-2, chaque motif **tourne sur lui-même** (diagonale imaginaire) : l'énergie reste dans le motif et sa phase précesse ;
    - dans V0L et V0La, la fréquence est un **échange entre deux motifs** (couplage antisymétrique réel) : l'énergie passe d'un motif à l'autre, et la lecture P_k voit ce va-et-vient.
2. **Le placement des fréquences :** V2-2 en a une par moitié de bande (tirage stratifié). V0L en tire deux au hasard dans toute la bande, qui peuvent tomber dans la même moitié et couvrir moins bien les vitesses.

Le point 1 est exactement la question de départ sur la diagonale : une précession sur soi apporte-t-elle quelque chose qu'un échange entre éléments n'apporte pas ?

### 17.3 Contrôle (préenregistré ici)

- **V0Ls :** comme V0La (O = identité, paires (0,1) et (2,3)), mais avec ses deux fréquences tirées comme V2-2, une par moitié logarithmique de la bande, attribution aux paires au hasard. **Même tirage que V2-2 pour une même graine.**
- **Comparaison :** V2-2 contre V0Ls. Mêmes fréquences, même nombre, même placement ; seule la structure diffère (rotation sur soi contre échange).
- **Condition :** r = 2, ×1, graines 3000 à 3029, soit 60 exécutions.
- **Mesure principale :** passage stable à 0,85. **Critère :** au moins 22/30 (p < 0,01). auc60 en secondaire.

| Résultat | Conclusion |
| --- | --- |
| V2-2 > V0Ls | la rotation sur soi (diagonale imaginaire) est un meilleur résonateur de rythme que l'échange entre deux motifs, à fréquences égales |
| V2-2 ≈ V0Ls | le gain venait du placement des fréquences : la structure ne compte pas |
| V0Ls > V2-2 | l'échange entre motifs est meilleur à placement égal ; le gain de V2 venait du placement |

**Note :** les fréquences effectives diffèrent un peu entre les deux variantes (la matrice de Gram étale V2-2, pas V0Ls). Rapporter les fréquences initiales de λ·aG des deux, graine par graine.

### 17.4 Archivage et suite

- Fusionner les parts dans `B4_controles_v11_r2_lr1.json`, commiter (`experiment(triade)`), mettre à jour TODO et DevPlan.
- La polyrythmie (§12.3) vient après le §17.3.

## 18. Avenant v13 (7 novembre) : réplication à r = 1 du contrôle « rotation sur soi contre échange »

Le contrôle du §17 (V2-2 bat V0Ls 23/30) ne porte que sur r = 2, ×1. On le réplique sur l'autre niveau de recouvrement, avant de s'appuyer dessus.

- **Variantes :** V2-2 et V0Ls, définis comme au §17.3 (même tirage de fréquences par graine).
- **Condition :** r = 1, ×1, graines 4000 à 4029 (données nouvelles), soit 60 exécutions.
- **Mesure principale :** passage stable à 0,85. **Critère :** au moins 22/30 en faveur de V2-2 (p < 0,01). auc60 en secondaire.
- **Analyse descriptive de la norme :** V0Ls part avec une mémoire environ 4 fois plus forte. Pour chaque graine, rapporter le rapport des normes initiales et l'écart d'époques. Tracer l'écart en fonction du log du rapport des normes, sur les graines 3000–3029 et 4000–4029. Si l'écart s'annule quand les normes se rapprochent, le gain viendrait de la norme et non de la structure. Cette analyse est descriptive, sans seuil.

| Résultat | Conclusion |
| --- | --- |
| ≥ 22/30 | la propriété de la rotation sur soi tient aux deux niveaux de recouvrement |
| 16–21/30 | même sens, plus faible à fort recouvrement ; à rapporter tel quel |
| ≤ 15/30 | le résultat de r = 2 ne se généralise pas ; on revoit la conclusion du §17 |

## 19. Avenant v14 : la boucle lente du 9, l'harmonie sans l'uniformité

Statut : la construction du test est en strate 1. La lecture « la sagesse naît de l'harmonie » est en strate 3 : le test peut la rendre opératoire, pas la démontrer.

### 19.1 Hypothèse

- La mémoire rapide (a) apprend chaque tâche avec les étiquettes.
- Le 9 ajuste lentement les tempéraments Ω, d'une tâche à l'autre, **sans voir les étiquettes**. Son seul guide est un critère d'harmonie calculé sur la dynamique.
- Un bon critère doit récompenser l'accord **sans effacer la diversité**. Maximiser la seule cohérence devrait mener à l'unisson (des tempéraments tous égaux), et donc à un transfert faible.

### 19.2 Dynamique et mesure de cohérence

- Même dynamique que B4 : c' = (−γ + λ·aG) c + A·e_s, avec a = (P − Pᵀ) + i·diag(ω/λ) (Ω par motif, comme V2).
- **Phases des motifs :** θ_k(t) = arg (Gc)_k(t).
- **Paramètre d'ordre :** R(t) = |(1/4) Σ_k e^{iθ_k(t)}|, calculé sur la fenêtre de mesure (75 % finaux de l'essai).

### 19.3 Les critères du 9

| Code | Critère maximisé par le 9 | Prédiction |
| --- | --- | --- |
| C1, cohérence | moyenne de R sur des stimuli structurés | les ω se resserrent vers une seule valeur (unisson) ; transfert faible |
| C2, contraste | moyenne de R sur stimuli structurés, moins moyenne de R sur stimuli à intervalles mélangés de même énergie | dispersion conservée ; transfert positif |
| C3, bord | métastabilité : écart-type temporel de R(t), moyenné sur les essais structurés | dispersion conservée ; système près du point d'inflexion ; transfert positif |

- **Témoins :**
    - T0 : Ω = 0, c'est-à-dire V0 ;
    - TΩ : Ω tiré au départ comme V2 (stratifié), puis jamais modifié. **C'est la comparaison principale,** car elle isole l'effet de la boucle lente à tirage initial égal.
- Le 9 ne reçoit **que des stimuli**, structurés ou mélangés : jamais d'étiquettes ni de perte de tâche.

### 19.4 Une « vie » : la suite de tâches

- **Une tâche :** classer 4 vitesses (raison q = 1,2), avec une période de base T₀ tirée log-uniforme dans [0,7 ; 1,4]. Elle est différente à chaque tâche.
- **Vie :** 10 tâches d'apprentissage successives.
- **Pour chaque tâche :**
    1. la mémoire a est réinitialisée (0,1 × N(0,1)), pour isoler l'effet de Ω ;
    2. a et le classifieur apprennent pendant 30 époques, Ω gelée, avec les mêmes réglages que B4 ;
    3. le 9 calcule son critère sur 40 stimuli non étiquetés de la tâche (20 structurés et 20 mélangés pour C2), avec la mémoire a apprise ;
    4. il fait 5 pas d'Adam (taux 0,02) sur log ω.
- **Borne :** ω dans [0,25 ; 4] × la bande des vitesses de l'ensemble des tâches.
- Le gradient du critère par rapport à ω passe par la simulation (différentiable, comme `powers`).

### 19.5 Évaluation du transfert

- Après la vie, Ω est gelée sur 5 tâches **nouvelles**, avec des T₀ tirés dans la même plage, sur des graines de données nouvelles.
- **Mesure :** pour chaque tâche, le nombre d'époques jusqu'au passage stable à 0,85, avec la mémoire repartant de zéro (même protocole que B4-eff, censure à 200). Le score d'une vie est la moyenne sur les 5 tâches.
- **À rapporter aussi :**
    - la dispersion finale des tempéraments, écart-type de log ω ;
    - la trajectoire de chaque critère au fil de la vie ;
    - R au repos et sous stimulus.

### 19.6 Préenregistrement

- **Graines :** 15 vies par condition (graines de vie 5000 à 5014), appariées entre conditions (même tirage initial de Ω, mêmes tâches, mêmes données).
- **Comparaisons principales :** C2 contre TΩ, et C3 contre TΩ, sur le score de transfert.
- **Critère :** au moins 13 vies sur 15 en faveur du critère (test des signes unilatéral, p ≈ 0,004 ; avec deux comparaisons, risque global < 0,01).
- **Comparaison secondaire :** C1 contre TΩ, descriptive. La prédiction est C1 ≤ TΩ, avec une dispersion finale plus faible.
- **Contrôle de l'unisson :** la dispersion finale de C1 doit être inférieure à celle de C2 et de C3 sur au moins 12 vies sur 15. Sinon, la distinction harmonie/uniformité n'est pas mise à l'épreuve par ce montage, et on le dit.

### 19.7 Garde-fou avant la série

Sans apprentissage, vérifier sur quelques configurations de Ω que les critères mesurent ce qu'on croit :
- C1 est maximal pour des ω tous égaux ;
- C2 est proche de zéro pour Ω = 0 ;
- C3 présente un maximum intermédiaire quand on fait varier la dispersion de Ω.

Si l'une de ces trois propriétés manque, corriger la définition du critère avant la série, et le consigner.

### 19.8 Lecture des issues

| Résultat | Conclusion |
| --- | --- |
| C2 ou C3 > TΩ, et C1 ≤ TΩ avec unisson | un critère d'harmonie qui préserve la diversité fait apprendre au 9 des tempéraments transférables ; la maximisation simple de la cohérence ne le fait pas |
| C1 ≈ C2 ≈ C3 > TΩ | la boucle lente aide, quel que soit le critère : la distinction harmonie/uniformité n'est pas nécessaire ici |
| tous ≈ TΩ | dans ce montage, le 9 n'apprend rien d'utile par la cohérence ; revoir la tâche ou la mesure |

### 19.9 Coût estimé

Environ 30 époques × 10 tâches + 5 tâches de test par vie, soit une dizaine de minutes par vie. Cela fait 5 conditions × 15 vies, environ 12 h de calcul, ou 3 à 4 h sur 4 cœurs. Lancer d'abord le garde-fou (§19.7), puis une vie par condition pour vérifier les durées.

## 20. Avenant v15 (7 novembre) : redéfinir la cohérence, après l'échec du garde-fou §19.7

### 20.1 Diagnostic

Le garde-fou a joué son rôle : la définition du §19.2 était fausse, et le défaut vient de la consigne, pas du code. R(t) = |moyenne des e^{iθ_k}| mesure l'**alignement** des phases (des phases égales). Or, sous une séquence où les motifs sont frappés à tour de rôle, des fréquences égales donnent des phases qui tournent ensemble **avec des décalages fixes**, imposés par l'ordre des impulsions. R est alors faible, alors que les motifs sont parfaitement accordés. L'hypothèse 1 de l'instance CLI est la bonne.

L'harmonie au sens du projet est une **relation de phase stable**, quel que soit le décalage, et non des phases identiques. C'est la définition du verrouillage de phase.

### 20.2 Nouvelle mesure : la valeur de verrouillage de phase (PLV)

- **Entre deux motifs k et l,** sur une fenêtre : PLV_kl = |⟨e^{i(θ_k(t) − θ_l(t))}⟩_t|. Elle vaut 1 si le décalage est constant, et 0 s'il dérive au hasard. C'est une mesure standard (Lachaux et coll., 1999).
- **Cohérence interne :** PLV_int = moyenne des PLV_kl sur les 6 paires.
- **Verrouillage au stimulus :** PLV_stim = moyenne sur k de |⟨e^{i(θ_k(t) − φ_s(t))}⟩_t|, où φ_s(t) est la phase de la séquence (2π × t / période de la séquence).

### 20.3 Les trois critères redéfinis

| Code | Critère | Fenêtre |
| --- | --- | --- |
| C1, cohérence interne | PLV_int | **dynamique libre** après l'arrêt du stimulus (le « monologue intérieur ») |
| C2, contraste | PLV_stim (structuré) − PLV_stim (mélangé) | pendant le stimulus |
| C3, bord | écart-type temporel de PLV_int, calculé sur des fenêtres glissantes d'une période de séquence | pendant le stimulus |

- **Essai allongé :** la stimulation dure 8 T₀ comme avant ; elle est suivie de 2 T₀ sans forçage. La fenêtre libre commence 0,25 T₀ après l'arrêt.
- **Mélangé à énergie égale :** chaque essai mélangé est remis à l'échelle pour que ∫f² soit égal à celui de l'essai structuré apparié. Cet ajustement est désormais exact.
- **Repos :** il n'est plus utilisé. La comparaison de référence est l'essai mélangé.

### 20.4 Garde-fou, version 2 (avant toute série)

- **Sur une mémoire aléatoire fixe (0,1 × N(0,1)), sans apprentissage :**
    1. C1 est maximal pour des ω tous égaux, ou à la plus petite dispersion testée. En dynamique libre, des fréquences égales sonnent ensemble et des fréquences dispersées se déphasent : c'est attendu par construction, et cela vérifie seulement l'outil.
    2. |C2| pour Ω = 0 est inférieur à 10 % de l'étendue de C2 sur les dispersions testées.
    3. C3 présente un maximum intermédiaire quand la dispersion varie.
- **Contrôle descriptif, sans critère :** recalculer les trois courbes avec une mémoire apprise sur une tâche (30 époques). On saura si une mémoire apprise change le paysage.
- **Si la propriété 3 échoue encore :** retirer C3 de la série, la mener avec C1 et C2 seulement, et le consigner. On ne cherchera pas une troisième définition après coup.

### 20.5 Choix d'interprétation validés

- **Bande des vitesses :** [4,5 ; 15,5] rad/u, ce qui borne ω dans [1,12 ; 62].
- **C1 et C3** sont calculés sur les essais structurés (20 stimuli).
- **Adam** est neuf à chaque tâche : le 9 n'a pas d'élan d'une tâche à l'autre. C'est consigné.

### 20.6 Lecture

Le §19.8 reste valable. La prédiction de C1 s'en trouve renforcée : maximiser la cohérence interne en dynamique libre pousse vers l'unisson, ce qui est précisément la pente naïve que C2 et C3 doivent éviter.

## 21. Avenant v16 (7 novembre) : propriété 1 du garde-fou, amendement déclaré après coup

### 21.1 Constat

C1 (cohérence interne en dynamique libre) n'est pas maximal à ω strictement égaux. Il l'est à une dispersion faible et non nulle :
- s = 0,25 avec la mémoire aléatoire ;
- s = 0,5 avec la mémoire apprise.

L'argmax est le même sur les 5 graines, avec 100 stimuli. Ce n'est pas du bruit. Au-delà, C1 chute fortement : pour s ≥ 1, il perd 62 % (mémoire aléatoire) et 67 % (mémoire apprise) par rapport à son maximum.

### 21.2 Explication probable (à vérifier, strate 2)

À fréquences strictement égales, les quatre rotations sont dégénérées. Le petit couplage de la mémoire les fait alors échanger de l'énergie : des battements apparaissent, et les phases glissent. Un léger désaccord, plus grand que le couplage, lève la dégénérescence et stabilise les relations de phase. C'est le comportement classique d'oscillateurs couplés quasi dégénérés.

**Prédiction vérifiable :** la dispersion optimale de C1 croît avec la force de la mémoire. C'est déjà le cas ici, puisqu'on passe de 0,25 pour la mémoire aléatoire, faible, à 0,5 pour la mémoire apprise, plus forte. On peut le confirmer en traçant l'argmax de C1 en fonction de ‖a‖, sans seuil, en descriptif.

### 21.3 Décision

- **La définition de C1 ne change pas** (option 3 rejetée, par cohérence avec le §20.4).
- **La propriété 1 est reformulée, et déclarée comme amendement après coup :** « C1 décroît d'au moins 50 % entre son maximum et s ≥ 1 ». Cette reformulation est acceptable parce que C1 est un **contrôle**, et non une comparaison principale. Son rôle est de comprimer la dispersion par rapport à C2 et C3, et ce garde-fou montre qu'il le fait.
- **La prédiction de C1 est reformulée :** « C1 conduit à une dispersion faible, sans doute non nulle ». Le contrôle du §19.6 reste inchangé : la dispersion finale de C1 doit être plus faible que celles de C2 et de C3 sur au moins 12 vies sur 15.
- **Les comparaisons principales (C2 et C3 contre TΩ) et leurs seuils ne changent pas.**
- **Les propriétés 2 et 3 s'appliquent telles qu'écrites.** Si la propriété 3 échoue, C3 est retiré de la série (§20.4), sans nouvelle définition.

### 21.4 Lecture possible, strate 3

Même le critère naïf préfère un léger désaccord à l'unisson strict. Dans le langage du projet : des voix exactement à l'unisson se brouillent, des voix légèrement distinctes s'accordent. Cette lecture n'est pas une conclusion, et le test ne la démontre pas.

## 22. Avenant v17 (7 novembre, soir) : bilan du garde-fou v2 et de la réplication à r = 1

### 22.1 Garde-fou v2

- **Propriétés 2 et 3 : validées.** C3 reste dans la série.
- **Propriété 1 :** on applique la reformulation du §21.3, soit au moins 50 % de baisse entre le maximum de C1 et s ≥ 1. Elle est satisfaite (62 % et 67 %).
- **Vérification sur graines neuves,** comme le propose l'instance CLI : refaire le balayage de C1 sur les graines de stimuli 201 à 205, avec la même règle (≥ 50 %), avant la série. Si la règle tient, la série part. Le seuil proposé par l'instance (C1(s=1) < 0,6 × max, soit 40 % de baisse) est moins strict ; on garde 50 %, déjà écrit.

### 22.2 Réplication à r = 1 (§18)

- V2-2 bat V0Ls sur 19/30. On est dans la bande 16–21 du §18 : **même sens, plus faible à fort recouvrement. On le rapporte tel quel.**
- **Estimation commune sur r = 2 et r = 1 :** 42 victoires sur 60, soit un taux d'environ 0,70. Comme au §17.1, c'est une estimation, et non un nouveau test.
- **Explication possible (strate 2) :** avec un recouvrement plus fort, la rotation d'un motif se transmet davantage aux autres par la matrice de Gram. La différence entre « tourner sur soi » et « échanger » s'estompe alors. Les fréquences effectives de V2-2 sont d'ailleurs plus étalées à r = 1. Il faut rapporter cet étalement, graine par graine.
- **Analyse de la norme (§18), toujours demandée :** l'écart d'époques en fonction du log du rapport des normes initiales, sur les graines 3000–3029 et 4000–4029.

### 22.3 Ordre des travaux

1. Balayage de C1 sur les graines 201–205.
2. Une vie par condition (durées).
3. Série du §19 : 15 vies × 5 conditions.
4. En parallèle si possible : l'analyse de la norme.

### 22.4 Vérification sur graines neuves (201–205) : feu vert

- **Mémoire aléatoire (règle du garde-fou) :** baisse de 60,6 à 62,4 % à s = 1, avec un maximum à s = 0,25 sur 5 graines sur 5. **La règle est tenue ; la série part.**
- **Précision du §21.3 :** la règle porte sur la mémoire aléatoire, et s'applique **à s = 1**. Pour la mémoire apprise, le relevé reste descriptif : maximum à s = 0,5 et baisse de 48 % à s = 1, de 65 % à s = 2.
- **Conséquence pour la série :** pendant une vie, la mémoire est apprise. C1 devrait donc conduire vers une dispersion d'environ 0,3 en écart-type de log ω (s ≈ 0,5), contre environ 0,6 pour un tirage V2. Le contrôle de l'unisson du §19.6 reste valable, avec une marge plus étroite. Si la dispersion finale de C1 n'est pas plus faible que celles de C2 et C3 sur 12 vies sur 15, on le rapporte comme le prévoit le §19.6. On ne relâche pas le contrôle.
- Ce décalage du maximum (0,25 → 0,5 quand la mémoire se renforce) va dans le sens de l'explication du §21.2.

## 23. Avenant v18 (7 novembre) : avant la série, deux risques de non-information

### 23.1 L'écart (viii) est accepté

La durée de stimulation est de 8 unités fixes, et non 8 T₀ par tâche. C'est consigné dans l'en-tête du script commité. Le choix est le même pour toutes les conditions (vie et transfert), et ne favorise donc aucune d'elles. La série en hérite, et le compte rendu le mentionne.

### 23.2 Risque 1 : un plancher sur le transfert

TΩ atteint déjà le passage stable en environ 11 époques. Le minimum possible est de 3 relevés, et le bruit d'une tâche à l'autre est de quelques époques. La marge pour qu'une boucle lente fasse mieux que TΩ est étroite. C'est le même risque de saturation qu'avec B4.

**Deux mesures secondaires de transfert, préenregistrées ici**, calculées sur les mêmes vies et le même Ω final :

| Mesure | Définition | Rôle |
| --- | --- | --- |
| Transfert à peu de données | 5 tâches nouvelles, 25 exemples par classe au lieu de 50 | éloigner le plancher |
| Transfert hors plage | 5 tâches dont T₀ est tiré log-uniforme dans [1,4 ; 2,0], donc hors de la plage des vies | voir si le tempérament se généralise au-delà de ce qu'il a vécu |

- Elles sont comparées à TΩ au même seuil (13 vies sur 15), mais **elles restent secondaires** : elles ne remplacent pas la comparaison principale.
- **Borne :** pour le hors plage, la borne de log ω est inchangée. Si les fréquences utiles sortent de la borne, on le rapporte.
- **Coût supplémentaire :** environ + 50 %.

### 23.3 Risque 2 : un 9 qui ne bouge presque pas

Sur la vie 5000, la dispersion de C1 passe de 0,55 à 0,22, alors que celles de C2 et de C3 restent proches de 0,50. Si Ω bouge peu sous C2 et C3, un résultat « C2 ≈ TΩ » ne dirait rien des critères : il dirait seulement que le 9 a peu appris.

- **À rapporter pour chaque vie et chaque condition :**
    - le déplacement total ‖log ω_final − log ω_init‖ ;
    - l'évolution du critère avant et après chaque pas du 9 (déjà dans la trajectoire).
- **Règle d'interprétation, fixée ici :** si la médiane du déplacement sous C2 (ou C3) est inférieure à 0,2, un résultat d'égalité avec TΩ est déclaré **« non concluant (9 trop lent) »**, et non « le critère n'apporte rien ». On pourra alors augmenter le nombre de pas du 9, dans une série distincte et déclarée comme telle.

### 23.4 Feu vert

Série : 15 vies (graines 5000 à 5014) × 5 conditions, avec les mesures principales et secondaires.

## 24. Avenant v19 (8 novembre) : « sentir avant de voir », la justesse en fonction de la durée d'écoute

Statut : le test est en strate 1. Le rapprochement avec la perception du grossier au fin (Bar, 2006) est en strate 2. L'image du médium qui « sent la présence avant le contour » est en strate 3.

### 24.1 Hypothèse

Un tempérament (Ω) agit comme un filtre accordé dès le départ. Il devrait permettre une décision correcte **plus tôt** dans l'essai qu'une mémoire de même échelle sans tempérament, même quand les deux finissent au même niveau.

### 24.2 Protocole

- **Variantes :** V2 (comparaison principale), V0L (témoin à même échelle), V0 (référence). Mêmes définitions que les §13 et §16.
- **Condition :** r = 2, ×1, graines 6000 à 6029 (données nouvelles).
- **Étape 1 :** apprentissage complet comme dans B4-eff (200 époques, fenêtre habituelle). La mémoire a est ensuite gelée.
- **Étape 2, écoute tronquée :** pour chaque durée τ ∈ {0,5 ; 1 ; 2 ; 3 ; 4 ; 6 ; 8} cycles de séquence, mesurés depuis le début du stimulus :
    - calculer P_k sur la fenêtre [0 ; τ], sans transitoire rejeté ;
    - réapprendre **seulement** le classifieur linéaire sur les essais d'apprentissage tronqués de la même façon (300 pas d'Adam, taux 0,05) ;
    - mesurer l'exactitude équilibrée sur les essais de test tronqués.

  On mesure ainsi l'information disponible tôt dans la dynamique, sans pénaliser un classifieur réglé pour la fenêtre complète.
- **Contrôle :** stimuli à intervalles mélangés, aux mêmes durées. Aucune variante ne doit y montrer d'avance précoce.

### 24.3 Mesures

- **Mesure principale :** τ₅₀, la plus petite durée où l'exactitude atteint 0,50 (le hasard est à 0,25). Une graine qui n'atteint jamais 0,50 reçoit τ₅₀ = 8, censure à rapporter.
- **Mesure secondaire :** l'aire sous la courbe d'exactitude en fonction de τ, normalisée.
- **Descriptif :** les courbes complètes, et l'exactitude à τ = 8 pour vérifier que V2 et V0L finissent au même niveau.

### 24.4 Critère (préenregistré)

- V2 a un τ₅₀ plus petit que V0L sur **au moins 22 graines sur 30**, égalités exclues et rapportées. C'est un test des signes unilatéral, p < 0,01.
- Si les deux finissent à des niveaux différents à τ = 8 (écart de plus de 0,05), l'avance précoce ne peut pas être séparée d'une avance globale. On le rapporte comme tel.

### 24.5 Limite théorique à garder en tête

Distinguer deux fréquences voisines de raison q demande une durée d'environ 1/(q − 1) cycles, soit environ 5 cycles pour q = 1,2. C'est la relation temps-fréquence, qui s'applique à toute variante. Une avance de V2 ne peut donc venir que d'un **filtre déjà accordé**, et pas d'une résolution plus fine que cette limite. Si aucune variante ne dépasse 0,50 avant 4 cycles, c'est la physique qui borne le test, et non l'absence d'effet. On le dit ainsi.

### 24.6 Coût

Environ 90 apprentissages (3 variantes × 30 graines), comme les séries précédentes, plus 7 réapprentissages de classifieur par graine (négligeables). À lancer après l'archivage des séries en cours.

## 25. Avenant v20 (8 novembre) : boucle lente, version 2. Le 9 qui restaure l'harmonie

Statut : le montage est en strate 1. La lecture (« la sagesse restaure l'accord là où il semble absent ») est en strate 3.

### 25.1 Pourquoi une seconde version

La série du §19 (15 vies, « tous ≈ TΩ ») a testé une version appauvrie de l'hypothèse. Les critères C1 à C3 récompensaient la cohérence **présente**, sur des stimuli souvent déjà bien accordés. L'hypothèse de Bertrand est différente : chercher l'harmonie, c'est **la rétablir là où elle semble absente**. Le 9 doit être jugé sur ce qu'il répare.

Deux exigences en découlent :
1. **Partir d'une dissonance apparente qui cache une structure,** et récompenser le retour de l'accord.
2. **Ne rien récompenser quand il n'y a rien à restaurer.** Un 9 qui « trouve » de l'harmonie dans du pur hasard fabrique un attracteur parasite.

### 25.2 Situations dissonantes

| Type | Construction | Ce qu'elle contient |
| --- | --- | --- |
| Dissonance à structure cachée (DS) | séquence de la tâche, gigue des instants de ± J (J calibré au §25.5), et **état initial aléatoire** des motifs (amplitude comparable au régime établi, phases tirées au hasard) | un rythme réel, brouillé au départ |
| Hasard pur (HP) | intervalles mélangés comme au §20.3, à énergie égale, même état initial aléatoire | rien à restaurer |

### 25.3 Le critère de restauration C4

- **Fenêtres :** précoce, les 2 premiers cycles de séquence après le début ; tardive, les 3 derniers cycles de la stimulation.
- **Restauration d'un essai :** R = PLV_stim(tardive) − PLV_stim(précoce). C'est le retour de l'accord avec le rythme du monde.
- **Critère :** C4 = moyenne de R sur DS − moyenne de R sur HP.

Le 9 maximise C4 avec les mêmes modalités qu'au §19.4 : 5 pas d'Adam sur log ω après chaque tâche, sans étiquettes, avec la mémoire a apprise gelée. Il est récompensé quand l'accord revient là où il y a une structure, et pénalisé quand il en invente là où il n'y en a pas.

**Variante exploratoire C4e, descriptive et sans seuil :** l'intensité vécue règle la consolidation. Le pas du 9 sur une tâche est multiplié par l'erreur de la mémoire rapide sur cette tâche (1 − exactitude finale, normalisée sur la vie). Une tâche ratée marque davantage qu'une tâche réussie.

### 25.4 Conditions

| Code | Description |
| --- | --- |
| TΩ | tempéraments tirés comme V2, jamais modifiés (comparaison principale) |
| C2 | contraste du §20 (cohérence sur structuré moins mélangé, stimuli propres), pour savoir si la restauration ajoute quelque chose |
| C4 | restauration |
| C4e | restauration pondérée par l'erreur (exploratoire) |

### 25.5 Garde-fous (avant la série)

1. **Calibrage de la gigue J,** sur des vies réservées (7900 à 7902), jamais réutilisées. On choisit J dans {0,15 ; 0,25 ; 0,35}, le plus petit pour lequel TΩ, en transfert dissonant, met entre 30 et 120 époques au passage stable : loin du plancher et loin de la censure. Si aucune valeur ne convient, on le dit et on s'arrête.
2. **Pas d'harmonie inventée :** sans apprentissage, sur 5 configurations aléatoires de Ω, la restauration moyenne sur HP doit rester inférieure à 20 % de celle sur DS.
3. **Non-redondance avec C2 :** sur 20 configurations aléatoires de Ω, la corrélation entre C4 et C2 doit être inférieure à 0,8. Sinon, C4 mesure la même chose que C2 ; on le rapporte, et la comparaison C4 contre C2 devient descriptive.

### 25.6 Évaluation du transfert

Après la vie (10 tâches, comme au §19.4), Ω est gelée :
- **Transfert dissonant (mesure principale) :** 5 tâches nouvelles avec gigue J et état initial aléatoire. On mesure les époques jusqu'au passage stable, la mémoire repartant de zéro, avec censure à 200.
- **Transfert propre (secondaire) :** comme au §19.5.
- **Contrôle d'hallucination (secondaire) :** sur HP, l'exactitude reste au hasard (≤ 0,35) pour toutes les conditions.

### 25.7 Préenregistrement

- **Vies :** 7000 à 7014 (15), appariées entre conditions.
- **Comparaison principale :** C4 contre TΩ sur le transfert dissonant. Il faut au moins 13 vies sur 15 en faveur de C4 (p ≈ 0,004).
- **Comparaison secondaire :** C4 contre C2 sur le transfert dissonant, au même seuil. Elle reste descriptive si le garde-fou 3 échoue.
- **À rapporter :**
    - le déplacement de log ω (même règle qu'au §23.3 : médiane < 0,2 → « non concluant, 9 trop lent ») ;
    - la trajectoire de C4 avant et après chaque pas ;
    - la dispersion finale.

### 25.8 Lecture des issues

| Résultat | Conclusion |
| --- | --- |
| C4 > TΩ et C4 > C2 | un 9 entraîné à restaurer l'accord fait apprendre plus vite dans la dissonance, au-delà du contraste simple |
| C4 > TΩ, C4 ≈ C2 | la boucle lente aide dans la dissonance, mais la restauration n'ajoute rien au contraste |
| C4 ≈ TΩ | dans ce montage, restaurer l'accord n'apprend rien de transférable ; à rapporter tel quel |
| HP > 0,35 pour C4 | le 9 invente de l'harmonie : attracteur parasite, résultat principal invalidé |

### 25.9 Coût

4 conditions × 15 vies, avec une vie plus longue (stimuli DS et HP), soit environ 1 h à 1 h 30 en parallèle. Le calibrage de J ajoute environ 30 min.

## 26. Avenant v21 (8 novembre) : trois tests issus du dialogue avec Gemini

Ces tests sont des **propositions**, à lancer après la boucle lente v2 (§25). Ils ne sont pas encore préenregistrés : les seuils seront fixés dans un avenant au moment du lancement, avant toute donnée.

### 26.1 La dissonance utile (« le taon »)

- **Hypothèse :** un 9 sage peut **baisser** la cohérence interne (casser l'unisson, le consensus mou) pour **augmenter** l'accord avec la structure du monde.
- **Montage :** une vie où les premières tâches installent un unisson trompeur. Les tâches 1 à 5 sont résolubles avec des tempéraments resserrés ; les tâches 6 à 10 exigent une dispersion.
- **Mesure :** les trajectoires de PLV_int (cohérence interne) et de PLV_stim (accord au monde) au moment du changement.
- **Prédiction :** sous C4 (restauration), la cohérence interne baisse d'abord, puis l'accord au monde remonte au-dessus de son niveau de départ. Sous C1 (cohérence seule), la cohérence interne reste haute et l'accord au monde reste bas.

### 26.2 Le désapprentissage du 9

- **Hypothèse :** mûrir, c'est aussi défaire des interdits devenus anachroniques. Un 9 qui ne fait qu'accumuler se rigidifie, comme un trauma enkysté.
- **Montage :**
    - le 9 garde une liste de « clauses » apprises de ses conflits : des configurations de Ω pénalisées après une erreur ;
    - à mi-vie, la structure du monde change, et certaines de ces clauses deviennent fausses ;
    - deux variantes sont comparées : avec oubli (une clause qui n'a pas servi depuis k tâches perd son poids, comme dans les solveurs qui réduisent leur base de clauses) et sans oubli.
- **Prédiction :** après le changement, la variante avec oubli se réadapte plus vite. Celle sans oubli reste piégée par ses anciennes interdictions.

### 26.3 Trois individus et le recollement (laplacien de faisceau)

- **Hypothèse :** des accords deux à deux peuvent ne pas se recoller en une langue commune, et cet obstacle se mesure.
- **Montage :**
    - trois individus apprennent deux à deux des traductions σ_AB, σ_BC et σ_CA, normalisées pour être unitaires ;
    - on calcule l'écart de fermeture ‖σ_CA σ_BC σ_AB − I‖ ;
    - on calcule aussi le laplacien de faisceau correspondant (Hansen et Ghrist, 2019), qui localise la torsion.
- **Contrôles :**
    - le bruit de fermeture, estimé en réapprenant plusieurs fois la même traduction ;
    - un témoin où les mémoires commutent, et où l'holonomie doit disparaître.
- **Prédiction :** on ne parle d'obstacle au recollement que si l'écart dépasse nettement le bruit, et disparaît chez le témoin.

### 26.4 Critère de lecture pour un programme évolutif

À la suite de la remarque de Bertrand (« la rigidité prédictive ne s'applique pas à un processus évolutif »), le critère de Gemini est remplacé par celui de Lakatos.
- **Progressif :** chaque révision du cadre (par exemple C1 → C2/C3 → C4) prédit quelque chose de nouveau, qui est ensuite vérifié.
- **Dégénérescent :** les révisions ne font qu'absorber l'échec précédent, sans prédiction nouvelle.

Chaque avenant de ce fichier doit dire, pour la révision qu'il introduit, quelle prédiction nouvelle elle fait.

## 27. Avenant v22 (8 novembre) : refonte du §24, après l'essai sur les graines 6000–6001

### 27.1 Constat (instance CLI)

- **Le test est au plafond dès τ = 0,5 T₀ :** V2 et V0L y sont à 1,00. On aurait 30 égalités sur 30 : le test ne mesure rien, ce qui n'est pas une absence d'effet.
- **Cause, propre à la consigne :** avec un train d'impulsions, l'intervalle entre deux impulsions (0,25/1,2ᵏ T₀) donne directement la classe dès qu'on en a vu deux. C'est une information de **durée**, que la limite temps-fréquence du §24.5 ne borne pas. Le §24 l'avait oubliée.
- **Retirer le repère d'ouverture ne suffit pas :** même avec une phase de départ aléatoire, deux impulsions suffisent à mesurer l'intervalle. Tant que le stimulus est fait d'impulsions, la cadence répond avant toute résonance.

### 27.2 Nouveau stimulus : une porteuse continue dans le bruit

- **Forçage du motif k :** A · cos(ω_s t + 2πk/4 + ψ) + bruit blanc d'écart-type σ, avec ω_s la fréquence de la classe et ψ tirée au hasard par essai. Il n'y a plus d'impulsions : aucune durée à mesurer, seule la fréquence porte la classe. L'ordre des motifs est conservé par le décalage de phase 2πk/4.
- **Énergie :** égale entre les classes, A fixe.
- **Hypothèse testée :** à faible rapport signal/bruit, un filtre déjà accordé (le tempérament) accumule l'énergie de la bonne fréquence plus tôt qu'une mémoire de même échelle sans tempérament.

### 27.3 Calibrage du bruit (avant la série)

Sur des graines réservées (6900 à 6902), jamais réutilisées, choisir σ parmi {0,5 ; 1 ; 2 ; 4} × A tel que :
- V2 soit entre 0,85 et 0,95 à τ = 8 T₀ (ni plafond, ni échec) ;
- V2 et V0L soient tous deux sous 0,50 à τ = 0,3 T₀ (le test démarre loin du plafond).

Si aucune valeur ne convient, on le dit et on s'arrête.

### 27.4 Grille, mesures et précisions

- **Grille :** τ ∈ {0,1 ; 0,2 ; 0,3 ; 0,5 ; 1 ; 2 ; 4 ; 8} **en unités de T₀** (8 = essai complet).
- **Mesure principale :** l'aire sous la courbe d'exactitude en fonction de log τ, normalisée. Elle est continue, donc donne peu d'égalités.
- **Mesure secondaire :** τ₅₀, première durée où l'exactitude atteint 0,50 **et y reste** à la durée suivante, la courbe pouvant ne pas être monotone (erreur-type d'environ 0,035).
- **Classifieur :** 50 exemples par classe pour l'apprentissage (graine 100 + s) et 50 pour le test (graine 300 + s). Normalisation recalculée à chaque τ sur l'apprentissage tronqué. Le choix de l'instance CLI est validé.
- **Étape 1 :** apprentissage complet de la mémoire sur le **nouveau** stimulus (porteuse dans le bruit), à la même valeur de σ.

### 27.5 Contrôle

- **Bruit seul,** sans porteuse : l'exactitude de chaque variante doit rester ≤ 0,35 à toutes les durées.
- **Différence :** l'ancien contrôle « aucune avance précoce en mélangé » est retiré. Le comptage d'impulsions n'existe plus dans ce stimulus.

### 27.6 Critère (préenregistré ici, avant toute donnée sur le nouveau stimulus)

- V2 a une aire supérieure à celle de V0L sur **au moins 22 graines sur 30** (graines 6000 à 6029), soit un test des signes unilatéral, p ≈ 0,008.
- **Puissance :** la confirmation V2 contre V0L avait donné 27/30 puis 21/30 sur le passage stable. Le seuil est donc exigeant. Un résultat entre 18 et 21 sera rapporté comme « même sens, non établi ».
- Si V2 et V0L finissent à des niveaux différents à τ = 8 (écart > 0,05), l'avance précoce ne peut pas être séparée d'une avance globale ; on le rapporte comme tel.

### 27.7 Critère de Lakatos (§26.4)

**La prédiction nouvelle de cette révision :** l'écart V2 − V0L doit être **maximal aux durées intermédiaires** (1 à 2 T₀) et **se réduire** à τ = 8. Si l'écart est constant sur toutes les durées, le tempérament donne une avance globale, et non un « sentir avant de voir ».

### 27.8 Référence

Bar et coll. (2006), « Top-down facilitation of visual recognition », *PNAS* 103(2), 449–454. Strate 2, sans conséquence sur le test.

## 28. Avenant v23 (8 novembre) : corrections du §25 avant le calibrage de J, et définitions du §26

### 28.1 Le contrôle d'« harmonie inventée » (remplace les §25.6, dernière puce, et §25.8, dernière ligne)

L'exactitude de classification était le mauvais instrument. HP conservait la cadence moyenne de chaque classe, donc l'exactitude restait haute pour une raison sans rapport avec le 9.

- **Nouveau HP :** les intervalles sont tirés selon une loi **commune à toutes les classes**, L ~ U(0,2 ; 1,8) × pas de référence, où le pas de référence est la moyenne géométrique des pas des 4 classes. L'énergie est égale, l'état initial aléatoire. HP ne porte plus aucune information de classe.
- **Rythme de référence pour PLV_stim sur HP :** chaque essai HP est apparié à un essai DS d'une classe donnée, et on prend la période nominale de cette classe.
- **Ce qu'est une harmonie inventée :** un 9 qui fait **remonter l'accord sur HP** davantage que des tempéraments fixes.
- **Contrôle :** R(HP) sous C4 n'est pas supérieur à R(HP) sous TΩ. Écart moyen < 0,05, et pas plus de 10 vies sur 15 en faveur de C4. Sinon, le résultat principal est invalidé.

### 28.2 Témoin apparié C2d

- **C2d :** même critère de contraste que C2, mais calculé sur les stimuli **dissonants** (PLV_stim sur DS moins PLV_stim sur HP), comme C4.
- La comparaison secondaire du §25.7 devient **C4 contre C2d**. C4 contre C2 reste descriptive : son écart pourrait venir de l'appariement des distributions, et non du critère.

### 28.3 Le raccourci de C4 est fermé

- **Nouvelle définition :** C4 = R(DS) − |R(HP)|. Toute dérive sur HP, montante ou descendante, est pénalisée. Le 9 ne peut plus gagner en rendant le hasard « moins cohérent avec le temps ».
- **À rapporter séparément,** par vie et par tâche : R(DS) et R(HP).

### 28.4 Garde-fou 3 (non-redondance)

Il reste le test sur 20 configurations aléatoires de Ω. On ajoute, en descriptif, la corrélation des **variations** de C4 et de C2d le long des trajectoires d'apprentissage. On reconnaît que c'est un test d'indépendance faible.

### 28.5 Précisions

- **Fenêtres, en unités de T₀ de la tâche :** précoce [0 ; 1 T₀] ; tardive, les 3 derniers T₀ de la stimulation. L'état initial aléatoire se dissipe en environ 1/γ ≈ 1,6 unité, à l'intérieur de la fenêtre précoce.
- **Table d'issues complétée :**

| Résultat | Conclusion |
| --- | --- |
| C4 < TΩ (au moins 13 vies sur 15 contre C4) | la restauration nuit : le 9 dérègle les tempéraments ; à rapporter |
| C4 ≈ TΩ et C4 > C2d | effet relatif sans gain absolu ; non concluant |

### 28.6 Prédiction nouvelle du §25 (critère de Lakatos, §26.4)

Sous C4, l'avantage sur TΩ doit apparaître **dans le transfert dissonant, et pas, ou peu, dans le transfert propre**. Les versions précédentes du 9 (C1 à C3) ne prédisaient pas cette dissociation. Si C4 gagne autant en transfert propre, la révision n'apporte rien de spécifique.

### 28.7 Définitions pour le §26 (toujours non préenregistré)

**26.1, le taon.**
- **Tâches 1 à 5 :** 2 classes (raison 1,2), résolubles avec des tempéraments resserrés.
- **Tâches 6 à 10 :** 4 classes de raison 1,5, sur une bande large, qui exigent une dispersion.
- **Garde-fou de falsifiabilité :** TΩ resserré (écart-type de log ω = 0,1) atteint le passage stable en 30 époques au plus sur les tâches 1 à 5. Sur les tâches 6 à 10, il met au moins deux fois plus d'époques que TΩ dispersé. Sinon, le montage ne pose pas la question, et on le redéfinit.

**26.2, les clauses et l'oubli.**
- **Une clause :** une pénalité gaussienne dans l'espace de log ω, centrée sur la configuration de Ω au moment d'une tâche ratée (erreur finale > 0,3), de largeur w = 0,2. Le critère du 9 devient C − Σ_c α_c exp(−‖log ω − μ_c‖² / 2w²).
- **Oubli :** α_c est multiplié par ρ à chaque tâche, avec ρ = 0,7 (avec oubli) ou ρ = 1 (sans oubli).
- **Témoin contre la confusion avec un apprentissage plus rapide :** une variante sans clauses, avec un pas du 9 doublé.
- **Prédiction :** après le changement de monde à mi-vie, la variante avec oubli se réadapte plus vite que la variante sans oubli **et** que le témoin à pas doublé.

**26.3, le faisceau.**
- **Plancher de bruit :** apprendre chaque traduction deux fois (graines différentes). Le bruit de fermeture est la fermeture obtenue en composant ces doublons, à laquelle on ajoute le témoin commutatif.
- **Règle :** on parle d'obstacle au recollement seulement si l'écart dépasse le 95ᵉ centile du plancher, sur au moins 22 graines sur 30.
- **Référence :** Hansen et Ghrist (2019), « Toward a spectral theory of cellular sheaves », *Journal of Applied and Computational Topology*.

**26.4 :** chaque test du §26, une fois préenregistré, devra énoncer sa prédiction nouvelle, comme le §27.7 et le §28.6.

## 29. Avenant v24 (8 novembre) : derniers arbitrages avant lancement des §27 et §25

### 29.1 Le §27 (« sentir avant de voir »)

**Critère principal (remplace le §27.6, préenregistré ici, avant toute donnée sur le nouveau stimulus).**
- D_tôt = moyenne de (exactitude V2 − exactitude V0L) sur τ ∈ {1 ; 2} T₀.
- D_fin = (exactitude V2 − exactitude V0L) à τ = 8 T₀.
- **Mesure principale : Δ = D_tôt − D_fin.** Il faut Δ > 0 sur au moins 22 graines sur 30.

C'est la traduction directe de « sentir avant de voir » : une avance qui se concentre tôt et se résorbe ensuite.

**Critère secondaire :** l'aire sous la courbe sur τ ≤ 2 T₀ seulement, V2 contre V0L, avec le même seuil. L'aire sur toute la plage devient descriptive : un avantage global la ferait passer à elle seule.

**Calibrage du bruit (remplace le §27.3) :**
- σ est choisi pour que la **moyenne de V2 et V0L** soit entre 0,85 et 0,95 à τ = 8, et pour que les deux soient sous 0,50 à τ = 0,3.
- On rapporte l'écart V2 − V0L à τ = 8 dès le calibrage.
- Le calibrage se fait sur 3 graines réservées ; son bruit (environ 0,035 par graine) est rapporté.

**Convention du bruit :**
- C'est un bruit blanc gaussien de densité spectrale σ²A².
- **Mise en œuvre :** à chaque pas, la valeur du forçage reçoit σ·A·N(0, 1)/√DT, tirée indépendamment par pas et par motif. Le rapport signal/bruit ne dépend donc pas du pas DT.

**Contrôle bruit seul (remplace le §27.5) :** la moyenne sur les graines est ≤ 0,30 à chaque durée (le hasard est à 0,25). On rapporte aussi le maximum individuel, sans en faire un critère.

**Lecture :** « filtre accordé » veut dire ici **bande couverte**. Les fréquences de V2 sont tirées par strates sur la bande, et ne sont pas posées sur celles des classes. Une avance éventuelle viendrait d'une couverture de bande, et non d'un accord à la classe.

**Graines :** 6000 et 6001 ont servi à l'essai sur l'ancien stimulus à impulsions. Le stimulus étant neuf, on les garde, et c'est consigné.

### 29.2 Le §25 (boucle lente v2)

- **Contrôle d'exactitude rétabli sur le nouveau HP,** en complément de R(HP) : la moyenne sur les graines est ≤ 0,30 (attendu 0,25).
- **C4 = R(DS) − |R(HP)| :** la valeur absolue n'est pas dérivable en 0, ce qu'Adam supporte. On rapporte le **signe de R(HP) au départ** de chaque vie.
- **Résidu de l'état initial dans la fenêtre tardive :** environ 4 % à t = 5. À confirmer au calibrage de J. Au-delà de 10 %, la fenêtre tardive est décalée d'un T₀ vers la fin, et c'est consigné.

### 29.3 Le §26.3 (faisceau) : définition du plancher de bruit

Chaque traduction est apprise deux fois, σ et σ′, avec des graines différentes.
- **Fermeture mesurée :** X = σ_CA σ_BC σ_AB ; l'écart est ‖X − I‖.
- **Plancher de bruit :** N = (σ′_AB† σ_AB)(σ′_BC† σ_BC)(σ′_CA† σ_CA), soit un aller-retour par lien. Il contient autant de traductions apprises, mais aucune courbure ne peut y apparaître. L'écart est ‖N − I‖, et sa distribution sur les graines donne le plancher.
- **Témoin commutatif :** la même procédure, avec des mémoires qui commutent.
- **Règle :** on parle d'obstacle seulement si ‖X − I‖ dépasse le 95ᵉ centile de ‖N − I‖ sur au moins 22 graines sur 30, et pas chez le témoin.
- **Référence vérifiée :** Hansen et Ghrist, « Toward a spectral theory of cellular sheaves », *Journal of Applied and Computational Topology* (2019), arXiv:1808.01513.

## 30. Avenant v25 (9 novembre) : après le calibrage du §27

### 30.1 Extension de la grille de σ : validée

Aucune valeur de {0,5 ; 1 ; 2 ; 4} ne satisfait le §29.1 : la plage utile est entre 0,5 et 1. L'extension {0,6 ; 0,7 ; 0,8 ; 0,9} est **validée et déclarée comme déviation** du §27.3. Elle ne change ni le critère ni les graines de confirmation. On garde les mêmes graines réservées, 6900 à 6902. Si plusieurs valeurs conviennent, on prend la plus grande, la plus bruitée, qui éloigne le plus le plafond.

### 30.2 La zone « tôt » doit suivre la physique, pas une durée fixée d'avance

À σ = 0,5, les deux variantes sont encore au hasard à τ = 1 T₀. Elles montent entre 2 et 8 T₀. C'est la limite temps-fréquence annoncée au §24.5 : environ 5 cycles pour séparer des fréquences de raison 1,2. La fenêtre D_tôt du §29.1 (τ ∈ {1 ; 2} T₀) tomberait donc dans la zone de hasard, où aucune avance ne peut se voir.

**Redéfinition par une règle, sans regarder les écarts entre variantes :**
- **Grille de durées :** {0,1 ; 0,2 ; 0,3 ; 0,5 ; 1 ; 2 ; 3 ; 4 ; 6 ; 8} T₀. On ajoute 3 et 6.
- **Zone de montée :** au σ retenu, sur les graines réservées, ce sont les durées où la **moyenne de V2 et V0L** est comprise entre 0,40 et 0,75. Elle est fixée et consignée avant la série, à partir de la seule courbe moyenne.
- **D_tôt :** moyenne de (V2 − V0L) sur la zone de montée. **D_fin :** (V2 − V0L) à τ = 8. **Critère principal inchangé :** Δ = D_tôt − D_fin > 0 sur au moins 22 graines sur 30 (6000 à 6029).
- **Si la zone de montée contient moins de deux durées,** on prend les deux durées de la grille les plus proches d'une moyenne de 0,55, et c'est consigné.

### 30.3 Lecture honnête, écrite avant la série

- Sur les 3 graines de calibrage, à σ = 0,5, V2 n'est pas en avance (0,83 contre 0,84 à τ = 8). Ce n'est pas un test, mais l'attente doit être modeste.
- La physique borne l'hypothèse. Au mieux, le tempérament fait « sentir un peu avant », **dans la zone de montée**. Il ne peut pas faire décider en dessous de la limite temps-fréquence. Une issue nulle sera lue comme : « une bande couverte d'avance ne raccourcit pas le temps nécessaire pour distinguer des rythmes proches ».
- **Prédiction nouvelle (Lakatos) :** l'avance de V2, si elle existe, est maximale au milieu de la zone de montée, et nulle à ses deux extrémités, au hasard comme au plateau.

### 30.4 Ordre des travaux

1. Commiter `exp_B4_porteuse.py` et ce fichier **avant** la série.
2. Calibrage étendu de σ (§30.1), puis fixation de la zone de montée (§30.2).
3. Série du §27 (90 apprentissages).
4. En parallèle : calibrage de J pour le §25.
5. Mettre à jour TODO.md et DevPlan.md : l'essai du §24 au plafond, la refonte du §27, le calibrage.

## 31. Avenant v26 (10 novembre) : correction du §30.1, et un biais du stimulus en faveur de l'échange

### 31.1 Erreur de sens au §30.1

À σ = 0,5, la moyenne était de 0,836, donc **sous** la cible de 0,85. Il fallait réduire σ, pas l'augmenter. La phrase « la plage utile est entre 0,5 et 1 » du §30.1 est fausse. L'erreur est dans l'avenant : l'instance CLI l'a reprise sans la recouper, et elle l'a signalée. L'extension {0,6 ; … ; 0,9} est donc sans objet.

### 31.2 Un biais du stimulus du §27.2

Le forçage donne au motif k la phase 2πk/4. Deux motifs voisins sont donc toujours en **quadrature**. C'est exactement la forme des modes propres de V0L. Un couplage antisymétrique réel entre deux motifs a pour modes propres e_a ± i·e_b, soit deux motifs décalés d'un quart de tour. La porteuse se projette donc presque entièrement sur un mode d'échange de V0L, alors que les rotations sur soi de V2 ne relient pas les motifs entre eux. Le stimulus favorise l'échange par construction.

C'est cohérent avec ce que montre le calibrage : V0L est devant V2 à toutes les valeurs de σ, de 0,05 à 0,11 à τ = 8. Ce n'est pas un test, mais le biais suffit à l'expliquer.

**Correction :** la phase de chaque motif est tirée **indépendamment**, au hasard, à chaque essai : ψ_k ~ U(0, 2π). Plus aucune relation de phase fixe entre motifs, donc aucune structure n'est favorisée. La fréquence reste la seule porteuse de la classe.

### 31.3 Recalibrage de σ, vers le bas

- Le stimulus change, il faut recalibrer.
- **Grille descendante :** σ ∈ {0,3 ; 0,35 ; 0,4 ; 0,45 ; 0,5}, sur les mêmes graines réservées (6900 à 6902). Elle est validée et déclarée comme deuxième déviation du §27.3.
- **Règle inchangée :** on retient la moyenne de V2 et V0L entre 0,85 et 0,95 à τ = 8, la plus grande valeur de σ qui convient, et la zone de montée fixée par la règle du §30.2.
- **Si rien ne convient :** on s'arrête, et on passe à la recherche automatique par dichotomie, mise de côté pour l'instant. Celle-ci ne regarde que la moyenne des deux variantes, jamais leur écart.

### 31.4 Ce qu'on retient déjà

Avec une structure de phase en quadrature entre motifs, l'échange (V0L) suit mieux le stimulus que la rotation sur soi (V2). C'est l'image inverse du résultat B4, où les impulsions frappaient un motif à la fois. Strate 1, sur 3 graines, à confirmer.

En lecture (strate 2) : la rotation sur soi convient aux rythmes portés par chaque élément ; l'échange convient aux ondes qui voyagent d'un élément à l'autre. On rejoint la quadrature comme angle du transfert maximal.
