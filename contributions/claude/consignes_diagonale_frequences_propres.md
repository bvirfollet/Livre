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
