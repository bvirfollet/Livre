# K_ana optimal — mode opératoire (à relire avant tout code)

> **Revue du 2026-12-29** (`Revue_protocoles_2026-12-29.md`) : clos, remplacé par la v2 sans données.

Rédigé le 2026-12-27. **Statut : validé par Bertrand le 2026-12-27. Aucun code écrit, aucune simulation lancée.**
Commité, ce document vaut préenregistrement.

## 1. Question

Existe-t-il une intensité de mesure K_ana intermédiaire qui fait **mieux** que trancher tout de suite, et mieux
qu'une mémoire classique ?

Origine : §5 du manuscrit (cloche sur la justesse du choix, Strate 3, « non encore vérifiée en simulation »).
Aucune simulation du projet, sur les branches locales et distantes, ne l'a établie à ce jour.

### Ce qui ne serait pas une preuve

- **La cloche seule.** Avec une échéance T, un K_ana trop faible ne tranche pas à temps et un K_ana trop fort
  renvoie l'indice de départ. Un maximum intermédiaire est presque acquis par construction.
- **Le déplacement en 1/τ.** En remplaçant H₀ par s·H₀, K_ana par s·K_ana et T par T/s, l'équation est
  inchangée. C'est une identité (elle sert ici de test d'intégration, pas de résultat).
- **L'optimum sans échéance.** Sans T, un K_ana très faible finit toujours par trancher. La branche gauche de la
  cloche n'existe que par l'échéance, qui est donc fixée d'avance.

## 2. Système

La plaque de l'oracle 9 (`scripts/oracle_plaque.py`, figures v2), calcul dans les 144 modes (m, n) ≤ 12, Ω = 0.

- 8 motifs ξ_p : 6 motifs de base orthogonaux et 2 illusions A′ = A + δ·(mode de détail), renormalisées.
- Poids de mémorisation w_p : 1,5 pour A1 et A2, 1 pour les autres.
- Mémoire linéaire : W = Σ_p w_p ξ_p ξ_p†. La correction diagonale de la base de l'oracle 9 (environ 0,01) est
  **omise** : elle sortirait du sous-espace des 144 modes. Écart assumé.
- Hamiltonien : H₀ = κ(−Δ) − W, avec κ = 0,05.
- Sauts : L_p = √K · |e_p⟩⟨e_p|, p = 1…8 (choix des e_p : voir §9).
- **Le premier saut est la décision.**

Évolution sans saut : H_eff = H₀ − (i/2)·K·Σ_p |e_p⟩⟨e_p|, et ψ̃(t) = exp(−i H_eff t) ψ₀ (non normalisé).

Probabilité de décider p avant T : P_p = K ∫₀ᵀ |⟨e_p|ψ̃(t)⟩|² dt.

Probabilité de ne rien décider : N = ‖ψ̃(T)‖². On a exactement Σ_p P_p + N = 1.

Le calcul est exact (aucun tirage de trajectoires). C'est l'équation de l'annexe B.5 limitée au premier saut.

## 3. Sondes et mesures

- Indice : ψ₀ = normalisé(ξ_c + σ·z), z bruit complexe gaussien de norme 1.
- Par graine : 200 sondes sur les illusions (100 A1′, 100 A2′), 100 sondes sur A1 et A2 (contrôle du coût).
  Les mêmes sondes servent à tous les K et à toutes les comparaisons.
- Trois sorties, toujours rapportées : **juste**, **fausse**, **non résolue**. Une non-résolution est une
  information d'état, pas une erreur à forcer ; dans les critères, elle compte comme « pas juste ».
- Descriptif : juste / résolue.

### Échelle de temps

τ = 2π / (E_max − E_min), où les E sont les valeurs propres de H₀ restreint au sous-espace des 8 motifs.
τ se calcule sans connaître la bonne réponse. Échéance : T = 10·τ. Variable balayée : c = K·τ, 25 valeurs
logarithmiques de 0,01 à 100.

### Indicateurs de paysage (descriptifs, ajout du 2026-12-27 avant tout code)

Écrits par graine dans le JSON de sortie, sans calcul de spectre, hors critères :
R_F = ‖W‖_F / ‖κ(−Δ)‖_F ; ΔE(A, A′) = ⟨A|H₀|A⟩ − ⟨A′|H₀|A′⟩ pour les deux paires ; **fuite**
‖(1 − Π) H₀ Π‖ (norme spectrale), Π projecteur sur l'espace des 8 motifs.

Valeurs structurelles sur les graines 9910-9912 (δ = 0,6 avant calibrage, aucune dynamique simulée) :
R_F = 6,08 ; ΔE de −0,16 à −0,15 ; fuite ≈ 0,016.

## 4. Comparateurs classiques

Reconnaissance par la descente : le motif p est reconnu si |⟨ξ_p|ψ_final⟩|² > 0,9 (convention de l'oracle 9) ;
sinon la sonde est non résolue.

1. **Descente de Hopfield** : l'énergie de l'oracle 9 (softmax, β = 16), relaxation depuis le même indice.
2. **Marche aléatoire classique** : populations sur une base orthonormée (les e_p complétés), taux de passage
   Γ_ij = |⟨i|H₀|j⟩|²·τ (ħ = 1), population initiale |⟨i|ψ₀⟩|², absorption au taux K sur les e_p, même T. Elle reçoit
   son propre c, choisi sur les graines de calibrage comme celui du système quantique.

## 5. Étapes

| Étape | Contenu | Graines | Sortie |
|---|---|---|---|
| 0 | Branche `dev/kana-optimal`, partie de `dev/oracle-9` ; commit de ce document | — | préenregistrement |
| 1 | Code et tests (§6) | 9910 | tests verts |
| 2 | Calibrage : δ, σ, puis c* | 9910-9912 | valeurs gelées, commitées |
| 3 | Série | 9200-9229 | JSON, tableau, courbes |
| 4 | Lecture avec Bertrand ; citation éventuelle | — | si validé : entrée dans `test_plan.md`, puis `Simulations_API.md` |

**Calibrage.**
- δ, graine par graine, par dichotomie : la descente de Hopfield reconnaît A′ dans 20 à 60 % des cas (cible
  40 %) et A dans au moins 90 %. Seul le comparateur classique est regardé.
- σ : départ à 0,3 (valeur de l'oracle 9), ajusté seulement si le critère sur δ ne peut pas être atteint. Une
  seule valeur, commune aux trois graines.
- **δ gelé pour la série : la médiane des trois δ calibrés.** Aucun recalibrage sur 9200-9229. La réussite de la
  descente est rapportée graine par graine ; aucune graine n'est exclue si elle sort de la fenêtre 20-60 %.
- c* : la valeur de c qui maximise la moyenne de P(juste) sur les illusions, graines 9910-9912. Puis gelée.

## 6. Tests avant la série

Unitaires :
- K = 0 : norme conservée, aucune décision.
- Fermeture : Σ_p P_p + N = 1 à 10⁻⁸ près.
- Cas à deux niveaux, comparé à la solution analytique.

Intégration (graine 9910) :
- Invariance d'échelle (s·H₀, s·K, T/s) : mêmes probabilités.
- K très grand (option A seulement) : P_p tend vers |⟨e_p|ψ₀⟩|² (gel de Zénon).
- Intégrale par diagonalisation de H_eff contre intégration pas à pas. H_eff n'est pas hermitien : on rapporte
  le conditionnement des vecteurs propres.
- Contre-épreuve par 2 000 trajectoires à sauts sur 3 sondes.

Si un test échoue, la série n'est pas lancée.

## 7. Critères (fixés avant toute donnée)

Unité : la graine. Seuil : au moins 22 graines sur 30 (test des signes unilatéral, p ≈ 0,008). Marge : 0,05 sur
P(juste) moyenne des sondes d'illusion.

| Critère | Énoncé | S'il échoue |
|---|---|---|
| C1 | P(c*) − P(c = 100) ≥ 0,05 | explorer n'apporte rien par rapport à trancher tout de suite |
| C2 | P(c*) − P(descente de Hopfield) ≥ 0,05 | pas d'avantage sur la mémoire classique |
| C3 | P(c*) − P(marche classique à son propre optimum) ≥ 0,05 | les interférences n'y sont pour rien |
| C4 | max_c P(c) − P(c*) ≤ 0,02 | le réglage ne se transfère pas d'un paysage à l'autre |

**Faiblesse connue de C2 en option A (§9).** La base orthogonalisée contient déjà la distinction entre A et A′.
Estimation à la main (non calculée en simulation) : une mesure immédiate réussirait environ 0,7 des sondes
d'illusion, contre 0,4 visé pour la descente. C2 serait donc presque acquis par la base seule et ne dirait rien
de K_ana. **Les critères discriminants sont C1 et C3.**

**Veto sur le coût :** sur les sondes A, P(juste) à c* ne doit pas être inférieur de plus de 0,05 en moyenne à
celui de la descente. Sinon, la lecture est « libère, mais abîme ce qui était juste ».

**Lecture.**
- C1 à C4 et veto : un K_ana optimal utile et transférable est établi **dans ce modèle** (Strate 1, avec cette
  réserve).
- C1 seul : il existe un optimum, sans avantage sur le classique.
- C1 en échec : la prédiction du §5 n'est pas soutenue ; le texte devra le refléter.

La courbe P(c) complète est tracée et rapportée, à titre descriptif, quel que soit le résultat.

## 8. Règle d'arrêt et limites

- Un seul amendement est admis après le calibrage, écrit et commité avant la série. Aucun après.
- Si le calibrage de δ échoue, on le dit et on s'arrête.
- **Un échec est plausible :** rien ne garantit que H₀ transporte l'indice vers A′ plutôt que vers A, mémorisé
  plus fort.
- Portée : un modèle de 144 modes, une mémoire linéaire, des sauts projectifs. Aucun énoncé sur la cognition
  humaine n'en découle directement.
- *K_ana est ici constant et imposé. L'asservissement à l'état (γ) — c'est-à-dire la synchronisation dynamique
  de l'intensité de mesure sur les périodes de Rabi propres au paysage — et le lien K_ana ↔ β ne sont pas testés
  dans ce protocole.*

**Perspectives si C1 échoue** (ajout descriptif, hors préenregistrement du présent run). L'hypothèse à examiner
serait un paysage trop peu structuré, où l'évolution disperse l'indice au lieu de le conduire vers A′. Les
valeurs du §3 (R_F = 6, fuite faible) ne l'indiquent pas à δ = 0,6.
1. Approfondir la mémoire face au terme cinétique : augmenter uniformément les w_p, ou réduire κ.
2. Rééquilibrer le contraste (A, A′) : réduire l'écart des poids 1,5 / 1, ou choisir un mode de détail moins
   coûteux en énergie cinétique.

Un échec de C1 reste un échec de ce préenregistrement, quels que soient les indicateurs. Toute remédiation ferait
l'objet d'un nouveau préenregistrement, sur des graines neuves.

## 9. Sur quoi projettent les sauts ?

A et A′ se recouvrent fortement (|⟨A|A′⟩|² ≈ 0,74).

| Option | e_p | Conséquence |
|---|---|---|
| **A (retenue)** | motifs rendus orthogonaux (Löwdin, sans ordre privilégié) | la mesure peut distinguer A de A′ ; elle contient donc déjà une connaissance du détail |
| B | motifs bruts ξ_p | plus proche de « les croyances posent les questions » ; mais la mesure discrimine mal : depuis un état exactement A′, une décision immédiate (K très grand) ne donne A′ qu'à 0,63, contre 0,37 pour A |

**Décision : A en critère principal, B rapportée à titre descriptif.**

- En option A, la marche classique (C3) utilise la même base e_p, donc la même connaissance du détail : ce
  critère est particulièrement exigeant. La descente de Hopfield (C2) ne dispose pas de cette base. C1 compare à
  une mesure immédiate qui a la même connaissance.
- En option B, la fermeture Σ_p P_p + N = 1 reste exacte sans orthogonalité, puisque L_p†L_p = K·|ξ_p⟩⟨ξ_p| pour
  ξ_p normé. B reste inadaptée comme critère principal à cause de sa faible discrimination.

Les valeurs 0,63 et 0,37 sont celles de deux motifs isolés avec |⟨A|A′⟩|² = 0,74 (δ = 0,6 ; elles varient avec le
δ calibré). Ce n'est pas un plafond à K fini, la dynamique pouvant déplacer l'état. Une version antérieure de ce
document annonçait un plafond de 0,58, qui n'est que le rapport des taux à t = 0.

## Constats antérieurs à la série (2026-12-27)

Issus de `scripts/diag_paysage_oracle9.py` (graines 9910-9912, sans dynamique avec sauts). Ils ne modifient
aucun critère ; ils sont consignés parce qu'ils étaient connus avant la série.

- Sous H₀, aucune barrière entre les motifs ; chaque paire (A, A′) est un système à deux niveaux isolé.
- La descente réussit 0 % ou 100 % des sondes d'une illusion donnée : à σ = 0,3, le bruit ne les différencie
  presque pas. La cible de 40 % du §5 n'est atteinte que comme moyenne de deux paires en tout ou rien.
- Depuis A1′ exact (graine 9910), la probabilité de e_A1′ vaut 0,73 à l'instant initial et 0,45 en moyenne sous
  H₀ sans mesure. Un échec de C1 est attendu.

## 10. Livrables

`scripts/exp_kana_optimal.py`, `tests/test_kana_optimal.py`, `docs/results/kana_optimal_*.json`, entrées dans
`docs/TODO.md` et `docs/DevPlan.md`. Commits au format Conventional Commits, portée `triade`, sans mention d'IA
(règles de `simulations/CLAUDE.md`).
