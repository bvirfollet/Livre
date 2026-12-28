# Pourquoi l'étude H₀ (et la v2) ne pouvaient pas réussir

Rédigé le 2026-12-28, après les résultats. Exploratoire : graines déjà utilisées.
Vérifications : `tests/test_borne_immediate.py`.

## 1. Énoncé

Soient un H constant et hermitien, des détecteurs constants, et la décision au premier saut. Si la densité des indices
d'une classe p est ρ_p = α·Π_p + β·I, où Π_p est le détecteur qui compte pour p, alors **aucun H, aucune intensité K et
aucun horizon T ne font mieux que la décision immédiate**, à un terme d'ordre β près.

## 2. Preuve (saut de rang 1, |p⟩⟨p|)

Soit G la somme de tous les L†L et M = −G/2 − iH/K. La probabilité finale du saut p vaut ⟨ψ|X_p|ψ⟩, avec

M†X_p + X_p M = −|p⟩⟨p|.

On multiplie par X_p et on prend la trace. Le terme en H est la trace d'un commutateur : il disparaît. Il reste

**⟨p|X_p|p⟩ = tr(G X_p²)**, pour tout H.

Soit X⁰ la solution à H = 0 : (G X⁰ + X⁰ G)/2 = |p⟩⟨p|. Alors f = ⟨p|X_p|p⟩ = tr(|p⟩⟨p| X_p) est le produit scalaire de
X⁰ et X_p pour ⟨A, B⟩ = tr(A (GB + BG)/2). Cauchy-Schwarz donne f ≤ √f⁰·√f, donc **f ≤ f⁰**. ∎

À horizon fini, la probabilité de saut est inférieure à sa valeur à horizon infini. La preuve ne dépend ni de la
dimension, ni du nombre de détecteurs.

## 3. Le reste, dû au bruit

| σ | α | β |
|---|---|---|
| 0,1 | 0,990 | 0,001 |
| 0,3 | 0,916 | 0,011 |
| 0,6 | 0,722 | 0,035 |

H peut déplacer du poids entre les huit canaux et gagner au plus β sur la moyenne des quatre canaux notés. Le critère
exigeait +0,05 au-dessus de P(100) : **inatteignable** pour les 600 tirages et les 25 recherches (σ ≤ 0,6). La forme
ρ = α·Π + β·I vaut en espérance ; avec 100 indices par groupe, l'écart est de l'ordre de 0,001.

## 4. Pourquoi il reste un écart à Helstrom

Pour deux motifs de recouvrement r = |⟨A|A′⟩|, la mesure immédiate observe la **bonne** observable, mais floue :
contraste √(1 − r²) au lieu de 1. D'où une réussite de 1 − r²/2 (0,63) contre 1/2 + √(1 − r²)/2 (0,76). Le flou vient
des détecteurs eux-mêmes, et H ne peut pas le corriger pendant qu'ils agissent.

## 5. Erreurs de méthode

- Le contrôle de marge (H_Helstrom − P(100) ≥ 0,05) visait le mauvais plafond. Helstrom borne toute mesure ; ce
  dispositif est borné par sa décision immédiate.
- Aucun **témoin positif** : je n'ai jamais montré qu'un système connu passait le critère avant de le figer.
- §4 du préenregistrement (h « placé avant les détecteurs ») : faux, H et les détecteurs agissent ensemble.
- `Bilan_phase_positive.md`, précision (2) (« pas un théorème ») : faux pour ce montage. C'en est un.

## 6. Ce qu'il faut casser pour qu'une intensité optimale existe

| Voie | Hypothèse levée | Sens |
|---|---|---|
| A | ρ_p ≠ α·Π_p + β·I : l'indice n'a pas la forme du détecteur (vue partielle, association) | H doit **transporter** l'indice vers la réponse |
| B | H ou K dépendent du temps | explorer, puis trancher |
| C | dissipation sans décision avant la mesure | relaxer, puis lire |

La voie A est nécessaire mais pas suffisante : elle permet une cloche sans la garantir.

## 7. Règle pour le prochain préenregistrement

Avant de figer un seuil : calculer le plafond du dispositif, et exhiber un témoin positif qui passe tous les critères et
un témoin négatif qui les rate, sur des graines d'essai.
