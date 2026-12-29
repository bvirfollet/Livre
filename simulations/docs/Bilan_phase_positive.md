# Bilan de la phase positive (2026-12-28)

Phase : mémoires et lectures jugées contre des lois de probabilité classiques. **Tout ce qui suit est un résultat de
simulation sur ces modèles. Aucun n'est admissible comme résultat sur la cognition** (`Cahier_admissibilite.md`), et
aucun n'est inscrit dans `Simulations_API.md`.

## 1. K_ana optimal (protocole v2, graines 9200-9229)

Plaque à 144 modes, six motifs et deux illusions proches ; décision au premier saut, à l'intensité K.

**L'intensité sans dimension est c = K·τ**, où τ = 2π/(E_max − E_min) est le temps caractéristique de H₀ restreint aux
huit motifs, et l'horizon vaut T = 10·τ. Pour c ≪ 1, l'attente est longue et dépasse souvent l'horizon (à c = 0,01,
85 % des essais restent sans décision, comptés comme non réussis). Pour c ≫ 1, la mesure est quasi immédiate.

| Mesure | Valeur |
|---|---|
| Borne de Helstrom (toute lecture linéaire) | 0,740 |
| Meilleur c (100, bord de la grille) et mesure immédiate | 0,589 |
| Marche classique | 0,570 |
| Descente de Hopfield, non linéaire, descriptive | 0,999 |

- **Établi :** dans ce modèle, la réussite croît avec c ; il n'y a pas d'intensité intermédiaire optimale
  (C1 : 0/30, issue imposée par le théorème ci-dessous ; C3, contre une marche sans phases : 0/30 ; C4 et veto sont
  vides puisque c* est le point comparé, cf. `Revue_protocoles_2026-12-29.md`).
- **L'absence de « cloche » ne vient pas de la borne de la grille.** La courbe sature : à c = 100, la réussite est à
  moins de 0,01 de sa valeur à c = 10⁵ (test sur la graine 9910). Étendre la grille ne ferait pas apparaître
  d'optimum.
- **C'est un théorème de ce montage** (`Diagnostic_echec_H0.md`, ajouté après l'étude H₀). Si la densité des indices
  d'une classe vaut ρ_p = α·Π_p + β·I, où Π_p est son détecteur, et si H et les détecteurs sont constants, aucun H,
  aucun K et aucun horizon ne dépassent la décision immédiate, à un terme d'ordre β près (0,011 à σ = 0,3). La mesure
  immédiate reste loin de Helstrom parce que les détecteurs la rendent floue, et H ne peut pas le corriger pendant
  qu'ils agissent.
- **Étude H₀** (`Protocole_etude_H0.md`) : 0 cloche sur 600 tirages (six familles) et sur 25 recherches, comme
  l'impose le théorème ; le critère était inatteignable.
- **Portée :** le théorème ne dit rien si l'indice n'a pas la forme du détecteur, si H ou K dépendent du temps, ou si
  une dissipation sans décision précède la mesure.
- **Non établi :** rien sur d'autres formes de K_ana. La « cloche » du §5 du manuscrit n'est ni soutenue ni réfutée
  au-delà de ce modèle.

## 2. Graphe hétéro-associatif (test de composant, graines 9400-9429)

50 états en dimension 256, 1 à 4 successeurs, poids √p, états duaux.

- **Établi :** sur une cause nette, les probabilités apprises sont rendues exactement, et la remontée par W† avec les
  duaux aussi. La reconnaissance souple bat le choix tranché sous bruit (voisins, σ = 6 : écart à Bayes 0,092 contre
  0,276) : contrôle, le lecteur tranché étant privé de l'ambiguïté.
- **Comparaison à armes égales :** la table classique, avec la même reconnaissance, fait un peu mieux (0,080 contre
  0,092). La lecture dans la matrice a la forme close P(t) ∝ (Σ_s √(α_s·p_ts))².
- **Limites :** les duaux exigent au plus autant d'états que de dimensions et la connaissance de tous les états à
  l'écriture. À 200 états voisins, leur conditionnement atteint environ 1000.
- **Non établi :** un avantage sur une table, en précision, en coût ou en mémoire.

## 3. Ce qui reste ouvert

| Sujet | État |
|---|---|
| K_ana en grande dimension (`Protocole_K_ana_grande_dimension.md`) | suspendu ; étape 0, comparateurs et seuil à refaire (revue) |
| Voie A : l'indice n'a pas la forme du détecteur | suspendu ; reclassé en exploration (revue) |
| A = (W − W†)/2, recoupement cause partielle et effet lointain | protocole distinct, non rédigé |
| Compacité : amplitudes contre modèle positif à budget égal | proposé, non rédigé ; relève de la phase suivante |
| Manuscrit §2 : note sur Schooler, « ils obéissent tous » | à corriger dans une session sur le texte |
| Manuscrit §5 : prédiction d'une intensité optimale | à réexaminer au vu du §1 ci-dessus |

## 4. Passage à la phase interférence

- Cible : des évènements de probabilité positive dont les **amplitudes de chemins peuvent s'annuler**.
- Règle d'entrée : E1 à E3, puis E4, avec une même mémoire et les mêmes paramètres ; témoin classique C.
- Difficulté principale : apprendre les signes ou les phases **à partir des données**, sans les régler à la main.
- Acquis réutilisables : pilotes à graines réservées, contrôle de marge avant série, reconnaissance souple, états
  duaux pour l'écriture.
