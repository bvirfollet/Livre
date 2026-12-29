# Éclair bicausal — consignes pour les étapes 1 à 3

Référence : avenant de définitions (cadrage v5), sections 4 à 7 et 10.
L'étape 0 est faite (`etape0_eclair_bidirectionnel.py`). Résultats sur 12 graines par valeur de η :

- rencontre obtenue 36/36 ;
- la tour la plus haute (T2) attire 35 fois sur 36 ;
- la ramification diminue quand η augmente (cases/longueur du canal 6,3 → 2,8 → 1,6).

## Étape 1 — croissance pilotée par |Φ₆₉| dans une cavité de Helmholtz

### Montage

- **Cavité :** grille 2D d'environ 61 × 61, longueur d'onde d'environ 8 cases.
- **Opérateur :** A = Δ + k²·n², avec n² = 1 + iσ(r). σ est une éponge absorbante sur les bords ; A est symétrique complexe.
- **Obstacle :** une barre centrale à fort indice (n² ≈ 4), pour que le chemin ne soit pas trivial.
- **Sources :** la source du 6 en haut au centre ; deux tours candidates en bas, B1 à gauche et B2 à droite, symétriques par rapport au 6.
- **Le 9 :** seule B1 chante (source s₉ en B1). Les deux tours peuvent faire croître un traceur ascendant.

### Champs et croissance

- φ₆ = A⁻¹ s₆ et φ₉ = A⁻¹ s₉ ; comme A est symétrique, l'onde retour vaut conj(φ₉).
- Φ₆₉ = φ₆ · φ₉.
- À chaque pas :
    1. tirer une case sur le périmètre global des amas, avec une probabilité ∝ poids^η ;
    2. les cases des amas reçoivent n² += Δ (le canal guide l'onde, sans perte) ;
    3. résoudre de nouveau.
- Arrêt à la rencontre de l'amas descendant avec un amas ascendant.

### Quatre conditions, mêmes graines

| Condition | Poids de croissance | Δ |
| --- | --- | --- |
| bicausal | \|Φ₆₉\| | 1 |
| bicausal sans rétroaction | \|Φ₆₉\| | 0 |
| unicausal (le 9 se tait) | \|φ₆\| | 1 |
| hasard | uniforme (η = 0) | 1 |

### Mesures

1. Fraction des canaux qui aboutissent à B1, la tour qui chante.
2. Moyenne de \|Φ₆₉\| le long du canal, rapportée à la condition « hasard ».

### Critère de passage

- **Bicausal :** nettement plus de B1 que unicausal, qui doit rester proche de 50/50 par symétrie.
- **Accord le long du canal :** plus élevé que pour le hasard.

**Note honnête :** le critère sur B1 vérifie que le mécanisme fonctionne ; il ne prouve aucune « intelligence ». La vraie question est la comparaison avec et sans rétroaction (Δ = 1 contre Δ = 0).

## Étape 2 — le sillon

- Après chaque décharge, renforcer la mémoire hermitienne W le long du canal retenu, par une règle de Hebb locale (diagonale nulle, zone d'exclusion d'une demi-longueur d'onde).
- Les décharges suivantes doivent réutiliser le canal.
- **Critère :** le chemin se stabilise au fil des cycles.

## Étape 3 — comparaison

- Tâche de désignation de la v2.3 : cycle 69 linéaire contre cycle 69 éclair, avec mêmes graines et nombres aléatoires communs.
- Inclure les paires illusion.
- **Critère :** l'éclair fait au moins aussi bien, et mieux sur les paires illusion. Une différence nulle est aussi un résultat : la non-linéarité ne serait pas nécessaire.

## Précautions

- La dissipation reste fixée par la mesure (κ ≈ 1) ; elle n'est jamais apprise.
- Surveiller l'emballement (canal → plus de champ → canal). Le régler avec η et κ.
- Vérifier les cas limites : un traceur montant qui atteint la source compte comme une rencontre (déjà le cas à l'étape 0).
