# simulations — Changelog des résultats

<!--
  Format des entrées :
    ## YYYY-MM-DD-vN  [PENDING: RadioHumaine]
    - Description de la modification

  Après acquittement par RadioHumaine :
    ## YYYY-MM-DD-vN  [ACKED: RadioHumaine — YYYY-MM-DD]
    - Description de la modification

  Règle : ajouter une entrée [PENDING] dans le même commit que la
  modification du contrat (Simulations_API.md).
  La version ici doit correspondre au champ contract_version dans
  Simulations_API.md.
  Les entrées sont en ordre antéchronologique (la plus récente en haut).
-->

---

## 2026-09-26-v3  [PENDING: RadioHumaine]
- Ajout des résultats du protocole comparatif pré-enregistré : BERT Hermitien
  bicanal vs bert-tiny sur SST-2 sous 3 régimes dynamiques.
  Parité exacte d'accuracy SST-2 (71.71% vs 71.79%, p=0.81) et émergence
  contrôlable des effets d'ordre (ΔP jusqu'à 2.46e-4 sous Kana > 0). Détail dans
  Simulations_API.md, section 1.

## 2026-09-18-v2  [PENDING: RadioHumaine]
- Ajout du premier résultat citable : violation de Leggett-Garg (nS=3)
  dans un réseau hermitien à deux motifs, nN=3 et nN=10, protocole
  confirmatoire pré-enregistré (test binomial). Détail dans
  Simulations_API.md, section 1.

## 2026-08-14-v1  [PENDING: RadioHumaine]
- Initialisation du contrat — aucun résultat encore disponible.
