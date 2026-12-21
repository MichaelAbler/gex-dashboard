# Onglet 6 — Gradient

*[← Retour au sommaire](README.md)*

Cette vue reprend la lecture « Gradient View » : une carte sur deux axes — le **prix hypothétique** du sous-jacent (vertical) et l'**heure** (horizontal), de la réouverture Globex (18:00 ET la veille, dimanche pour un lundi) jusqu'à 16:00 ET. Le parcours du prix, overnight compris quand les futures sont disponibles, se superpose à la carte.

![Gradient](../screenshots/onglet-gradient.png)

<a id="gradient"></a>
## Comment lire la carte

Chaque point répond à une question : *si le sous-jacent était à ce prix à cette heure, quelle serait l'exposition dealer agrégée ?*

- **Charm** (défaut) : de combien le delta dealers dérive par **heure** écoulée, prix figé. C'est le flux mécanique du temps qui passe.
- **Gamma** : exposition en $ par 1 % de move, même définition que le GEX.
- **Vanna** : de combien le delta dealers bouge si l'IV varie d'un **point**.

L'affichage par défaut est le **flux de couverture** (−variation du delta dealer), comme VS3D : jaune = les dealers doivent acheter, bleu = ils doivent vendre. Le toggle *Delta dealer* montre la variation de delta elle-même. Le trait blanc suit le passage par zéro. En rétro, la ligne pointillée est le **dernier prix réel** de la séance, pas le spot parfois périmé du snapshot d'ouverture.

## Les commandes

- **Grecque** : Charm, Gamma ou Vanna.
- **Échéances** : toute la chaîne par défaut, ou 0DTE / jusqu'à N jours. Les strikes retenus couvrent la fenêtre affichée ±3 % plus une marge.
- **Affichage** : flux de couverture (défaut) ou delta dealer.
- **Séance** : *Live / projeté* utilise la chaîne courante et projette jusqu'à la clôture. Une date passée (ou aujourd'hui, pour comparer) recalcule la surface depuis le dernier snapshot enregistré **à ou avant l'open** — l'open interest ne bougeant qu'une fois par jour, c'est la photo de position d'ouverture — et superpose le parcours de prix réel de cette séance.

## Hypothèses

L'IV de chaque contrat est celle du snapshot (**sticky-strike**). La taille de position est l'open interest. Le signe dealer est le même que partout ailleurs : dealers longs calls, courts puts. Les options SPX / SPXO / NDX mensuelles sont traitées en règlement AM (09:30 ET), les SPXW / NDXP / ETF en PM (16:00 ET).

Pour recalculer une séance hors dashboard :

```
python scripts/gradient_day.py SPX 2026-12-21 --greek charm --out gradient.png
```

---

*[← Retour au sommaire](README.md) · [← Heatmap](4-heatmap.md) · [Onglet suivant : Positionnement →](5-positionnement.md)*
