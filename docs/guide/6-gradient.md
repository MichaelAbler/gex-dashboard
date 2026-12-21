# Onglet 6 — Gradient

*[← Retour au sommaire](README.md)*

Cette vue reprend la lecture « Gradient View » : une carte de l'exposition dealers sur deux axes — le **prix hypothétique** du sous-jacent (vertical) et l'**heure** de la séance (horizontal), de la clôture précédente jusqu'à 16:00 ET. Le parcours réel du prix se superpose à la carte.

![Gradient](../screenshots/onglet-gradient.png)

<a id="gradient"></a>
## Comment lire la carte

Chaque point répond à une question : *si le sous-jacent était à ce prix à cette heure, quelle serait l'exposition dealer agrégée ?*

- **Charm** (défaut) : de combien le delta dealers dérive par **heure** écoulée, prix figé. C'est le flux mécanique du temps qui passe.
- **Gamma** : exposition en $ par 1 % de move, même définition que le GEX.
- **Vanna** : de combien le delta dealers bouge si l'IV varie d'un **point**.

Jaune = exposition positive, bleu = négative. Le trait blanc suit le passage par zéro : de l'autre côté, le signe de la couverture s'inverse. La ligne pointillée horizontale marque le spot de référence.

## Les commandes

- **Grecque** : Charm, Gamma ou Vanna.
- **Échéances** : 0DTE, jusqu'à N jours, ou toute la chaîne.
- **Séance** : *Live / projeté* utilise la chaîne courante et projette jusqu'à la clôture. Une date passée (ou aujourd'hui, pour comparer) recalcule la surface depuis le dernier snapshot enregistré **à ou avant l'open** — l'open interest ne bougeant qu'une fois par jour, c'est la photo de position d'ouverture — et superpose le parcours de prix réel de cette séance.

## Hypothèses

L'IV de chaque contrat est celle du snapshot (**sticky-strike**). La taille de position est l'open interest. Le signe dealer est le même que partout ailleurs : dealers longs calls, courts puts. Les options SPX / SPXO / NDX mensuelles sont traitées en règlement AM (09:30 ET), les SPXW / NDXP / ETF en PM (16:00 ET).

Pour recalculer une séance hors dashboard :

```
python scripts/gradient_day.py SPX 2026-12-21 --greek charm --out gradient.png
```

---

*[← Retour au sommaire](README.md) · [← Heatmap](4-heatmap.md) · [Onglet suivant : Positionnement →](5-positionnement.md)*
