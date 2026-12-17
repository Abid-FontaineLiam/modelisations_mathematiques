"""Apprendre à combiner les scores : régression logistique et descente de gradient."""

import numpy as np

from autodiff import Dual, gradient, log1pexp, moyenne


def perte(poids, X, y):
    """Entropie croisée de la régression logistique : moyenne de log(1 + exp(z)) - y z.

    X : une ligne par page, une colonne par score. y : 1 si la page est pertinente, 0 sinon.
    Le dernier poids est le biais.
    """
    z = poids[-1] + sum(p * X[:, j] for j, p in enumerate(poids[:-1]))
    return moyenne(log1pexp(z) - y * z)


def perte_totale(poids, exemples):
    """Perte moyenne sur toutes les requêtes."""
    duaux = [Dual(p) for p in poids]
    return np.mean([perte(duaux, X, y).valeur for X, y in exemples])


def entrainer(exemples, methode="adam", pas=0.1, iterations=1500, graine=0):
    """Descente de gradient stochastique : à chaque pas, une requête tirée au hasard.

    `exemples` est une liste de couples (X, y), un par requête.
    Renvoie les poids et la perte totale toutes les 10 itérations.
    """
    tirage = np.random.default_rng(graine)
    poids = np.zeros(exemples[0][0].shape[1] + 1)
    m, v = np.zeros_like(poids), np.zeros_like(poids)
    historique = []
    for t in range(1, iterations + 1):
        X, y = exemples[tirage.integers(len(exemples))]
        g = gradient(lambda p: perte(p, X, y), poids)
        if methode == "adam":
            # source : Kingma et Ba (2015), "Adam: A Method for Stochastic Optimization", algorithme 1
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * g ** 2
            poids = poids - pas * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        else:
            poids = poids - pas * g
        if t % 10 == 0:
            historique.append(perte_totale(poids, exemples))
    return poids, historique


# source : Manning, Raghavan et Schütze (2008), "Introduction to Information Retrieval", chapitre 8
def precision_moyenne(scores, y):
    """Vaut 1 si toutes les pages pertinentes sont en tête du classement."""
    pertinentes = y[np.argsort(-scores, kind="stable")]
    rangs = np.flatnonzero(pertinentes) + 1
    return np.mean(np.arange(1, len(rangs) + 1) / rangs)


def validation_croisee(exemples, parts=5, **options):
    """Précision moyenne de chaque requête, avec un modèle qui ne l'a jamais vue."""
    resultats = np.zeros(len(exemples))
    for part in range(parts):
        apprentissage = [e for i, e in enumerate(exemples) if i % parts != part]
        poids, _ = entrainer(apprentissage, **options)
        for i in range(part, len(exemples), parts):
            X, y = exemples[i]
            resultats[i] = precision_moyenne(X @ poids[:-1], y)
    return resultats
