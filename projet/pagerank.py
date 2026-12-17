"""PageRank : marche aléatoire sur le graphe de liens."""

import numpy as np


# source : TP2, exercices 1 et 2.2
def matrice_transition(pages):
    """P[i, j] = probabilité d'aller de la page i à la page j en suivant un lien au hasard."""
    index = {titre: i for i, titre in enumerate(pages)}
    A = np.zeros((len(pages), len(pages)))
    for titre, page in pages.items():
        for lien in page["liens"]:
            A[index[titre], index[lien]] = 1
    # une page sans lien est un puits : l'internaute repart alors sur une page au hasard
    A[A.sum(axis=1) == 0] = 1
    return A / A.sum(axis=1, keepdims=True)


# source : énoncé du TP2, étape 3 (Christophe Guyeux, CC BY-NC-SA 4.0)
# https://cours.gclab.fr/modelisation/tp2-marche-aleatoire/
# modification : on renvoie l'écart à chaque itération, pour tracer la convergence
def pagerank(P, alpha=0.85, iterations=10_000, tolerance=1e-12):
    """Méthode itérative : on répète x <- alpha * x P + (1 - alpha) / n."""
    n = P.shape[0]
    x = np.ones(n) / n
    ecarts = []
    for _ in range(iterations):
        suivant = alpha * (x @ P) + (1 - alpha) / n
        ecarts.append(np.abs(suivant - x).sum())
        x = suivant
        if ecarts[-1] < tolerance:
            break
    return x, ecarts


def systeme(P, alpha):
    """Matrice I - alpha * P^T. La transposée vient de ce que x est ici une colonne."""
    return np.eye(P.shape[0]) - alpha * P.T


# source : Langville et Meyer (2004), "Deeper Inside PageRank"
def pagerank_direct(P, alpha=0.85):
    """Méthode directe : on résout (I - alpha * P^T) x = (1 - alpha) v."""
    n = P.shape[0]
    return np.linalg.solve(systeme(P, alpha), (1 - alpha) * np.ones(n) / n)


def conditionnement(P, alpha):
    """Conditionnement en norme 1 de la matrice du système."""
    return np.linalg.cond(systeme(P, alpha), 1)


# source : Langville et Meyer (2004), partie sur la deuxième valeur propre
def deuxieme_valeur_propre(P):
    """|lambda_2| de P. L'erreur de PageRank est multipliée par alpha * |lambda_2| à chaque pas."""
    return np.sort(np.abs(np.linalg.eigvals(P)))[-2]
