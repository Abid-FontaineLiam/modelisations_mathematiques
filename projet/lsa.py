"""Analyse sémantique latente : la SVD du TP1 appliquée à du texte."""

import numpy as np


# source : TP1, étapes 2 et 3
# source : Deerwester et al. (1990), "Indexing by Latent Semantic Analysis"
class LSA:
    """Garde les k plus grandes valeurs singulières de la matrice termes-documents."""

    def __init__(self, A, k=50):
        self.U, self.S, self.Vt = np.linalg.svd(A, full_matrices=False)
        self.choisir_rang(k)

    def choisir_rang(self, k):
        """Change k sans refaire la SVD."""
        self.k = k
        # coordonnées des documents dans l'espace réduit : une colonne par document
        self.documents = np.diag(self.S[:k]) @ self.Vt[:k, :]

    def scores(self, requete):
        """Cosinus entre la requête (vecteur TF-IDF) et les documents, dans l'espace réduit."""
        q = self.U[:, :self.k].T @ requete
        normes = np.linalg.norm(self.documents, axis=0) * np.linalg.norm(q)
        return np.divide(q @ self.documents, normes, out=np.zeros(len(normes)), where=normes > 0)

    def erreur(self, k):
        """Erreur relative de l'approximation de rang k (théorème d'Eckart-Young, TP1 exercice 3.1)."""
        return np.sqrt(np.sum(self.S[k:] ** 2) / np.sum(self.S ** 2))

    def mots_proches(self, mot, index, nombre=5):
        """Mots dont les vecteurs sont les plus alignés avec celui de `mot`."""
        termes = self.U[:, :self.k] * self.S[:self.k]
        normes = np.linalg.norm(termes, axis=1)
        produits = termes @ termes[index[mot]]
        cosinus = np.divide(produits, normes * normes[index[mot]],
                            out=np.zeros(len(normes)), where=normes > 1e-12)
        mots = list(index)
        return [mots[i] for i in np.argsort(-cosinus) if mots[i] != mot][:nombre]
