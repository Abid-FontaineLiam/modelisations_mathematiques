"""Modèle de langue à bigrammes de mots, entropie croisée et perplexité."""

from collections import Counter

import numpy as np


# source : Zhai et Lafferty (2004), "A Study of Smoothing Methods for Language Models"
def lisser(compte, total, base, mu):
    """Mélange la fréquence observée et une loi de base, pour éviter les probabilités nulles."""
    return (compte + mu * base) / (total + mu)


# source : énoncé du TP2, étapes 4 et 5, avec des mots à la place des caractères
class ModeleLangue:
    """P(mot | mot précédent), estimée sur une liste de mots.

    `fond` est un modèle plus général (tout le corpus) sur lequel s'appuyer
    quand la liste est courte (une seule page).
    """

    def __init__(self, mots, fond=None, mu_mot=1000, mu_paire=100):
        self.mots = Counter(mots)
        self.paires = Counter(zip(mots, mots[1:]))
        self.avant = Counter(mots[:-1])
        self.total = len(mots)
        self.fond = fond
        self.mu_mot, self.mu_paire = mu_mot, mu_paire

    def proba_mot(self, mot):
        """P(mot), sans contexte."""
        # sans modèle de fond : loi uniforme sur le vocabulaire, plus une case « mot inconnu »
        base = self.fond.proba_mot(mot) if self.fond else 1 / (len(self.mots) + 1)
        return lisser(self.mots[mot], self.total, base, self.mu_mot)

    def proba_paire(self, avant, mot):
        """P(mot | avant)."""
        return lisser(self.paires[avant, mot], self.avant[avant], self.proba_mot(mot), self.mu_paire)

    # source : Shannon (1948), "A Mathematical Theory of Communication"
    def entropie_croisee(self, mots, contexte=True):
        """Nombre moyen de bits par mot pour coder `mots` avec ce modèle."""
        probas = [self.proba_mot(mots[0])]
        for avant, mot in zip(mots, mots[1:]):
            probas.append(self.proba_paire(avant, mot) if contexte else self.proba_mot(mot))
        return -np.mean(np.log2(probas))

    def perplexite(self, mots):
        """2 puissance l'entropie croisée : nombre de mots entre lesquels le modèle hésite."""
        return 2 ** self.entropie_croisee(mots)
