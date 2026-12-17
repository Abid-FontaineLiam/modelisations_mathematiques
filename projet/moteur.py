"""Le moteur de recherche : assemble les scores et trie les pages."""

import json
from pathlib import Path

import numpy as np

import corpus
from classement import entrainer
from langue import ModeleLangue
from lsa import LSA
from pagerank import matrice_transition, pagerank
from texte import TfIdf, decouper

REQUETES = Path(__file__).parent / "requetes.json"
NOMS = ["TF-IDF", "LSA", "PageRank", "langue"]


def ramener_entre_0_et_1(scores):
    """Met des scores d'échelles différentes sur la même échelle."""
    etendue = scores.max() - scores.min()
    return (scores - scores.min()) / etendue if etendue > 0 else np.zeros_like(scores)


class Moteur:
    def __init__(self, pages, k=50):
        self.titres = list(pages)
        self.documents = [decouper(titre + " " + page["texte"]) for titre, page in pages.items()]
        self.tfidf = TfIdf(self.documents)
        self.lsa = LSA(self.tfidf.A, k)
        self.P = matrice_transition(pages)
        self.rangs, _ = pagerank(self.P)
        self.langue = ModeleLangue([mot for mots in self.documents for mot in mots])
        self.langues = [ModeleLangue(mots, fond=self.langue) for mots in self.documents]
        self.poids = None

    def scores(self, requete):
        """Une ligne par page, une colonne par score (dans l'ordre de NOMS)."""
        mots = decouper(requete)
        colonnes = [
            self.tfidf.scores(mots),
            self.lsa.scores(self.tfidf.vecteur(mots)),
            np.log(self.rangs),  # le logarithme évite que quelques pages écrasent les autres
            np.array([-modele.entropie_croisee(mots) for modele in self.langues]),
        ]
        return np.column_stack([ramener_entre_0_et_1(c) for c in colonnes])

    def exemples(self, requetes):
        """Transforme les requêtes annotées en couples (X, y) pour l'apprentissage."""
        return [(self.scores(requete), np.array([float(t in pertinentes) for t in self.titres]))
                for requete, pertinentes in requetes.items()]

    def apprendre(self, requetes):
        self.poids, _ = entrainer(self.exemples(requetes))

    def rechercher(self, requete, nombre=5):
        """Renvoie les meilleures pages : liste de (titre, score)."""
        if not any(mot in self.tfidf.index for mot in decouper(requete)):
            return []  # aucun mot connu : mieux vaut ne rien répondre
        finaux = self.scores(requete) @ self.poids[:-1] + self.poids[-1]
        return [(self.titres[i], float(finaux[i])) for i in np.argsort(-finaux)[:nombre]]


def charger_requetes():
    return json.loads(REQUETES.read_text(encoding="utf-8"))


def charger_moteur():
    """Construit le moteur sur le corpus téléchargé et apprend les poids."""
    moteur = Moteur(corpus.charger())
    moteur.apprendre(charger_requetes())
    return moteur


if __name__ == "__main__":
    print("Préparation du moteur...")
    moteur = charger_moteur()
    while requete := input("\nRecherche (Entrée pour quitter) : ").strip():
        resultats = moteur.rechercher(requete)
        if not resultats:
            print("Aucun mot de la requête n'est dans le corpus.")
        for rang, (titre, score) in enumerate(resultats, 1):
            print(f"{rang}. {titre}  ({score:.2f})")
