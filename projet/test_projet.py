"""Vérifications sans réseau. Lancer avec : python -m unittest"""

import unittest

import numpy as np

from autodiff import Dual, gradient
from classement import entrainer, perte, precision_moyenne
from langue import ModeleLangue
from lsa import LSA
from moteur import Moteur
from pagerank import matrice_transition, pagerank, pagerank_direct
from texte import TfIdf, decouper

# le petit site du TP2
SITE = {
    "accueil": ["cours", "tp", "plan"], "cours": ["tp", "exos"], "tp": ["exos", "accueil"],
    "exos": ["tp"], "biblio": ["cours", "accueil"], "contact": ["accueil"],
    "plan": ["accueil", "cours", "tp", "biblio", "contact"],
}


def site(**changements):
    return {t: {"texte": t, "liens": liens} for t, liens in (SITE | changements).items()}


class TestTexte(unittest.TestCase):
    def test_decouper(self):
        self.assertEqual(decouper("Les Matrices {\\displaystyle {\\frac {a}{b}}} créées"),
                         ["matrice", "creee"])

    def test_tfidf_colonnes_normees(self):
        A = TfIdf([["chat", "chien"], ["chat", "lion"], ["lion", "tigre"]]).A
        np.testing.assert_allclose(np.linalg.norm(A, axis=0), 1)


class TestPageRank(unittest.TestCase):
    def test_resultat_du_tp2(self):
        x, _ = pagerank(matrice_transition(site()))
        rangs = dict(zip(SITE, x))
        self.assertAlmostEqual(rangs["tp"], 0.3167, places=4)
        self.assertAlmostEqual(rangs["accueil"], 0.2152, places=4)

    def test_puits_et_methode_directe(self):
        P = matrice_transition(site(contact=[]))
        x, _ = pagerank(P)
        self.assertAlmostEqual(x.sum(), 1)  # la masse ne fuit plus
        np.testing.assert_allclose(x, pagerank_direct(P), atol=1e-10)


class TestLSA(unittest.TestCase):
    def test_erreur_de_rang_k(self):
        A = np.random.default_rng(0).normal(size=(12, 8))
        lsa = LSA(A, k=3)
        mesuree = np.linalg.norm(A - lsa.U[:, :3] @ lsa.documents) / np.linalg.norm(A)
        self.assertAlmostEqual(mesuree, lsa.erreur(3))


class TestLangue(unittest.TestCase):
    def test_les_probabilites_somment_a_1(self):
        fond = ModeleLangue("le chat dort le chien dort le chat mange".split())
        page = ModeleLangue("le chat mange".split(), fond=fond)
        for modele in (fond, page):
            for avant in ("chat", "jamais_vu"):
                somme = sum(modele.proba_paire(avant, m) for m in list(fond.mots) + ["inconnu"])
                self.assertAlmostEqual(somme, 1)


class TestClassement(unittest.TestCase):
    def setUp(self):
        tirage = np.random.default_rng(0)
        self.X = tirage.normal(size=(50, 3))
        self.y = (self.X[:, 0] > 0.5).astype(float)

    def test_gradient_contre_differences_finies(self):
        f = lambda p: perte([Dual(v) for v in p], self.X, self.y).valeur
        point, h = np.array([0.3, -0.2, 0.5, 0.1]), 6e-6  # h : TP3, exercice 1.1
        attendu = [(f(point + h * e) - f(point - h * e)) / (2 * h) for e in np.eye(4)]
        obtenu = gradient(lambda p: perte(p, self.X, self.y), point)
        np.testing.assert_allclose(obtenu, attendu, atol=1e-9)

    def test_sgd_et_adam_apprennent(self):
        for methode in ("sgd", "adam"):
            poids, historique = entrainer([(self.X, self.y)], methode, iterations=300)
            self.assertLess(historique[-1], historique[0])
            self.assertGreater(precision_moyenne(self.X @ poids[:-1], self.y), 0.9)

    def test_precision_moyenne(self):
        # pages pertinentes aux rangs 1 et 3 : (1/1 + 2/3) / 2
        self.assertAlmostEqual(precision_moyenne(np.array([3., 2., 1.]), np.array([1., 0., 1.])), 5 / 6)


class TestMoteur(unittest.TestCase):
    def test_recherche(self):
        pages = {
            "Chat": {"texte": "le chat est un felin domestique", "liens": ["Lion"]},
            "Lion": {"texte": "le lion est un felin sauvage", "liens": ["Chat"]},
            "Avion": {"texte": "un avion vole dans le ciel", "liens": []},
        }
        moteur = Moteur(pages, k=2)
        moteur.apprendre({"chat domestique": ["Chat"], "avion ciel": ["Avion"]})
        self.assertEqual(moteur.rechercher("avion")[0][0], "Avion")
        self.assertEqual(moteur.rechercher("xyzabc"), [])
        self.assertEqual(moteur.rechercher(""), [])


if __name__ == "__main__":
    unittest.main()
