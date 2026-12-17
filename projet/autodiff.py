"""Dérivation automatique par nombres duaux.

source : TP3, exercices 2 et 3 (classe Dual et fonction gradient)
Modification : `valeur` et `derivee` peuvent être des tableaux numpy, ce qui permet
de dériver la perte sur toutes les pages à la fois.
"""

import numpy as np


class Dual:
    """Un nombre a + b·ε avec ε² = 0 : b porte la dérivée."""

    __array_ufunc__ = None  # demande à numpy d'utiliser nos opérations pour tableau * Dual

    def __init__(self, valeur, derivee=0.0):
        self.valeur = valeur
        self.derivee = derivee

    @staticmethod
    def _promouvoir(autre):
        """Un flottant est un dual de dérivée nulle : c'est une constante."""
        return autre if isinstance(autre, Dual) else Dual(autre)

    def __add__(self, autre):
        autre = Dual._promouvoir(autre)
        return Dual(self.valeur + autre.valeur, self.derivee + autre.derivee)

    __radd__ = __add__

    def __mul__(self, autre):
        autre = Dual._promouvoir(autre)
        return Dual(self.valeur * autre.valeur,
                    self.derivee * autre.valeur + self.valeur * autre.derivee)

    __rmul__ = __mul__

    def __sub__(self, autre):
        autre = Dual._promouvoir(autre)
        return Dual(self.valeur - autre.valeur, self.derivee - autre.derivee)

    def __rsub__(self, autre):
        return Dual._promouvoir(autre) - self


def sigmoide(z):
    """1 / (1 + exp(-z)), sur des nombres ordinaires."""
    return 1 / (1 + np.exp(-z))


def log1pexp(u):
    """log(1 + exp(u)) sur un dual. Sa dérivée est la sigmoïde."""
    return Dual(np.logaddexp(0, u.valeur), sigmoide(u.valeur) * u.derivee)


def moyenne(u):
    """Moyenne d'un dual qui contient un tableau."""
    return Dual(np.mean(u.valeur), np.mean(u.derivee))


def gradient(fonction, point):
    """Une dérivée partielle par passage, en mettant ε sur une seule coordonnée à la fois."""
    point = np.asarray(point, dtype=float)
    grad = np.zeros_like(point)
    for i in range(point.size):
        duaux = [Dual(valeur, 1.0 if j == i else 0.0)
                 for j, valeur in enumerate(point)]
        grad[i] = fonction(duaux).derivee
    return grad
