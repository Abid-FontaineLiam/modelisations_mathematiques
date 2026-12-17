"""Du texte brut à la matrice termes-documents."""

import re
import unicodedata
from collections import Counter

import numpy as np

# mots trop courants pour aider la recherche (écrits sans accent)
MOTS_VIDES = set("""
a ai ainsi alors apres au aucun aussi autre autres aux avant avec avoir car ce ceci cela celle
celles celui ces cet cette ceux chaque comme comment dans de des donc dont du elle elles en encore
entre est et etaient etait etant etc ete etre eux fait faire fois font il ils je la le les leur
leurs lors lorsque lui ma mais meme memes moins mon ne ni non nos notre nous on ont ou par parce
parfois pas peu peut peuvent plus plusieurs pour pourquoi quand que quel quelle quelles quels qui
quoi sa sans se selon sera ses si sinon soit son sont sous souvent sur ta te tel telle telles tels
toujours tous tout toute toutes tres trop tu un une vers voir vos votre vous y
""".split())


def enlever_formules(texte):
    """Supprime les blocs LaTeX {\\displaystyle ...} laissés par Wikipédia."""
    morceaux, position = [], 0
    for debut in re.finditer(r"\{\\(displaystyle|textstyle)", texte):
        if debut.start() < position:
            continue  # formule imbriquée, déjà supprimée
        morceaux.append(texte[position:debut.start()])
        profondeur, position = 1, debut.end()
        while profondeur > 0 and position < len(texte):
            profondeur += {"{": 1, "}": -1}.get(texte[position], 0)
            position += 1
    return " ".join(morceaux + [texte[position:]])


# source : énoncé du TP2, étape 4 (Christophe Guyeux, CC BY-NC-SA 4.0)
# https://cours.gclab.fr/modelisation/tp2-marche-aleatoire/
def nettoyer(texte):
    """Minuscules, sans accents, et tout ce qui n'est pas une lettre devient une espace."""
    sans_accent = "".join(
        c for c in unicodedata.normalize("NFD", texte.lower())
        if unicodedata.category(c) != "Mn"
    )
    return "".join(c if c.isalpha() and c.isascii() else " " for c in sans_accent)


def decouper(texte):
    """Liste des mots utiles. On retire le s ou x final pour réunir singulier et pluriel."""
    mots = nettoyer(enlever_formules(texte).replace("œ", "oe")).split()
    mots = [m for m in mots if len(m) > 1 and m not in MOTS_VIDES]
    return [m[:-1] if len(m) > 3 and m[-1] in "sx" else m for m in mots]


class TfIdf:
    """Matrice A : une ligne par terme, une colonne (de norme 1) par document."""

    def __init__(self, documents):
        # nombre de documents qui contiennent chaque mot
        presence = Counter(mot for mots in documents for mot in set(mots))
        # un mot présent dans un seul document est souvent une faute ou un nom propre,
        # mais on le garde : il peut être exactement ce que l'on cherche
        self.index = {mot: i for i, mot in enumerate(sorted(presence))}
        self.idf = np.array([np.log(len(documents) / presence[mot]) for mot in self.index])
        self.A = np.column_stack([self.vecteur(mots) for mots in documents])

    # source : Salton et Buckley (1988), "Term-weighting approaches in automatic text retrieval"
    def vecteur(self, mots):
        """Poids (1 + log tf) * idf de chaque terme, puis normalisation."""
        v = np.zeros(len(self.index))
        for mot, tf in Counter(mots).items():
            if mot in self.index:
                v[self.index[mot]] = (1 + np.log(tf)) * self.idf[self.index[mot]]
        norme = np.linalg.norm(v)
        return v / norme if norme > 0 else v

    def scores(self, mots):
        """Cosinus entre la requête et chaque document."""
        return self.vecteur(mots) @ self.A
