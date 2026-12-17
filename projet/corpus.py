"""Crawl d'un petit morceau de Wikipédia : le texte des pages et leurs liens."""

# Par Crawl je parle du Web Crawler ou Robot d'Indexation
# qui à pour but de collecter des resources sur le web (image, video, texte, pdf, ...) afin de permettre à un
# moteur de recherche de les indexées
#
# source : https://fr.wikipedia.org/wiki/Robot_d%27indexation

import http.client
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

FICHIER = Path(__file__).parent / "donnees" / "corpus.json"
API = "https://fr.wikipedia.org/w/api.php"

# pages de départ du crawl
DEPARTS = [
    "PageRank", "Chaîne de Markov", "Marche aléatoire", "Théorie des graphes",
    "Matrice (mathématiques)", "Décomposition en valeurs singulières",
    "Valeur propre, vecteur propre et espace propre", "Algèbre linéaire",
    "Algorithme du gradient", "Dérivée", "Optimisation (mathématiques)",
    "Apprentissage automatique", "Réseau de neurones artificiels",
    "Régression logistique", "Entropie de Shannon", "Théorie de l'information",
    "Traitement automatique du langage naturel", "Moteur de recherche",
    "Recherche d'information", "Analyse sémantique latente", "TF-IDF",
    "Algorithme", "Informatique", "Probabilité", "Analyse numérique",
    "Conditionnement (analyse numérique)", "Cryptographie", "Base de données",
]

# pages citées partout (références, identifiants) mais sans rapport avec le sujet
A_EVITER = ("International Standard", "Digital Object", "Bibliothèque", "Library",
            "Autorité", "Système universitaire", "Gemeinsame", "WorldCat", "ArXiv",
            "PubMed", "Online Computer", "Zentralblatt", "Mathematical Reviews",
            "JSTOR", "Internet Archive", "Cambridge University", "Anglais", "États-Unis", 
            "Wiki", "Encyclop", "Notice", "Code Bib", "Semantic Scholar")


# source : https://www.mediawiki.org/wiki/API:Query
# source : https://www.mediawiki.org/wiki/Wikimedia_APIs/Rate_limits
def interroger(parametres, essais=8, pause=1.5):
    """Envoie une requête à l'API de Wikipédia et renvoie la réponse JSON."""
    url = API + "?" + urllib.parse.urlencode(parametres)
    demande = urllib.request.Request(url, headers={"User-Agent": "MiniMoteur/1.0 (projet etudiant)"})
    for _ in range(essais):
        time.sleep(pause)  # on reste poli avec le serveur / respecte les regles d'utilisations
        try:
            with urllib.request.urlopen(demande, timeout=30) as reponse:
                return json.load(reponse)
        except urllib.error.HTTPError as erreur:
            if erreur.code != 429:
                raise
            # trop de requêtes / le serveur dit combien de secondes attendre
            time.sleep(int(erreur.headers.get("Retry-After", 30)) + 1)
        except (OSError, http.client.HTTPException):
            time.sleep(5)  # connexion coupée : on attend pendant 5 ms et réessaie
    raise RuntimeError("Wikipédia ne répond pas, réessayez plus tard")


def telecharger(titre):
    """Renvoie (titre officiel, texte, liens) ou None si la page n'existe pas."""
    
    parametres = {
        "action": "query", 
        "format": "json", 
        "formatversion": 2,
        "prop": "extracts|links",
        "explaintext": 1,
        "redirects": 1,
        "plnamespace": 0, 
        "pllimit": "max", 
        "titles": titre
    }

    texte, liens, suite = "", [], {}
    while True:  # l'API renvoie les longues listes de liens en plusieurs morceaux
        reponse = interroger(parametres | suite)
        page = reponse["query"]["pages"][0]
        if "missing" in page:
            return None
        texte = texte or page.get("extract", "")
        liens += [lien["title"] for lien in page.get("links", [])]
        if "continue" not in reponse:
            return page["title"], texte, liens
        suite = reponse["continue"]


def enregistrer(pages):
    FICHIER.parent.mkdir(exist_ok=True)
    FICHIER.write_text(json.dumps(pages, ensure_ascii=False, indent=1), encoding="utf-8")


def crawler(nombre=200):
    """
    Visite d'abord les départs, puis toujours la page la plus citée par les pages visitées.

    Chaque page est enregistrée aussitôt : si le crawl est interrompu, on le relance
    et il reprend où il en était.
    """
    pages = json.loads(FICHIER.read_text(encoding="utf-8")) if FICHIER.exists() else {}
    vus = set(pages)
    citations = Counter(lien for page in pages.values() for lien in page["liens"])
    a_visiter = [titre for titre in DEPARTS if titre not in pages]
    while len(pages) < nombre:
        if a_visiter:
            titre = a_visiter.pop(0)
        else:
            titre = next(t for t, _ in citations.most_common()
                         if t not in vus and not t.startswith(A_EVITER))
        vus.add(titre)
        resultat = telecharger(titre)
        if resultat is None or resultat[0] in pages:
            continue  # page inexistante, ou redirection vers une page déjà visitée
        officiel, texte, liens = resultat
        vus.add(officiel)
        pages[officiel] = {"texte": texte, "liens": sorted(set(liens))}
        citations.update(pages[officiel]["liens"])
        enregistrer(pages)
        print(f"{len(pages):3d}/{nombre} {officiel}")

def charger():
    """Lit le corpus téléchargé, en ne gardant que les liens entre ses pages."""
    pages = json.loads(FICHIER.read_text(encoding="utf-8"))
    for titre, page in pages.items():
        page["liens"] = [lien for lien in page["liens"] if lien in pages and lien != titre]
    return pages

if __name__ == "__main__":
    crawler()
