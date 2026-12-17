# Modélisation mathématique : TP + Projet

Ce dépôt rassemble les trois travaux pratiques et le mini moteur de recherche réalisés dans le cadre du cours de modélisation mathématique : https://cours.gclab.fr/modelisation/evaluation/

## Organisation du dépôt

- `tp/` contient les trois travaux pratiques sous forme de notebooks Jupyter :
  - `TP1` : représentation d'une image par une matrice et compression par décomposition en valeurs singulières.
  - `TP2` : graphes, marches aléatoires, PageRank, corpus textuel et modèles de type bigramme.
  - `TP3` : polynômes, dérivation numérique, nombres duaux, descente de gradient et optimisation.
- `projet/` contient le mini moteur de recherche ainsi que ses différents modules Python.
- `requirements.txt` liste les dépendances nécessaires.

## Installation

Créer un environnement Python, puis installer les dépendances depuis la racine du dépôt :

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Exécution

Ouvrir les notebooks depuis Jupyter :

```bash
jupyter notebook
```

Pour lancer le moteur dans le terminal :

```bash
cd projet
python moteur.py
```

Pour télécharger ou actualiser le corpus Wikipédia :

```bash
cd projet
python corpus.py
```

Le parcours du corpus peut prendre du temps, car les appels à l'API Wikipédia sont temporisés afin d'éviter les requêtes trop fréquentes. Le nombre de pages à parcourir peut être modifié dans `corpus.py`.

## Mini moteur de recherche

Le projet construit un moteur de recherche sur environ 200 articles Wikipédia en français, principalement consacrés aux mathématiques et à l'informatique.

Chaque page est indexée avec plusieurs représentations :

- TF-IDF pour mesurer la similarité entre une requête et un document.
- LSA, basée sur une SVD tronquée, pour rapprocher des termes présents dans des contextes similaires.
- PageRank pour tenir compte de la structure de liens entre les pages.
- Modèle de langue à bigrammes pour évaluer la vraisemblance d'une requête.

Une régression logistique combine ensuite ces quatre scores. Ses paramètres sont appris avec la descente de gradient stochastique ou Adam. La dérivation des nombres duaux, étudiée dans le TP3, est utilisée pour calculer les gradients.

Le corpus fourni est disponible dans `projet/donnees/corpus.json`. Le fichier `projet/requetes.json` contient les requêtes de test et les pages jugées pertinentes.

## Structure du projet

| Fichier | Rôle |
| :-- | :-- |
| `corpus.py` | Téléchargement du corpus depuis Wikipédia et sauvegarde des pages. |
| `texte.py` | Nettoyage du texte et calcul de la matrice TF-IDF. |
| `pagerank.py` | Calcul du PageRank et analyse de la convergence. |
| `lsa.py` | Réduction de dimension par SVD tronquée. |
| `langue.py` | Modélisation du langage avec des bigrammes. |
| `autodiff.py` | Implémentation des nombres duaux pour la dérivation automatique. |
| `classement.py` | Régression logistique et optimisation avec SGD ou Adam. |
| `moteur.py` | Assemblage des composants et interface de recherche. |
| `projet.ipynb` | Expériences, visualisations et explications. |
| `test_projet.py` | Tests simples du projet sans accès au réseau. |
| `CONCEPTION.md` | Choix de conception et organisation du moteur. |
| `SOURCES.md` | Sources du code, des données et de la documentation. |

## Données et limites

Le moteur utilise des matrices denses : cette solution convient à un petit corpus, mais pas à l'échelle du web. Les relevés de qualité sont indicatifs, car les annotations disponibles portent sur une vingtaine de requêtes. Aucun modèle externe comme scikit-learn ou PyTorch n'est utilisé.

