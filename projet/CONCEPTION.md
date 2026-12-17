# Conception du mini moteur de recherche

## But

Réutiliser les notions des TP 1 à 3 dans un seul programme : un moteur de recherche
sur environ 200 pages de Wikipédia en français (maths et informatique).
Le code doit rester court, lisible et sourcé.

## Fichiers

| Fichier | Rôle | Notion du README | Repris de |
| :-- | :-- | :--: | :--: |
| `corpus.py` | crawl en largeur par l'API de Wikipédia, sauvegarde dans `donnees/corpus.json` | crawl | |
| `texte.py` | nettoyage du texte, matrice TF-IDF | matrice termes-documents | `nettoyer` (énoncé TP2) |
| `pagerank.py` | matrice de transition, puissance itérée, système linéaire, conditionnement | marches aléatoires, méthodes itératives, conditionnement | TP2, TP1 |
| `lsa.py` | SVD tronquée au rang k, similarité requête/document | SVD et rang faible | TP1 |
| `langue.py` | bigrammes de mots lissés, entropie croisée, perplexité | modèles de langue, entropie | énoncé TP2 |
| `autodiff.py` | classe `Dual` et `gradient` | dérivation automatique | TP3 |
| `classement.py` | régression logistique, descente de gradient (SGD et Adam) | descente de gradient | TP3 |
| `moteur.py` | assemble le tout, `rechercher("...")` et boucle dans le terminal | | |
| `requetes.json` | environ 20 requêtes et leurs pages pertinentes, à relire | | |
| `projet.ipynb` | expériences, graphiques, explications | toutes | |
| `test_projet.py` | vérifications simples, sans réseau | | |
| `SOURCES.md` | toutes les sources, fichier par fichier | | |

## Fonctionnement

1. Pour une requête, chaque page reçoit quatre scores : TF-IDF, LSA, PageRank et
   modèle de langue.
2. Une régression logistique combine ces scores. Ses poids sont appris par
   descente de gradient, avec le gradient calculé par les nombres duaux du TP3.
3. Les pages sont triées par score final.

## Expériences du notebook

- PageRank : puissance itérée contre résolution de `(I − αP)x = (1−α)v`.
- α → 1 : nombre d'itérations, conditionnement et trou spectral.
- LSA : effet de k sur l'erreur et sur la qualité de recherche, exemple de synonymes.
- Langue : entropies uniforme, unigramme, bigramme, puis perplexité de requêtes.
- Classement : SGD contre Adam, et comparaison du modèle appris à chaque score seul.

La qualité est mesurée sur des requêtes **non utilisées** pour l'apprentissage
(validation croisée par requête). Avec environ 20 requêtes, les écarts restent indicatifs.

## Approches envisagées

- **Modules + notebook (choisi)** : un fichier par notion, facile à relire.
- Un seul notebook : plus simple à rendre, mais long et peu réutilisable.
- Scripts seuls : moins adapté pour expliquer les maths.

## Limites volontaires

- Seulement `numpy`, `scipy` et `matplotlib`, déjà dans `requirements.txt`. Pas de scikit-learn ni de PyTorch.
- Pas de page web, pas de lemmatisation, pas de réseau de neurones.
- Matrices denses : suffisant pour 200 pages, pas pour un vrai web.

## Citations

Un commentaire `# source :` près du code repris, comme dans les TP, et la liste complète
dans `SOURCES.md` : TP, cours de Christophe Guyeux (CC BY-NC-SA 4.0), articles
d'origine et textes de Wikipédia (CC BY-SA 4.0). L'aide de l'IA y est aussi mentionnée.
