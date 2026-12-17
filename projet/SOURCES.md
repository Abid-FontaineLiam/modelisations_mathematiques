# Sources

Chaque passage repris ou adapté porte aussi un commentaire `# source :` dans le code.

## Code repris ou adapté

| Où | Quoi | Origine | Modification |
| :-- | :-- | :-- | :-- |
| `autodiff.py` | `Dual`, `gradient` | `tp/TP3/tp3.ipynb`, exercices 2 et 3 [1] | accepte des tableaux numpy, ajout de `log1pexp` et `moyenne` |
| `pagerank.py` | `matrice_transition` | `tp/TP2/tp2.ipynb`, exercices 1 et 2.2 [2] | les puits deviennent des lignes uniformes |
| `pagerank.py` | `pagerank` | énoncé du TP2, étape 3 [2] | renvoie l'écart à chaque itération |
| `texte.py` | `nettoyer` | énoncé du TP2, étape 4 [2] | aucune |
| `langue.py` | bigrammes, entropie | énoncé du TP2, étapes 4 et 5 [2] | mots au lieu de caractères, lissage ajouté |
| `lsa.py` | SVD tronquée, erreur de rang k | `tp/TP1/tp1.ipynb`, étapes 2 et 3 [3] | appliquée à une matrice termes-documents |
| `classement.py` | Adam | algorithme 1 de l'article [10] | réécrit avec numpy |

Cours de Christophe Guyeux, IUT Nord Franche-Comté, sous licence CC BY-NC-SA 4.0 :

1. TP3, *Dériver, descendre, diverger* : <https://cours.gclab.fr/modelisation/tp3-gradient-bifurcation/>
2. TP2, *La marche aléatoire, du graphe au texte* : <https://cours.gclab.fr/modelisation/tp2-marche-aleatoire/>
3. TP1, *Ce qu'une matrice sait faire* : <https://cours.gclab.fr/modelisation/tp1-matrice-svd/>

Cette licence demande de citer l'auteur, interdit l'usage commercial et impose de
partager les adaptations sous la même licence.

## Méthodes

4. PageRank : S. Brin et L. Page (1998), *The anatomy of a large-scale hypertextual Web search engine*. <https://doi.org/10.1016/S0169-7552(98)00110-X>
5. Système linéaire, conditionnement et deuxième valeur propre : A. Langville et C. Meyer (2004), *Deeper Inside PageRank*. <https://doi.org/10.1080/15427951.2004.10129091>
6. TF-IDF : G. Salton et C. Buckley (1988), *Term-weighting approaches in automatic text retrieval*. <https://doi.org/10.1016/0306-4573(88)90021-0>
7. LSA : S. Deerwester et al. (1990), *Indexing by latent semantic analysis*. <https://doi.org/10.1002/(SICI)1097-4571(199009)41:6%3C391::AID-ASI1%3E3.0.CO;2-9>
8. Meilleure approximation de rang k : C. Eckart et G. Young (1936), *The approximation of one matrix by another of lower rank*. <https://doi.org/10.1007/BF02288367>
9. Entropie : C. Shannon (1948), *A Mathematical Theory of Communication*. <https://doi.org/10.1002/j.1538-7305.1948.tb01338.x>
10. Adam : D. Kingma et J. Ba (2015), *Adam: A Method for Stochastic Optimization*. <https://arxiv.org/abs/1412.6980>
11. Lissage des modèles de langue : C. Zhai et J. Lafferty (2004), *A study of smoothing methods for language models applied to information retrieval*. <https://doi.org/10.1145/984321.984322>
12. Précision moyenne : C. Manning, P. Raghavan et H. Schütze (2008), *Introduction to Information Retrieval*, chapitre 8. <https://doi.org/10.1017/CBO9780511809071>

## Données

- Textes et liens : Wikipédia en français, téléchargés le 10 décembre 2026, sous licence
  CC BY-SA 4.0. Les auteurs sont listés dans l'historique de chaque page, à l'adresse
  `https://fr.wikipedia.org/wiki/<titre>`. Les textes sont stockés dans `donnees/corpus.json`.
- API : <https://www.mediawiki.org/wiki/API:Query>, limites d'usage :
  <https://www.mediawiki.org/wiki/Wikimedia_APIs/Rate_limits>

## Outils

- Bibliothèques : numpy et matplotlib.
- Assistant IA : Claude (Anthropic), utilisé pour écrire le code, les tests, le notebook
  et une première version des annotations de `requetes.json`.
