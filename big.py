
import json
import numpy as np
import networkx as nx
from collections import Counter, defaultdict
from itertools import combinations
from sklearn.metrics import normalized_mutual_info_score

with open("/Users/Felix/Theorie_desgraphes-projectG76/train_normalised.json", "r") as file1:
    data1 = json.load(file1)

#Code de fusion fourni par Claude, dans ce devoir nous allons considerer que certaines petites variations d'ingrédients ne nous importent pas.
fusion = {
    # poivre : toutes les formes -> "black pepper"
    "pepper": "black pepper",
    "ground black pepper": "black pepper",
    "ground pepper": "black pepper",
    "cracked black pepper": "black pepper",
    "white pepper": "black pepper",
    "ground white pepper": "black pepper",
    "black peppercorn": "black pepper",
    "white peppercorn": "black pepper",
    "peppercorn": "black pepper",
    # ail, herbes
    "garlic clove": "garlic",
    "cilantro leaf": "cilantro",
    "cilantro sprig": "cilantro",
    "basil leaf": "basil",
    "parsley leaf": "parsley",
    "parsley sprig": "parsley",
    "flat leaf parsley": "parsley",
    "italian parsley leaf": "parsley",
    "oregano leaf": "oregano",
    "thyme leaf": "thyme",
    "thyme sprig": "thyme",
    # oignons
    "purple onion": "red onion",
    "scallion": "green onion",
    "scallion green": "green onion",
    "spring onion": "green onion",
    # divers
    "mayonaise": "mayonnaise",
    "plain flour": "all purpose flour",
    "all purpose unbleached flour": "all purpose flour",
    "confectioner sugar": "powdered sugar",
    "firmly brown sugar": "brown sugar",
}

ingredient_count = Counter()
link_count = Counter()
nbre_recettes = len(data1)
for recipe in data1:
    ingredients = sorted(set(fusion.get(i,i) for i in recipe["ingredients"]))
    ingredient_count.update(ingredients)
    for pair in combinations(ingredients, 2):
        link_count[pair] += 1
G = nx.Graph()


#On va créer une arête si le PMI est > 0,5. Le PMI est défini comme: PMI(x, y) = log_2(P(x, y)/(P(x)*P(y))). 
#Ce qui est intéressant avec cette mesure (pas au sens rigoureux mathématique) est que P(x, y) = P(x | y) * P(y) donc
#PMI(x, y) = log_2(P(x, y)/(P(x)*P(y))) = log_2(P(x | y)/P(x)) = log_2(P(y | x)/P(y))
#De plus, on filtre par le nombre de presences, ici on exigera que l'ingredient doit apparaitre au moins 8 fois
for pair, count in link_count.items():
    x,y = pair
    if (ingredient_count[x] < 40 or ingredient_count[y] < 40 or count < 5): continue
    P_xy = count/nbre_recettes
    P_x = ingredient_count[x]/nbre_recettes
    P_y = ingredient_count[y]/nbre_recettes
    pmi = np.log(P_xy/(P_x * P_y))/np.log(2)
    if (pmi <= 0.5): continue
    G.add_edge(x, y, weight = pmi)

top_10_nodes = sorted(G.degree(), key=lambda x: x[1], reverse=True)[:10]

print("P_x < ", 40)
print(G.number_of_edges())
print(G.number_of_nodes())
print(top_10_nodes)
temp = ingredient_count["black pepper"]/nbre_recettes
print(temp)
print(np.log2(1/temp))


#partie Louvain
from networkx.algorithms.community import louvain_communities, modularity

communautes = louvain_communities(G, weight = "weight", resolution = 1.0, seed = 42)
print(len(communautes), "communautés, modularités = ", modularity(G, communautes, weight = "weight"))

#dictionnaire qui donne le numero de la communaté si on lui donne un ingrédient
comm_index = {}
for k,c in enumerate(communautes):#k le numero de la communauté, c les membres de la communauté
    for ingr in c:
        comm_index[ingr] = k

#prediction de la communauté culinaire d'une recette sur base de 
pred, true = [], []
for recette in data1:
    cs = Counter()
    for ingr in recette["ingredients"]:
        nom = fusion.get(ingr,ingr)
        if (nom in comm_index):
            cs[comm_index[nom]] += 1
    if cs:
        true.append(recette["cuisine"])
        pred.append(cs.most_common(1)[0][0])

print("NMI: ", normalized_mutual_info_score(true, pred))