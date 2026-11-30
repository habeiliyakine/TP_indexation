import re
import matplotlib.pyplot as plt
import pandas as pd
from collections import Counter
import math
from scipy.stats import spearmanr, rankdata
documents = { }

stopwords = {
"le", "la", "les", "un", "une",
"de", "des", "du", "et", "dans",
"par", "pour", "d", "l"
}
#on choisit des documents proches thematiquement pour mieux evaluer la difference de classement 
documents = {}

with open("documents.tsv", "r", encoding="utf-8") as f:
    for ligne in f:
        doc_id, contenu = ligne.strip().split("\t", 1)

        doc_id = doc_id.strip()
        documents[doc_id] = contenu

for doc_id, contenu in documents.items():
    print(doc_id, "", contenu)

#fonction de recherche boolean
def boolean_and_search(query, documents, k=5):
    #preparer la requete 
    termes = list(dict.fromkeys(pretraitement(query)))

    resultats = []

    #parcourir tous les documents
    for doc_id, contenu in documents.items():

        # Prétraiter le contenu du document
        mots_document = set(pretraitement(contenu))

        # Vérifier si tous les termes existent dans le document
        if all(terme in mots_document for terme in termes):
            resultats.append((doc_id, 1))

    # Trier les documents par identifiant
    resultats.sort(key=lambda x: x[0])

    return resultats[:k]    
#preprocess
def pretraitement(texte, stemming=False):

    texte = texte.lower()
    tokens = re.findall(r"\b\w+\b", texte)
    tokens = [t for t in tokens if t not in stopwords]
    if stemming:
        tokens = [normaliser_mot(t) for t in tokens]
    return tokens


#index enrichi
def construire_index_enrichi(documents, stemming=False):
    index_inverse = {}
    for doc_id, contenu in documents.items():
        tokens = pretraitement(contenu,stemming)
        frequences = Counter(tokens)
        for terme, tf in frequences.items():
            if terme not in index_inverse:
                index_inverse[terme] = {
                    "df": 0,
                    "postings": {}
                }
            index_inverse[terme]["df"] += 1

            index_inverse[terme]["postings"][doc_id] = {
                "tf": tf
            }
    return index_inverse



#claculer idf
def calculer_idf(terme, index_inverse, N):
    df = index_inverse[terme]["df"]
    idf = math.log10(N / df)
    return idf
def poids_tfidf(terme, doc_id, index_inverse, N):

    if terme not in index_inverse:
        return 0
    postings = index_inverse[terme]["postings"]
    if doc_id not in postings:
        return 0
    
    tf = postings[doc_id]["tf"]
    idf = calculer_idf(terme, index_inverse, N)
    poids = (1 + math.log10(tf)) * idf

    return poids
def cosine_similarity(v1, v2):
    # Calcul du produit scalaire
    produit_scalaire = 0
    for i in range(len(v1)):
        produit_scalaire += v1[i] * v2[i]

    # Calcul de la norme de v1
    norme1 = math.sqrt(sum(x**2 for x in v1))

    # Calcul de la norme de v2
    norme2 = math.sqrt(sum(x**2 for x in v2))

    # Eviter la division par zero
    if (norme1 == 0 or norme2 == 0):
        return 0

    # Calcul de la similarite
    score = produit_scalaire / (norme1 * norme2)
    return score
def document_vector(doc_id, vocabulary, index_inverse, N):
    vector = []
    for terme in vocabulary:
        poids = poids_tfidf(
            terme, doc_id, index_inverse, N
        )
        vector.append(poids)
    return vector
def query_vector(query, vocabulary, index_inverse, N,stemming=False):

    tokens = pretraitement(query,stemming)
    frequences = Counter(tokens)
    vector_q = []

    for terme in vocabulary:

        if terme in frequences and terme in index_inverse:
            tf = frequences[terme]
            idf = calculer_idf(terme, index_inverse, N)
            poids = (1 + math.log10(tf)) * idf
        else:
            poids = 0

        vector_q.append(poids)
    return vector_q
#search
def search(query, documents, index_inverse, vocabulary, N, k=5,stemming=False):

    # construire le vecteur de la requête
    vector_q = query_vector(
        query, vocabulary, index_inverse, N
    )

    resultats = []
    for doc_id in documents:

        # Construire le vecteur du document
        vector_d = document_vector(
            doc_id, vocabulary, index_inverse, N
        )

        # Calculer la similarite
        score = cosine_similarity(vector_q, vector_d)

        # Eliminer les scores nuls
        if score > 0:

            resultats.append((doc_id, score))

    # Trier par score decroissant
    resultats.sort(key=lambda x: x[1], reverse=True)

    # Retourner les k premiers
    return resultats[:k]

#Exercice 1:
#statistiques de longueur des documents
def construire_stats(documents, stemming=False):

    doc_len = {}

    # Parcourir chaque document
    for doc_id, contenu in documents.items():

        # Appliquer le même prétraitement que celui du TP3
        tokens = pretraitement(contenu, stemming)

        # Enregistrer le nombre de tokens de ce document
        doc_len[doc_id] = len(tokens)

    # Nombre total de documents
    N = len(documents)

    # Calcul de la longueur moyenne
    avgdl = sum(doc_len.values()) / N if N > 0 else 0

    return doc_len, avgdl
#l'appel de fonction des statistiques
doc_len, avgdl = construire_stats(documents)

N = len(documents)

print("\n--- Statistiques BM25 ---")
print("Nombre de documents :", N)
print("Longueur moyenne (avgdl) :", avgdl)

for i in doc_len:
    print("Longueur de document",i)
    print (doc_len[i])
# trier du court au plus long (croissant)
documents_courts = sorted(doc_len.items(), key=lambda x: x[1])
print("les 5 les plus courts:")
for doc_id , longueur in documents_courts[:5] :
    print(doc_id, ":", longueur, "termes")
    
# trier du long au plus court (decroissant)
documents_courts = sorted(doc_len.items(), key=lambda x: x[1],reverse=True)
print("les 5 les plus longs:")
for doc_id , longueur in documents_courts[:5] :
    print(doc_id, ":", longueur, "termes")
    
#la longueur du document doit etre calculee apres le preprocess car BM25 utilise les termes indexes du document.on cherche la coherence

#Exercice 2:
#formule BM25
def idf_bm25 (terme , index_inverse , N):
    df= index_inverse[terme]["df"]
    return (math.log(1 + (N - df + 0.5) / (df + 0.5)))
#formule RSJ
def idf_rsj(terme, index_inverse, N):

    df = index_inverse[terme]["df"]

    return (math.log((N - df + 0.5) / (df + 0.5)))

index_inverse=construire_index_enrichi(documents)
print("\n   COMPARAISON DES IDF    ")
print(f"{'Terme':<20} {'DF':<8} {'IDF TF-IDF':<15} "
      f"{'IDF BM25':<15} {'IDF RSJ':<15}")

for terme in index_inverse:

    df = index_inverse[terme]["df"]

    idf_tf = calculer_idf(terme, index_inverse, N)
    idf_bm = idf_bm25(terme, index_inverse, N)
    idf_original = idf_rsj(terme, index_inverse, N)

    print(f"{terme:<20} {df:<8} {idf_tf:<15.4f} "
          f"{idf_bm:<15.4f} {idf_original:<15.4f}")
#formule idf_rsj peut donner une valeur negative si le terme apparait dans plus ce que la moitie de nombre des documents df>N/2
#formule idf_bm25 garantit la positivite
#c'est genant pour un score de ranking Parce qu'un terme fréquent pourrait diminuer le score de pertinence d'un document lorsqu'il apparaît dans celui-ci. Cela peut produire des scores négatifs et compliquer l'interprétation du classement.
#Exercice 3:
def bm25_search(query, index_inverse, doc_len, avgdl,N, k1=1.2, b=0.75, k=5,return_visits=False):

    scores={} #stocker le score associe a son document
    documents_visites = set() #compter les documents visites
    tokens=list(dict.fromkeys(pretraitement(query)))# eviter de compter deux fois le meme terme dans la requete
    for terme in tokens:

        if terme not in index_inverse:
            continue

        idf = idf_bm25(terme, index_inverse, N)
        #parcourt uniquemment les documents presents dans sa postings list 
        for doc_id, info in index_inverse[terme]["postings"].items():
            documents_visites.add(doc_id)
            tf = info["tf"] #recupere le tf du terme dans chaque document
            #calculer le facteur de longueur
            K = k1 * (1 - b + b * doc_len[doc_id] / avgdl)
            #calculer la contribution du terme
            contribution = idf * (tf * (k1 + 1)) / (tf + K)
            scores[doc_id] = scores.get(doc_id, 0) + contribution #un document peut contenir plusieurs termes de la requete alors il faut ajouter leurs contributions
#Trier les documents par score décroissant
    resultats = sorted(
        scores.items(),
        key=lambda x: x[1],
        reverse=True
    )

    # Garder les k premiers documents
    resultats = resultats[:k]

    if return_visits:
        return resultats, len(documents_visites)

    return resultats
req = "dense information retrieval"
resultats ,visites = bm25_search(req,index_inverse,doc_len,avgdl,N,k1=1.2,b=0.75,k=5,return_visits=True)
print("Documents visités par BM25 :", visites)
print("Nombre total de documents :", N)
print("\n      RESULTATS BM25         ")

for rang, (doc_id, score) in enumerate(resultats, start=1):

    print("Rank :", rang)
    print("DocID :", doc_id)
    print("Score :", round(score, 4))
    print("Document :", documents[doc_id])
    print("\n")
# on choisit de ne pas compter cahque terme de la requete qu'une seule fois . en effet si on prend en consideration la repetition la contribution sera double pour le score bm25.
# pour la recherche cosinus on parcourt touts les ocuments meme ceux qui ne contiennent pas les termes de la requete
# pour le bm25 on parcourt uniquement les documents presents dans les postings listes des termes de la requete (8 documents seulement visites)
#Exercice 4:
print("                 Exercice4:                ")
corpus_cours = {
    "D1": "information retrieval systems",
    "D2": "information retrieval models vector",
    "D3": "boolean retrieval model",
    "D4": "vector space model information"
}
#pretraitement sans stopwords et sans stemming
def preprocess_cours(texte):
    texte = texte.lower()
    tokens = re.findall(r"\b\w+\b", texte)
    return tokens

len_doc_corpus_cours={}
for doc_id, contenu in corpus_cours.items():
    tokens = preprocess_cours(contenu)
    len_doc_corpus_cours[doc_id] = len(tokens)

    print(doc_id, ":", tokens)
    print("Longueur :", len(tokens))
    
longueur_corpus = len(corpus_cours)
avgdl_cours = sum(len_doc_corpus_cours.values()) / longueur_corpus
print("\nNombre de documents :",longueur_corpus )
print("Longueur moyenne :", avgdl_cours)


def construire_index_cours(corpus):

    index = {}

    for doc_id, contenu in corpus.items():

        tokens = preprocess_cours(contenu)

        frequences = Counter(tokens)

        for terme, tf in frequences.items():

            if terme not in index:
                index[terme] = {
                    "df": 0,
                    "postings": {}
                }

            index[terme]["df"] += 1

            index[terme]["postings"][doc_id] = {
                "tf": tf
            }

    return index
index_cours = construire_index_cours(corpus_cours)

print("\nINDEX INVERSE")

for terme, infos in index_cours.items():
    print(terme, ":", infos)


def idf_bm25_cours(terme, index, N):

    df = index[terme]["df"]

    idf = math.log(
        1 + (N - df + 0.5) / (df + 0.5)
    )

    return idf
def bm25_cours(query, index, doc_len, avgdl, N,
               k1=1.2, b=0.75):

    scores = {}

    # Prétraiter la requête
    tokens = preprocess_cours(query)

    # Parcourir les termes de la requête
    for terme in tokens:

        if terme not in index:
            continue

        # Calculer IDF
        idf = idf_bm25_cours(terme, index, N)

        # Parcourir les documents contenant le terme
        for doc_id, info in index[terme]["postings"].items():

            tf = info["tf"]

            # Calculer K du document
            K = k1 * (
                1 - b + b * doc_len[doc_id] / avgdl
            )

            # Calculer la contribution du terme
            contribution = (
                idf * tf * (k1 + 1) / (tf + K)
            )

            # Ajouter la contribution au score
            scores[doc_id] = (
                scores.get(doc_id, 0) + contribution
            )

    # Trier les documents par score décroissant
    resultats = sorted(
        scores.items(),
        key=lambda x: x[1],
        reverse=True
    )

    return resultats

# Requête du cours
query_cours = "information retrieval model"

# Recherche BM25
resultats = bm25_cours(
    query_cours,
    index_cours,
    len_doc_corpus_cours,
    avgdl_cours,
    longueur_corpus,
    k1=1.2,
    b=0.75
)

print("\nRESULTATS BM25 - EXERCICE 4")

for rang, (doc_id, score) in enumerate(resultats, start=1):

    print("\nRank :", rang)
    print("DocID :", doc_id)
    print("Score :", round(score, 4))
    print("Document :", corpus_cours[doc_id])
    print("-" * 30)


#verification des resultat trouvés
scores_attendus = {
    "D3": 1.1150,
    "D4": 0.9919,
    "D1": 0.7576,
    "D2": 0.6740
}

# Vérifier les scores calculés
for doc_id, score in resultats:

    attendu = scores_attendus[doc_id]

    assert abs(score - attendu) < 1e-3, (
        f"Erreur pour {doc_id}: "
        f"obtenu={score}, attendu={attendu}"
    )

print("\nTous les tests sont réussis !\n")



#Exercice 5:
#les documents de test 
documents_test = {
    "B1": "blockchain " + "neutre " * 9,
    "B3": "blockchain " * 3 + "neutre " * 7,
    "B10": "blockchain " * 10
}

# ajouter les documents au corpus existant
for doc_id, contenu in documents_test.items():
    documents[doc_id] = contenu.strip()

# Vérifier les documents ajoutés
print("   Documents ajoutés   :\n")

for doc_id, contenu in documents_test.items():
    tokens = pretraitement(contenu)

    print(doc_id, ":", contenu)
    print("Nombre de termes :", len(tokens))
    print("Occurrences de blockchain :", tokens.count("blockchain"))
    print("\n")

#l'index inversé avec les nouveaux documents
index_inverse = construire_index_enrichi(documents)

#les longueurs et la longueur moyenne
doc_len, avgdl = construire_stats(documents)

#le nombre total de documents
N = len(documents)

print("Nombre total de documents :", N)
print("Longueur moyenne (avgdl) :", round(avgdl, 2))

print("DF de blockchain :",
      index_inverse["blockchain"]["df"])


#valeurs de k1 à tester
k1_values = [0, 0.5, 1.2, 2, 10]

b = 0.75
terme = "blockchain"

idf = idf_bm25(terme, index_inverse, N)

resultats_ex5 = []

for k1 in k1_values:

    for doc_id in ["B1", "B3", "B10"]:

        #Fréquence du terme dans le document
        tf = index_inverse[terme]["postings"][doc_id]["tf"]

        #Calcul de K_D:facteur qui tient compte de la longueur du document
        K_D = k1 * (
            1 - b + b * doc_len[doc_id] / avgdl
        )

        # Calcul de la saturation TF
        if tf + K_D == 0:
            tf_sat = 0
        else:
            tf_sat = tf * (k1 + 1) / (tf + K_D)

        #score BM25
        score = idf * tf_sat
        resultats_ex5.append({
            "k1": k1,
            "Document": doc_id,
            "tf": tf,
            "K_D": K_D,
            "TF_sat": tf_sat,
            "Score BM25": score
        })

#le tableau
tableau_ex5 = pd.DataFrame(resultats_ex5)

print("\nTableau des résultats de l'exercice 5 :")
print(tableau_ex5.round(4).to_string(index=False))
#graphique
# Fréquences de 0 à 30
tf_values = range(0, 31)

# Tracer les courbes BM25
for k1 in k1_values:

    tf_sat_values = []

    # Calculer TF_sat pour chaque fréquence
    for tf in tf_values:

        # Pour tf = 0, la contribution est nulle
        if tf == 0:
            tf_sat = 0

        else:
            # On utilise une longueur de document égale à avgdl
            # pour isoler l'effet de k1
            K = k1

            tf_sat = (tf * (k1 + 1)) / (tf + K)

        tf_sat_values.append(tf_sat)

    plt.plot(tf_values, tf_sat_values, label=f"BM25 k1={k1}")

    # Asymptote horizontale
    plt.axhline(y=k1 + 1, linestyle="--", alpha=0.4)

# Courbe TF brute
plt.plot(tf_values, tf_values, label="TF brute", linestyle=":")

# Informations du graphique
plt.xlabel("Fréquence du terme (tf)")
plt.ylabel("Composante TF")
plt.title("Comparaison entre TF brute et saturation BM25")
plt.legend()
plt.grid(True)

# Afficher le graphique
plt.show()

#Exercice 6

document_court = "blockchain blockchain blockchain court_a court_b court_c"


termes_neutres = [f"theme{i}" for i in range(1, 58)]

document_long = "blockchain blockchain blockchain " + " ".join(termes_neutres)

documents["EX6_COURT"] = document_court
documents["EX6_LONG"] = document_long


for doc_id in ["EX6_COURT", "EX6_LONG"]:

    tokens = pretraitement(documents[doc_id])

    print("\nDocument :", doc_id)
    print("Nombre de termes indexés :", len(tokens))
    print("Occurrences de blockchain :", tokens.count("blockchain"))

# Reconstruire l'index après l'ajout des deux documents
index_inverse = construire_index_enrichi(documents)

# Recalculer les longueurs et la longueur moyenne
doc_len, avgdl = construire_stats(documents)

N = len(documents)

k1 = 1.2
b_values = [0, 0.25, 0.5, 0.75, 1]

terme = "blockchain"

# Calcul de l'IDF du terme
idf = idf_bm25(terme, index_inverse, N)

# Identifiants des deux documents
documents_test = ["EX6_COURT", "EX6_LONG"]

resultats_ex6 = []

for b in b_values:

    # Calculer les résultats pour les deux documents
    for doc_id in documents_test:

        # Fréquence du terme dans le document
        tf = index_inverse[terme]["postings"][doc_id]["tf"]

        # Longueur du document
        longueur = doc_len[doc_id]

        # Calcul de K_D
        K_D = k1 * (
            1 - b + b * longueur / avgdl
        )

        # Calcul de TF saturée
        TF_sat = (tf * (k1 + 1)) / (tf + K_D)

        # Calcul du score BM25
        score = idf * TF_sat

        # Enregistrer les résultats
        resultats_ex6.append({
            "b": b,
            "Document": doc_id,
            "Longueur": longueur,
            "TF": tf,
            "K_D": K_D,
            "TF_sat": TF_sat,
            "Score BM25": score
        })

print("\n EXERCICE 6 : RESULTATS ")

print("Nombre total de documents :", N)
print("Longueur moyenne avgdl :", round(avgdl, 4))
print("IDF de blockchain :", round(idf, 4))

print("\nb | Document | Longueur | TF | K_D | TF_sat | Score")

for r in resultats_ex6:
    print(
        r["b"], "|",
        r["Document"], "|",
        r["Longueur"], "|",
        r["TF"], "|",
        round(r["K_D"], 4), "|",
        round(r["TF_sat"], 4), "|",
        round(r["Score BM25"], 4)
    )
    
#graphique 
rho_values = []

#Calculer le ratio pour chaque valeur de b
for b in b_values:

    # Récupérer le score du document court
    score_court = next(
        r["Score BM25"] for r in resultats_ex6
        if r["b"] == b and r["Document"] == "EX6_COURT"
    )

    # Récupérer le score du document long
    score_long = next(
        r["Score BM25"] for r in resultats_ex6
        if r["b"] == b and r["Document"] == "EX6_LONG"
    )

    # Calculer le ratio
    rho = score_court / score_long
    rho_values.append(rho)

    print(f"b = {b} --> rho = {rho:.4f}")


plt.plot(b_values, rho_values, marker="o",
         label="Ratio rho(b)")

plt.axhline(y=1, linestyle="--",
            label="Scores égaux (rho = 1)")

plt.xlabel("Paramètre b")
plt.ylabel("Ratio rho(b)")
plt.title("Influence de b sur le ratio des scores BM25")
plt.grid(True)
plt.legend()


plt.show()

#Exercice7


requetes = [
    "recherche information documents",
    "systèmes recherche information",
    "indexation documents pertinents",
    "techniques classement documents",
    "moteurs recherche utilisateurs"
]
vocabulary = sorted(index_inverse.keys())
k1 = 1.2
b = 0.75
k = 5

for q in requetes:

    print("\n")
    print("REQUETE :", q)
    print("")
    #rechercher tf idf
    resultats_tfidf = search(
        q, documents, index_inverse,
        vocabulary, N, k=N
    )

   #recherche bm25
    resultats_bm25 = bm25_search(
        q, index_inverse, doc_len,
        avgdl, N, k1=k1, b=b, k=N
    )

    scores_tfidf = dict(resultats_tfidf)
    scores_bm25 = dict(resultats_bm25)


    print("\nComparaison des Top-5 :")
    print(f"{'Rang':<8}{'TF-IDF + Cosinus':<30}{'BM25':<30}")

    for i in range(5):

        if i < len(resultats_tfidf):
            doc_tf, score_tf = resultats_tfidf[i]
            affichage_tf = f"{doc_tf} ({score_tf:.4f})"
        else:
            affichage_tf = "-"

        if i < len(resultats_bm25):
            doc_bm, score_bm = resultats_bm25[i]
            affichage_bm = f"{doc_bm} ({score_bm:.4f})"
        else:
            affichage_bm = "-"

        print(
            f"{i+1:<8}{affichage_tf:<30}{affichage_bm:<30}"
        )


    top5_tfidf = {
        doc for doc, score in resultats_tfidf[:5]
    }

    top5_bm25 = {
        doc for doc, score in resultats_bm25[:5]
    }

    communs = top5_tfidf.intersection(top5_bm25)

    print("\nDocuments communs :", communs)
    print("Nombre de documents communs :", len(communs))

    
    tous_docs = list(documents.keys())

    # Un document non retourne a un score nul
    valeurs_tfidf = [
        scores_tfidf.get(doc, 0) for doc in tous_docs
    ]

    valeurs_bm25 = [
        scores_bm25.get(doc, 0) for doc in tous_docs
    ]
    #transformation en rang 

    rangs_tfidf = rankdata(
        [-score for score in valeurs_tfidf],
        method="average"
    )

    rangs_bm25 = rankdata(
        [-score for score in valeurs_bm25],
        method="average"
    )

    #spearamn

    rho_s, p_value = spearmanr(
        rangs_tfidf, rangs_bm25
    )

    print("\nCorrelation de Spearman :", round(rho_s, 4))

    ecarts = {}

    for i, doc in enumerate(tous_docs):

        ecarts[doc] = abs(
            rangs_tfidf[i] - rangs_bm25[i]
        )

    doc_max = max(ecarts, key=ecarts.get)

    position = tous_docs.index(doc_max)

    print("\nDocument avec le plus grand changement de rang :")
    print("Document :", doc_max)
    print("Rang TF-IDF :", rangs_tfidf[position])
    print("Rang BM25 :", rangs_bm25[position])
    print("Ecart :", round(ecarts[doc_max], 2))

    
    tokens_doc = pretraitement(documents[doc_max])
    termes_requete = set(pretraitement(q))

    print("\nAnalyse du document :")
    print("Longueur :", doc_len[doc_max])

    for terme in termes_requete:

        tf = tokens_doc.count(terme)

        if tf > 0:
            print("TF de", terme, "=", tf)

#exercice 8
# Chargement de queries.tsv
queries = {}

with open("queries.tsv", "r", encoding="utf-8") as f:
    for ligne in f:
        query_id, texte = ligne.strip().split("\t", 1)
        queries[query_id] = texte


# Chargement de qrels.tsv
qrels = {}

with open("qrels.tsv", "r", encoding="utf-8") as f:
    for ligne in f:
        query_id, doc_id, grade = ligne.strip().split("\t")
        query_id = query_id.strip()
        doc_id = doc_id.strip()
        if query_id not in qrels:
            qrels[query_id] = {}
        qrels[query_id][doc_id] = int(grade)


print("Requêtes chargées :", len(queries))
print("Jugements chargés :", sum(len(v) for v in qrels.values()))

# Precision à k
def precision_at_k(ranking, qrels_q, k):
    top_k = ranking[:k]
    pertinents = sum(1 for doc, score in top_k if qrels_q.get(doc, 0) >= 1)
    return pertinents / k


# Recall à k
def recall_at_k(ranking, qrels_q, k):
    total_pertinents = sum(1 for grade in qrels_q.values() if grade >= 1)
    if total_pertinents == 0:
        return 0

    retrouves = sum(1 for doc, score in ranking[:k]
                    if qrels_q.get(doc, 0) >= 1)
    return retrouves / total_pertinents


# Average Precision
def average_precision(ranking, qrels_q):
    total_pertinents = sum(1 for grade in qrels_q.values() if grade >= 1)
    if total_pertinents == 0:
        return 0

    somme = 0
    nb_pertinents = 0

    for i, (doc, score) in enumerate(ranking, start=1):
        if qrels_q.get(doc, 0) >= 1:
            nb_pertinents += 1
            somme += nb_pertinents / i

    return somme / total_pertinents


# nDCG à k
def ndcg_at_k(ranking, qrels_q, k):
    grades = [qrels_q.get(doc, 0) for doc, score in ranking[:k]]

    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(grades))

    grades_ideaux = sorted(qrels_q.values(), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 2)
               for i, g in enumerate(grades_ideaux))

    return dcg / idcg if idcg > 0 else 0

# Test avec 4 documents pertinents
qrels_test = {
    "D1": 2,
    "D2": 2,
    "D3": 1,
    "D4": 1
}

# Top-5 : grades obtenus = 2, 0, 1, 2, 0
ranking_test = [
    ("D1", 3),
    ("D5", 2),
    ("D3", 1),
    ("D2", 0.5),
    ("D6", 0.2)
]

print("P@5 :", round(precision_at_k(ranking_test, qrels_test, 5), 4))
print("R@5 :", round(recall_at_k(ranking_test, qrels_test, 5), 4))
print("AP :", round(average_precision(ranking_test, qrels_test), 4))
print("nDCG@5 :", round(ndcg_at_k(ranking_test, qrels_test, 5), 4))

#evaluation des requetes pout tf-idf et bm25
resultats = {"Boolean AND": [],"TF-IDF": [], "BM25": []}

for qid, query in queries.items():

    # Recherche TF-IDF
    r_tfidf = search(query, documents, index_inverse,
                     vocabulary, N, k=N)

    # Recherche BM25
    r_bm25 = bm25_search(query, index_inverse, doc_len,
                         avgdl, N, k=N)
    #Recherche boolean
    r_boolean = boolean_and_search(query, documents, k=N)
    for modele, ranking in [ ("Boolean AND", r_boolean),("TF-IDF", r_tfidf), ("BM25", r_bm25)]:
        jugements = qrels.get(qid, {})

        resultats[modele].append([
            precision_at_k(ranking, jugements, 5),
            recall_at_k(ranking, jugements, 5),
            average_precision(ranking, jugements),
            ndcg_at_k(ranking, jugements, 5)
        ])

print("\n===== VERIFICATION DES RESULTATS =====")

for qid, query in queries.items():

    r_boolean = boolean_and_search(query, documents, k=N)

    r_tfidf = search(
        query, documents, index_inverse, vocabulary, N, k=N
    )

    r_bm25 = bm25_search(
        query, index_inverse, doc_len, avgdl, N, k=N
    )

    print("\n", qid, "-", query)

    print("Boolean AND :", r_boolean[:5])
    print("TF-IDF :", r_tfidf[:5])
    print("BM25 :", r_bm25[:5]) 
# Affichage des moyennes
for modele, valeurs in resultats.items():
    moyennes = [sum(col) / len(col)
                for col in zip(*valeurs)]

    print("\n", modele)
    print("P@5 :", round(moyennes[0], 4))
    print("R@5 :", round(moyennes[1], 4))
    print("MAP :", round(moyennes[2], 4))
    print("nDCG@5 :", round(moyennes[3], 4))


#exercice 10
# 1. Définir les valeurs à tester
valeurs_k1 = [0.5, 0.8, 1.2, 1.6, 2.0]
valeurs_b = [0, 0.25, 0.5, 0.75, 1]

N = len(documents)

#calculer le MAP sur plusieurs requêtes
def calculer_map_requetes(liste_qids, k1, b):

    somme_ap = 0

    for qid in liste_qids:

        query = queries[qid]
        jugements = qrels.get(qid, {})

        # Recherche BM25 avec les paramètres choisis
        ranking = bm25_search(
            query,
            index_inverse,
            doc_len,
            avgdl,
            N,
            k1=k1,
            b=b,
            k=N
        )

        # Calcul de l'Average Precision
        ap = average_precision(ranking, jugements)

        somme_ap += ap

    return somme_ap / len(liste_qids)


# 2. Recherche en grille : tester les 25 combinaisons

resultats_grille = []

print("\n RECHERCHE EN GRILLE ")

for k1 in valeurs_k1:

    ligne = []

    for b in valeurs_b:

        map_val = calculer_map_requetes(
            list(queries.keys()), k1, b
        )

        ligne.append(map_val)

        print(
            f"k1={k1}, b={b} --> MAP={map_val:.4f}"
        )

    resultats_grille.append(ligne)


# 3. Afficher la Heatmap du MAP sur les 8 requêtes

plt.figure(figsize=(8, 5))

plt.imshow(resultats_grille, cmap="YlGnBu", aspect="auto")

plt.xticks(range(len(valeurs_b)), valeurs_b)
plt.yticks(range(len(valeurs_k1)), valeurs_k1)

plt.xlabel("Paramètre b")
plt.ylabel("Paramètre k1")
plt.title("Optimisation BM25 : MAP pour les 25 combinaisons")

plt.colorbar(label="MAP")

# Afficher les valeurs dans les cases
for i in range(len(valeurs_k1)):
    for j in range(len(valeurs_b)):
        plt.text(
            j, i,
            f"{resultats_grille[i][j]:.3f}",
            ha="center",
            va="center"
        )

plt.tight_layout()
plt.show()


#apprentissage

qids_train = ["Q1", "Q2", "Q3", "Q4", "Q5"]

# test
qids_test = ["Q6", "Q7", "Q8"]


#le meilleur couple sur l'apprentissage

meilleur_map = -1
meilleur_k1 = None
meilleur_b = None

for k1 in valeurs_k1:

    for b in valeurs_b:

        map_train = calculer_map_requetes(
            qids_train, k1, b
        )

        if map_train > meilleur_map:

            meilleur_map = map_train
            meilleur_k1 = k1
            meilleur_b = b


print("\n MEILLEUR COUPLE ")
print("Meilleur k1 :", meilleur_k1)
print("Meilleur b :", meilleur_b)
print("MAP apprentissage :", round(meilleur_map, 4))


# 6. Comparer la configuration par défaut et le meilleur couple

# Configuration par défaut
map_train_defaut = calculer_map_requetes(
    qids_train, 1.2, 0.75
)

map_test_defaut = calculer_map_requetes(
    qids_test, 1.2, 0.75
)

# Meilleur couple trouvé
map_train_opt = calculer_map_requetes(
    qids_train, meilleur_k1, meilleur_b
)

map_test_opt = calculer_map_requetes(
    qids_test, meilleur_k1, meilleur_b
)


# 7. Afficher le tableau comparatif

print("\n COMPARAISON APPRENTISSAGE / TEST ")

print(f"{'Configuration':<25} {'MAP apprentissage':<20} {'MAP test'}")

print(
    f"{'Défaut (1.2, 0.75)':<25} "
    f"{map_train_defaut:<20.4f} {map_test_defaut:.4f}"
)

print(
    f"{'Meilleur couple':<25} "
    f"{map_train_opt:<20.4f} {map_test_opt:.4f}"
)
 
#exercice 12

N = len(documents)
vocabulary = list(index_inverse.keys())

# Paramètres initiaux
modele = 1   #pour tf_idf
k = 5
k1 = 1.2
b = 0.75



def bm25_search_details(query, index_inverse, doc_len, avgdl, N,
                        k1=1.2, b=0.75):

    scores = {}
    contributions = {}

    # Éviter de compter deux fois le même terme
    termes = list(dict.fromkeys(pretraitement(query)))

    for terme in termes:

        if terme not in index_inverse:
            continue

        idf = idf_bm25(terme, index_inverse, N)

        # Parcourir uniquement les postings du terme
        for doc_id, info in index_inverse[terme]["postings"].items():

            tf = info["tf"]

            K = k1 * (1 - b + b * doc_len[doc_id] / avgdl)

            contribution = idf * (
                tf * (k1 + 1)
            ) / (tf + K)

            scores[doc_id] = scores.get(doc_id, 0) + contribution

            if doc_id not in contributions:
                contributions[doc_id] = {}

            contributions[doc_id][terme] = contribution

    ranking = sorted(
        scores.items(),
        key=lambda x: x[1],
        reverse=True
    )

    return ranking, contributions


#recherche selon le modele 
def lancer_recherche(query):

    if modele == 1:

        # Recherche TF-IDF par similarité cosinus
        return search(
            query,
            documents,
            index_inverse,
            vocabulary,
            N,
            k=N
        )

    elif modele == 2:

        # Recherche BM25
        return bm25_search(
            query,
            index_inverse,
            doc_len,
            avgdl,
            N,
            k1=k1,
            b=b,
            k=N
        )

    elif modele == 3:

        # Recherche booléenne AND
        return boolean_and_search(
            query,
            documents,
            k=N
        )


def afficher_resultats(query):

    if modele == 2:

        ranking, contributions = bm25_search_details(
            query,
            index_inverse,
            doc_len,
            avgdl,
            N,
            k1,
            b
        )

    else:

        ranking = lancer_recherche(query)
        contributions = {}

    print("\nRésultats de la recherche :")
    

    if len(ranking) == 0:
        print("Aucun document trouvé.")
        return

    for rang, (doc_id, score) in enumerate(ranking[:k], start=1):

        contenu = documents.get(doc_id, "")

        print(f"\n{rang}. {doc_id} | Score = {score:.4f}")

        # Afficher un extrait du document
        print("   ", contenu[:180])

        # Pour BM25, afficher la contribution de chaque terme
        if modele == 2 and doc_id in contributions:

            details = contributions[doc_id]

            texte_details = " | ".join(
                f"{terme}: {valeur:.4f}"
                for terme, valeur in details.items()
            )

            print("   [" + texte_details + "]")


def evaluer_modele():

    somme_p = 0
    somme_ap = 0
    somme_ndcg = 0
    nombre_requetes = 0

    for qid, query in queries.items():

        jugements = qrels.get(qid, {})

        # Utiliser le classement complet pour calculer AP
        ranking = lancer_recherche(query)

        p = precision_at_k(ranking, jugements, 5)
        ap = average_precision(ranking, jugements)
        ndcg = ndcg_at_k(ranking, jugements, 5)

        somme_p += p
        somme_ap += ap
        somme_ndcg += ndcg

        nombre_requetes += 1

    if nombre_requetes == 0:
        print("Aucune requête disponible pour l'évaluation.")
        return

    print("\n    ÉVALUATION      ")
    print(f"Modèle : {modele}")
    print(f"P@5    : {somme_p / nombre_requetes:.4f}")
    print(f"MAP    : {somme_ap / nombre_requetes:.4f}")
    print(f"nDCG@5 : {somme_ndcg / nombre_requetes:.4f}")
    print("\n")


print("\n")
print("       FIGL SEARCH ENGINE V3")
print("")

print("Documents indexed :", N)
print("Vocabulary size   :", len(vocabulary))
print("avgdl             :", round(avgdl, 4))

print("\nModel : [1] TF-IDF cosinus [2] BM25 [3] Booléen AND")
print("Commandes :")
print("  :model 2       -> choisir le modèle BM25")
print("  :k 5           -> choisir le nombre de résultats")
print("  :params 1.2 0.75 -> modifier k1 et b")
print("  :eval          -> évaluer le modèle courant")
print("  :quit          -> quitter le moteur")

print("\n")

while True:

    query = input("\nQuery > ").strip()

    # Quitter le programme
    if query == ":quit":
        print("Fermeture du moteur de recherche.")
        break

    # Afficher les commandes
    elif query == ":help":
        print("Commandes : :model 1/2/3, :k 3/5/10,")
        print(":params k1 b, :eval, :quit")
        continue

    # Changer le modèle
    elif query.startswith(":model"):

        try:
            nouveau_modele = int(query.split()[1])

            if nouveau_modele in [1, 2, 3]:
                modele = nouveau_modele

                noms = {
                    1: "TF-IDF cosinus",
                    2: "BM25",
                    3: "Booléen AND"
                }

                print("Modèle sélectionné :", noms[modele])

            else:
                print("Choisir 1, 2 ou 3.")

        except (ValueError, IndexError):
            print("Syntaxe : :model 1 ou :model 2 ou :model 3")

        continue

    # Changer le nombre de résultats
    elif query.startswith(":k"):

        try:
            nouveau_k = int(query.split()[1])

            if nouveau_k in [3, 5, 10]:
                k = nouveau_k
                print("Nombre de résultats :", k)
            else:
                print("k doit être égal à 3, 5 ou 10.")

        except (ValueError, IndexError):
            print("Syntaxe : :k 5")

        continue

    # Modifier les paramètres BM25
    elif query.startswith(":params"):

        try:
            valeurs = query.split()

            nouveau_k1 = float(valeurs[1])
            nouveau_b = float(valeurs[2])

            if nouveau_k1 > 0 and 0 <= nouveau_b <= 1:

                k1 = nouveau_k1
                b = nouveau_b

                print("Nouveaux paramètres BM25 :")
                print("k1 =", k1)
                print("b  =", b)

            else:
                print("k1 doit être positif et b compris entre 0 et 1.")

        except (ValueError, IndexError):
            print("Syntaxe : :params 1.2 0.75")

        continue

    # Évaluer le modèle courant
    elif query == ":eval":

        evaluer_modele()
        continue

    # Ignorer une requête vide
    elif query == "":
        continue

    # Recherche normale
    else:
        afficher_resultats(query)
