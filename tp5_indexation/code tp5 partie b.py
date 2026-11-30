
import math
from corpus import CORPUS

requete = "blockchain sécurité"
termes = requete.split()

N = len(CORPUS)

k1 = 1.2
b = 0.75

#Tokenisation et longueur des documents
tokens_documents = {}
doc_len = {}

for doc_id, texte in CORPUS.items():
    tokens = texte.split()

    tokens_documents[doc_id] = tokens
    doc_len[doc_id] = len(tokens)

#Calcul de la longueur moyenne
avgdl = sum(doc_len.values()) / N

print("LONGUEUR DES DOCUMENTS")

for doc_id in CORPUS:
    print(doc_id, ":", doc_len[doc_id], "mots")

print("Longueur moyenne avgdl =", avgdl)


#Calcul de df pour chaque terme
def calculer_df(terme):
    df = 0

    for tokens in tokens_documents.values():
        if terme in tokens:
            df += 1

    return df


#Calcul des IDF
def idf_tfidf(terme):
    df = calculer_df(terme)
    return math.log(N / df)


def idf_bm25(terme):
    df = calculer_df(terme)
    return math.log(1 + (N - df + 0.5) / (df + 0.5))


print("\n IDF DES TERMES ")

for terme in termes:
    print(terme)
    print("IDF TF-IDF =", round(idf_tfidf(terme), 4))
    print("IDF BM25   =", round(idf_bm25(terme), 4))


#Calcul des scores TF-IDF
# Score = somme de TF * IDF des termes de la requete

scores_tfidf = {}

for doc_id, tokens in tokens_documents.items():

    score = 0

    for terme in termes:
        tf = tokens.count(terme)
        score += tf * idf_tfidf(terme)

    scores_tfidf[doc_id] = score


#Calcul des scores BM25

scores_bm25 = {}

for doc_id, tokens in tokens_documents.items():

    score = 0

    # Calcul de K_D pour le document
    KD = k1 * (1 - b + b * doc_len[doc_id] / avgdl)

    for terme in termes:

        tf = tokens.count(terme)

        if tf > 0:

            idf = idf_bm25(terme)

            contribution = (
                idf * tf * (k1 + 1)
                / (tf + KD)
            )

            score += contribution

    scores_bm25[doc_id] = score


#Classement TF-IDF
classement_tfidf = sorted(
    scores_tfidf.items(),
    key=lambda x: x[1],
    reverse=True
)

#Classement BM25
classement_bm25 = sorted(
    scores_bm25.items(),
    key=lambda x: x[1],
    reverse=True
)


#Affichage des resultats
print("\n CLASSEMENT TF-IDF ")

for rang, (doc_id, score) in enumerate(classement_tfidf, start=1):
    print(rang, "-", doc_id, ":", round(score, 4))


print("\n CLASSEMENT BM25 ")

for rang, (doc_id, score) in enumerate(classement_bm25, start=1):
    print(rang, "-", doc_id, ":", round(score, 4))
#B3:

valeurs_k1 = [0.01, 0.5, 1.2, 2, 5, 10, 50]

b = 0.75

print("\n INFLUENCE DE K1 SUR BM25 ")

for k1 in valeurs_k1:

    scores = {}

    # Calcul du score pour chaque document
    for doc_id, tokens in tokens_documents.items():

        score = 0

        KD = k1 * (
            1 - b + b * doc_len[doc_id] / avgdl
        )

        for terme in termes:

            tf = tokens.count(terme)

            if tf > 0:

                idf = idf_bm25(terme)

                contribution = (
                    idf * tf * (k1 + 1)
                    / (tf + KD)
                )

                score += contribution

        scores[doc_id] = score

    #classement decroissant
    classement = sorted(
        scores.items(),
        key=lambda x: x[1],
        reverse=True
    )

    print("\nk1 =", k1)

    for rang, (doc_id, score) in enumerate(classement, start=1):
        print(rang, "-", doc_id, ":", round(score, 4))

    #comparaison entre D1 et D2
    if scores["D1"] > scores["D2"]:
        print("D1 depasse D2")
    else:
        print("D2 reste devant D1")
#B4:
k1 = 1.2
b = 0.75
valeurs_n = [1, 5, 20, 100, 1000]

# Borne théorique du score de D1
borne = idf_bm25("blockchain") * (k1 + 1)

print("\n Effet du nombre de répétitions")
print("Borne théorique de D1 :", round(borne, 4))

for n in valeurs_n:

    #Créer une copie du corpus
    corpus_test = CORPUS.copy()

    #Remplacer D1 par n répétitions de blockchain
    corpus_test["D1"] = "blockchain " * n

    #Tokeniser les documents
    tokens_test = {
        doc_id: texte.split()
        for doc_id, texte in corpus_test.items()
    }

    # Calculer les longueurs et avgdl
    longueurs = {
        doc_id: len(tokens)
        for doc_id, tokens in tokens_test.items()
    }

    avgdl_test = sum(longueurs.values()) / len(longueurs)

    # Calculer les scores BM25 de D1 et D2
    scores = {}

    for doc_id in ["D1", "D2"]:

        score = 0
        tokens = tokens_test[doc_id]
        dl = longueurs[doc_id]

        KD = k1 * (1 - b + b * dl / avgdl_test)

        for terme in ["blockchain", "sécurité"]:

            tf = tokens.count(terme)

            if tf > 0:
                idf = idf_bm25(terme)

                contribution = (
                    idf * tf * (k1 + 1) / (tf + KD)
                )

                score += contribution

        scores[doc_id] = score

    print(
        f"n={n:4} | avgdl={avgdl_test:8.2f} "
        f"| D1={scores['D1']:.4f} "
        f"| D2={scores['D2']:.4f}"
    )


# B5:

valeurs_b = [0, 0.75, 1]
valeurs_k1 = [0.01, 0.5, 1.2, 2, 5, 10, 50]

print("\n Influence du parametre b")

for b in valeurs_b:

    print(f"\n b = {b}")

    for k1 in valeurs_k1:

        scores = {}

        for doc_id, tokens in tokens_documents.items():

            score = 0
            dl = doc_len[doc_id]

            KD = k1 * (1 - b + b * dl / avgdl)

            for terme in termes:

                tf = tokens.count(terme)

                if tf > 0:
                    idf = idf_bm25(terme)

                    contribution = (
                        idf * tf * (k1 + 1) / (tf + KD)
                    )

                    score += contribution

            scores[doc_id] = score

        classement = sorted(
            scores.items(),
            key=lambda x: x[1],
            reverse=True
        )

        print(
            f"k1={k1:5} | "
            f"D1={scores['D1']:.4f} | "
            f"D2={scores['D2']:.4f} | "
            f"Premier={classement[0][0]}"
        )
