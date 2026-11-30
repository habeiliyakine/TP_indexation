#A1:
def tf_sat(tf, k1=1.2, b=0.75, dl=None, avgdl=None):
    """
    Composante TF saturée de BM25.
    Si dl et avgdl ne sont pas fournis,
    on suppose que dl = avgdl.
    """

    # Calcul de K_D
    if dl is None:
        K = k1
    else:
        K = k1 * (1 - b + b * dl / avgdl)

    # Si le terme n'apparait pas
    if tf == 0:
        return 0.0

    # Calcul de TF saturé
    return (tf * (k1 + 1)) / (tf + K)


# Tests de la fonction
print("TF = 1 :", tf_sat(1))
print("TF = 2 :", tf_sat(2))
print("TF = 3 :", tf_sat(3))
# le score augmente mais de moins au moins rapide c'est la saturation car meme tf augmente le poids ne doit pas depasser k1+1
#A2:

k1 = 1.2

# Les valeurs de tf 
tf_values= [1, 2, 3, 5, 10, 20, 50]

# Borne théorique
borne = k1 + 1

print("Borne theorique =", borne)

print("\nTableau de saturation de TF")
print("-" * 75)

print(f"{'TF':<10} {'TF sature':<18} {'Gain':<18} {'% de la borne':<15}")

print("-" * 75)

tf_precedent = None

for tf in tf_values:

    # Calcul du TF saturé
    valeur = tf_sat(tf, k1=k1)

    # Calcul du gain
    if tf_precedent is None:
        gain = "-"
    else:
        gain = f"{valeur - tf_precedent:.4f}"

    # Pourcentage de la borne
    pourcentage = (valeur / borne) * 100

    # Affichage
    print(f"{tf:<10} {valeur:<18.4f} {gain:<18} {pourcentage:<15.2f}%")

    # Mémoriser la valeur actuelle
    tf_precedent = valeur
#Quand tf augmente tf_sature augmente aussi et le gain diminue a partir d'un certain valeur
#tf sature se rapproche de la borne progressivement sans la depasser
    
    #A3:
    
import matplotlib.pyplot as plt

# Exercice A3

# Valeurs de k1 à comparer
valeurs_k1 = [0.5, 1.2, 2.0, 10]

# Valeurs de tf entre 0 et 30
frequences = [i / 10 for i in range(301)]

# Tracer les courbes de TF sature
for k1 in valeurs_k1:

    valeurs_tf_sat = []

    for tf in frequences:
        valeur = tf_sat(tf, k1=k1)
        valeurs_tf_sat.append(valeur)

    # Courbe de TF sature
    plt.plot(frequences, valeurs_tf_sat,
             label=f"TF sature (k1={k1})")

    # Borne theorique en pointilles
    borne = k1 + 1
    plt.axhline(y=borne, linestyle="--",
                label=f"Borne k1+1 ({borne})")

# Droite du TF brut
plt.plot(frequences, frequences,
         label="TF brut (y=tf)")

# Titres et etiquettes
plt.title("Saturation de TF dans BM25")
plt.xlabel("Frequence TF")
plt.ylabel("Valeur de TF")

plt.xlim(0, 30)
plt.ylim(0, 12)

plt.grid(True)
plt.legend()
plt.show()


# Verification avec k1 = 0.01
print("\nVerification avec k1 = 0.01")

for tf in [1, 2, 3, 10, 20]:
    print("TF =", tf, " -> TF sature =",
          round(tf_sat(tf, k1=0.01), 4))
#tf brute augment continuellement
#tf sature augmente puis stabilise
#les limites theorique k1+1
#plus k1 est petit plus la saturation arrive rapidement
#QUESTIONS :
#1
#lorsque k1=0.5 le modele booleen considere uniquement la presence ou absence d'un terme alors tf saturé se rapproche rapidemment de 1 des que le terme apparait
#la courbe ressemble le plus au tf brut c'est celle avc k1=10car elle augmente de plus avant d'attendre sa borne
#2
#lorsque dl=avgdl alors lorsque k1 tend vers 0 donc tf sat tend vers 1
#A4:

# Exercice A4

k1 = 1.2

# puisque dl = avgdl, KD = k1
KD = k1

borne = k1 + 1

# Verification pour p = 0.5 et p = 0.9
for p in [0.5, 0.9]:

    # Calcul de tf avec la formule demontree
    tf = KD * p / (1 - p)

    # Calcul de TF sature
    resultat = tf_sat(tf, k1=k1)

    # Fraction de la borne atteinte
    fraction = resultat / borne

    print("\n p =", p)
    print("TF calcule =", round(tf, 4))
    print("TF sature =", round(resultat, 4))
    print("Fraction de la borne =", round(fraction * 100, 2), "%")
    print("\n ")

# Exercice A5

k1 = 1.2
b = 0.75
avgdl = 100
tf = 3

#longueurs des deux documents
documents = {
    "Document court": 50,
    "Document long": 200
}

for nom, dl in documents.items():

    #calcul de K_D
    KD = k1 * (1 - b + b * dl / avgdl)

    #calcul de TF sature
    resultat = tf_sat(tf, k1, b, dl, avgdl)

    print(nom)
    print("Longueur =", dl)
    print("KD =", round(KD, 4))
    print("TF sature =", round(resultat, 4))
    print("\n")
# la saturation vient plus vite dans le document court car sa longueur est inferieure a la longueur moyenne du corpus donc son kd est plus petit et ca engendre une valeur de tf saturee plus eleve pour la meme frequence.
#kd est plus grand pour le document long ce qui reduit alors la contribution du terme.
