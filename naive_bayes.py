import pandas as pd
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import numpy as np

# Cargar archivo
df = pd.read_csv("iris_mixed.csv", encoding="utf-8")

df['sepal width'] = df['sepal width'].astype('category').cat.codes
df['petal width'] = df['petal width'].astype('category').cat.codes

print("Primeras filas del dataset:")
print(df.head(), "\n")

resultados = []

for i in range(1, 6):
    print(f"\nIteracion {i}")

    train = df.sample(frac=0.8, random_state=i)
    test = df.drop(train.index)

    X_train = train[['sepal length', 'sepal width', 'petal length', 'petal width']]
    y_train = train['Iris']
    X_test = test[['sepal length', 'sepal width', 'petal length', 'petal width']]
    y_test = test['Iris']

    gaussianNB = GaussianNB()
    gaussianNB.fit(X_train, y_train)
    y_pred_g = gaussianNB.predict(X_test)
    acc_g = accuracy_score(y_test, y_pred_g)

    multinomialNB = MultinomialNB()
    multinomialNB.fit(X_train, y_train)
    y_pred_m = multinomialNB.predict(X_test)
    acc_m = accuracy_score(y_test, y_pred_m)

    
    print("Modelo GaussianNB:")
    print(f"Exactitud: {acc_g:.4f}")
    print(confusion_matrix(y_test, y_pred_g), "\n")

    print("Modelo MultinomialNB:")
    print(f"Exactitud: {acc_m:.4f}")
    print(confusion_matrix(y_test, y_pred_m), "\n")

    
    resultados.append({
        "Iteración": i,
        "GaussianNB": acc_g,
        "MultinomialNB": acc_m
    })

resultados_df = pd.DataFrame(resultados)
print("\nResultados Finales")
print(resultados_df)

mean_g = resultados_df["GaussianNB"].mean()
mean_m = resultados_df["MultinomialNB"].mean()

print(f"\nPromedio GaussianNB: {mean_g:.4f}")
print(f"Promedio MultinomialNB: {mean_m:.4f}")

if mean_g > mean_m:
    print("\n El modelo con mejor desempeño es: GaussianNB\n")
else:
    print("\n El modelo con mejor desempeño es: MultinomialNB\n")
