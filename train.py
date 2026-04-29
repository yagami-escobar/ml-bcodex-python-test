"""
Simple trainin script:
- loads iris dataset from sklearn
- trains a Algorithm LR
- saves model to model.pkl
"""

# Declaracion de imports
from sklearn.datasets import load_iris                     # Pkg para cargar datasets predefinidos, como iris. """
from sklearn.linear_model import LogisticRegression        # Pkg con el algoritmo de regresion logistica, un modelo de clasificacion. """
from sklearn.model_selection import train_test_split       # Pkg para dividir el dataset en entrenamiento y prueba. """
import joblib                                                   # Pkg para guardar y cargar modelos de ML. """
import os                                                       # Pkg para interactuar con el file system. """
import json                                                     # Pkg para trabajar con archivos JSON. """

def main():
    iris = load_iris()                                      # Carga dset iris, que contiene datos de flores con 4 features y 3 clases.
    X, y = iris.data, iris.target                           # Split las features (X) y las etiquetas (y).
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)   # Divide el dset en 80% train y 20% test, con una semilla para reproducibilidad.

    model = LogisticRegression(max_iter=200)                # Crea un modelo de regresion logistica con un maximo de iteraciones.
    model.fit(X_train, y_train)                             # Entrena el modelo con los datos de entrenamiento.

    # Save model [model.pkl]
    os.makedirs("artifacts", exist_ok=True)                 # Crea un dir 'artifacts' si no existe, para guardar model-metrics.
    model_path = os.path.join("artifacts", "model.pkl")     # Define la ruta para guardar el modelo.
    joblib.dump(model, model_path)                          # Guarda el modelo entrenado en un archivo .pkl.

    # Save metrics [metrics.json]
    acc = model.score(X_test, y_test)                        # Calcula la precision del modelo
    metrics = {"accuracy": float(acc)}                       # Crea un dict con la precision.
    with open(os.path.join("artifacts", "metrics.json"), "w") as f:     # Abre un archivo JSON para escribir las metrics.
        json.dump(metrics, f)                                           # Guarda las metrics en el archivo JSON.

    print(f"Saved model to {model_path}")                               # imprime la ruta donde se guardo el modelo.
    print(f"Test accuracy: {acc:.4f}")                                  # Imprime la precision del modelo en el conjunto de prueba.

if __name__ == "__main__":
    main()
