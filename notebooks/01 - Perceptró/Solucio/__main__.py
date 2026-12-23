import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from Perceptron import Perceptron

# Generació del conjunt de mostres
X, y = make_classification(n_samples=100, n_features=2, n_redundant=0, n_repeated=0,
                           n_classes=2, n_clusters_per_class=1, class_sep=1.25,
                           random_state=0)

y[y == 0] = -1  # La nostra implementació esta pensada per tenir les classes 1 i -1.


perceptron = Perceptron(eta=0.01, n_iter=10)
perceptron.fit(X, y)  # Ajusta els pesos
y_prediction = perceptron.predict(X)  # Prediu

print("Pesos:", perceptron.w_)
print("Errors per iteració:", perceptron.errors_)
print(f"Accuracy: {np.mean(y_prediction == y):.2f}")

#  Resultats
# La recta de divisió és w0 + w1*x1 + w2*x2 = 0  =>  x2 = -(w0 + w1*x1) / w2
w0, w1, w2 = perceptron.w_

plt.figure(1)
plt.scatter(X[:, 0], X[:, 1], c=y_prediction)  # Mostram el conjunt de mostres el color indica la classe
plt.axline(xy1=(0, -w0 / w2), slope=-w1 / w2, color="red")
plt.title("Perceptró: recta de divisió")

plt.figure(2)
plt.plot(range(1, len(perceptron.errors_) + 1), perceptron.errors_, marker="o")
plt.xlabel("Iteració")
plt.ylabel("Nombre d'errors")
plt.title("Convergència del perceptró")

plt.show()
