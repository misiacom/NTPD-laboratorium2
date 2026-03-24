import mlflow
import mlflow.sklearn
from sklearn.datasets import load_iris

# Ścieżka lokalna do folderu modelu
model_path = r"C:\Users\Asus\PycharmProjects\NTPD_lab2\mlartifacts\0\models\m-1bda1bbc0b9644769c60fd8bf95f3810\artifacts"
# lub alternatywnie:
# model_path = "file:///C:/Users/Asus/PycharmProjects/NTPD_lab2/mlruns/0/6890297c1ef24a1ca56e2ce468f648da/artifacts/model"

loaded_model = mlflow.sklearn.load_model(model_path)

# Testowe dane
iris = load_iris()
X_test = iris.data[:5]
y_true = iris.target[:5]

y_pred = loaded_model.predict(X_test)
print("Prawdziwe klasy:", y_true)
print("Predykcje modelu:", y_pred)