import mlflow
import mlflow.sklearn
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

mlflow.set_tracking_uri("http://127.0.0.1:5000")

# Załadowanie danych
iris = load_iris()
X = iris.data
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Lista hiperparametrów do przetestowania
max_depth_values = [3, 5, 7]

for max_depth in max_depth_values:
    with mlflow.start_run():
        # Model
        model = DecisionTreeClassifier(max_depth=max_depth, random_state=42)
        model.fit(X_train, y_train)

        # Predykcje
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)

        # Logowanie hiperparametrów i metryk
        mlflow.log_param("max_depth", max_depth)
        mlflow.log_metric("accuracy", acc)

        # Logowanie modelu
        mlflow.sklearn.log_model(model, artifact_path="model")

        print(f"Run zakończony dla max_depth={max_depth}, accuracy={acc:.4f}")