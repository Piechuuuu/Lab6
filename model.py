from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


def train_and_predict():
    """
    Wczytuje zbiór Iris, trenuje model RandomForest i zwraca predykcje oraz dane testowe.
    Zwraca: (predictions, y_test)
    """
    iris = load_iris()
    X, y = iris.data, iris.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    return predictions, y_test


def get_accuracy():
    """
    Trenuje model i zwraca dokładność (accuracy) na zbiorze testowym.
    """
    predictions, y_test = train_and_predict()
    return accuracy_score(y_test, predictions)


if __name__ == "__main__":
    preds, y_test = train_and_predict()
    acc = get_accuracy()
    print(f"Predykcje: {preds}")
    print(f"Dokładność modelu: {acc:.2%}")
