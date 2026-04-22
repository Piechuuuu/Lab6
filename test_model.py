import numpy as np
from model import train_and_predict, get_accuracy


def test_predictions_not_none():
    """
    Test 1: Sprawdza, czy otrzymujemy jakąkolwiek predykcję.
    """
    preds, _ = train_and_predict()
    assert preds is not None, "Predictions should not be None."


def test_predictions_length():
    """
    Test 2: Sprawdza, czy długość listy predykcji jest większa od 0
    i czy odpowiada przewidywanej liczbie próbek testowych.
    Zbiór Iris ma 150 próbek; przy test_size=0.2 oczekujemy 30 próbek testowych.
    """
    preds, y_test = train_and_predict()
    assert len(preds) > 0, "Predictions list should not be empty."
    assert len(preds) == len(y_test), (
        f"Length of predictions ({len(preds)}) should match "
        f"length of test labels ({len(y_test)})."
    )
    expected_test_size = int(150 * 0.2)
    assert len(preds) == expected_test_size, (
        f"Expected {expected_test_size} test samples, got {len(preds)}."
    )


def test_predictions_value_range():
    """
    Test 3: Sprawdza, czy wartości w predykcjach mieszczą się
    w spodziewanym zakresie: Dla zbioru Iris mamy 3 klasy (0, 1, 2).
    """
    preds, _ = train_and_predict()
    valid_classes = {0, 1, 2}
    for pred in preds:
        assert pred in valid_classes, (
            f"Prediction value {pred} is outside expected range {valid_classes}."
        )
    # Alternatywnie z numpy
    assert np.all((preds >= 0) & (preds <= 2)), (
        "All predictions should be in range [0, 2]."
    )


def test_model_accuracy():
    """
    Test 4: Sprawdza, czy model osiąga co najmniej 70% dokładności.
    RandomForest na zbiorze Iris zwykle osiąga > 95%, więc próg 70% jest bezpieczny.
    """
    acc = get_accuracy()
    assert acc >= 0.70, (
        f"Model accuracy {acc:.2%} is below the required threshold of 70%."
    )
