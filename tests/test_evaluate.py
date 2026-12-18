import numpy as np
from neural_network.architecture import NeuralNetwork
from neural_network.evaluate import predict, evaluate


def test_predict_returns_probabilities_and_labels():
    nn = NeuralNetwork([3, 4, 1])
    X = np.array([[0.5, 0.8, 0.2], [0.3, 0.4, 0.9]])

    probabilities = predict(nn, X)
    labels = predict(nn, X, threshold=0.5)

    assert probabilities.shape == (2,)
    assert np.all(probabilities >= 0) and np.all(probabilities <= 1)
    assert set(labels.tolist()) <= {0, 1}


def test_evaluate_metrics():
    nn = NeuralNetwork([2, 1])
    # Fixed weights: output is high when the first feature is large.
    nn.weights = [np.array([[10.0], [0.0]])]
    nn.biases = [np.array([[-5.0]])]

    X = np.array([[1.0, 0], [1.0, 0], [0.0, 0], [0.0, 0], [1.0, 0]])
    y = np.array([1, 0, 0, 1, 1])  # predictions: 1, 1, 0, 0, 1

    m = evaluate(nn, X, y, threshold=0.5)

    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 1, 1, 1)
    assert np.isclose(m["accuracy"], 3 / 5)
    assert np.isclose(m["precision"], 2 / 3)
    assert np.isclose(m["recall"], 2 / 3)
    assert np.isclose(m["f1"], 2 / 3)


if __name__ == "__main__":
    test_predict_returns_probabilities_and_labels()
    test_evaluate_metrics()
    print("Evaluate & Predict Tests Passed!")
