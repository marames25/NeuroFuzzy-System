import numpy as np
from neural_network.architecture import NeuralNetwork
from neural_network.forward import forward_propagation
from neural_network.backward import train
from neural_network.save_load import save_model, load_model


def test_save_and_load():
    nn = NeuralNetwork([3, 4, 1], learning_rate=0.5, epochs=200)

    X = np.array([
        [0.5, 0.8, 0.2],
        [0.3, 0.4, 0.9]
    ])
    y = np.array([[1], [0]])

    train(nn, X, y)
    _, pred_before = forward_propagation(nn, X)

    filepath = "test_model.json"
    save_model(nn, filepath)
    loaded_nn = load_model(filepath)

    _, pred_after = forward_propagation(loaded_nn, X)

    assert loaded_nn.layers == nn.layers
    assert loaded_nn.learning_rate == nn.learning_rate
    assert loaded_nn.epochs == nn.epochs

    for w_orig, w_loaded in zip(nn.weights, loaded_nn.weights):
        assert np.allclose(w_orig, w_loaded)

    for b_orig, b_loaded in zip(nn.biases, loaded_nn.biases):
        assert np.allclose(b_orig, b_loaded)

    assert np.allclose(pred_before, pred_after)
    print("Prediction before saving:\n", pred_before)
    print("Prediction after loading:\n", pred_after)
    print("Save & Load Test Passed!")


if __name__ == "__main__":
    test_save_and_load()