import numpy as np
from neural_network.architecture import NeuralNetwork
from neural_network.forward import forward_propagation
from neural_network.backward import backward_propagation, compute_loss

def test_backward_propagation():
    nn = NeuralNetwork([2, 2, 2], learning_rate=0.5, epochs=1)

    nn.weights = [
        np.array([[0.5, 0.3],
                  [-0.8, 0.9]]),
        np.array([[1.1, 0.8],
                  [-0.9, -1.0]])
    ]
    nn.biases = [
        np.zeros((1, 2)),
        np.zeros((1, 2))
    ]
    X = np.array([[1, 3]])
    y = np.array([[0.9, 0.1]])

    activations, pred_before = forward_propagation(nn, X)
    loss_before = compute_loss(y, pred_before)

    backward_propagation(nn, activations, y)

    _, pred_after = forward_propagation(nn, X)
    loss_after = compute_loss(y, pred_after)

    print("Prediction before:", pred_before)
    print("Loss before:", loss_before)
    print("Updated weights[0]:\n", nn.weights[0])
    print("Updated weights[1]:\n", nn.weights[1])
    print("Prediction after:", pred_after)
    print("Loss after:", loss_after)

    assert loss_after < loss_before
    print("Backward Propagation Test Passed!")

if __name__ == "__main__":
    test_backward_propagation()