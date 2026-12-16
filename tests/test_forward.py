
import numpy as np
from neural_network.architecture import NeuralNetwork
from neural_network.forward import forward_propagation

def test_forward_propagation():

    nn = NeuralNetwork([3, 4, 1])

    X = np.array([
        [0.5, 0.8, 0.2],
        [0.3, 0.4, 0.9]
    ])

    activations, prediction = forward_propagation(nn, X)

    assert prediction.shape == (2, 1)
    assert len(activations) == 3
    assert np.all(prediction >= 0) and np.all(prediction <= 1)

    print("Forward Propagation Test Passed!")

if __name__ == "__main__":
    test_forward_propagation()
