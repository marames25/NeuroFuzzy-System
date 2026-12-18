import json
import numpy as np
from neural_network.architecture import NeuralNetwork


def save_model(network, filepath):
    model_data = {
        "layers": network.layers,
        "learning_rate": network.learning_rate,
        "epochs": network.epochs,
        "weights": [w.tolist() for w in network.weights],
        "biases": [b.tolist() for b in network.biases]
    }

    with open(filepath, "w") as f:
        json.dump(model_data, f, indent=4)


def load_model(filepath):
    with open(filepath, "r") as f:
        model_data = json.load(f)

    network = NeuralNetwork(
        layers=model_data["layers"],
        learning_rate=model_data["learning_rate"],
        epochs=model_data["epochs"]
    )

    network.weights = [np.array(w) for w in model_data["weights"]]
    network.biases = [np.array(b) for b in model_data["biases"]]

    return network