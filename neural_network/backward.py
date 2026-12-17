import numpy as np
from .forward import forward_propagation

def sigmoid_derivative(a):
    return a*(1-a)

def compute_loss(ytrue, ypred):
    return np.mean((ypred-ytrue)**2)


def backward_propagation(network, activations, y):
    m=y.shape[0]
    out = activations[-1]

    delta = (out-y)/m * sigmoid_derivative(out)
    for i in range(len(network.weights)-1, -1, -1):
        a_prev = activations[i]
        dW = np.dot(a_prev.T, delta)
        db = np.sum(delta, axis=0, keepdims=True)
        if i > 0:
            delta = np.dot(delta, network.weights[i].T) * sigmoid_derivative(a_prev)
        network.weights[i] -= network.learning_rate * dW
        network.biases[i] -= network.learning_rate * db

def train(network, x, y):
    for i in range(network.epochs):
        activations, out = forward_propagation(network, x)
        loss = compute_loss(y, out)
        backward_propagation(network, activations, y)
        if i % 100 == 0:
            print(f"Epoch {i}, Loss: {loss}")