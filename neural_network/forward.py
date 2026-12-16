import numpy as np

def forward_propagation(network, X):
 
    activations = [X]
    curr_output = X
    
    for i in range(len(network.weights)):
        z = np.dot(curr_output, network.weights[i]) + network.biases[i]
        curr_output = network.sigmoid(z)
        activations.append(curr_output)

    return activations, curr_output