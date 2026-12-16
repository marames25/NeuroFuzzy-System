import numpy as np

class NeuralNetwork:
    def __init__(self, layers,learning_rate=0.01,epochs=1000):
        self.layers = layers
        self.learning_rate = learning_rate
        self.epochs = epochs
        
        self.weights = []
        self.biases = []
        
        self.initialize_weights()

    def initialize_weights(self):
        for i in range(len(self.layers) - 1):
            input_neurons = self.layers[i]
            output_neurons = self.layers[i + 1]
            
            weight_matrix = np.random.randn(
                input_neurons, output_neurons
                ) * 0.01
            bias_vector = np.zeros((1, output_neurons))
            
            self.weights.append(weight_matrix)
            self.biases.append(bias_vector)
         
    
    def sigmoid(self, x):

        x = np.clip(x, -500, 500)

        return 1 / (1 + np.exp(-x))
        
    