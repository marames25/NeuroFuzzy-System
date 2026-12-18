from data.preprocessing import DataPreprocessor
from neural_network.architecture import NeuralNetwork
from neural_network.backward import train
import numpy as np

dp = DataPreprocessor("../data/ai4i2020.csv")
X_train, X_test, Y_train, Y_test = dp.preprocess()
X_train = np.array(X_train)
Y_train = np.array(Y_train)
X_test = np.array(X_test)
Y_test = np.array(Y_test)

nn = NeuralNetwork([X_train.shape[1], 32, 16, 1])
train(nn, X_train, Y_train)

# neural network is ready to predict new input data and integrate with the fuzzy system
# using forward_propagation(nn, input[i])