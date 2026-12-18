
from data.preprocessing import DataPreprocessor
from fuzzy_system.fuzzy_system import FuzzySystem
from neural_network.architecture import NeuralNetwork
from neural_network.backward import train
from neural_network.forward import forward_propagation

import numpy as np


# 1. Data preprocessing
dp = DataPreprocessor("../data/ai4i2020.csv")

X_train, X_test, Y_train, Y_test, X_test_fuzzy = dp.preprocess()

X_train = np.array(X_train)
Y_train = np.array(Y_train)
X_test = np.array(X_test)
Y_test = np.array(Y_test)


# 2. Train Neural Network
nn = NeuralNetwork([X_train.shape[1], 32, 16, 1])

train(nn, X_train, Y_train)


# 3. Initialize Fuzzy System
fuzzy = FuzzySystem()


# 4. Integrate Neural Network with Fuzzy System
results = []

for i in range(len(X_test)):

    # Get NN failure probability.
    _, nn_output = forward_propagation(
        nn,
        X_test[i].reshape(1, -1)
    )

    failure_probability = float(
        np.asarray(nn_output).flatten()[0]
    )

    # Get original sensor values for the same test sample.
    tool_wear = float(
        X_test_fuzzy.iloc[i]["Tool wear [min]"]
    )

    temperature_difference = float(
        X_test_fuzzy.iloc[i]["Temperature difference"]
    )

    # Get maintenance risk from Fuzzy System.
    result = fuzzy.predict(
        failure_probability=failure_probability,
        tool_wear=tool_wear,
        temperature_difference=temperature_difference
    )

    results.append({
        "failure_probability": failure_probability,
        "risk_score": result["risk_score"],
        "risk_level": result["risk_level"]
    })


# 5. Display results
for i in range(min(5, len(results))):

    print(f"\nSample {i + 1}")

    print(
        "NN Failure Probability:",
        results[i]["failure_probability"]
    )

    print(
        "Risk Score:",
        results[i]["risk_score"]
    )

    print(
        "Risk Level:",
        results[i]["risk_level"]
    )
