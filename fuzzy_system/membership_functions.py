
import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl


def create_membership_functions():
    # Input 1: Neural Network failure probability
    probability = ctrl.Antecedent(
        np.linspace(0, 1, 101),
        "probability"
    )

    probability["low"] = fuzz.trapmf(
        probability.universe, [0, 0, 0.2, 0.4]
    )
    probability["medium"] = fuzz.trimf(
        probability.universe, [0.2, 0.5, 0.8]
    )
    probability["high"] = fuzz.trapmf(
        probability.universe, [0.6, 0.8, 1, 1]
    )

    # Input 2: Tool wear
    tool_wear = ctrl.Antecedent(
        np.arange(0, 254, 1),
        "tool_wear"
    )

    tool_wear["low"] = fuzz.trapmf(
        tool_wear.universe, [0, 0, 50, 100]
    )
    tool_wear["medium"] = fuzz.trimf(
        tool_wear.universe, [50, 125, 200]
    )
    tool_wear["high"] = fuzz.trapmf(
        tool_wear.universe, [150, 200, 253, 253]
    )

    # Input 3: Temperature difference
    temperature_difference = ctrl.Antecedent(
        np.linspace(7.6, 12.1, 91),
        "temperature_difference"
    )

    temperature_difference["low"] = fuzz.trapmf(
        temperature_difference.universe, [7.6, 7.6, 9, 10]
    )
    temperature_difference["medium"] = fuzz.trimf(
        temperature_difference.universe, [9, 10, 11]
    )
    temperature_difference["high"] = fuzz.trapmf(
        temperature_difference.universe, [10, 11, 12.1, 12.1]
    )

    # Output: Maintenance risk
    risk = ctrl.Consequent(
        np.linspace(0, 1, 101),
        "risk"
    )

    risk["low"] = fuzz.trapmf(
        risk.universe, [0, 0, 0.2, 0.4]
    )
    risk["medium"] = fuzz.trimf(
        risk.universe, [0.2, 0.5, 0.8]
    )
    risk["high"] = fuzz.trapmf(
        risk.universe, [0.6, 0.8, 1, 1]
    )

    return probability, tool_wear, temperature_difference, risk
