from fuzzy_system.fuzzy_system import FuzzySystem
from neural_network.evaluate import predict


def run_hybrid_system(nn, X_test, X_test_fuzzy):
    """Run the full Neuro-Fuzzy pipeline on the test set.

    1. The neural network predicts the failure probability of every sample.
    2. The fuzzy system combines that probability with tool wear and
       temperature difference to produce a risk score and a risk level.
    """
    fuzzy = FuzzySystem()
    probabilities = predict(nn, X_test)

    results = []
    for i, failure_probability in enumerate(probabilities):
        result = fuzzy.predict(
            failure_probability=float(failure_probability),
            tool_wear=float(X_test_fuzzy.iloc[i]["Tool wear [min]"]),
            temperature_difference=float(
                X_test_fuzzy.iloc[i]["Temperature difference"]
            ),
        )
        results.append({
            "failure_probability": float(failure_probability),
            "risk_score": result["risk_score"],
            "risk_level": result["risk_level"],
        })

    return results
