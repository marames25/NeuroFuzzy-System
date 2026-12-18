import argparse
import os

import numpy as np

from data.preprocessing import DataPreprocessor
from hybrid.NN_prediction import run_hybrid_system
from neural_network.architecture import NeuralNetwork
from neural_network.backward import train
from neural_network.evaluate import evaluate
from neural_network.save_load import save_model, load_model

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(ROOT, "data", "ai4i2020.csv")
MODEL_PATH = os.path.join(ROOT, "models", "nn_model.json")


def main(retrain=False, epochs=1000):
    # 1. Data preprocessing
    dp = DataPreprocessor(DATA_PATH)
    X_train, X_test, Y_train, Y_test, X_test_fuzzy = dp.preprocess()

    X_train, X_test = np.array(X_train), np.array(X_test)
    Y_train, Y_test = np.array(Y_train), np.array(Y_test)

    # 2. Load the saved network, or train a new one and save it
    if os.path.exists(MODEL_PATH) and not retrain:
        print(f"Loading saved model from {MODEL_PATH}")
        nn = load_model(MODEL_PATH)
    else:
        print("Training a new neural network...")
        nn = NeuralNetwork([X_train.shape[1], 32, 16, 1], epochs=epochs)
        train(nn, X_train, Y_train)
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        save_model(nn, MODEL_PATH)
        print(f"Model saved to {MODEL_PATH}")

    # 3. Evaluate the neural network alone
    print("\n=== Neural network evaluation (test set) ===")
    for threshold in [0.5, 0.2, 0.1]:
        m = evaluate(nn, X_test, Y_test, threshold)
        print(
            f"threshold={threshold}: TP={m['tp']} FP={m['fp']} "
            f"FN={m['fn']} TN={m['tn']} | accuracy={m['accuracy']:.3f} "
            f"precision={m['precision']:.3f} recall={m['recall']:.3f} "
            f"F1={m['f1']:.3f}"
        )

    # 4. Run the hybrid Neuro-Fuzzy system
    print("\n=== Hybrid system (test set) ===")
    results = run_hybrid_system(nn, X_test, X_test_fuzzy)

    for level in ["LOW", "MEDIUM", "HIGH"]:
        idx = [i for i, r in enumerate(results) if r["risk_level"] == level]
        failures = int(sum(Y_test[i] for i in idx))
        print(f"{level}: {len(idx)} samples, {failures} actual failures")

    print("\nFirst 5 predictions:")
    for i in range(5):
        r = results[i]
        print(
            f"Sample {i + 1}: probability={r['failure_probability']:.4f} "
            f"risk_score={r['risk_score']:.4f} level={r['risk_level']} "
            f"(actual={int(Y_test[i])})"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrain", action="store_true",
                        help="train a new model even if a saved one exists")
    parser.add_argument("--epochs", type=int, default=1000)
    args = parser.parse_args()
    main(retrain=args.retrain, epochs=args.epochs)
