# Neuro-Fuzzy Predictive Maintenance - Project Report

Soft Computing, Fall 2026

## 1. Application and Problem

This project predicts machine failures in an industrial setting and turns the prediction into a maintenance decision: a risk score, a risk level (LOW, MEDIUM, or HIGH), and a maintenance priority.

Unplanned machine breakdowns cause downtime and cost money, while maintaining machines too often wastes time and parts. A system that reads sensor values (air/process temperature, rotational speed, torque, tool wear) and warns early lets maintenance be scheduled before a failure happens.

A plain classifier answers only "will it fail?". A maintenance planner needs more: how risky is this machine, given both the prediction and its current condition? Our hybrid system answers that second question.

## 2. Why These Soft Computing Techniques

We combine a neural network and fuzzy logic because each covers what the other lacks.

- **Neural network.** Failure depends on non-linear interactions between sensor readings (for example high torque at low speed, or high wear at a large temperature gap). These interactions are hard to write as rules by hand, but a network learns them from labelled data.
- **Fuzzy logic.** A raw probability such as 0.43 is hard for a technician to act on, and a hard threshold ("fail if p >= 0.5") treats 0.49 and 0.51 as completely different. Fuzzy sets give smooth boundaries (a tool wear of 120 min is partly medium and partly high), and IF-THEN rules let us write maintenance knowledge in readable form.
- **Why they fit together.** The network provides the learned, data-driven estimate of failure probability. The fuzzy system adds expert reasoning on top: it combines that probability with two operating conditions (tool wear and temperature difference) and produces an interpretable risk level. This is a Neuro-Fuzzy hybrid with a **sequential integration** strategy: the output of the first technique is passed as an input to the second in a pipeline.

## 3. System Architecture and Integration

The pipeline is sequential: the neural network runs first, and its output is one of three inputs to the fuzzy system.

1. **Input.** A machine record (type, air temperature, process temperature, rotational speed, torque, tool wear) arrives.
2. **Preprocessing.** The record is encoded and standardised and passed to the network. The original tool wear and the temperature difference are kept aside (unscaled) for the fuzzy system.
3. **Neural network.** A feed-forward network written from scratch in NumPy (`neural_network/`) outputs a failure probability `p` between 0 and 1.
4. **Fuzzy system.** The fuzzy system (`fuzzy_system/`, built with `scikit-fuzzy`) fuzzifies `p`, tool wear, and temperature difference, fires its rules, and defuzzifies to a risk score between 0 and 1.
5. **Output.** The final output is the risk score and the risk level (LOW, MEDIUM, or HIGH), which is the fuzzy label with the highest membership at that score.

### Neural network (Part 1, implemented from scratch)

| Setting               | Value                                                                                                                                                                                              |
| --------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Architecture          | 8 inputs, hidden layers of 32 and 16 neurons, 1 output                                                                                                                                             |
| Activation            | Sigmoid on every layer                                                                                                                                                                             |
| Weight initialisation | Normal random values \* 0.01, biases 0                                                                                                                                                             |
| Loss                  | Mean squared error                                                                                                                                                                                 |
| Training              | Backpropagation, one sample at a time, learning rate 0.01, 1,000 epochs                                                                                                                            |
| Capabilities          | Architecture/hyperparameter configuration, forward propagation, backpropagation training, evaluation, prediction, save/load model (`neural_network/save_load.py`, saved as `models/nn_model.json`) |

### Fuzzy system (Part 2)

All membership functions are trapezoidal or triangular. The probability and risk variables share the same shapes.

| Variable                   | Role   |       Range | Low                    | Medium               | High                      |
| -------------------------- | ------ | ----------: | ---------------------- | -------------------- | ------------------------- |
| Probability p              | Input  |      0 to 1 | trapezoid 0,0,0.2,0.4  | triangle 0.2,0.5,0.8 | trapezoid 0.6,0.8,1,1     |
| Tool wear (min)            | Input  |    0 to 253 | trapezoid 0,0,50,100   | triangle 50,125,200  | trapezoid 150,200,253,253 |
| Temperature difference (K) | Input  | 7.6 to 12.1 | trapezoid 7.6,7.6,9,10 | triangle 9,10,11     | trapezoid 10,11,12.1,12.1 |
| Risk                       | Output |      0 to 1 | trapezoid 0,0,0.2,0.4  | triangle 0.2,0.5,0.8 | trapezoid 0.6,0.8,1,1     |

The rule base covers all 3 x 3 x 3 = 27 combinations of the three inputs:

- If the network probability is high, risk is high.
- If the probability is medium and tool wear or temperature difference is high, risk is high.
- If probability, tool wear, and temperature difference are all low, risk is low.
- Every other combination gives medium risk.

The fuzzy system therefore refines the network: it can raise the risk of a machine the network is unsure about when the machine is also worn or running hot.

## 4. Dataset

We use the **AI4I 2020 Predictive Maintenance Dataset (UCI)**: 10,000 synthetic records of machine operation, of which only 339 (3.39%) are failures.  
Link: https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset

| Feature                 | Meaning                    | Use in system             |
| ----------------------- | -------------------------- | ------------------------- |
| Type (L/M/H)            | Product quality variant    | NN input, one-hot encoded |
| Air temperature [K]     | Ambient temperature        | NN input                  |
| Process temperature [K] | Temperature of the process | NN input                  |
| Rotational speed [rpm]  | Spindle speed              | NN input                  |
| Torque [Nm]             | Torque applied             | NN input                  |
| Tool wear [min]         | Minutes of tool use        | NN input and fuzzy input  |
| Machine failure         | 0/1 label                  | NN target                 |

Preprocessing (`data/preprocessing.py`):

- Dropped identifier columns (UDI, Product ID) and the five failure-mode columns (TWF, HDF, PWF, OSF, RNF). Those columns describe the cause of a failure and would leak the label.
- One-hot encoded Type, giving 8 input features in total.
- Stratified 80/20 train/test split with `random_state=42`: 8,000 training rows (271 failures) and 2,000 test rows (68 failures).
- Standardised the five numeric features (scaler fitted on the training set only).
- For the fuzzy system, kept the original tool wear and computed `temperature difference = process temperature - air temperature` for each test row.

The heavy class imbalance (about 1 failure in 30 machines) is the main difficulty of this dataset and shapes the evaluation below.

## 5. Experiments and Results

The following numbers come from running the submitted system (`python main.py`) on the 2,000-row test set (68 failures) using the saved model (`models/nn_model.json`) with the architecture and hyperparameters of Section 3.

### 5.1 Neural network alone

Because only 3.4% of rows are failures, accuracy is misleading: a model that always predicts "no failure" is already 96.6% accurate with 0% recall. We therefore report precision, recall, and F1 for the failure class at several decision thresholds.

| Threshold |  TP |  FP |  FN |   TN | Precision | Recall |    F1 | Accuracy |
| --------: | --: | --: | --: | ---: | --------: | -----: | ----: | -------: |
|      0.50 |  12 |   8 |  56 | 1924 |     0.600 |  0.176 | 0.273 |    96.8% |
|      0.30 |  22 |  20 |  46 | 1912 |     0.524 |  0.324 | 0.400 |    96.7% |
|      0.20 |  27 |  34 |  41 | 1898 |     0.443 |  0.397 | 0.419 |    96.3% |
|      0.10 |  37 |  70 |  31 | 1862 |     0.346 |  0.544 | 0.423 |    95.0% |
|      0.05 |  42 | 137 |  26 | 1795 |     0.235 |  0.618 | 0.340 |    91.9% |

Lowering the threshold trades precision for recall. F1 is best around 0.10-0.20. Accuracy barely moves from the 96.6% baseline, which confirms it cannot judge this problem.

### 5.2 Hybrid neuro-fuzzy system

Every test sample was passed through the network and then the fuzzy system.

| Risk level | Samples | Actual failures | Failure rate |
| ---------- | ------: | --------------: | -----------: |
| LOW        |     189 |               7 |         3.7% |
| MEDIUM     |    1787 |              45 |         2.5% |
| HIGH       |      24 |              16 |        66.7% |

Treating HIGH as the alarm, the hybrid system compares with the network at its default 0.5 threshold:

| System                       | Alarms |  TP |   FP |  FN | Precision | Recall |    F1 |
| ---------------------------- | -----: | --: | ---: | --: | --------: | -----: | ----: |
| Network alone, threshold 0.5 |     20 |  12 |    8 |  56 |     0.600 |  0.176 | 0.273 |
| Hybrid, level HIGH           |     24 |  16 |    8 |  52 |     0.667 |  0.235 | 0.348 |
| Hybrid, level MEDIUM or HIGH |   1811 |  61 | 1750 |   7 |     0.034 |  0.897 | 0.065 |

### 5.3 Discussion

- **The fuzzy layer helped at the top.** Compared with the network at 0.5, HIGH catches 4 more failures with the same 8 false alarms: recall rises from 17.6% to 23.5% and F1 from 0.273 to 0.348.
- **HIGH is a strong signal.** Its failure rate is about 20 times the 3.4% base rate, so machines at this level deserve immediate maintenance.
- **The hybrid does not beat a tuned network on F1.** The network at threshold 0.10-0.20 reaches F1 around 0.42, above the hybrid HIGH rule's 0.348. What the hybrid adds is a graded, explainable output rather than a better single number.
- **LOW is not a safe level.** Its failure rate (3.7%) is slightly above MEDIUM (2.5%). A machine is LOW only when probability, wear, and temperature difference are all low, and the network cannot see most failures, so a few failures still land there.
- **Most machines are MEDIUM.** The rule base sends 89% of samples (1,787 of 2,000) to MEDIUM, so MEDIUM works as a "monitor" bucket.

## 6. Screenshots

**Figure 1. System run and hybrid output.** Terminal output of `python main.py` showing NN evaluation metrics, hybrid risk-level distribution, and sample predictions.
![System run and hybrid output](image.png)

**Figure 2. Threshold tuning.** Output of the threshold-tuning cell in `neural_network/NN_tuning.ipynb`.
![Threshold tuning](image-1.png)

## 7. Limitations and Future Work

- **Class imbalance.** With 3.4% failures, the network trained with mean squared error and sigmoid outputs predicts low probabilities for most failures, which is why recall is only 17.6% at threshold 0.5. Class weighting, oversampling failures, or a cross-entropy loss would likely help.
- **Hand-designed fuzzy system.** Membership functions and rules were set by judgement, not tuned. The rule base sends 89% of samples to MEDIUM and gives LOW a slightly higher failure rate than MEDIUM, so it needs refinement (finer fuzzy sets or a rule base tuned by a GA).
- **Small evaluation.** Results come from one train/test split with 68 failures in the test set, so a difference of a few samples could change with another split or seed. Cross-validation over several seeds would give a firmer comparison.
- **Training cost.** Training updates weights one sample at a time, which can be slow for more epochs. Mini-batch training would be faster.
- **Synthetic data.** AI4I 2020 is synthetic, so results indicate how the method behaves, not how it would perform on a real factory.

## Appendix A: Initial Design and AI Usage

> This appendix reflects the team's work process. The sketch in A.1 should be replaced with the team's own hand-drawn/photo design made before using AI, and the prompts in A.2 should be replaced with the exact prompts the team actually used.

### A.1 Initial design (before using AI)

![alt text](image-2.png)

**Initial architecture sketch:**

`	ext
AI4I 2020 CSV
  -> Preprocessing
     (drop UDI/Product ID/failure-mode cols, one-hot Type,
      stratified 80/20 split, standardize numeric features)
  -> NN inputs (8 features)
        [Input 8] -> [Hidden 32, sigmoid] -> [Hidden 16, sigmoid] -> [Output 1, sigmoid]
        output = failure probability p (0..1)
  -> Fuzzy inputs:
        p + Tool wear (original) + Temperature difference (Process temp - Air temp)
  -> Fuzzy inference (27 rules) + defuzzification
  -> Final output: risk_score + risk_level (LOW / MEDIUM / HIGH)
`

- **Neural network initial plan (layers, inputs, activation, training idea):**  
  We planned a feed-forward neural network implemented from scratch in Python/NumPy (without ready-made NN libraries). The input is 8 preprocessed features from the AI4I dataset. The planned architecture was 2 hidden layers (32 and 16 neurons) and 1 output neuron. We used sigmoid activation on all layers and a binary failure target (0/1). Training was planned with forward propagation and backpropagation using MSE loss, learning rate 0.01, and 1000 epochs. We also planned to support evaluation (accuracy/precision/recall/F1/confusion counts), prediction, and saving/loading the trained model.

- **Fuzzy variables/rules initial plan:**  
   We planned a Mamdani-style fuzzy system with 3 inputs and 1 output:
  - failure_probability (0-1): Low / Medium / High
  -     tool_wear (0-253 min): Low / Medium / High
  -     temperature_difference (7.6-12.1 K): Low / Medium / High
  - Output
    risk (0-1): Low / Medium / High

  Initial rule idea: high probability => high risk; medium probability with high wear or high temperature difference => high risk; all low => low risk; all other combinations => medium risk (27 rules total).

- **How we planned to connect NN output to fuzzy system:**  
   Sequential (pipeline) integration: the NN predicts the failure probability for each test sample, then that probability is passed together with the sample's original tool wear and temperature difference into the fuzzy system. The fuzzy system returns the final maintenance decision (
  isk_score and
  isk_level).

### A.2 Where and how AI was used

| Component                              | What AI was used for                                                                                                                                           | Prompt used                                                                                                                                                                                                                                                                                                                                                                                                                  |
| -------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Fuzzy membership functions & rules     | Helped define scikit-fuzzy inputs/output, membership functions, and the 27-rule base. We reviewed the rule logic and adjusted it to our design.                | "Using scikit-fuzzy, create a fuzzy system with inputs: failure_probaVbility (0-1), tool_wear (0-253), temperature_difference (7.6-12.1), and output risk (0-1). Use Low/Medium/High trapezoid/triangle membership functions. Then write 27 rules for all combinations where high probability => high risk, medium probability plus high wear or high temperature difference => high risk, all low => low risk, else medium." |
| NN + fuzzy integration                 | Helped connect NN prediction output to the fuzzy system in a sequential pipeline. We verified the passed values and final output format.                       | "I have a trained NumPy neural network that outputs failure probability and a scikit-fuzzy system with a predict(failure_probability, tool_wear, temperature_difference) method. Write a Python function that runs them sequentially on X_test and returns for each sample: failure_probability, risk_score, and risk_level."                                                                                                |
| Debugging / evaluation / main pipeline | Helped add evaluation metrics (TP/FP/FN/TN, accuracy, precision, recall, F1), save/load usage, and a main.py entry point; also helped debug run/import issues. | "Add a predict() and evaluate() function for my from-scratch NN that returns probabilities or 0/1 labels and computes TP/FP/FN/TN, accuracy, precision, recall, and F1. Also create a main.py that loads/saves the model, evaluates thresholds, and runs the hybrid system."                                                                                                                                                 |
