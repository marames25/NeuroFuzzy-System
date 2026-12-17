# NeuroFuzzy System

A Hybrid Soft Computing System that combines **Artificial Neural Networks** and **Fuzzy Logic** to build an intelligent prediction system.

## Overview

NeuroFuzzy System is a university project developed as part of the Soft Computing course.

The project integrates two soft computing techniques:

- **Neural Networks:** Learn patterns from data through training and weight optimization.
- **Fuzzy Logic:** Handle uncertainty using fuzzy sets, membership functions, and IF-THEN rules.

The goal is to combine the learning capabilities of neural networks with the reasoning capabilities of fuzzy logic.

## Key Features

- Neural Network implementation from scratch.
- Configurable network architecture.
- Customizable learning rate and training epochs.
- Weight and bias initialization.
- Forward propagation.
- Backpropagation and model training.
- Fuzzy inference system.
- Hybrid Neuro-Fuzzy integration.
- Model evaluation and prediction.

_Features are being implemented progressively._

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-Fuzzy
- Pytest

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/marames25/NeuroFuzzy-System.git
cd NeuroFuzzy-System
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows:**

```bash
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Project

```bash
python main.py
```

## Testing

Run the tests using:

```bash
python -m pytest tests/ -v
```

## Probelm Overview

**Predictive Maintenance for Industrial Machines** is a hybrid Neuro-Fuzzy system that aims to predict potential machine failures and support smarter maintenance decisions.

The project combines:

- **Neural Networks:** Analyze machine sensor data, such as temperature, speed, torque, and tool wear, to predict the likelihood of failure.
- **Fuzzy Logic:** Evaluate failure risk and determine maintenance priority based on the network's predictions and machine conditions.

Using the **AI4I 2020 Predictive Maintenance Dataset**, the system aims to detect potential failures early, reduce unexpected downtime, and improve maintenance planning.

**Dataset:** [UCI – AI4I 2020 Predictive Maintenance](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)

### Hybrid Approach

The proposed system follows a Neuro-Fuzzy architecture:

1. The Neural Network analyzes machine sensor data and predicts the likelihood of failure.
2. The Fuzzy Logic system interprets the prediction and relevant operating conditions.
3. The system produces a failure-risk level and a maintenance priority recommendation.

The final goal is to transform raw sensor readings into actionable maintenance decisions.
