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

## Project Architecture

```text
NeuroFuzzy-System/
│
├── data/
│
├── neural_network/
│   ├── __init__.py
│   ├── architecture.py
│   ├── forward.py
│   ├── backward.py
│   └── training.py
│
├── fuzzy_system/
│
├── hybrid/
│
├── models/
│
├── results/
│
├── tests/
│
├── main.py
├── requirements.txt
└── README.md
```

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

## Team

Developed by a team of 4 students as part of the Soft Computing course at Cairo University.

## Project Status

**In Progress** — Neural Network architecture and forward propagation have been implemented. Training, fuzzy logic, and hybrid integration are under development.

---

**NeuroFuzzy System | Soft Computing Project**  
Cairo University · 2026
