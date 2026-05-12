# Radar-Style Signal Classification Using Machine Learning

This project simulates radar-style signals and trains a machine learning model to classify different signal types using time-domain and frequency-domain features.

The goal of this project is to demonstrate applied AI/ML knowledge in a signal-processing simulation context. The project uses synthetic data only and does not use real radar, defence, or electronic warfare data.

## Project Overview

This project generates simulated signal data, extracts numerical features from each signal, and trains a machine learning classifier to identify the signal type.

The workflow is:

1. Generate synthetic radar-style signals
2. Add randomized background noise
3. Extract time-domain and frequency-domain features
4. Train a Random Forest classifier
5. Evaluate model performance using accuracy, classification metrics, and a confusion matrix

## Signal Classes

The model classifies five types of signals:

| Signal Type | Description |
|---|---|
| `sine` | A clean periodic sine wave |
| `pulse` | A radar-style pulse burst signal |
| `chirp` | A signal with frequency increasing over time |
| `noisy_sine` | A sine wave with heavy random noise |
| `jammed_signal` | A simplified signal affected by interference |

## Tools and Libraries

- Python
- NumPy
- Matplotlib
- scikit-learn
- Fast Fourier Transform analysis
- Random Forest classification

## Features Extracted

Each signal is converted into numerical features before classification.

| Feature | Purpose |
|---|---|
| Mean amplitude | Measures average signal value |
| Standard deviation | Measures signal variation |
| Maximum amplitude | Captures peak signal strength |
| Minimum amplitude | Captures lowest signal value |
| Signal energy | Measures total signal power |
| Dominant frequency | Identifies the strongest frequency component |
| Spectral energy | Measures energy in the frequency domain |
| Estimated bandwidth | Estimates spread of strong frequency components |

## Machine Learning Approach

A Random Forest classifier is trained using extracted features from simulated signals. The dataset is split into training and testing sets using stratified sampling to keep each signal class balanced.

The model pipeline includes:

- Feature scaling using `StandardScaler`
- Classification using `RandomForestClassifier`
- Evaluation using accuracy, precision, recall, F1-score, and confusion matrix

## Results

The model achieved:

```text
Accuracy: 99.84%