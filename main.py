import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
)


# -----------------------------
# Project settings
# -----------------------------

SAMPLE_RATE = 1000  # samples per second
DURATION = 1.0      # seconds
N_SAMPLES = int(SAMPLE_RATE * DURATION)
TIME = np.linspace(0, DURATION, N_SAMPLES, endpoint=False)

SIGNAL_TYPES = ["sine", "pulse", "chirp", "noisy_sine", "jammed_signal"]


# -----------------------------
# Signal generation functions
# -----------------------------

def generate_sine_wave():
    freq = np.random.uniform(30, 120)
    amplitude = np.random.uniform(0.7, 1.3)
    phase = np.random.uniform(0, 2 * np.pi)

    signal = amplitude * np.sin(2 * np.pi * freq * TIME + phase)
    return signal


def generate_pulse_signal():
    signal = np.zeros_like(TIME)

    pulse_width = np.random.uniform(0.02, 0.08)
    num_pulses = np.random.randint(3, 8)

    for _ in range(num_pulses):
        start_time = np.random.uniform(0, DURATION - pulse_width)
        end_time = start_time + pulse_width

        pulse_indices = (TIME >= start_time) & (TIME <= end_time)
        signal[pulse_indices] = np.random.uniform(0.8, 1.4)

    return signal


def generate_chirp_signal():
    start_freq = np.random.uniform(20, 60)
    end_freq = np.random.uniform(120, 220)

    # Frequency increases over time
    k = (end_freq - start_freq) / DURATION
    phase = 2 * np.pi * (start_freq * TIME + 0.5 * k * TIME**2)

    signal = np.sin(phase)
    return signal


def generate_noisy_sine_wave():
    signal = generate_sine_wave()

    # Stronger random noise than the normal signals
    heavy_noise = np.random.normal(0, 0.7, size=N_SAMPLES)

    return signal + heavy_noise


def generate_jammed_signal():
    """
    Simulates a useful signal affected by interference.
    This is a simplified educational simulation, not real radar/EW data.
    """

    useful_signal = generate_sine_wave()

    jammer_freq = np.random.uniform(150, 300)
    jammer_amplitude = np.random.uniform(1.2, 2.0)
    jammer = jammer_amplitude * np.sin(2 * np.pi * jammer_freq * TIME)

    burst_noise = np.zeros_like(TIME)
    burst_start = np.random.uniform(0.2, 0.7)
    burst_end = burst_start + np.random.uniform(0.1, 0.25)

    burst_indices = (TIME >= burst_start) & (TIME <= burst_end)
    burst_noise[burst_indices] = np.random.normal(0, 1.0, np.sum(burst_indices))

    return useful_signal + jammer + burst_noise


def add_background_noise(signal):
    noise_level = np.random.uniform(0.05, 0.25)
    noise = np.random.normal(0, noise_level, size=N_SAMPLES)

    return signal + noise


def generate_signal(signal_type):
    if signal_type == "sine":
        signal = generate_sine_wave()
    elif signal_type == "pulse":
        signal = generate_pulse_signal()
    elif signal_type == "chirp":
        signal = generate_chirp_signal()
    elif signal_type == "noisy_sine":
        signal = generate_noisy_sine_wave()
    elif signal_type == "jammed_signal":
        signal = generate_jammed_signal()
    else:
        raise ValueError(f"Unknown signal type: {signal_type}")

    return add_background_noise(signal)


# -----------------------------
# Feature extraction
# -----------------------------

def extract_features(signal):
    """
    Converts a raw signal into numerical features for machine learning.
    """

    # Time-domain features
    mean_value = np.mean(signal)
    std_value = np.std(signal)
    max_value = np.max(signal)
    min_value = np.min(signal)
    energy = np.sum(signal ** 2)

    # Frequency-domain features using FFT
    fft_values = np.fft.rfft(signal)
    fft_magnitudes = np.abs(fft_values)
    freqs = np.fft.rfftfreq(len(signal), d=1 / SAMPLE_RATE)

    dominant_freq = freqs[np.argmax(fft_magnitudes)]
    spectral_energy = np.sum(fft_magnitudes ** 2)

    # Bandwidth estimate: range of frequencies with strong magnitude
    threshold = 0.3 * np.max(fft_magnitudes)
    strong_freqs = freqs[fft_magnitudes >= threshold]

    if len(strong_freqs) > 0:
        bandwidth = np.max(strong_freqs) - np.min(strong_freqs)
    else:
        bandwidth = 0

    features = [
        mean_value,
        std_value,
        max_value,
        min_value,
        energy,
        dominant_freq,
        spectral_energy,
        bandwidth,
    ]

    return features


# -----------------------------
# Dataset creation
# -----------------------------

def create_dataset(samples_per_class=500):
    X = []
    y = []

    for signal_type in SIGNAL_TYPES:
        for _ in range(samples_per_class):
            signal = generate_signal(signal_type)
            features = extract_features(signal)

            X.append(features)
            y.append(signal_type)

    return np.array(X), np.array(y)


# -----------------------------
# Plotting
# -----------------------------

def plot_example_signals():
    plt.figure(figsize=(10, 9))

    for i, signal_type in enumerate(SIGNAL_TYPES):
        signal = generate_signal(signal_type)

        plt.subplot(len(SIGNAL_TYPES), 1, i + 1)
        plt.plot(TIME, signal)
        plt.title(f"Example {signal_type} signal")
        plt.xlabel("Time (s)")
        plt.ylabel("Amplitude")

    plt.tight_layout()
    plt.savefig("example_signals.png", dpi=200)
    plt.show()


# -----------------------------
# Model training and evaluation
# -----------------------------

def train_model():
    print("Generating dataset...")
    X, y = create_dataset(samples_per_class=500)

    print("Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y,
    )

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", RandomForestClassifier(
            n_estimators=150,
            random_state=42,
        )),
    ])

    print("Training model...")
    model.fit(X_train, y_train)

    print("Evaluating model...")
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    print(f"\nModel Accuracy: {accuracy * 100:.2f}%\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred))

    cm = confusion_matrix(y_test, y_pred, labels=SIGNAL_TYPES)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=SIGNAL_TYPES,
    )

    display.plot()
    plt.title("Radar-Style Signal Classifier Confusion Matrix")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=200)
    plt.show()

    return model


# -----------------------------
# Run project
# -----------------------------

if __name__ == "__main__":
    plot_example_signals()
    trained_model = train_model()