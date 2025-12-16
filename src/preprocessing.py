import numpy as np
import os
from sklearn.model_selection import train_test_split

# Paths
# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data", "CSGO Aimbot Dataset")
CHEATERS_PATH = os.path.join(DATA_DIR, "cheaters", "cheaters.npy")
LEGIT_PATH = os.path.join(DATA_DIR, "legit", "legit.npy")

# Output to data/ directory (not inside CSGO folder)
OUTPUT_PATH = os.path.join(BASE_DIR, "data", "processed_data.npz")

def load_and_process():
    print("Loading data...")
    try:
        cheaters = np.load(CHEATERS_PATH, allow_pickle=True)
        legit = np.load(LEGIT_PATH, allow_pickle=True)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        return

    print(f"Cheaters raw shape: {cheaters.shape}")
    print(f"Legit raw shape: {legit.shape}")

    # Reshape: (samples, sequences, ticks, features) -> (total_sequences, ticks, features)
    # We treat each 192-tick sequence as a data point
    X_cheaters = cheaters.reshape(-1, cheaters.shape[2], cheaters.shape[3])
    X_legit = legit.reshape(-1, legit.shape[2], legit.shape[3])

    print(f"Cheaters reshaped: {X_cheaters.shape}")
    print(f"Legit reshaped: {X_legit.shape}")

    # Create labels
    y_cheaters = np.ones(len(X_cheaters))  # 1 = Aimbot
    y_legit = np.zeros(len(X_legit))       # 0 = Human

    # Combine
    X = np.concatenate([X_cheaters, X_legit], axis=0)
    y = np.concatenate([y_cheaters, y_legit], axis=0)

    print(f"Combined X shape: {X.shape}")
    print(f"Combined y shape: {y.shape}")

    # Split
    print("Splitting into Train/Test...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=True)

    print(f"Train shape: {X_train.shape}")
    print(f"Test shape: {X_test.shape}")

    # Save
    print(f"Saving to {OUTPUT_PATH}...")
    np.savez_compressed(OUTPUT_PATH, X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test)
    print("Done.")

if __name__ == "__main__":
    load_and_process()
