import numpy as np
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data_dir = os.path.join(BASE_DIR, "data", "CSGO Aimbot Dataset")
cheaters_path = os.path.join(data_dir, "cheaters", "cheaters.npy")
legit_path = os.path.join(data_dir, "legit", "legit.npy")

def inspect(name, path):
    try:
        print(f"--- {name} ---")
        data = np.load(path, allow_pickle=True)
        print(f"Shape: {data.shape}")
        
        if data.ndim == 4:
            # Flatten samples and sequences
            # (samples, sequences, ticks, features) -> (total_ticks, features)
            reshaped = data.reshape(-1, data.shape[3])
            print(f"Reshaped to: {reshaped.shape}")
            
            for i in range(reshaped.shape[1]):
                feat = reshaped[:, i]
                print(f"Feature {i}: Min={feat.min():.4f}, Max={feat.max():.4f}, Mean={feat.mean():.4f}, Std={feat.std():.4f}")
                print(f"  First 5 values: {feat[:5]}")
                
        else:
            print("Unexpected dimensions.")
    except Exception as e:
        print(f"Error: {e}")

inspect("Cheaters", cheaters_path)
