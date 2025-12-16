import numpy as np
import os

# Paths
# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
INPUT_PATH = os.path.join(DATA_DIR, "processed_data.npz")
OUTPUT_PATH = os.path.join(DATA_DIR, "features_data.npz")

def extract_features(X):
    # X shape: (samples, 192, 5)
    # Features: dx, dy, yaw, pitch, shot
    
    features = []
    
    for i in range(len(X)):
        seq = X[i]
        dx = seq[:, 0]
        dy = seq[:, 1]
        shot = seq[:, 4]
        
        # 1. Speed (Snap Angle)
        speed = np.sqrt(dx**2 + dy**2)
        mean_speed = np.mean(speed)
        max_speed = np.max(speed) # Snap
        
        # 2. Jitter (Micro-Corrections)
        jitter = np.std(speed)
        
        # 3. Direction Changes (Smoothness)
        # Count sign flips
        dx_sign_flips = np.sum(np.diff(np.sign(dx[dx != 0])) != 0)
        dy_sign_flips = np.sum(np.diff(np.sign(dy[dy != 0])) != 0)
        
        # 4. Shot Info
        shot_count = np.sum(shot)
        time_to_first_shot = np.argmax(shot) if shot_count > 0 else 192
        
        # Accuracy Proxy: Shot Stability (Movement std dev when shooting)
        if shot_count > 0:
            shot_indices = np.where(shot == 1)[0]
            # Get speed at shot indices
            shot_stability = np.mean(speed[shot_indices])
        else:
            shot_stability = 0
        
        # 5. Horizontal vs Vertical
        total_dx = np.sum(np.abs(dx))
        total_dy = np.sum(np.abs(dy))
        hv_ratio = total_dx / (total_dy + 1e-6)
        
        features.append([
            mean_speed,
            max_speed,
            jitter,
            dx_sign_flips,
            dy_sign_flips,
            shot_count,
            time_to_first_shot,
            shot_stability,
            hv_ratio
        ])
        
    return np.array(features)

def main():
    print("Loading processed data...")
    data = np.load(INPUT_PATH)
    X_train = data['X_train']
    X_test = data['X_test']
    y_train = data['y_train']
    y_test = data['y_test']
    
    print("Extracting features for Train...")
    X_train_feats = extract_features(X_train)
    print(f"Train features shape: {X_train_feats.shape}")
    
    print("Extracting features for Test...")
    X_test_feats = extract_features(X_test)
    print(f"Test features shape: {X_test_feats.shape}")
    
    print(f"Saving to {OUTPUT_PATH}...")
    np.savez_compressed(OUTPUT_PATH, 
                        X_train=X_train_feats, X_test=X_test_feats, 
                        y_train=y_train, y_test=y_test)
    print("Done.")

if __name__ == "__main__":
    main()
