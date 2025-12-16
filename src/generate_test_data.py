import pandas as pd
import numpy as np
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")

def generate_human_data():
    # Human: Smooth curve, noise, overshooting
    t = np.linspace(0, 1, 192)
    
    # Smooth movement towards target at (100, 50)
    target_x, target_y = 100, 50
    
    # Sigmoid-like movement (ease-in, ease-out)
    progress = 1 / (1 + np.exp(-10 * (t - 0.5)))
    
    x = target_x * progress
    y = target_y * progress
    
    # Add noise (jitter)
    x += np.random.normal(0, 0.5, size=len(t))
    y += np.random.normal(0, 0.5, size=len(t))
    
    # Calculate dx, dy
    dx = np.diff(x, prepend=0)
    dy = np.diff(y, prepend=0)
    
    # Shots: Fire near the end
    shot = np.zeros(len(t))
    shot[150:155] = 1
    
    df = pd.DataFrame({'dx': dx, 'dy': dy, 'shot': shot, 'x': x, 'y': y})
    return df

def generate_aimbot_data():
    # Aimbot: Instant snap, linear, no noise
    t = np.linspace(0, 1, 192)
    
    x = np.zeros(len(t))
    y = np.zeros(len(t))
    
    # Target at (100, 50)
    # Snap instantly at frame 10
    x[10:] = 100
    y[10:] = 50
    
    # Calculate dx, dy
    dx = np.diff(x, prepend=0)
    dy = np.diff(y, prepend=0)
    
    # Perfect shots immediately after snap
    shot = np.zeros(len(t))
    shot[12:17] = 1
    
    df = pd.DataFrame({'dx': dx, 'dy': dy, 'shot': shot, 'x': x, 'y': y})
    return df

if __name__ == "__main__":
    print("Generating human_test.csv...")
    df_human = generate_human_data()
    df_human.to_csv(os.path.join(DATA_DIR, "human_test.csv"), index=False)
    
    print("Generating aimbot_test.csv...")
    df_aimbot = generate_aimbot_data()
    df_aimbot.to_csv(os.path.join(DATA_DIR, "aimbot_test.csv"), index=False)
    
    print("Done.")
