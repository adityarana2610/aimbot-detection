import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

# Load Model and Scaler
import os

# Load Model and Scaler
# Use relative path handling
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

MODEL_PATH = os.path.join(DATA_DIR, "aimbot_model.pkl")
SCALER_PATH = os.path.join(DATA_DIR, "scaler.pkl")

@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler

model, scaler = load_artifacts()

st.title("🎯 Aimbot Detection System")
st.write("Upload mouse movement data (CSV) to detect aimbot behavior.")

uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

def extract_features_single(df):
    # Expects columns: dx, dy, yaw, pitch, shot
    # Or just dx, dy if others missing
    
    if 'dx' not in df.columns or 'dy' not in df.columns:
        st.error("CSV must contain 'dx' and 'dy' columns.")
        return None
        
    dx = df['dx'].values
    dy = df['dy'].values
    shot = df['shot'].values if 'shot' in df.columns else np.zeros_like(dx)
    
    # 1. Speed
    speed = np.sqrt(dx**2 + dy**2)
    mean_speed = np.mean(speed)
    max_speed = np.max(speed)
    
    # 2. Jitter
    jitter = np.std(speed)
    
    # 3. Direction Changes
    dx_sign_flips = np.sum(np.diff(np.sign(dx[dx != 0])) != 0)
    dy_sign_flips = np.sum(np.diff(np.sign(dy[dy != 0])) != 0)
    
    # 4. Shot Info
    shot_count = np.sum(shot)
    time_to_first_shot = np.argmax(shot) if shot_count > 0 else len(df)
    
    # Accuracy Proxy: Shot Stability
    if shot_count > 0:
        shot_indices = np.where(shot == 1)[0]
        shot_stability = np.mean(speed[shot_indices])
    else:
        shot_stability = 0
    
    # 5. HV Ratio
    total_dx = np.sum(np.abs(dx))
    total_dy = np.sum(np.abs(dy))
    hv_ratio = total_dx / (total_dy + 1e-6)
    
    features = [
        mean_speed,
        max_speed,
        jitter,
        dx_sign_flips,
        dy_sign_flips,
        shot_count,
        time_to_first_shot,
        shot_stability,
        hv_ratio
    ]
    return np.array(features).reshape(1, -1)

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.write("### Raw Data Preview")
    st.dataframe(df.head())
    
    # Plot Trajectory
    st.write("### Mouse Trajectory")
    fig, ax = plt.subplots()
    if 'x' in df.columns and 'y' in df.columns:
        ax.plot(df['x'], df['y'], label='Movement')
    else:
        # Reconstruct path from dx, dy
        x = np.cumsum(df['dx'])
        y = np.cumsum(df['dy'])
        ax.plot(x, y, label='Movement')
    
    st.pyplot(fig)
    
    # Prediction
    if st.button("Analyze for Aimbot"):
        features = extract_features_single(df)
        if features is not None:
            # Scale features
            features_scaled = scaler.transform(features)
            
            prediction = model.predict(features_scaled)[0]
            probability = model.predict_proba(features_scaled)[0][1]
            
            st.write("---")
            st.write("## Analysis Result")
            
            if prediction == 1:
                st.error(f"🚨 AIMBOT DETECTED! (Confidence: {probability:.2%})")
            else:
                st.success(f"✅ Human Player (Confidence: {1-probability:.2%})")
                
            st.write("### Key Indicators")
            st.write(f"- **Snap Speed (Max Speed):** {features[0][1]:.2f}")
            st.write(f"- **Micro-Jitter:** {features[0][2]:.2f}")
            st.write(f"- **Shot Stability:** {features[0][7]:.2f}")
            st.write(f"- **Smoothness (Direction Flips):** {features[0][3] + features[0][4]}")
