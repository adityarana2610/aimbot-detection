import numpy as np
import os
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Paths
# Paths
# Go up one level from src/ to root, then to data/
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
INPUT_PATH = os.path.join(DATA_DIR, "features_data.npz")
MODEL_PATH = os.path.join(DATA_DIR, "aimbot_model.pkl")
SCALER_PATH = os.path.join(DATA_DIR, "scaler.pkl")

def train_and_evaluate():
    print("Loading feature data...")
    data = np.load(INPUT_PATH)
    X_train = data['X_train']
    X_test = data['X_test']
    y_train = data['y_train']
    y_test = data['y_test']
    
    print("Scaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"Saving scaler to {SCALER_PATH}...")
    joblib.dump(scaler, SCALER_PATH)
    
    print(f"Training Random Forest on {len(X_train)} samples...")
    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train_scaled, y_train)
    
    print("Evaluating...")
    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]
    
    print("\nClassification Report:")
    report = classification_report(y_test, y_pred)
    print(report)
    
    auc = roc_auc_score(y_test, y_prob)
    print(f"ROC-AUC Score: {auc:.4f}")
    
    # Save model
    print(f"Saving model to {MODEL_PATH}...")
    joblib.dump(model, MODEL_PATH)
    
    # Feature Importance
    importances = model.feature_importances_
    feature_names = ["Mean Speed", "Max Speed", "Jitter", "Dx Flips", "Dy Flips", "Shot Count", "Time to Shot", "Shot Stability", "HV Ratio"]
    
    print("\nFeature Importances:")
    for name, imp in zip(feature_names, importances):
        print(f"{name}: {imp:.4f}")

if __name__ == "__main__":
    train_and_evaluate()
