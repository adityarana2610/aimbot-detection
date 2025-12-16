# 🎯 CS:GO Aimbot Detection System

An End-to-End Machine Learning pipeline to detect aimbot-assisted gameplay in CS:GO using raw mouse movement data.

![Status](https://img.shields.io/badge/Status-Complete-success)
![Python](https://img.shields.io/badge/Python-3.8+-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red)

## 📖 Overview

This project implements a supervised learning approach (Random Forest) to distinguish between legitimate human mouse movement and software-assisted "aimbot" movement. It analyzes behavioral features such as:
- **Snap Speed**: Instantaneous velocity peaks.
- **Micro-Jitter**: Deviation in movement trajectory.
- **Shot Stability**: Consistency of movement during firing events.

## 📂 Project Structure

```
aimbot_detection/
├── data/               # Data directory (Dataset not included in repo)
├── notebooks/          # Jupyter notebooks for EDA
├── src/                # Source code
│   ├── features.py     # Feature engineering
│   ├── preprocessing.py# Data loading and cleaning
│   └── train.py        # Model training script
├── app.py              # Streamlit dashboard
├── requirements.txt    # Dependencies
└── README.md           # This file
```

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/yourusername/aimbot-detection.git
cd aimbot-detection
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the App
To test the pre-trained model with the sample data provided:
```bash
streamlit run app.py
```
This will launch the dashboard in your browser. Upload `data/human_test.csv` or `data/aimbot_test.csv` to see the detection working.

## 🔬 Model Details
- **Algorithm**: Random Forest Classifier
- **Input**: 192-tick mouse movement sequences (dx, dy, shot_flag)
- **Features Used**: Mean Speed, Max Speed, Jitter, Direction Flips, Shot Stability, HV Ratio.
- **Performance**: ~95% Precision, 0.87 ROC-AUC on validation set.

## 🛠️ Training Your Own Model
1. Place your dataset (`.npy` or `.csv`) in the `data/` folder.
2. Run preprocessing:
   ```bash
   python src/preprocessing.py
   ```
3. Extract features:
   ```bash
   python src/features.py
   ```
4. Train the model:
   ```bash
   python src/train.py
   ```

## 📜 License
MIT
