# Aimbot Detection System - Requirements & Scope

## 1. Problem Definition
The goal is to detect aimbot assistance in First-Person Shooter (FPS) games, specifically CS:GO, by analyzing raw mouse movement data. The system must distinguish between legitimate human players and software-assisted aiming (aimbots).

## 2. Scope
### In-Scope
- **Data Source**: Replays or raw mouse input logs (timestamp, dx, dy, yaw, pitch, button state).
- **Detection Method**: Supervised Machine Learning (Random Forest) based on behavioral features.
- **Features**:
    - Snap Angle / Speed
    - Micro-corrections (Jitter)
    - Tracking Smoothness
    - Reaction Time
    - Shot Stability (Accuracy proxy)
- **Output**: Binary classification (Human vs. Aimbot) with a confidence score.
- **Interface**: Streamlit web dashboard for offline analysis of CSV/log files.

### Out-of-Scope
- Real-time memory scanning or process injection.
- Server-side integration (e.g., SourceMod plugin).
- Analysis of video pixels (Computer Vision) - we are using telemetry data only.

## 3. Functional Requirements
- **FR1**: System shall accept `.csv` or `.npy` files containing mouse trajectory data.
- **FR2**: System shall normalize input data to handle different sensitivities/DPI.
- **FR3**: System shall extract behavioral features including speed, jitter, and smoothness.
- **FR4**: System shall classify sequences with >90% precision to minimize false bans.
- **FR5**: System shall visualize the mouse trajectory for manual review.

## 4. Non-Functional Requirements
- **NFR1 (Performance)**: Inference time < 100ms per sequence.
- **NFR2 (Reliability)**: False Positive Rate (FPR) should be < 1%.
- **NFR3 (Usability)**: Dashboard must be accessible to non-technical moderators.
