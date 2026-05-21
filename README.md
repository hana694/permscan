# 🛡️ PermScan — Android Malware Detection

Detect malicious Android apps from their permission requests using Machine Learning.

## 🚀 Live Demo
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://your-app-url.streamlit.app)

## 📊 Project Overview
- **Dataset:** 7,491 unique Android apps × 85 permission features
- **Best Model:** Logistic Regression — AUC-ROC: 0.9815, Recall: 95.24%
- **Clustering:** KMeans (k=5, ARI: 0.3638) + DBSCAN

## 🗂️ Folder Structure
```
permscan/
├── permscan_app.py          # Main Streamlit app
├── requirements.txt         # Python dependencies
├── .streamlit/
│   └── config.toml          # Streamlit theme config
└── models/                  # (optional) trained model .pkl files
    ├── logistic_regression.pkl
    ├── random_forest.pkl
    └── scaler.pkl
```

## ⚙️ Deployment

### Option 1 — Streamlit Community Cloud (Free)
1. Push this repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Click **New app** → select repo → set main file to `permscan_app.py`
4. Click **Deploy**

### Option 2 — Run Locally
```bash
pip install -r requirements.txt
streamlit run permscan_app.py
```

## 🤖 Model Files (Optional)
The app includes a built-in fallback model trained on synthetic data.
To use your real trained models, place them in the `models/` folder:
- `models/logistic_regression.pkl`
- `models/random_forest.pkl`
- `models/scaler.pkl`

Or upload them directly via the sidebar upload button in the app.
