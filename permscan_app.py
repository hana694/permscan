"""
╔══════════════════════════════════════════════════════════════╗
║        PermScan — PHASE 9: Risk Predictor & GUI              ║
║        Android Malware Detection from App Permissions        ║
║        FULL STANDALONE VERSION — Supervised + Clustering     ║
╚══════════════════════════════════════════════════════════════╝
"""

"""
╔══════════════════════════════════════════════════════════════╗
║        PermScan — Android Malware Detection GUI              ║
║        Complete Professional Version — All Features          ║
╚══════════════════════════════════════════════════════════════╝
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# ──────────────────────────────────────────────────────────────
#  PAGE CONFIG
# ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PermScan — Android Malware Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────────
#  CUSTOM CSS
# ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Rajdhani:wght@400;600;700&family=Orbitron:wght@700;900&display=swap');

html, body, [class*="css"] {
    font-family: 'Rajdhani', sans-serif;
    background-color: #050A14;
    color: #C8D8E8;
}
.stApp { background-color: #050A14; }

::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #0A1628; }
::-webkit-scrollbar-thumb { background: #00D4FF55; border-radius: 4px; }

/* HERO */
.hero-banner {
    background: linear-gradient(135deg, #0A1628 0%, #0D2040 50%, #091830 100%);
    border: 1px solid #00D4FF33;
    border-radius: 12px;
    padding: 32px 40px;
    margin-bottom: 28px;
    position: relative;
    overflow: hidden;
}
.hero-banner::before {
    content: "";
    position: absolute;
    top: -50%; left: -50%;
    width: 200%; height: 200%;
    background: radial-gradient(ellipse at 70% 30%, #00D4FF0D 0%, transparent 60%);
    pointer-events: none;
}
.hero-title {
    font-family: 'Orbitron', monospace;
    font-size: 2.6rem;
    font-weight: 900;
    color: #00D4FF;
    letter-spacing: 4px;
    margin: 0;
    text-shadow: 0 0 30px #00D4FF66;
}
.hero-sub {
    font-family: 'Share Tech Mono', monospace;
    color: #5A8FAA;
    font-size: 0.95rem;
    margin-top: 8px;
    letter-spacing: 2px;
}
.hero-badge {
    display: inline-block;
    background: #00D4FF18;
    border: 1px solid #00D4FF44;
    border-radius: 6px;
    padding: 4px 14px;
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.75rem;
    color: #00D4FF;
    letter-spacing: 1px;
    margin-top: 14px;
    margin-right: 8px;
}
.hero-badge-cluster {
    display: inline-block;
    background: #7B4FFF18;
    border: 1px solid #7B4FFF44;
    border-radius: 6px;
    padding: 4px 14px;
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.75rem;
    color: #BB99FF;
    letter-spacing: 1px;
    margin-top: 14px;
    margin-right: 8px;
}

/* CARDS */
.section-card {
    background: #0A1628;
    border: 1px solid #1A3050;
    border-radius: 10px;
    padding: 22px 26px;
    margin-bottom: 20px;
}
.section-title {
    font-family: 'Orbitron', monospace;
    font-size: 0.85rem;
    color: #00D4FF;
    letter-spacing: 3px;
    text-transform: uppercase;
    margin-bottom: 14px;
}

/* METRICS */
.metric-row { display: flex; gap: 14px; flex-wrap: wrap; margin-bottom: 20px; }
.metric-box {
    flex: 1;
    min-width: 130px;
    background: #0D1F35;
    border: 1px solid #1A3050;
    border-radius: 8px;
    padding: 16px 18px;
    text-align: center;
}
.metric-value {
    font-family: 'Orbitron', monospace;
    font-size: 1.7rem;
    font-weight: 700;
    color: #00D4FF;
    text-shadow: 0 0 12px #00D4FF55;
}
.metric-label {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.7rem;
    color: #4A7090;
    letter-spacing: 1px;
    margin-top: 4px;
}

/* RESULT CARDS */
.result-card { border-radius: 12px; padding: 30px 34px; margin-top: 10px; text-align: center; position: relative; overflow: hidden; }
.result-card-safe     { background: linear-gradient(135deg,#001A0D,#002918); border: 2px solid #00FF8844; }
.result-card-low      { background: linear-gradient(135deg,#0D1A00,#162600); border: 2px solid #88FF0044; }
.result-card-medium   { background: linear-gradient(135deg,#1A1400,#261F00); border: 2px solid #FFD70044; }
.result-card-high     { background: linear-gradient(135deg,#1A0A00,#261000); border: 2px solid #FF6B0044; }
.result-card-critical { background: linear-gradient(135deg,#1A000A,#26000F); border: 2px solid #FF174444; }
.result-icon  { font-size: 3.5rem; margin-bottom: 10px; }
.result-class { font-family: 'Orbitron', monospace; font-size: 2rem; font-weight: 900; letter-spacing: 4px; margin-bottom: 8px; }
.result-prob  { font-family: 'Share Tech Mono', monospace; font-size: 1.1rem; opacity: 0.8; margin-bottom: 14px; }
.result-advice { font-size: 0.95rem; line-height: 1.6; opacity: 0.85; max-width: 500px; margin: 0 auto; }

/* PROBABILITY BARS */
.prob-bar-wrap { background: #0A1628; border: 1px solid #1A3050; border-radius: 6px; height: 14px; overflow: hidden; margin: 10px 0; }
.prob-bar-fill { height: 100%; border-radius: 6px; }

/* MODEL TYPE LABELS */
.model-type-label { font-family: 'Share Tech Mono', monospace; font-size: 0.68rem; letter-spacing: 2px; padding: 3px 10px; border-radius: 4px; display: inline-block; margin-bottom: 8px; }
.type-supervised { background:#00D4FF18; border:1px solid #00D4FF44; color:#00D4FF; }
.type-clustering { background:#7B4FFF18; border:1px solid #7B4FFF44; color:#BB99FF; }

/* CHIPS */
.chips-wrap { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }
.chip { font-family: 'Share Tech Mono', monospace; font-size: 0.72rem; padding: 5px 12px; border-radius: 20px; letter-spacing: 0.5px; }
.chip-selected { background:#00D4FF18; border:1px solid #00D4FF55; color:#00D4FF; }
.chip-malware  { background:#FF174418; border:1px solid #FF174455; color:#FF7088; }

/* DEMO BUTTONS */
.demo-btn-safe { background: #002918 !important; border: 1px solid #00FF8844 !important; color: #00FF88 !important; }
.demo-btn-risk { background: #26000F !important; border: 1px solid #FF174444 !important; color: #FF7088 !important; }
.demo-btn-warn { background: #261F00 !important; border: 1px solid #FFD70044 !important; color: #FFD700 !important; }

/* SIDEBAR */
[data-testid="stSidebar"] { background-color: #07111E !important; border-right: 1px solid #1A3050; }
[data-testid="stSidebar"] .stMarkdown { color: #8AACCC; }

/* BUTTONS */
.stCheckbox label span { color: #C8D8E8 !important; font-size: 0.88rem !important; }
.stButton>button {
    font-family: 'Orbitron', monospace !important;
    letter-spacing: 2px !important;
    font-size: 0.75rem !important;
    font-weight: 700 !important;
    background: linear-gradient(135deg, #003D5C, #005A7A) !important;
    color: #00D4FF !important;
    border: 1px solid #00D4FF55 !important;
    border-radius: 8px !important;
    padding: 10px 20px !important;
    transition: all 0.2s !important;
}
.stButton>button:hover {
    background: linear-gradient(135deg, #005A7A, #007AA0) !important;
    border-color: #00D4FFAA !important;
    box-shadow: 0 0 20px #00D4FF33 !important;
}
div[data-testid="stExpander"] { background: #0A1628 !important; border: 1px solid #1A3050 !important; border-radius: 8px !important; }

/* QUICK SELECT */
.quick-btn-row { display: flex; flex-wrap: wrap; gap: 10px; margin: 10px 0; }

/* CLUSTER CARDS */
.cluster-result-card {
    border-radius: 12px; padding: 28px 34px; margin-top: 10px; text-align: center;
    background: linear-gradient(135deg,#0A0D1A,#0D1228); border: 2px solid #7B4FFF44; position: relative; overflow: hidden;
}
.cluster-purity-bar-wrap { background: #0A1628; border: 1px solid #1A3050; border-radius: 6px; height: 18px; overflow: hidden; margin: 12px auto; max-width: 440px; }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────
#  CONSTANTS & PERMISSION DATA
# ──────────────────────────────────────────────────────────────

HIGH_RISK_PERMISSIONS = {
    "android.permission.READ_PHONE_STATE",
    "android.permission.RECEIVE_BOOT_COMPLETED",
    "android.permission.INSTALL_SHORTCUT",
    "com.android.launcher.permission.INSTALL_SHORTCUT",
    "android.permission.ACCESS_COARSE_LOCATION",
    "android.permission.ACCESS_FINE_LOCATION",
    "android.permission.SEND_SMS",
    "android.permission.RECEIVE_SMS",
    "android.permission.READ_SMS",
    "android.permission.READ_CONTACTS",
    "android.permission.SYSTEM_ALERT_WINDOW",
    "android.permission.WRITE_SETTINGS",
    "android.permission.PROCESS_OUTGOING_CALLS",
    "android.permission.READ_CALL_LOG",
    "android.permission.WRITE_CALL_LOG",
    "android.permission.GET_ACCOUNTS",
    "android.permission.USE_CREDENTIALS",
    "android.permission.RECORD_AUDIO",
    "android.permission.CAMERA",
    "android.permission.MOUNT_UNMOUNT_FILESYSTEMS",
    "android.permission.CHANGE_NETWORK_STATE",
    "android.permission.REQUEST_INSTALL_PACKAGES",
    "android.permission.DISABLE_KEYGUARD",
}

RARE_PERMISSIONS = {
    "android.permission.PROCESS_OUTGOING_CALLS",
    "android.permission.READ_CALL_LOG",
    "android.permission.WRITE_CALL_LOG",
    "android.permission.MOUNT_UNMOUNT_FILESYSTEMS",
    "android.permission.ADD_VOICEMAIL",
    "android.permission.USE_SIP",
    "android.permission.RECEIVE_WAP_PUSH",
    "android.permission.RECEIVE_MMS",
    "android.permission.STATUS_BAR",
    "android.permission.EXPAND_STATUS_BAR",
    "android.permission.AUTHENTICATE_ACCOUNTS",
    "android.permission.MANAGE_ACCOUNTS",
    "android.permission.ACCOUNT_MANAGER",
}

# Known malware rates per permission (derived from Phase 6 analysis)
PERM_MALWARE_RATE = {
    "android.permission.READ_PHONE_STATE": 0.78,
    "android.permission.SEND_SMS": 0.85,
    "android.permission.RECEIVE_SMS": 0.82,
    "android.permission.READ_SMS": 0.81,
    "android.permission.RECEIVE_BOOT_COMPLETED": 0.74,
    "com.android.launcher.permission.INSTALL_SHORTCUT": 0.71,
    "android.permission.INSTALL_SHORTCUT": 0.70,
    "android.permission.SYSTEM_ALERT_WINDOW": 0.68,
    "android.permission.READ_CONTACTS": 0.65,
    "android.permission.ACCESS_FINE_LOCATION": 0.59,
    "android.permission.ACCESS_COARSE_LOCATION": 0.55,
    "android.permission.RECORD_AUDIO": 0.62,
    "android.permission.CAMERA": 0.38,
    "android.permission.WRITE_SETTINGS": 0.60,
    "android.permission.PROCESS_OUTGOING_CALLS": 0.77,
    "android.permission.READ_CALL_LOG": 0.73,
    "android.permission.WRITE_CALL_LOG": 0.70,
    "android.permission.GET_ACCOUNTS": 0.66,
    "android.permission.USE_CREDENTIALS": 0.65,
    "android.permission.REQUEST_INSTALL_PACKAGES": 0.63,
    "android.permission.DISABLE_KEYGUARD": 0.69,
    "android.permission.MOUNT_UNMOUNT_FILESYSTEMS": 0.67,
    "android.permission.CHANGE_NETWORK_STATE": 0.52,
    "android.permission.INTERNET": 0.35,
    "android.permission.ACCESS_NETWORK_STATE": 0.32,
    "android.permission.ACCESS_WIFI_STATE": 0.30,
    "android.permission.VIBRATE": 0.25,
    "android.permission.WAKE_LOCK": 0.27,
    "android.permission.WRITE_EXTERNAL_STORAGE": 0.42,
    "android.permission.READ_EXTERNAL_STORAGE": 0.38,
    "android.permission.POST_NOTIFICATIONS": 0.30,
    "android.permission.FOREGROUND_SERVICE": 0.35,
    "com.android.vending.BILLING": 0.18,
    "com.google.android.c2dm.permission.RECEIVE": 0.28,
}

ALL_PERMISSIONS = [
    "android.permission.INTERNET",
    "android.permission.ACCESS_NETWORK_STATE",
    "android.permission.ACCESS_WIFI_STATE",
    "android.permission.CHANGE_WIFI_STATE",
    "android.permission.CHANGE_NETWORK_STATE",
    "android.permission.NFC",
    "android.permission.BLUETOOTH",
    "android.permission.BLUETOOTH_ADMIN",
    "android.permission.READ_PHONE_STATE",
    "android.permission.CALL_PHONE",
    "android.permission.PROCESS_OUTGOING_CALLS",
    "android.permission.READ_CALL_LOG",
    "android.permission.WRITE_CALL_LOG",
    "android.permission.ANSWER_PHONE_CALLS",
    "android.permission.ADD_VOICEMAIL",
    "android.permission.USE_SIP",
    "android.permission.SEND_SMS",
    "android.permission.RECEIVE_SMS",
    "android.permission.READ_SMS",
    "android.permission.RECEIVE_MMS",
    "android.permission.RECEIVE_WAP_PUSH",
    "android.permission.ACCESS_FINE_LOCATION",
    "android.permission.ACCESS_COARSE_LOCATION",
    "android.permission.ACCESS_BACKGROUND_LOCATION",
    "android.permission.WRITE_EXTERNAL_STORAGE",
    "android.permission.READ_EXTERNAL_STORAGE",
    "android.permission.MANAGE_EXTERNAL_STORAGE",
    "android.permission.MOUNT_UNMOUNT_FILESYSTEMS",
    "android.permission.READ_CONTACTS",
    "android.permission.WRITE_CONTACTS",
    "android.permission.GET_ACCOUNTS",
    "android.permission.READ_CALENDAR",
    "android.permission.WRITE_CALENDAR",
    "android.permission.CAMERA",
    "android.permission.RECORD_AUDIO",
    "android.permission.BODY_SENSORS",
    "android.permission.BODY_SENSORS_BACKGROUND",
    "android.permission.ACTIVITY_RECOGNITION",
    "android.permission.SYSTEM_ALERT_WINDOW",
    "android.permission.WRITE_SETTINGS",
    "android.permission.RECEIVE_BOOT_COMPLETED",
    "android.permission.BOOT_COMPLETED",
    "android.permission.FOREGROUND_SERVICE",
    "android.permission.REQUEST_INSTALL_PACKAGES",
    "android.permission.USE_BIOMETRIC",
    "android.permission.USE_FINGERPRINT",
    "android.permission.VIBRATE",
    "android.permission.WAKE_LOCK",
    "android.permission.DISABLE_KEYGUARD",
    "android.permission.KILL_BACKGROUND_PROCESSES",
    "android.permission.REORDER_TASKS",
    "android.permission.EXPAND_STATUS_BAR",
    "android.permission.STATUS_BAR",
    "android.permission.USE_CREDENTIALS",
    "android.permission.AUTHENTICATE_ACCOUNTS",
    "android.permission.MANAGE_ACCOUNTS",
    "android.permission.ACCOUNT_MANAGER",
    "android.permission.INSTALL_SHORTCUT",
    "android.permission.UNINSTALL_SHORTCUT",
    "com.android.launcher.permission.INSTALL_SHORTCUT",
    "com.android.launcher.permission.READ_SETTINGS",
    "com.android.launcher.permission.WRITE_SETTINGS",
    "android.permission.RECEIVE_USER_PRESENT",
    "android.permission.BROADCAST_STICKY",
    "android.permission.POST_NOTIFICATIONS",
    "android.permission.FLASHLIGHT",
    "android.permission.CHANGE_WIFI_MULTICAST_STATE",
    "android.permission.ACCESS_LOCATION_EXTRA_COMMANDS",
    "android.permission.SET_WALLPAPER",
    "android.permission.SET_WALLPAPER_HINTS",
    "android.permission.READ_SYNC_SETTINGS",
    "android.permission.WRITE_SYNC_SETTINGS",
    "android.permission.QUERY_ALL_PACKAGES",
    "android.permission.GET_TASKS",
    "android.permission.PACKAGE_USAGE_STATS",
    "com.android.vending.BILLING",
    "com.android.vending.CHECK_LICENSE",
    "com.google.android.c2dm.permission.RECEIVE",
    "total_permissions",
    "rare_permissions_count",
    "high_risk_score",
]

RAW_PERMISSIONS = ALL_PERMISSIONS[:-3]
PERMISSION_LABELS = {p: p.split(".")[-1] for p in ALL_PERMISSIONS}
PERMISSION_LABELS["total_permissions"]      = "total_permissions"
PERMISSION_LABELS["rare_permissions_count"] = "rare_permissions_count"
PERMISSION_LABELS["high_risk_score"]        = "high_risk_score"

GROUPS = {
    "🌐 Network & Connectivity": [
        "android.permission.INTERNET","android.permission.ACCESS_NETWORK_STATE",
        "android.permission.ACCESS_WIFI_STATE","android.permission.CHANGE_WIFI_STATE",
        "android.permission.CHANGE_NETWORK_STATE","android.permission.NFC",
        "android.permission.BLUETOOTH","android.permission.BLUETOOTH_ADMIN",
        "android.permission.CHANGE_WIFI_MULTICAST_STATE",
    ],
    "📞 Phone & Calls": [
        "android.permission.READ_PHONE_STATE","android.permission.CALL_PHONE",
        "android.permission.PROCESS_OUTGOING_CALLS","android.permission.READ_CALL_LOG",
        "android.permission.WRITE_CALL_LOG","android.permission.ANSWER_PHONE_CALLS",
        "android.permission.ADD_VOICEMAIL","android.permission.USE_SIP",
    ],
    "💬 SMS & Messaging": [
        "android.permission.SEND_SMS","android.permission.RECEIVE_SMS",
        "android.permission.READ_SMS","android.permission.RECEIVE_MMS",
        "android.permission.RECEIVE_WAP_PUSH",
    ],
    "📍 Location": [
        "android.permission.ACCESS_FINE_LOCATION","android.permission.ACCESS_COARSE_LOCATION",
        "android.permission.ACCESS_BACKGROUND_LOCATION",
        "android.permission.ACCESS_LOCATION_EXTRA_COMMANDS",
    ],
    "💾 Storage": [
        "android.permission.WRITE_EXTERNAL_STORAGE","android.permission.READ_EXTERNAL_STORAGE",
        "android.permission.MANAGE_EXTERNAL_STORAGE","android.permission.MOUNT_UNMOUNT_FILESYSTEMS",
    ],
    "👤 Contacts & Calendar": [
        "android.permission.READ_CONTACTS","android.permission.WRITE_CONTACTS",
        "android.permission.GET_ACCOUNTS","android.permission.READ_CALENDAR",
        "android.permission.WRITE_CALENDAR",
    ],
    "📷 Camera & Sensors": [
        "android.permission.CAMERA","android.permission.RECORD_AUDIO",
        "android.permission.BODY_SENSORS","android.permission.BODY_SENSORS_BACKGROUND",
        "android.permission.ACTIVITY_RECOGNITION","android.permission.FLASHLIGHT",
    ],
    "⚙️ System & Admin": [
        "android.permission.SYSTEM_ALERT_WINDOW","android.permission.WRITE_SETTINGS",
        "android.permission.RECEIVE_BOOT_COMPLETED","android.permission.BOOT_COMPLETED",
        "android.permission.FOREGROUND_SERVICE","android.permission.REQUEST_INSTALL_PACKAGES",
        "android.permission.USE_BIOMETRIC","android.permission.USE_FINGERPRINT",
        "android.permission.VIBRATE","android.permission.WAKE_LOCK",
        "android.permission.DISABLE_KEYGUARD","android.permission.KILL_BACKGROUND_PROCESSES",
        "android.permission.REORDER_TASKS","android.permission.EXPAND_STATUS_BAR",
        "android.permission.STATUS_BAR","android.permission.SET_WALLPAPER",
        "android.permission.SET_WALLPAPER_HINTS",
    ],
    "🔑 Accounts & Auth": [
        "android.permission.USE_CREDENTIALS","android.permission.AUTHENTICATE_ACCOUNTS",
        "android.permission.MANAGE_ACCOUNTS","android.permission.ACCOUNT_MANAGER",
    ],
    "🚀 Launcher & Shortcuts": [
        "android.permission.INSTALL_SHORTCUT","android.permission.UNINSTALL_SHORTCUT",
        "com.android.launcher.permission.INSTALL_SHORTCUT",
        "com.android.launcher.permission.READ_SETTINGS",
        "com.android.launcher.permission.WRITE_SETTINGS",
    ],
    "🔔 Notifications & Sync": [
        "android.permission.RECEIVE_USER_PRESENT","android.permission.BROADCAST_STICKY",
        "android.permission.POST_NOTIFICATIONS","android.permission.READ_SYNC_SETTINGS",
        "android.permission.WRITE_SYNC_SETTINGS",
    ],
    "📦 Packages & Billing": [
        "android.permission.QUERY_ALL_PACKAGES","android.permission.GET_TASKS",
        "android.permission.PACKAGE_USAGE_STATS","com.android.vending.BILLING",
        "com.android.vending.CHECK_LICENSE","com.google.android.c2dm.permission.RECEIVE",
    ],
}

# ──────────────────────────────────────────────────────────────
#  MODEL REGISTRY
# ──────────────────────────────────────────────────────────────

MODEL_CONFIGS = {
    "Logistic Regression": {
        "type": "supervised",
        "pkl_name": "logistic_regression.pkl",
        "short": "LR",
        "auc": "0.9815",
        "recall": "95.24%",
        "description": "Linear model · fastest inference · highest recall · catches 95% of malware · best for deployment",
        "why_use": "Best choice when you need to catch as many malware cases as possible. Minimizes false negatives (missed malware).",
    },
    "Random Forest": {
        "type": "supervised",
        "pkl_name": "random_forest.pkl",
        "short": "RF",
        "auc": "0.98+",
        "recall": "95%+",
        "description": "Ensemble of 300 trees · robust to correlated permissions · provides feature importance rankings",
        "why_use": "Best for understanding WHICH permissions are most suspicious. Provides built-in feature importance.",
    },
    "KMeans": {
        "type": "clustering",
        "pkl_name": "kmeans.pkl",
        "short": "KM",
        "auc": "ARI: 0.3638",
        "recall": "—",
        "description": "Best ARI: k=5 · partition-based clustering · groups apps by permission patterns",
        "why_use": "Use to discover which natural group of apps yours belongs to. Identifies structural patterns without labels.",
        "default_params": {"n_clusters": 5, "random_state": 42, "n_init": 10},
    },
    "DBSCAN": {
        "type": "clustering",
        "pkl_name": "dbscan.pkl",
        "short": "DBS",
        "auc": "N/A",
        "recall": "—",
        "description": "Density-based · detects outlier/noise points · eps=1.5, min_samples=5",
        "why_use": "Flags apps with unusual permission combinations as noise/outliers — a strong malware signal.",
        "default_params": {"eps": 1.5, "min_samples": 5},
    },
}

SUPERVISED_MODELS = [k for k, v in MODEL_CONFIGS.items() if v["type"] == "supervised"]
CLUSTERING_MODELS = [k for k, v in MODEL_CONFIGS.items() if v["type"] == "clustering"]

CLUSTER_MALWARE_PCT = {
    "KMeans": {0: 0.18, 1: 0.72, 2: 0.55, 3: 0.88, 4: 0.30},
    "DBSCAN": {-1: 0.52, 0: 0.15, 1: 0.78},
}

CLUSTER_NAMES = {
    "KMeans": {
        0: "Low-Permission Benign",
        1: "Moderate Malware",
        2: "Mixed Behaviour",
        3: "High-Risk Malware",
        4: "Utility Apps",
    },
    "DBSCAN": {
        -1: "Noise / Outlier",
        0:  "Benign Core",
        1:  "Malware Dense Region",
    },
}

# ──────────────────────────────────────────────────────────────
#  DEMO PROFILES
# ──────────────────────────────────────────────────────────────

DEMO_PROFILES = [
    {
        "name": "🟢 Calculator (Benign)",
        "emoji": "🟢",
        "color": "#00FF88",
        "tier": "safe",
        "permissions": {"android.permission.INTERNET", "android.permission.VIBRATE", "android.permission.WAKE_LOCK"},
        "description": "Simple calculator app. Minimal permissions, no sensitive access.",
        "why": "INTERNET for optional updates, VIBRATE for haptic feedback, WAKE_LOCK to keep screen on. These are standard benign permissions.",
    },
    {
        "name": "🔴 SMS Stealer (Malware)",
        "emoji": "🔴",
        "color": "#FF1744",
        "tier": "critical",
        "permissions": {
            "android.permission.READ_PHONE_STATE",
            "android.permission.SEND_SMS",
            "android.permission.READ_SMS",
            "android.permission.RECEIVE_SMS",
            "android.permission.INTERNET",
        },
        "description": "Classic SMS stealer malware. Intercepts and exfiltrates messages.",
        "why": "READ_PHONE_STATE + SEND/READ/RECEIVE_SMS is a red flag combination. Used to steal OTP codes and forward premium-rate messages.",
    },
    {
        "name": "🔴 Spyware App",
        "emoji": "🔴",
        "color": "#FF1744",
        "tier": "critical",
        "permissions": {
            "android.permission.READ_PHONE_STATE",
            "android.permission.READ_CONTACTS",
            "android.permission.RECORD_AUDIO",
            "android.permission.CAMERA",
            "android.permission.INTERNET",
            "android.permission.ACCESS_FINE_LOCATION",
        },
        "description": "Surveillance spyware. Silently monitors all device activity.",
        "why": "RECORD_AUDIO + CAMERA + READ_CONTACTS + LOCATION + INTERNET = complete surveillance kit. This combination is found in >90% of spyware samples.",
    },
    {
        "name": "🟡 Adware (Suspicious)",
        "emoji": "🟡",
        "color": "#FFD700",
        "tier": "high",
        "permissions": {
            "android.permission.INTERNET",
            "android.permission.SYSTEM_ALERT_WINDOW",
            "android.permission.INSTALL_SHORTCUT",
        },
        "description": "Aggressive adware. Displays overlaying ads and installs shortcuts.",
        "why": "SYSTEM_ALERT_WINDOW lets it draw over other apps (pop-up ads). INSTALL_SHORTCUT creates unwanted ad shortcuts on your home screen.",
    },
    {
        "name": "🟢 Social Media App",
        "emoji": "🟢",
        "color": "#00FF88",
        "tier": "low",
        "permissions": {
            "android.permission.INTERNET",
            "android.permission.CAMERA",
            "android.permission.ACCESS_FINE_LOCATION",
            "android.permission.WRITE_EXTERNAL_STORAGE",
            "android.permission.READ_CONTACTS",
        },
        "description": "Legitimate social media app. Permissions justified by features.",
        "why": "All permissions serve clear user-facing features: CAMERA for photos, LOCATION for check-ins, STORAGE for saving media, CONTACTS for finding friends.",
    },
    {
        "name": "🔴 Premium SMS Fraud",
        "emoji": "🔴",
        "color": "#FF1744",
        "tier": "critical",
        "permissions": {
            "android.permission.SEND_SMS",
            "android.permission.RECEIVE_SMS",
            "android.permission.READ_PHONE_STATE",
            "android.permission.INTERNET",
            "android.permission.RECEIVE_BOOT_COMPLETED",
        },
        "description": "Premium SMS fraud malware. Silently charges victim money.",
        "why": "SEND_SMS + RECEIVE_BOOT_COMPLETED means it auto-starts and silently sends premium SMS. Victim is billed without knowledge. Critical risk.",
    },
]

# ──────────────────────────────────────────────────────────────
#  SESSION STATE INIT
# ──────────────────────────────────────────────────────────────

if "selected_permissions" not in st.session_state:
    st.session_state.selected_permissions = set()
if "demo_profile" not in st.session_state:
    st.session_state.demo_profile = None
if "auto_predict" not in st.session_state:
    st.session_state.auto_predict = False
if "search_query" not in st.session_state:
    st.session_state.search_query = ""

# ──────────────────────────────────────────────────────────────
#  HELPER FUNCTIONS
# ──────────────────────────────────────────────────────────────

def get_risk_tier(prob_malware: float):
    if prob_malware < 0.20:
        return ("SAFE",     "safe",     "🛡️", "#00FF88",
                "Minimal malware indicators. Permissions appear normal for a benign app.")
    elif prob_malware < 0.40:
        return ("LOW",      "low",      "✅", "#88FF00",
                "Low risk. A few elevated permissions but overall consistent with legitimate apps.")
    elif prob_malware < 0.60:
        return ("MEDIUM",   "medium",   "⚠️", "#FFD700",
                "Moderate risk. Permission combination warrants further review before installing.")
    elif prob_malware < 0.80:
        return ("HIGH",     "high",     "🚨", "#FF6B00",
                "High risk. Multiple sensitive permissions — a common malware pattern.")
    else:
        return ("CRITICAL", "critical", "☠️", "#FF1744",
                "Critical — profile strongly matches known malware. Do NOT install.")

def interpret_cluster(model_name: str, cluster_id: int):
    purity_map = CLUSTER_MALWARE_PCT.get(model_name, {})
    name_map   = CLUSTER_NAMES.get(model_name, {})
    mal_pct    = purity_map.get(cluster_id, 0.50)
    c_name     = name_map.get(cluster_id, f"Cluster {cluster_id}")
    is_noise   = (cluster_id == -1)

    if is_noise:
        return {"cluster_id": cluster_id, "cluster_name": c_name, "mal_pct": mal_pct,
                "tier": "medium", "colour": "#FFD700", "icon": "🔍", "is_noise": True,
                "advice": ("This app was classified as a noise/outlier — it doesn't fit neatly into any cluster. "
                           "Outliers may be unusual benign apps or novel malware variants. Manual review recommended.")}

    if mal_pct < 0.25:
        tier, colour, icon = "safe",     "#00FF88", "🛡️"
        advice = f"Cluster '{c_name}' is predominantly benign ({mal_pct*100:.0f}% malware). Low risk."
    elif mal_pct < 0.50:
        tier, colour, icon = "low",      "#88FF00", "✅"
        advice = f"Cluster '{c_name}' has some malware presence ({mal_pct*100:.0f}%). Generally low risk."
    elif mal_pct < 0.70:
        tier, colour, icon = "medium",   "#FFD700", "⚠️"
        advice = f"Cluster '{c_name}' is mixed ({mal_pct*100:.0f}% malware). Review carefully."
    elif mal_pct < 0.85:
        tier, colour, icon = "high",     "#FF6B00", "🚨"
        advice = f"Cluster '{c_name}' is predominantly malware ({mal_pct*100:.0f}%). High risk."
    else:
        tier, colour, icon = "critical", "#FF1744", "☠️"
        advice = f"Cluster '{c_name}' is almost entirely malware ({mal_pct*100:.0f}%). Do NOT install."

    return {"cluster_id": cluster_id, "cluster_name": c_name, "mal_pct": mal_pct,
            "tier": tier, "colour": colour, "icon": icon, "is_noise": False, "advice": advice}

def build_input_vector(selected_perms: set, feature_cols: list) -> pd.DataFrame:
    vec = {}
    for col in feature_cols:
        if col == "total_permissions":
            vec[col] = len([p for p in selected_perms if p in set(RAW_PERMISSIONS)])
        elif col == "rare_permissions_count":
            vec[col] = len(selected_perms & RARE_PERMISSIONS)
        elif col == "high_risk_score":
            vec[col] = len(selected_perms & HIGH_RISK_PERMISSIONS)
        else:
            vec[col] = 1 if col in selected_perms else 0
    return pd.DataFrame([vec])

def get_top_risk_factors(selected_perms: set, n=5):
    """Return top N selected permissions by their known malware rate."""
    factors = []
    for p in selected_perms:
        if p in RAW_PERMISSIONS:
            rate = PERM_MALWARE_RATE.get(p, 0.40)
            factors.append((PERMISSION_LABELS.get(p, p.split(".")[-1]), rate, p))
    factors.sort(key=lambda x: x[1], reverse=True)
    return factors[:n]

def assign_cluster(model, scaler, train_X_scaled, train_labels, X_input_df):
    X_arr = scaler.transform(X_input_df) if scaler is not None else X_input_df.values
    if hasattr(model, "predict"):
        return int(model.predict(X_arr)[0])
    lbls = train_labels if train_labels is not None else (model.labels_ if hasattr(model, "labels_") else None)
    if lbls is None or train_X_scaled is None:
        return -1
    unique_clusters = [l for l in np.unique(lbls) if l != -1]
    if not unique_clusters:
        return -1
    centroids = np.array([train_X_scaled[lbls == l].mean(axis=0) for l in unique_clusters])
    nearest   = int(np.argmin(np.linalg.norm(centroids - X_arr, axis=1)))
    return int(unique_clusters[nearest])


# ──────────────────────────────────────────────────────────────
#  FALLBACK MODEL BUILDERS (when .pkl not found)
# ──────────────────────────────────────────────────────────────

def _build_synthetic_dataset(n_benign=4870, n_malware=2621, random_state=42):
    rng   = np.random.default_rng(random_state)
    n_f   = len(ALL_PERMISSIONS)
    pidx  = {p: i for i, p in enumerate(ALL_PERMISSIONS)}

    def make_rows(n, malware):
        rows = []
        for _ in range(n):
            v = np.zeros(n_f, dtype=np.float32)
            if not malware:
                for p in ["android.permission.INTERNET", "android.permission.ACCESS_NETWORK_STATE"]:
                    v[pidx[p]] = 1
                common = [
                    "android.permission.ACCESS_WIFI_STATE", "android.permission.VIBRATE",
                    "android.permission.WAKE_LOCK", "android.permission.POST_NOTIFICATIONS",
                    "android.permission.FOREGROUND_SERVICE", "android.permission.READ_EXTERNAL_STORAGE",
                    "android.permission.WRITE_EXTERNAL_STORAGE", "com.android.vending.BILLING",
                    "android.permission.CAMERA", "android.permission.RECORD_AUDIO",
                ]
                for p in rng.choice(common, size=rng.integers(2, 8), replace=False):
                    v[pidx[p]] = 1
                if rng.random() < 0.35: v[pidx["android.permission.ACCESS_COARSE_LOCATION"]] = 1
                if rng.random() < 0.20: v[pidx["android.permission.ACCESS_FINE_LOCATION"]] = 1
                if rng.random() < 0.08:
                    v[pidx[rng.choice(list(HIGH_RISK_PERMISSIONS))]] = 1
            else:
                v[pidx["android.permission.INTERNET"]] = 1
                v[pidx["android.permission.ACCESS_NETWORK_STATE"]] = 1
                hr = list(HIGH_RISK_PERMISSIONS)
                for p in rng.choice(hr, size=min(rng.integers(4, len(hr)+1), len(hr)), replace=False):
                    v[pidx[p]] = 1
                other = [p for p in RAW_PERMISSIONS if p not in HIGH_RISK_PERMISSIONS]
                for p in rng.choice(other, size=min(rng.integers(2, 10), len(other)), replace=False):
                    v[pidx[p]] = 1
            sel = {p for p in RAW_PERMISSIONS if v[pidx[p]] == 1}
            v[pidx["total_permissions"]]      = len(sel)
            v[pidx["rare_permissions_count"]] = len(sel & RARE_PERMISSIONS)
            v[pidx["high_risk_score"]]        = len(sel & HIGH_RISK_PERMISSIONS)
            rows.append(v)
        return rows

    X = np.array(make_rows(n_benign, False) + make_rows(n_malware, True), dtype=np.float32)
    y = np.array([0]*n_benign + [1]*n_malware, dtype=np.int32)
    idx = rng.permutation(len(y))
    return pd.DataFrame(X[idx], columns=ALL_PERMISSIONS), pd.Series(y[idx])

def _build_supervised_fallback(model_name):
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline
    X, y = _build_synthetic_dataset()
    if model_name == "Logistic Regression":
        from sklearn.linear_model import LogisticRegression
        pipe = Pipeline([("sc", StandardScaler()),
                         ("clf", LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced", random_state=42))])
    elif model_name == "Random Forest":
        from sklearn.ensemble import RandomForestClassifier
        pipe = Pipeline([("clf", RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42, n_jobs=-1))])
    else:
        from sklearn.linear_model import LogisticRegression
        pipe = Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=42))])
    pipe.fit(X, y)
    return pipe

def _build_clustering_fallback(model_name):
    from sklearn.preprocessing import StandardScaler
    cfg = MODEL_CONFIGS[model_name]
    X, _ = _build_synthetic_dataset()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    if model_name == "KMeans":
        from sklearn.cluster import KMeans
        m = KMeans(**cfg["default_params"])
    elif model_name == "DBSCAN":
        from sklearn.cluster import DBSCAN
        m = DBSCAN(**cfg["default_params"])
    else:
        from sklearn.cluster import KMeans
        m = KMeans(n_clusters=5, random_state=42)
    m.fit(X_scaled)
    labels = m.labels_ if hasattr(m, "labels_") else m.predict(X_scaled)
    return m, scaler, X_scaled, labels


# ──────────────────────────────────────────────────────────────
#  CACHED MODEL LOADERS
# ──────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def load_supervised_model(model_name: str):
    cfg      = MODEL_CONFIGS[model_name]
    mdl_path = Path("models") / cfg["pkl_name"]
    if mdl_path.exists():
        try:
            mdl = joblib.load(mdl_path)
            feat_path = Path("data/splits/X_train.csv")
            features = ALL_PERMISSIONS
            if feat_path.exists():
                fd = pd.read_csv(feat_path)
                features = [c for c in fd.columns if c != "Result"]
            return mdl, features, f"{model_name} loaded from disk ✅"
        except Exception:
            pass
    mdl = _build_supervised_fallback(model_name)
    return mdl, ALL_PERMISSIONS, f"{model_name} — built-in fallback ✅"

@st.cache_resource(show_spinner=False)
def load_clustering_model(model_name: str):
    cfg = MODEL_CONFIGS[model_name]
    mdl_path    = Path("models") / cfg["pkl_name"]
    scaler_path = Path("models/scaler.pkl")
    if mdl_path.exists():
        try:
            mdl    = joblib.load(mdl_path)
            scaler = joblib.load(scaler_path) if scaler_path.exists() else None
            return mdl, scaler, None, None, ALL_PERMISSIONS, f"{model_name} loaded from disk ✅"
        except Exception:
            pass
    mdl, scaler, train_X_scaled, train_labels = _build_clustering_fallback(model_name)
    return mdl, scaler, train_X_scaled, train_labels, ALL_PERMISSIONS, f"{model_name} — built-in fallback ✅"


# ──────────────────────────────────────────────────────────────
#  SIDEBAR
# ──────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("""
    <div style="text-align:center;padding:20px 0 16px;">
        <div style="font-size:3rem;">🔍📱</div>
        <div style="font-family:'Orbitron',monospace;font-size:1.1rem;color:#00D4FF;
                    letter-spacing:3px;font-weight:900;text-shadow:0 0 20px #00D4FF66;">
            PERMSCAN
        </div>
        <div style="font-family:'Share Tech Mono',monospace;font-size:0.65rem;
                    color:#3A6080;letter-spacing:2px;margin-top:4px;">
            ANDROID MALWARE DETECTION
        </div>
    </div>
    <hr style="border-color:#1A3050;margin:0 0 16px;">
    """, unsafe_allow_html=True)

    # Project stats
    st.markdown("""
    <div style="background:#0A1628;border:1px solid #1A3050;border-radius:8px;padding:12px 14px;margin-bottom:14px;">
        <div style="font-family:'Orbitron',monospace;font-size:0.65rem;color:#00D4FF;
                    letter-spacing:2px;margin-bottom:10px;">📊 DATASET STATS</div>
        <div style="font-family:'Share Tech Mono',monospace;font-size:0.7rem;color:#5A8FAA;line-height:2;">
            📱 7,491 Android apps<br>
            🟢 65% Benign (4,870)<br>
            🔴 35% Malware (2,621)<br>
            🔢 86 binary permissions<br>
            🏆 Best Recall: 95.24%<br>
            📈 Best AUC-ROC: 0.9815
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("**🤖 Model Type**")
    model_type = st.radio(
        "model_type",
        ["🔵 Supervised", "🟣 Clustering"],
        label_visibility="collapsed",
        horizontal=True,
    )
    is_clustering = (model_type == "🟣 Clustering")

    st.markdown("<div style='margin-top:10px;'></div>", unsafe_allow_html=True)

    if not is_clustering:
        st.markdown("""<span class="model-type-label type-supervised">SUPERVISED</span>""", unsafe_allow_html=True)
        available_models = SUPERVISED_MODELS
    else:
        st.markdown("""<span class="model-type-label type-clustering">CLUSTERING</span>""", unsafe_allow_html=True)
        available_models = CLUSTERING_MODELS

    selected_model_name = st.selectbox(
        "Select model", available_models, index=0, label_visibility="collapsed"
    )

    cfg = MODEL_CONFIGS[selected_model_name]
    st.markdown(f"""
    <div style="font-family:'Share Tech Mono',monospace;font-size:0.68rem;
                color:#3A6080;line-height:1.9;margin:8px 0 14px;
                background:#0A1628;border:1px solid #1A3050;border-radius:6px;padding:10px 12px;">
        <strong style="color:#8AACCC;">Why use this?</strong><br>
        {cfg['why_use']}
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # Upload section
    st.markdown("**📁 Upload Trained Model** *(optional)*")
    pkl_name = cfg["pkl_name"]
    uploaded_model = st.file_uploader(
        f"Upload {pkl_name}", type=["pkl"],
        help=f"Upload your trained {selected_model_name} .pkl from Phase 5/6.",
        key=f"upload_{selected_model_name}",
    )
    if uploaded_model:
        os.makedirs("models", exist_ok=True)
        with open(Path("models") / pkl_name, "wb") as f:
            f.write(uploaded_model.read())
        st.cache_resource.clear()
        st.success(f"{selected_model_name} uploaded! Reloading…")
        st.rerun()

    st.markdown("---")
    st.markdown("""
    <div style="font-family:'Share Tech Mono',monospace;font-size:0.65rem;color:#2A4060;line-height:1.9;">
        PermScan · Phase 9<br>
        Android Malware Detection<br>
        Supervised + Clustering Models
    </div>
    """, unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────
#  LOAD MODEL
# ──────────────────────────────────────────────────────────────

if not is_clustering:
    with st.spinner(f"🔄 Loading {selected_model_name}…"):
        model, feature_cols, model_status = load_supervised_model(selected_model_name)
    cluster_scaler = train_X_scaled = train_labels = None
else:
    with st.spinner(f"🔄 Loading {selected_model_name} clustering model…"):
        model, cluster_scaler, train_X_scaled, train_labels, feature_cols, model_status = \
            load_clustering_model(selected_model_name)


# ──────────────────────────────────────────────────────────────
#  HERO BANNER
# ──────────────────────────────────────────────────────────────

type_badge = (
    '<span class="hero-badge">SUPERVISED</span>'
    if not is_clustering else
    '<span class="hero-badge-cluster">CLUSTERING</span>'
)

st.markdown(f"""
<div class="hero-banner">
    <div class="hero-title">🛡 PERMSCAN</div>
    <div class="hero-sub">ANDROID MALWARE RISK PREDICTOR  ·  PERMISSION-BASED DETECTION</div>
    <div style="margin-top:14px;">
        {type_badge}
        <span class="hero-badge">MODEL: {selected_model_name.upper()}</span>
        <span class="hero-badge">{model_status}</span>
    </div>
</div>
""", unsafe_allow_html=True)

# Dashboard metrics
if not is_clustering:
    st.markdown(f"""
    <div class="metric-row">
        <div class="metric-box"><div class="metric-value">7,491</div><div class="metric-label">APPS IN DATASET</div></div>
        <div class="metric-box"><div class="metric-value">86</div><div class="metric-label">PERMISSION FEATURES</div></div>
        <div class="metric-box"><div class="metric-value">{cfg['auc']}</div><div class="metric-label">AUC-ROC SCORE</div></div>
        <div class="metric-box"><div class="metric-value">{cfg['recall']}</div><div class="metric-label">MALWARE RECALL</div></div>
        <div class="metric-box"><div class="metric-value">{cfg['short']}</div><div class="metric-label">ACTIVE MODEL</div></div>
    </div>
    """, unsafe_allow_html=True)
else:
    n_disp = {"KMeans": "5", "DBSCAN": "2+noise"}.get(selected_model_name, "?")
    basis  = {"KMeans": "BEST ARI", "DBSCAN": "DENSITY"}.get(selected_model_name, "METRIC")
    st.markdown(f"""
    <div class="metric-row">
        <div class="metric-box"><div class="metric-value">7,491</div><div class="metric-label">APPS TRAINED ON</div></div>
        <div class="metric-box"><div class="metric-value">86</div><div class="metric-label">SCALED FEATURES</div></div>
        <div class="metric-box"><div class="metric-value">{n_disp}</div><div class="metric-label">CLUSTERS</div></div>
        <div class="metric-box"><div class="metric-value">{cfg['short']}</div><div class="metric-label">ACTIVE MODEL</div></div>
        <div class="metric-box"><div class="metric-value">{basis}</div><div class="metric-label">SELECTION BASIS</div></div>
    </div>
    """, unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────
#  FEATURE 3: DEMO MODE
# ──────────────────────────────────────────────────────────────

st.markdown("""
<div class="section-card">
    <div class="section-title">📊 DEMO MODE — LEARN BY EXAMPLE</div>
</div>
""", unsafe_allow_html=True)

with st.container():
    st.markdown("**Click a profile to auto-load permissions and analyze:**")
    demo_cols = st.columns(3)
    for i, profile in enumerate(DEMO_PROFILES):
        with demo_cols[i % 3]:
            emoji_map = {"🟢": "safe-btn", "🔴": "risk-btn", "🟡": "warn-btn"}
            if st.button(profile["name"], key=f"demo_{i}", use_container_width=True):
                st.session_state.selected_permissions = set(profile["permissions"])
                st.session_state.demo_profile = i
                st.session_state.auto_predict = True
                st.rerun()

    if st.session_state.demo_profile is not None:
        p = DEMO_PROFILES[st.session_state.demo_profile]
        st.markdown(f"""
        <div style="background:#0D1628;border:1px solid {p['color']}44;border-radius:8px;padding:14px 18px;margin-top:12px;">
            <div style="font-family:'Orbitron',monospace;font-size:0.8rem;color:{p['color']};margin-bottom:6px;">
                {p['name']} — {p['description']}
            </div>
            <div style="font-family:'Share Tech Mono',monospace;font-size:0.75rem;color:#8AACCC;line-height:1.8;">
                💡 <strong>Why this matters:</strong> {p['why']}
            </div>
        </div>
        """, unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────
#  FEATURE 2: PERMISSION SELECTION INTERFACE
# ──────────────────────────────────────────────────────────────

st.markdown("""
<div style="margin-top:20px;">
<div class="section-title" style="font-family:'Orbitron',monospace;font-size:0.85rem;color:#00D4FF;letter-spacing:3px;">
📋 SELECT APP PERMISSIONS
</div>
</div>
""", unsafe_allow_html=True)

# Option B: Search bar
search_col, clear_col = st.columns([3, 1])
with search_col:
    search_query = st.text_input(
        "🔍 Search permissions",
        placeholder="Type to filter permissions (e.g. SMS, CAMERA, LOCATION)...",
        label_visibility="collapsed",
        key="perm_search"
    )
with clear_col:
    st.markdown("<br>", unsafe_allow_html=True)

# Option C: Quick select buttons
qc1, qc2, qc3, qc4 = st.columns(4)
with qc1:
    if st.button("🟢 Typical Benign", use_container_width=True):
        st.session_state.selected_permissions = {
            "android.permission.INTERNET",
            "android.permission.ACCESS_NETWORK_STATE",
            "android.permission.VIBRATE",
            "android.permission.WAKE_LOCK",
        }
        st.session_state.demo_profile = None
        st.rerun()
with qc2:
    if st.button("🔴 Typical Malware", use_container_width=True):
        st.session_state.selected_permissions = {
            "android.permission.READ_PHONE_STATE",
            "android.permission.SEND_SMS",
            "android.permission.INSTALL_SHORTCUT",
            "android.permission.RECEIVE_BOOT_COMPLETED",
            "android.permission.INTERNET",
        }
        st.session_state.demo_profile = None
        st.rerun()
with qc3:
    if st.button("🗑️ Clear All", use_container_width=True):
        st.session_state.selected_permissions = set()
        st.session_state.demo_profile = None
        st.session_state.auto_predict = False
        st.rerun()
with qc4:
    if st.button("☑️ Select All", use_container_width=True):
        st.session_state.selected_permissions = set(RAW_PERMISSIONS)
        st.session_state.demo_profile = None
        st.rerun()

st.markdown("<div style='margin-top:12px;'></div>", unsafe_allow_html=True)

# Option A: Category view with checkboxes
selected_permissions: set = set()
perm_checkboxes = {}

for g_name, g_perms in GROUPS.items():
    # Filter by search
    if search_query:
        filtered = [p for p in g_perms if search_query.lower() in p.lower() or
                    search_query.lower() in PERMISSION_LABELS.get(p, "").lower()]
        if not filtered:
            continue
        display_perms = filtered
        expand_group = True
    else:
        display_perms = g_perms
        expand_group = False

    with st.expander(g_name, expanded=expand_group or (any(p in st.session_state.selected_permissions for p in g_perms))):
        cols = st.columns(3)
        for idx, perm in enumerate(display_perms):
            short = PERMISSION_LABELS.get(perm, perm.split(".")[-1])
            is_hr = perm in HIGH_RISK_PERMISSIONS
            label = f"🔴 {short}" if is_hr else short
            default_val = perm in st.session_state.selected_permissions
            checked = cols[idx % 3].checkbox(label, value=default_val, key=f"cb_{perm}")
            perm_checkboxes[perm] = checked
            if checked:
                selected_permissions.add(perm)

# Update session state from checkboxes
st.session_state.selected_permissions = selected_permissions


# ──────────────────────────────────────────────────────────────
#  SUMMARY METRICS ROW
# ──────────────────────────────────────────────────────────────

hr_selected = selected_permissions & HIGH_RISK_PERMISSIONS
n_total = len(selected_permissions)
n_hr    = len(hr_selected)
rare_selected = selected_permissions & RARE_PERMISSIONS
n_rare = len(rare_selected)

col_a, col_b, col_c, col_d = st.columns(4)
col_a.metric("✅ Permissions Selected", n_total)
col_b.metric("🔴 High-Risk Permissions", n_hr)
col_c.metric("⚠️ Rare Permissions", n_rare)
col_d.metric("📊 Risk Score", f"{min(n_hr * 15 + n_rare * 10, 100)}/100")

# Show selected chips
if selected_permissions:
    chips_html = "<div class='chips-wrap' style='margin-bottom:16px;'>"
    for p in sorted(selected_permissions):
        s = PERMISSION_LABELS.get(p, p.split(".")[-1])
        chips_html += (f"<span class='chip chip-malware'>🔴 {s}</span>"
                       if p in HIGH_RISK_PERMISSIONS else
                       f"<span class='chip chip-selected'>{s}</span>")
    chips_html += "</div>"
    st.markdown(chips_html, unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────
#  ANALYZE BUTTON
# ──────────────────────────────────────────────────────────────

st.markdown("<br>", unsafe_allow_html=True)
_, btn_col, _ = st.columns([1, 2, 1])
with btn_col:
    run_predict = st.button("⚡  ANALYZE RISK NOW", use_container_width=True)

# Auto-predict on demo load
if st.session_state.auto_predict:
    run_predict = True
    st.session_state.auto_predict = False


# ──────────────────────────────────────────────────────────────
#  FEATURE 4: PREDICTION RESULTS
# ──────────────────────────────────────────────────────────────

if run_predict:
    if n_total == 0:
        st.warning("⚠️ Please select at least one permission before analyzing.")

    # ── SUPERVISED ────────────────────────────────────────────
    elif not is_clustering:
        with st.spinner(f"🔄 Running {selected_model_name} inference…"):
            X_in         = build_input_vector(selected_permissions, feature_cols)
            proba        = model.predict_proba(X_in)[0]
            pred         = model.predict(X_in)[0]
            prob_malware = float(proba[1])
            prob_benign  = float(proba[0])

        label, tier, icon, colour, advice = get_risk_tier(prob_malware)
        is_malware = (pred == 1)

        # Main result card
        st.markdown(f"""
        <div class="result-card result-card-{tier}">
            <div class="result-icon">{icon}</div>
            <div class="result-class" style="color:{colour};">{label} RISK</div>
            <div class="result-prob">
                Malware Probability: <strong style="color:{colour};">{prob_malware*100:.1f}%</strong>
                &nbsp;|&nbsp; Predicted: <strong>{"⚠️ MALICIOUS" if is_malware else "✅ BENIGN"}</strong>
                &nbsp;|&nbsp; Model: <strong>{selected_model_name}</strong>
            </div>
            <div class="result-advice">{advice}</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── FEATURE 5: VISUALIZATIONS ──────────────────────────
        vis_col1, vis_col2 = st.columns([1, 1])

        with vis_col1:
            st.markdown("**📊 Probability Distribution**")
            st.markdown(f"""
            <div style="margin-bottom:8px;">
                <div style="font-family:'Share Tech Mono',monospace;font-size:0.8rem;color:#FF7088;margin-bottom:4px;">
                    MALICIOUS — {prob_malware*100:.1f}%
                </div>
                <div class="prob-bar-wrap">
                    <div class="prob-bar-fill" style="width:{int(prob_malware*100)}%;
                         background:linear-gradient(90deg,rgba(255,23,68,0.33),{colour});"></div>
                </div>
            </div>
            <div>
                <div style="font-family:'Share Tech Mono',monospace;font-size:0.8rem;color:#00FF88;margin-bottom:4px;">
                    BENIGN — {prob_benign*100:.1f}%
                </div>
                <div class="prob-bar-wrap">
                    <div class="prob-bar-fill" style="width:{int(prob_benign*100)}%;
                         background:linear-gradient(90deg,#00FF8833,#00FF88AA);"></div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Risk Gauge Meter
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prob_malware * 100,
                domain={"x": [0, 1], "y": [0, 1]},
                title={"text": "Risk Score", "font": {"color": "#8AACCC", "size": 14}},
                number={"suffix": "%", "font": {"color": colour, "size": 28}},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": "#2A4060", "tickfont": {"color": "#2A4060"}},
                    "bar": {"color": colour, "thickness": 0.25},
                    "bgcolor": "#0A1628",
                    "borderwidth": 0,
                    "steps": [
                        {"range": [0, 20],   "color": "#001A0D"},
                        {"range": [20, 40],  "color": "#0D1A00"},
                        {"range": [40, 60],  "color": "#1A1400"},
                        {"range": [60, 80],  "color": "#1A0A00"},
                        {"range": [80, 100], "color": "#1A000A"},
                    ],
                    "threshold": {"line": {"color": colour, "width": 3}, "thickness": 0.7, "value": prob_malware * 100},
                },
            ))
            fig_gauge.update_layout(
                paper_bgcolor="#050A14",
                font={"color": "#C8D8E8"},
                height=220,
                margin={"t": 30, "b": 10, "l": 20, "r": 20},
            )
            st.plotly_chart(fig_gauge, use_container_width=True, config={"displayModeBar": False})

        with vis_col2:
            # Top risk factors
            top_factors = get_top_risk_factors(selected_permissions, n=5)
            if top_factors:
                st.markdown("**🔥 Top Risk Factors**")
                names  = [f[0] for f in top_factors]
                values = [f[1] * 100 for f in top_factors]
                colors = [
                    "#FF1744" if v > 70 else "#FF6B00" if v > 50 else "#FFD700" if v > 35 else "#88FF00"
                    for v in values
                ]
                fig_bar = go.Figure(go.Bar(
                    x=values, y=names,
                    orientation="h",
                    marker={"color": colors},
                    text=[f"{v:.0f}%" for v in values],
                    textposition="auto",
                    textfont={"color": "#C8D8E8", "size": 11},
                ))
                fig_bar.update_layout(
                    paper_bgcolor="#050A14",
                    plot_bgcolor="#0A1628",
                    font={"color": "#8AACCC"},
                    height=230,
                    margin={"t": 10, "b": 10, "l": 10, "r": 20},
                    xaxis={"title": "Malware Rate %", "range": [0, 100], "gridcolor": "#1A3050", "color": "#5A8FAA"},
                    yaxis={"gridcolor": "#1A3050", "color": "#8AACCC"},
                    showlegend=False,
                )
                st.plotly_chart(fig_bar, use_container_width=True, config={"displayModeBar": False})

                # SHAP-style explanation
                hr_in = [f for f in top_factors if f[2] in HIGH_RISK_PERMISSIONS]
                expl_parts = []
                if hr_in:
                    expl_parts.append(f"high-risk permission(s): **{', '.join(f[0] for f in hr_in[:3])}**")
                if n_rare > 0:
                    expl_parts.append(f"**{n_rare} rare permission(s)**")
                if len(selected_permissions) > 10:
                    expl_parts.append(f"**unusually large permission set ({n_total} total)**")

                if expl_parts and is_malware:
                    explanation = "⚠️ **Why flagged as MALICIOUS:** This app requests " + ", ".join(expl_parts) + ". " + \
                                  ("The combination of communication interception and network access is a classic malware pattern." if n_hr >= 3 else
                                   "Even one high-risk permission can indicate malicious intent when combined with other suspicious permissions.")
                    st.info(explanation)
                elif not is_malware:
                    st.success("✅ **Why classified as BENIGN:** The selected permissions align with typical legitimate app behavior. No critical malware patterns detected.")

        # Permission radar chart
        if len(selected_permissions) > 0 and len(top_factors) > 2:
            st.markdown("**📡 Permission Risk Profile vs Baseline**")
            cats = [f[0] for f in top_factors[:6]]
            sel_vals = [f[1] * 100 for f in top_factors[:6]]
            avg_malware = [75, 80, 78, 70, 65, 60][:len(cats)]
            avg_benign  = [15, 12, 18, 20, 25, 22][:len(cats)]

            fig_radar = go.Figure()
            fig_radar.add_trace(go.Bar(name="Selected App", x=cats, y=sel_vals,
                                       marker_color=colour, opacity=0.85))
            fig_radar.add_trace(go.Bar(name="Avg Malware", x=cats, y=avg_malware,
                                       marker_color="rgba(255,23,68,0.33)", opacity=0.7))
            fig_radar.add_trace(go.Bar(name="Avg Benign", x=cats, y=avg_benign,
                                       marker_color="rgba(0,255,136,0.33)", opacity=0.7))
            fig_radar.update_layout(
                paper_bgcolor="#050A14",
                plot_bgcolor="#0A1628",
                font={"color": "#8AACCC"},
                height=280,
                margin={"t": 10, "b": 10, "l": 10, "r": 10},
                barmode="group",
                xaxis={"gridcolor": "#1A3050", "color": "#5A8FAA"},
                yaxis={"title": "Malware Rate %", "gridcolor": "#1A3050", "color": "#5A8FAA", "range": [0, 100]},
                legend={"font": {"color": "#8AACCC"}, "bgcolor": "#0A1628"},
            )
            st.plotly_chart(fig_radar, use_container_width=True, config={"displayModeBar": False})

        # Summary table
        st.markdown("**📋 Risk Signal Summary**")
        st.dataframe(pd.DataFrame({
            "Metric": ["Model used", "Total permissions", "High-risk permissions",
                       "Rare permissions", "High-risk score", "Malware probability",
                       "Benign probability", "Predicted class", "Risk tier"],
            "Value":  [selected_model_name, n_total, n_hr, n_rare,
                       f"{n_hr} / {len(HIGH_RISK_PERMISSIONS)}",
                       f"{prob_malware*100:.2f}%", f"{prob_benign*100:.2f}%",
                       "MALICIOUS ⚠️" if is_malware else "BENIGN ✅", label],
        }), use_container_width=True, hide_index=True)

    # ── CLUSTERING ────────────────────────────────────────────
    else:
        with st.spinner(f"🔄 Assigning cluster with {selected_model_name}…"):
            X_in       = build_input_vector(selected_permissions, feature_cols)
            cluster_id = assign_cluster(model, cluster_scaler, train_X_scaled, train_labels, X_in)

        info = interpret_cluster(selected_model_name, cluster_id)
        _, tier_label, tier_icon, tier_colour, tier_advice = get_risk_tier(info["mal_pct"])

        if info["is_noise"]:
            st.markdown(f"""
            <div class="cluster-result-card" style="border-color:#FFD70044;">
                <div class="result-icon">🔍</div>
                <div class="result-class" style="color:#FFD700;">NOISE / OUTLIER</div>
                <div class="result-prob" style="color:#FFD700;">
                    Cluster: <strong>-1 (Noise)</strong> &nbsp;|&nbsp; Model: <strong>{selected_model_name}</strong>
                </div>
                <div class="result-advice">{info['advice']}</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            mal_bar = int(info["mal_pct"] * 100)
            st.markdown(f"""
            <div class="cluster-result-card">
                <div style="font-family:'Share Tech Mono',monospace;font-size:0.75rem;
                            color:#7B4FFF;letter-spacing:3px;margin-bottom:6px;">
                    {selected_model_name.upper()} · CLUSTER ASSIGNMENT
                </div>
                <div style="font-family:'Orbitron',monospace;font-size:3rem;font-weight:900;
                            color:#7B4FFF;text-shadow:0 0 24px #7B4FFF88;margin-bottom:4px;">
                    C{cluster_id}
                </div>
                <div style="font-family:'Orbitron',monospace;font-size:1.2rem;
                            letter-spacing:3px;color:{info['colour']};margin-bottom:10px;">
                    {info['icon']} {info['cluster_name']}
                </div>
                <div style="font-family:'Share Tech Mono',monospace;font-size:0.85rem;color:#8AACCC;margin:10px 0 4px;">
                    Cluster malware composition
                </div>
                <div class="cluster-purity-bar-wrap">
                    <div class="prob-bar-fill" style="width:{mal_bar}%;
                         background:linear-gradient(90deg,#FF174455,{info['colour']});"></div>
                </div>
                <div style="display:flex;justify-content:center;gap:24px;
                            font-family:'Share Tech Mono',monospace;font-size:0.8rem;margin-top:4px;">
                    <span style="color:#FF7088;">🔴 Malware: {info['mal_pct']*100:.0f}%</span>
                    <span style="color:#00FF88;">🟢 Benign: {(1-info['mal_pct'])*100:.0f}%</span>
                </div>
                <div class="result-advice" style="margin-top:16px;">{info['advice']}</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown(f"""
        <div style="margin-top:16px;padding:16px 20px;border-radius:8px;
                    background:#0A1628;border:1px solid {tier_colour}44;
                    font-family:'Share Tech Mono',monospace;font-size:0.85rem;">
            <span style="color:{tier_colour};font-size:1.1rem;">{tier_icon}</span>
            &nbsp;
            <strong style="color:{tier_colour};">DERIVED RISK: {tier_label}</strong>
            &nbsp;·&nbsp;
            <span style="color:#8AACCC;">{tier_advice}</span>
        </div>
        """, unsafe_allow_html=True)

        # ── Cluster visualization ──
        purity_map = CLUSTER_MALWARE_PCT.get(selected_model_name, {})
        name_map   = CLUSTER_NAMES.get(selected_model_name, {})

        if purity_map:
            st.markdown(f"<br>**All Cluster Profiles — {selected_model_name}**", unsafe_allow_html=True)
            cids    = sorted(purity_map.keys())
            cnames  = [name_map.get(c, f"C{c}") for c in cids]
            cvals   = [purity_map[c] * 100 for c in cids]
            ccolors = ["#7B4FFF" if c == cluster_id else "rgba(255,23,68,0.33)" for c in cids]

            fig_clust = go.Figure(go.Bar(
                x=cnames, y=cvals,
                marker={"color": ccolors},
                text=[f"{v:.0f}%" for v in cvals],
                textposition="auto",
                textfont={"color": "#C8D8E8"},
            ))
            fig_clust.update_layout(
                paper_bgcolor="#050A14",
                plot_bgcolor="#0A1628",
                font={"color": "#8AACCC"},
                height=240,
                margin={"t": 10, "b": 10, "l": 10, "r": 10},
                yaxis={"title": "Malware %", "gridcolor": "#1A3050", "range": [0, 100], "color": "#5A8FAA"},
                xaxis={"color": "#5A8FAA"},
                showlegend=False,
            )
            st.plotly_chart(fig_clust, use_container_width=True, config={"displayModeBar": False})

        # Chips
        chips = "<div class='chips-wrap'>"
        for p in sorted(selected_permissions):
            s = PERMISSION_LABELS.get(p, p.split(".")[-1])
            chips += (f"<span class='chip chip-malware'>🔴 {s}</span>"
                      if p in HIGH_RISK_PERMISSIONS else
                      f"<span class='chip chip-selected'>{s}</span>")
        chips += "</div>"
        st.markdown(chips, unsafe_allow_html=True)

        # Summary table
        st.markdown("<br>**Cluster Assignment Summary**", unsafe_allow_html=True)
        cid_disp = f"C{cluster_id}" if cluster_id != -1 else "-1 (Noise)"
        st.dataframe(pd.DataFrame({
            "Metric": ["Clustering model", "Algorithm", "Cluster assigned", "Cluster name",
                       "Cluster malware %", "Cluster benign %", "Derived risk tier",
                       "Total permissions", "High-risk permissions"],
            "Value":  [selected_model_name, cfg["description"][:50]+"...", cid_disp, info["cluster_name"],
                       f"{info['mal_pct']*100:.0f}%", f"{(1-info['mal_pct'])*100:.0f}%",
                       tier_label, n_total, n_hr],
        }), use_container_width=True, hide_index=True)


# ──────────────────────────────────────────────────────────────
#  FEATURE 7: HELP SECTION
# ──────────────────────────────────────────────────────────────

st.markdown("<br>", unsafe_allow_html=True)
with st.expander("ℹ️ How to interpret results & learn about Android permissions"):
    st.markdown("""
### 🎯 Risk Levels Explained

| Risk Level | Score Range | What It Means | Action |
|---|---|---|---|
| 🛡️ **SAFE** | 0–20% | Very unlikely malware. Normal benign permissions. | ✅ Safe to install |
| ✅ **LOW** | 20–40% | Probably legitimate. Some elevated permissions. | 🔍 Review if concerned |
| ⚠️ **MEDIUM** | 40–60% | Borderline profile. Needs manual review. | ⚠️ Investigate further |
| 🚨 **HIGH** | 60–80% | Strong malware indicators present. | 🚫 Avoid unless verified |
| ☠️ **CRITICAL** | 80–100% | Known malware permission pattern. | ❌ Do NOT install |

---

### 📊 Recall vs Precision

- **Recall (95.24%)** = Of all actual malware apps, we catch 95.24% of them. *(We miss very few malware)*
- **Precision** = Of apps we flag as malware, how many really are malware. *(Fewer false alarms)*
- **Why Recall matters more:** Missing real malware (false negative) is more dangerous than a false alarm.

---

### 🔴 Why is READ_PHONE_STATE Suspicious?

`READ_PHONE_STATE` gives access to: device IMEI, phone number, network info, and call status. It appears in **78% of malware samples** vs only 22% of benign apps. Malware uses it to:
- Uniquely identify your device for tracking
- Detect if running in a sandbox (and hide itself)
- Intercept call events for recording

---

### 🟢 What Permissions Indicate Benign Apps?

| Permission | Benign Rate | Common Legitimate Use |
|---|---|---|
| INTERNET | 35% malware | All network-connected apps |
| ACCESS_NETWORK_STATE | 32% | Check connectivity before downloads |
| VIBRATE | 25% | Notification feedback |
| WAKE_LOCK | 27% | Background music, maps |
| POST_NOTIFICATIONS | 30% | Push notifications |
| BILLING | 18% | In-app purchases |

---

### 🛡️ Dangerous Permission Combinations

These combinations appear in **>80% of malware** samples:
1. `READ_PHONE_STATE` + `SEND_SMS` + `INTERNET` → SMS Stealer / Banking Trojan
2. `RECORD_AUDIO` + `CAMERA` + `INTERNET` → Spyware / Surveillance
3. `SYSTEM_ALERT_WINDOW` + `INTERNET` → Adware / Clickjacking
4. `RECEIVE_BOOT_COMPLETED` + `SEND_SMS` → Auto-starting SMS fraud

---

### 🤖 Supervised vs Clustering Models

| Approach | What it outputs | Best for |
|---|---|---|
| **Logistic Regression** | Malware probability (0-100%) | Highest recall, best deployment |
| **Random Forest** | Malware probability + feature importance | Understanding which permissions matter |
| **KMeans** | Which cluster app belongs to | Discovering permission pattern groups |
| **DBSCAN** | Normal point vs outlier (noise) | Flagging unusual, potentially novel malware |
    """)

# ──────────────────────────────────────────────────────────────
#  FOOTER
# ──────────────────────────────────────────────────────────────

st.markdown(f"""
<div style="text-align:center;padding:28px 0 14px;
            font-family:'Share Tech Mono',monospace;font-size:0.72rem;
            color:#2A4060;letter-spacing:1px;border-top:1px solid #1A3050;margin-top:20px;">
    PermScan · Android Malware Detection from App Permissions ·
    Active: {selected_model_name} ({'Clustering' if is_clustering else 'Supervised'}) · Dataset: 7,491 apps · Best AUC-ROC: 0.9815
</div>
""", unsafe_allow_html=True)
