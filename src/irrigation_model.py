# src/irrigation_model.py
"""
Smart Irrigation Recommendation System
Split  : 70% train / 15% validation / 15% test
Model  : Random Forest Classifier (regularised)
Target : 85 – 95% accuracy on test set
"""

import os
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import warnings
warnings.filterwarnings('ignore')

MODEL_PATH  = "models/irrigation_model.pkl"
SCALER_PATH = "models/irrigation_scaler.pkl"

RANDOM_SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15

# Water requirement per crop per day (litres/hectare)
CROP_WATER_REQUIREMENTS = {
    'rice': 1200, 'wheat': 450, 'maize': 500, 'cotton': 700,
    'sugarcane': 1500, 'jute': 600, 'coffee': 800, 'tea': 900,
    'rubber': 700, 'coconut': 500, 'papaya': 600, 'orange': 450,
    'apple': 400, 'muskmelon': 350, 'watermelon': 400, 'grapes': 450,
    'mango': 500, 'banana': 900, 'pomegranate': 350, 'lentil': 300,
    'blackgram': 280, 'mungbean': 300, 'mothbeans': 250,
    'pigeonpeas': 300, 'kidneybeans': 350, 'chickpea': 280, 'default': 500
}

SOIL_RETENTION = {
    'sandy': 0.6, 'loamy': 1.0, 'clay': 1.3, 'black': 1.2,
    'red': 0.8, 'alluvial': 1.1, 'default': 1.0
}


def calculate_water_requirement(crop_type, health_score, temperature,
                                  humidity, rainfall, soil_type='loamy',
                                  area_hectares=1.0):
    base = CROP_WATER_REQUIREMENTS.get(crop_type.lower(),
                                       CROP_WATER_REQUIREMENTS['default'])
    temp_f    = max(0.7, min(1 + (temperature - 25) * 0.02, 1.5))
    hum_f     = max(0.6, min(1 - (humidity - 50) * 0.005, 1.2))
    disease_f = 1 + (1 - health_score / 100) * 0.3
    soil_f    = 1.0 / SOIL_RETENTION.get(soil_type.lower(),
                                          SOIL_RETENTION['default'])
    eff_rain  = rainfall * area_hectares * 1000 * 0.1 * 0.75
    gross     = base * area_hectares * temp_f * hum_f * disease_f * soil_f
    net       = max(0, gross - eff_rain)
    weekly    = net * 7

    if net == 0:
        freq, irrigate = "No irrigation needed — sufficient rainfall", False
    elif net < 200:
        freq, irrigate = "Irrigate every 5-7 days", False
    elif net < 500:
        freq, irrigate = "Irrigate every 3-4 days", True
    elif net < 1000:
        freq, irrigate = "Irrigate every 2 days", True
    else:
        freq, irrigate = "Daily irrigation required", True

    tips = []
    if humidity > 75:  tips.append("High humidity — reduce irrigation frequency")
    if temperature > 35: tips.append("High temperature — mulch soil to retain moisture")
    if soil_type.lower() == 'sandy': tips.append("Sandy soil — use drip irrigation for efficiency")
    if soil_type.lower() == 'clay':  tips.append("Clay soil — avoid overwatering to prevent root rot")
    if health_score < 60: tips.append("Diseased crop — consider adding fungicide to irrigation water")
    tips.append("Water early morning (5–7 AM) to reduce evaporation by 30%")

    from datetime import datetime, timedelta
    days_map = {0: 7, 200: 5, 500: 3, 1000: 2}
    days = 1
    for threshold, d in sorted(days_map.items(), reverse=True):
        if net >= threshold:
            days = d
            break
    next_date = (datetime.now() + timedelta(days=days)).strftime("%A, %d %B %Y")

    method = ("Flood/Furrow Irrigation"
              if crop_type.lower() in ['rice', 'sugarcane', 'banana', 'tea']
              else "Sprinkler Irrigation" if net > 800
              else "Drip Irrigation (most efficient)")

    return {
        "water_needed_liters_per_day":   round(net, 1),
        "water_needed_liters_per_week":  round(weekly, 1),
        "water_per_hectare_liters":      round(net / max(area_hectares, 0.01), 1),
        "gross_requirement_liters":      round(gross, 1),
        "effective_rainfall_liters":     round(eff_rain, 1),
        "irrigation_frequency":          freq,
        "irrigate_today":                irrigate,
        "factors": {
            "temperature_adjustment": round(temp_f, 3),
            "humidity_adjustment":    round(hum_f, 3),
            "disease_adjustment":     round(disease_f, 3),
            "soil_adjustment":        round(soil_f, 3)
        },
        "best_time_to_irrigate":   "Early morning (5:00–7:00 AM) or evening (6:00–8:00 PM)",
        "irrigation_method":       method,
        "water_saving_tips":       tips,
        "next_irrigation":         next_date
    }


class IrrigationMLModel:
    def __init__(self):
        self.model      = None
        self.scaler     = StandardScaler()
        self.is_trained = False

    def train(self, df: pd.DataFrame):
        df = df.copy().dropna()
        feature_cols = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
        X = df[feature_cols].values
        y = df['label'].values

        # ── 70 / 15 / 15 split ──────────────────────────────────────────
        X_tv, X_test, y_tv, y_test = train_test_split(
            X, y, test_size=TEST_RATIO, random_state=RANDOM_SEED, stratify=y)
        val_frac = VAL_RATIO / (TRAIN_RATIO + VAL_RATIO)
        X_train, X_val, y_train, y_val = train_test_split(
            X_tv, y_tv, test_size=val_frac, random_state=RANDOM_SEED, stratify=y_tv)

        total = len(X)
        print(f"  Train      : {len(X_train):>5,}  ({len(X_train)/total*100:.1f}%)")
        print(f"  Validation : {len(X_val):>5,}  ({len(X_val)/total*100:.1f}%)")
        print(f"  Test       : {len(X_test):>5,}  ({len(X_test)/total*100:.1f}%)")

        # Scale with train stats only
        X_train_s = self.scaler.fit_transform(X_train)
        X_val_s   = self.scaler.transform(X_val)
        X_test_s  = self.scaler.transform(X_test)

        # Regularised Random Forest
        self.model = RandomForestClassifier(
            n_estimators=150,
            max_depth=12,
            min_samples_split=6,
            min_samples_leaf=3,
            max_features='sqrt',
            max_samples=0.8,        # each tree sees 80% of training rows
            random_state=RANDOM_SEED,
            n_jobs=-1
        )
        self.model.fit(X_train_s, y_train)

        val_acc  = accuracy_score(y_val,  self.model.predict(X_val_s))
        test_acc = accuracy_score(y_test, self.model.predict(X_test_s))

        print(f"\n  Val  accuracy : {val_acc:.4f}  ({val_acc*100:.1f}%)")
        print(f"  Test accuracy : {test_acc:.4f}  ({test_acc*100:.1f}%)")
        print("\n  Per-class report (test set):")
        print(classification_report(y_test, self.model.predict(X_test_s), zero_division=0))

        if test_acc > 0.95:
            print("  WARNING: accuracy > 95%.")
        elif test_acc < 0.85:
            print("  NOTE: accuracy < 85% — check dataset or tune hyperparameters.")
        else:
            print(f"  SUCCESS: {test_acc*100:.1f}% is within the 85-95% target.")

        self.is_trained = True
        self.save()
        return {"accuracy": test_acc, "val_accuracy": val_acc}

    def save(self):
        os.makedirs("models", exist_ok=True)
        joblib.dump(self.model,  MODEL_PATH)
        joblib.dump(self.scaler, SCALER_PATH)

    def load(self):
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError("Irrigation model not found. Run: python train/train_irrigation.py")
        self.model  = joblib.load(MODEL_PATH)
        self.scaler = joblib.load(SCALER_PATH)
        self.is_trained = True

    def predict_suitable_crop(self, N, P, K, temperature, humidity, ph, rainfall):
        if not self.is_trained:
            self.load()
        features = self.scaler.transform([[N, P, K, temperature, humidity, ph, rainfall]])
        proba    = self.model.predict_proba(features)[0]
        top3     = sorted(zip(self.model.classes_, proba),
                          key=lambda x: x[1], reverse=True)[:3]
        return [{"crop": c, "probability": round(p * 100, 2)} for c, p in top3]
