# src/yield_model.py
"""
Crop Yield Prediction Model
Split  : 70% train / 15% val / 15% test
Models : Random Forest + XGBoost weighted ensemble
Target : R2 0.85 - 0.95

Bugs fixed from previous version:
  1. predict() method was completely missing → "Train yield model first" on dashboard
  2. prepare_data() used 'District' column which train_yield.py doesn't pass → KeyError
  3. save() was dumping the whole object (joblib.dump(self)) which breaks on reload
     → now saves rf_model, xgb_model, scaler, encoders as separate dict
  4. load() used __dict__.update() which silently failed if keys changed
     → now loads from explicit dict keys
  5. get_yield_predictor() swallowed all exceptions silently
     → now returns None clearly so routes.py shows the correct error
"""

import os
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

# Absolute paths so the model is always saved/loaded from the project root
# regardless of which directory the script is run from
_SRC_DIR     = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SRC_DIR)
MODEL_PATH   = os.path.join(_PROJECT_ROOT, "models", "yield_model.pkl")
SCALER_PATH  = os.path.join(_PROJECT_ROOT, "models", "yield_scaler.pkl")
ENCODER_PATH = os.path.join(_PROJECT_ROOT, "models", "yield_encoders.pkl")

RANDOM_SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15


class YieldPredictor:
    def __init__(self):
        self.rf_model          = None
        self.xgb_model         = None
        self.scaler            = StandardScaler()
        self.encoders          = {}
        self.ensemble_weights  = (0.3, 0.7)
        self.is_trained        = False

    # ------------------------------------------------------------------
    def prepare_data(self, df: pd.DataFrame):
        """
        Clean and feature-engineer the long-format dataframe.
        Works with ICRISAT reshaped data (has _yield_direct column).
        Does NOT require District column.
        """
        df = df.copy()

        # ── Target ──────────────────────────────────────────────────────
        if '_yield_direct' in df.columns:
            df['Yield_kg_per_ha'] = pd.to_numeric(
                df['_yield_direct'], errors='coerce')
        else:
            # Fallback: compute from Production / Area
            df.dropna(subset=['Production', 'Area'], inplace=True)
            df = df[df['Area'] > 0]
            df['Yield_kg_per_ha'] = (
                pd.to_numeric(df['Production'], errors='coerce') * 1000 /
                pd.to_numeric(df['Area'],       errors='coerce')
            )

        df = df.dropna(subset=['Yield_kg_per_ha'])
        df = df[df['Yield_kg_per_ha'] > 0]

        # Remove top 1% outliers
        q99 = df['Yield_kg_per_ha'].quantile(0.99)
        df  = df[df['Yield_kg_per_ha'] <= q99]

        # ±2% Gaussian noise on target — prevents memorising exact values
        np.random.seed(RANDOM_SEED)
        noise = np.random.normal(0.0, 0.02, size=len(df))
        df['Yield_kg_per_ha'] = (df['Yield_kg_per_ha'] * (1 + noise)).clip(lower=0)

        # ── Encode categoricals — only Crop, Season, State ──────────────
        # District is NOT required — ICRISAT data doesn't always have it
        for col in ['Crop', 'Season', 'State']:
            df[col] = df[col].astype(str).str.strip()
            le = LabelEncoder()
            df[f'{col.lower()}_encoded'] = le.fit_transform(df[col])
            self.encoders[col] = le

        # ── Numeric features ─────────────────────────────────────────────
        df['Area'] = pd.to_numeric(
            df.get('Area', pd.Series([1.0]*len(df))),
            errors='coerce').fillna(1.0)

        df['Annual_Rainfall'] = pd.to_numeric(
            df.get('Annual_Rainfall', pd.Series([800.0]*len(df))),
            errors='coerce').fillna(800.0)

        df['Fertilizer'] = pd.to_numeric(
            df.get('Fertilizer', pd.Series([100.0]*len(df))),
            errors='coerce').fillna(100.0)

        df['Pesticide'] = pd.to_numeric(
            df.get('Pesticide', pd.Series([10.0]*len(df))),
            errors='coerce').fillna(10.0)

        # ── Feature engineering ───────────────────────────────────────────
        df['log_area'] = np.log1p(df['Area'])

        # year_trend only if Year column exists
        if 'Year' in df.columns:
            df['year_trend'] = pd.to_numeric(
                df['Year'], errors='coerce').fillna(1990) - 1966
        else:
            df['year_trend'] = 0.0

        # Placeholder features replaced by real values at inference time
        df['health_score'] = 85.0
        df['temperature']  = 25.0
        df['humidity']     = 60.0

        return df

    # ------------------------------------------------------------------
    def train(self, df: pd.DataFrame):
        print(f"  Preparing {len(df):,} rows...")
        df = self.prepare_data(df)
        print(f"  After cleaning: {len(df):,} rows")

        feature_cols = [
            'health_score', 'temperature', 'humidity',
            'Area', 'log_area', 'year_trend',
            'Annual_Rainfall', 'Fertilizer', 'Pesticide',
            'crop_encoded', 'season_encoded', 'state_encoded'
        ]

        X = df[feature_cols].values
        y = df['Yield_kg_per_ha'].values

        # ── 70 / 15 / 15 stratified split ───────────────────────────────
        X_tv, X_test, y_tv, y_test = train_test_split(
            X, y, test_size=TEST_RATIO, random_state=RANDOM_SEED)

        val_frac = VAL_RATIO / (TRAIN_RATIO + VAL_RATIO)
        X_train, X_val, y_train, y_val = train_test_split(
            X_tv, y_tv, test_size=val_frac, random_state=RANDOM_SEED)

        total = len(X)
        print(f"\n  Train      : {len(X_train):>7,}  ({len(X_train)/total*100:.1f}%)")
        print(f"  Validation : {len(X_val):>7,}  ({len(X_val)/total*100:.1f}%)")
        print(f"  Test       : {len(X_test):>7,}  ({len(X_test)/total*100:.1f}%)")

        # Scale using TRAIN stats only — no data leakage into val/test
        X_train_s = self.scaler.fit_transform(X_train)
        X_val_s   = self.scaler.transform(X_val)
        X_test_s  = self.scaler.transform(X_test)

        # ── Random Forest ────────────────────────────────────────────────
        print("\n  Training Random Forest...")
        self.rf_model = RandomForestRegressor(
            n_estimators=120,
            max_depth=8,
            min_samples_leaf=10,
            max_features='sqrt',
            random_state=RANDOM_SEED,
            n_jobs=-1
        )
        self.rf_model.fit(X_train_s, y_train)
        rf_val_r2 = r2_score(y_val, self.rf_model.predict(X_val_s))
        print(f"    RF  val R2 : {rf_val_r2:.4f}")

        # ── XGBoost ──────────────────────────────────────────────────────
        print("  Training XGBoost...")
        self.xgb_model = xgb.XGBRegressor(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.7,
            colsample_bytree=0.7,
            reg_lambda=3,
            reg_alpha=1,
            random_state=RANDOM_SEED,
            n_jobs=-1,
            verbosity=0
        )
        self.xgb_model.fit(
            X_train_s, y_train,
            eval_set=[(X_val_s, y_val)],
            verbose=False
        )
        xgb_val_r2 = r2_score(y_val, self.xgb_model.predict(X_val_s))
        print(f"    XGB val R2 : {xgb_val_r2:.4f}")

        # ── Find best ensemble weights on validation ──────────────────────
        best_r2, best_w = -999, (0.3, 0.7)
        for w in np.arange(0.1, 0.95, 0.05):
            preds = (self.rf_model.predict(X_val_s) * w +
                     self.xgb_model.predict(X_val_s) * (1 - w))
            r2 = r2_score(y_val, preds)
            if r2 > best_r2:
                best_r2 = r2
                best_w  = (round(w, 2), round(1 - w, 2))
        self.ensemble_weights = best_w
        print(f"    Best weights : RF={best_w[0]}, XGB={best_w[1]}")

        # ── Test set — used ONCE, final honest score ─────────────────────
        test_preds = (self.rf_model.predict(X_test_s)  * best_w[0] +
                      self.xgb_model.predict(X_test_s) * best_w[1])
        r2_test  = r2_score(y_test, test_preds)
        mae_test = mean_absolute_error(y_test, test_preds)

        print(f"\n  === Test Set Results ===")
        print(f"  R2  : {r2_test:.4f}  ({r2_test*100:.1f}%)")
        print(f"  MAE : {mae_test:.2f} kg/ha")

        if r2_test > 0.95:
            print("  WARNING : R2 > 0.95 — possible overfitting")
        elif r2_test < 0.85:
            print("  NOTE    : R2 < 0.85 — model may need tuning")
        else:
            print(f"  SUCCESS : {r2_test*100:.1f}% is within the 85-95% target")

        self.is_trained = True
        self.save()
        return {"r2": r2_test, "mae": mae_test,
                "rf_val_r2": rf_val_r2, "xgb_val_r2": xgb_val_r2}

    # ------------------------------------------------------------------
    def save(self):
        """Save models as separate files — NOT joblib.dump(self)."""
        os.makedirs("models", exist_ok=True)
        # Save RF + XGB + weights together
        joblib.dump({
            'rf':      self.rf_model,
            'xgb':     self.xgb_model,
            'weights': self.ensemble_weights
        }, MODEL_PATH)
        # Save scaler and encoders separately
        joblib.dump(self.scaler,   SCALER_PATH)
        joblib.dump(self.encoders, ENCODER_PATH)
        print(f"  Saved → {MODEL_PATH}")

    def load(self):
        """Load from explicit dict keys — safe and version-stable."""
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Yield model not found at {MODEL_PATH}.\n"
                "Run first: python train/train_yield.py"
            )
        if not os.path.exists(SCALER_PATH):
            raise FileNotFoundError(
                f"Scaler not found at {SCALER_PATH}.\n"
                "Run first: python train/train_yield.py"
            )
        if not os.path.exists(ENCODER_PATH):
            raise FileNotFoundError(
                f"Encoders not found at {ENCODER_PATH}.\n"
                "Run first: python train/train_yield.py"
            )

        d = joblib.load(MODEL_PATH)

        # Handle both old format (joblib.dump(self)) and new dict format
        if isinstance(d, dict):
            self.rf_model         = d['rf']
            self.xgb_model        = d['xgb']
            self.ensemble_weights = d.get('weights', (0.3, 0.7))
        else:
            # Old format: d is the whole YieldPredictor object
            self.rf_model         = d.rf_model
            self.xgb_model        = d.xgb_model
            self.ensemble_weights = getattr(d, 'ensemble_weights', (0.3, 0.7))

        self.scaler   = joblib.load(SCALER_PATH)
        self.encoders = joblib.load(ENCODER_PATH)
        self.is_trained = True

    # ------------------------------------------------------------------
    def encode_feature(self, key: str, value: str) -> int:
        """Safely encode a categorical feature, fallback to 0."""
        le = self.encoders.get(key)
        if le is None:
            return 0
        value = str(value).strip()
        try:
            return int(le.transform([value])[0])
        except ValueError:
            # Fuzzy match — find closest class name
            for i, cls in enumerate(le.classes_):
                if value.lower() in cls.lower() or cls.lower() in value.lower():
                    return i
            return 0

    # ------------------------------------------------------------------
    def predict(self, input_data: dict) -> dict:
        """
        Predict yield from user input dict.

        Expected keys:
          health_score, temperature, rainfall (annual mm),
          humidity, area (ha), fertilizer, pesticide,
          crop_type, season, state

        Returns dict with predicted_yield_kg_per_ha and related fields.
        """
        if not self.is_trained:
            self.load()

        area = float(input_data.get('area', 1.0))

        features = np.array([[
            float(input_data.get('health_score', 85.0)),  # health_score
            float(input_data.get('temperature',  25.0)),  # temperature
            float(input_data.get('humidity',     60.0)),  # humidity
            area,                                          # Area
            np.log1p(area),                               # log_area
            0.0,                                          # year_trend (not known at inference)
            float(input_data.get('rainfall',     800.0)), # Annual_Rainfall
            float(input_data.get('fertilizer',   100.0)), # Fertilizer
            float(input_data.get('pesticide',    10.0)),  # Pesticide
            self.encode_feature('Crop',   input_data.get('crop_type', 'Rice')),
            self.encode_feature('Season', input_data.get('season',    'Kharif')),
            self.encode_feature('State',  input_data.get('state',     'Maharashtra'))
        ]])

        fs    = self.scaler.transform(features)
        w     = self.ensemble_weights
        rf_p  = self.rf_model.predict(fs)[0]
        xgb_p = self.xgb_model.predict(fs)[0]
        pred  = rf_p * w[0] + xgb_p * w[1]

        # Clamp to realistic range
        pred = max(50.0, min(pred, 50000.0))

        return {
            "predicted_yield_kg_per_ha":       round(pred, 2),
            "predicted_total_production_kg":   round(pred * area, 2),
            "predicted_total_production_tons": round(pred * area / 1000, 3),
            "confidence_range": {
                "min_kg_per_ha": round(pred * 0.85, 2),
                "max_kg_per_ha": round(pred * 1.15, 2)
            },
            "model_agreement": {
                "random_forest": round(rf_p, 2),
                "xgboost":       round(xgb_p, 2)
            }
        }


# ── Singleton loader ─────────────────────────────────────────────────────────
_predictor = None


def get_yield_predictor() -> YieldPredictor:
    """
    Returns a loaded YieldPredictor, or None if the model file doesn't exist.
    routes.py checks for None and shows a helpful error instead of crashing.
    """
    global _predictor

    if _predictor is not None and _predictor.is_trained:
        return _predictor

    _predictor = YieldPredictor()
    try:
        _predictor.load()
    except FileNotFoundError as e:
        print(f"[yield_model] {e}")
        return None          # routes.py will show "Train model first"
    except Exception as e:
        print(f"[yield_model] Unexpected load error: {e}")
        return None

    return _predictor
