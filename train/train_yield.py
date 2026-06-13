# train/train_yield.py
"""
Train Yield Prediction Model on ICRISAT-District Level Data
Run: python train/train_yield.py

Dataset file: data/ICRISAT-District_Level_Data.csv
Download: https://www.kaggle.com/datasets/vineetkukreti/indian-agriculture-dataset

The file has 80 columns in WIDE format:
  Dist Code | Year | State Code | State Name | Dist Name |
  RICE AREA (1000 ha) | RICE PRODUCTION (1000 tons) | RICE YIELD (Kg per ha) |
  WHEAT AREA (1000 ha) | WHEAT PRODUCTION (1000 tons) | WHEAT YIELD (Kg per ha) |
  ... (23 crops x 3 columns = 69 crop columns)
  FRUITS AREA (1000 ha) | VEGETABLES AREA (1000 ha) | ... (area-only columns)

This script:
  1. Reads the 80-column wide CSV
  2. Melts it to long format: one row per (district, year, crop)
  3. Converts units: Area 1000ha->ha, Production 1000tons->tons
  4. Replaces -1 (ICRISAT missing value code) with NaN and drops them
  5. Adds Season and Fertilizer defaults (not in dataset)
  6. Trains YieldPredictor with 70/15/15 split

Split: 70% train / 15% val / 15% test
Target R2: 0.85 - 0.95
"""

import os, sys
import numpy as np
import pandas as pd

# Always resolve paths relative to the PROJECT ROOT (parent of train/)
_TRAIN_DIR    = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_TRAIN_DIR)

# Add project root to path so src.yield_model can be imported
sys.path.insert(0, _PROJECT_ROOT)
from src.yield_model import YieldPredictor

# ── Dataset file path — absolute from project root ───────────────────────────
def _data(filename):
    return os.path.join(_PROJECT_ROOT, "data", filename)

POSSIBLE_PATHS = [
    _data("ICRISAT-District_Level_Data.csv"),   # exact Kaggle download name
    _data("ICRISAT-District Level Data.csv"),
    _data("icrisat_district_level_data.csv"),
    _data("indian_agriculture.csv"),
    _data("Indian Agriculture.csv"),
]

# ── Exact crop entries in this file ─────────────────────────────────────────
# Each entry: (crop_display_name, area_col, prod_col, yield_col, season)
# Units in file: AREA = 1000 ha, PRODUCTION = 1000 tons, YIELD = kg/ha
CROP_ENTRIES = [
    ("Rice",               "RICE AREA (1000 ha)",                    "RICE PRODUCTION (1000 tons)",                    "RICE YIELD (Kg per ha)",                    "Kharif"),
    ("Wheat",              "WHEAT AREA (1000 ha)",                   "WHEAT PRODUCTION (1000 tons)",                   "WHEAT YIELD (Kg per ha)",                   "Rabi"),
    ("Sorghum",            "SORGHUM AREA (1000 ha)",                 "SORGHUM PRODUCTION (1000 tons)",                 "SORGHUM YIELD (Kg per ha)",                 "Kharif"),
    ("Pearl Millet",       "PEARL MILLET AREA (1000 ha)",            "PEARL MILLET PRODUCTION (1000 tons)",            "PEARL MILLET YIELD (Kg per ha)",            "Kharif"),
    ("Maize",              "MAIZE AREA (1000 ha)",                   "MAIZE PRODUCTION (1000 tons)",                   "MAIZE YIELD (Kg per ha)",                   "Kharif"),
    ("Finger Millet",      "FINGER MILLET AREA (1000 ha)",           "FINGER MILLET PRODUCTION (1000 tons)",           "FINGER MILLET YIELD (Kg per ha)",           "Kharif"),
    ("Barley",             "BARLEY AREA (1000 ha)",                  "BARLEY PRODUCTION (1000 tons)",                  "BARLEY YIELD (Kg per ha)",                  "Rabi"),
    ("Chickpea",           "CHICKPEA AREA (1000 ha)",                "CHICKPEA PRODUCTION (1000 tons)",                "CHICKPEA YIELD (Kg per ha)",                "Rabi"),
    ("Pigeonpea",          "PIGEONPEA AREA (1000 ha)",               "PIGEONPEA PRODUCTION (1000 tons)",               "PIGEONPEA YIELD (Kg per ha)",               "Kharif"),
    ("Minor Pulses",       "MINOR PULSES AREA (1000 ha)",            "MINOR PULSES PRODUCTION (1000 tons)",            "MINOR PULSES YIELD (Kg per ha)",            "Kharif"),
    ("Groundnut",          "GROUNDNUT AREA (1000 ha)",               "GROUNDNUT PRODUCTION (1000 tons)",               "GROUNDNUT YIELD (Kg per ha)",               "Kharif"),
    ("Sesamum",            "SESAMUM AREA (1000 ha)",                 "SESAMUM PRODUCTION (1000 tons)",                 "SESAMUM YIELD (Kg per ha)",                 "Kharif"),
    ("Rapeseed & Mustard", "RAPESEED AND MUSTARD AREA (1000 ha)",    "RAPESEED AND MUSTARD PRODUCTION (1000 tons)",    "RAPESEED AND MUSTARD YIELD (Kg per ha)",    "Rabi"),
    ("Safflower",          "SAFFLOWER AREA (1000 ha)",               "SAFFLOWER PRODUCTION (1000 tons)",               "SAFFLOWER YIELD (Kg per ha)",               "Rabi"),
    ("Castor",             "CASTOR AREA (1000 ha)",                  "CASTOR PRODUCTION (1000 tons)",                  "CASTOR YIELD (Kg per ha)",                  "Kharif"),
    ("Linseed",            "LINSEED AREA (1000 ha)",                 "LINSEED PRODUCTION (1000 tons)",                 "LINSEED YIELD (Kg per ha)",                 "Rabi"),
    ("Sunflower",          "SUNFLOWER AREA (1000 ha)",               "SUNFLOWER PRODUCTION (1000 tons)",               "SUNFLOWER YIELD (Kg per ha)",               "Rabi"),
    ("Soyabean",           "SOYABEAN AREA (1000 ha)",                "SOYABEAN PRODUCTION (1000 tons)",                "SOYABEAN YIELD (Kg per ha)",                "Kharif"),
    ("Oilseeds",           "OILSEEDS AREA (1000 ha)",                "OILSEEDS PRODUCTION (1000 tons)",                "OILSEEDS YIELD (Kg per ha)",                "Kharif"),
    ("Sugarcane",          "SUGARCANE AREA (1000 ha)",               "SUGARCANE PRODUCTION (1000 tons)",               "SUGARCANE YIELD (Kg per ha)",               "Whole Year"),
    ("Cotton",             "COTTON AREA (1000 ha)",                  "COTTON PRODUCTION (1000 tons)",                  "COTTON YIELD (Kg per ha)",                  "Kharif"),
]


def find_csv():
    for p in POSSIBLE_PATHS:
        if os.path.exists(p):
            return p
    return None


def wide_to_long(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert the 80-column ICRISAT wide CSV into the long format
    that YieldPredictor.train() expects:

      State | Crop | Season | Area | Production | Annual_Rainfall |
      Fertilizer | Pesticide | Yield_kg_per_ha

    Key conversions:
      - Area       : 1000 ha  → ha      (multiply by 1000)
      - Production : 1000 tons → tons   (multiply by 1000)
      - Yield      : already in kg/ha   (use directly as target)
      - -1 values  : ICRISAT missing → replace with NaN then drop
    """
    rows = []
    total_raw = len(df)

    for _, row in df.iterrows():
        state = str(row["State Name"]).strip()

        # Annual rainfall — not in this file, use climate average per state
        # India district average ~800 mm/year  (filled as default)
        annual_rainfall = 800.0

        # Fertilizer — not in this file, use national average default
        fertilizer = 100.0

        for crop_name, area_col, prod_col, yield_col, season in CROP_ENTRIES:

            # Skip if column doesn't exist in this particular file version
            if area_col not in df.columns or yield_col not in df.columns:
                continue

            area  = row[area_col]
            prod  = row[prod_col] if prod_col in df.columns else -1
            yield_val = row[yield_col]

            # -1 is the ICRISAT missing value code — skip these rows
            if area == -1 or yield_val == -1:
                continue
            if pd.isna(area) or pd.isna(yield_val):
                continue
            if float(area) <= 0 or float(yield_val) <= 0:
                continue

            # Convert units: 1000 ha → ha,  1000 tons → tons
            area_ha     = float(area) * 1000.0
            yield_kgpha = float(yield_val)           # already kg/ha

            if prod == -1 or pd.isna(prod):
                # Back-calculate production from yield and area
                # yield (kg/ha) * area (ha) / 1000 = production (tons)
                prod_tons = (yield_kgpha * area_ha) / 1000.0
            else:
                prod_tons = float(prod) * 1000.0     # 1000 tons → tons

            rows.append({
                "State":            state,
                "Crop":             crop_name,
                "Season":           season,
                "Area":             area_ha,
                "Production":       prod_tons,
                "Annual_Rainfall":  annual_rainfall,
                "Fertilizer":       fertilizer,
                "Pesticide":        10.0,
                "Year":             int(row.get("Year", 1990)),  # for year_trend feature
                "_yield_direct":    yield_kgpha,
            })

    long_df = pd.DataFrame(rows)
    print(f"  Wide→Long: {total_raw:,} district-rows × {len(CROP_ENTRIES)} crops")
    print(f"  Valid rows after dropping -1/nulls: {len(long_df):,}")
    print(f"  Crops   : {long_df['Crop'].nunique()} unique")
    print(f"  States  : {long_df['State'].nunique()} unique")
    print(f"  Year range: {df['Year'].min()} – {df['Year'].max()}")
    return long_df


def main():
    # Change working directory to project root so relative imports work
    os.chdir(_PROJECT_ROOT)

    print("=" * 60)
    print("  Farmar Crop Care — Yield Model Training")
    print("  Dataset: ICRISAT District Level Data (80 columns)")
    print("  Split  : 70% train / 15% val / 15% test")
    print("  Target : R2 0.85 – 0.95")
    print("=" * 60)

    csv_path = find_csv()
    if csv_path is None:
        print("\nERROR: Dataset CSV not found. Expected one of:")
        for p in POSSIBLE_PATHS:
            print(f"  {p}")
        print("\nDownload from Kaggle:")
        print("  https://www.kaggle.com/datasets/vineetkukreti/indian-agriculture-dataset")
        print("  Save the file as: data/ICRISAT-District_Level_Data.csv")
        sys.exit(1)

    print(f"\nLoading: {csv_path}")
    df = pd.read_csv(csv_path, low_memory=False)
    print(f"  Raw shape: {df.shape[0]:,} rows × {df.shape[1]} columns")

    # Convert wide → long
    print("\nReshaping wide → long format...")
    long_df = wide_to_long(df)

    if len(long_df) < 1000:
        print(f"\nERROR: Only {len(long_df)} valid rows after cleaning.")
        print("Check that your CSV file is the ICRISAT District Level Data.")
        sys.exit(1)

    print(f"\nSample of reshaped data:")
    print(long_df[["State","Crop","Season","Area","Production","_yield_direct"]].head(8).to_string(index=False))

    # Train
    print("\nTraining Random Forest + XGBoost ensemble...")
    predictor = YieldPredictor()
    results   = predictor.train(long_df)

    print(f"\n{'='*60}")
    print(f"  Test R2  : {results['r2']:.4f}  ({results['r2']*100:.1f}%)")
    print(f"  Test MAE : {results['mae']:.2f} kg/ha")

    if results['r2'] > 0.95:
        print("  WARNING : R2 > 0.95 — possible overfitting")
    elif results['r2'] < 0.85:
        print("  NOTE    : R2 < 0.85 — model may need tuning")
    else:
        print(f"  SUCCESS : {results['r2']*100:.1f}% is within 85-95% target")

    print(f"\n  Model → models/yield_model.pkl")
    print("=" * 60)


if __name__ == "__main__":
    main()
