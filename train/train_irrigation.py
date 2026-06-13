# train/train_irrigation.py
"""
Train Irrigation/Crop Recommendation Model
Run: python train/train_irrigation.py
Split: 70% train / 15% validation / 15% test
Target: 85 – 95% accuracy on test set
"""

import os, sys, pandas as pd
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.irrigation_model import IrrigationMLModel

def main():
    print("=" * 60)
    print("  Farmar Crop Care — Irrigation Model Training")
    print("  Split  : 70% train / 15% val / 15% test")
    print("  Target : 85 – 95% accuracy")
    print("=" * 60)

    path = None
    for p in ["data/Crop_recommendation.csv",
              "data/crop_recommendation.csv",
              "data/Crop_Recommendation.csv"]:
        if os.path.exists(p):
            path = p
            break

    if path is None:
        print("\nERROR: Crop recommendation dataset not found.")
        print("Download: kaggle datasets download "
              "-d atharvaingle/crop-recommendation-dataset -p data --unzip")
        sys.exit(1)

    print(f"\nLoading: {path}")
    df = pd.read_csv(path)
    print(f"Shape        : {df.shape}")
    print(f"Unique crops : {df['label'].nunique()}")

    model   = IrrigationMLModel()
    results = model.train(df)

    print(f"\n  Final Test Accuracy : {results['accuracy']:.4f}  "
          f"({results['accuracy']*100:.1f}%)")
    print(f"  Model → models/irrigation_model.pkl")

if __name__ == "__main__":
    main()
