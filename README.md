# 🌾 Farmar Crop Care - AI-Powered Crop Health System

## Project Structure
```
farmar_crop_care/
│
├── README.md
├── requirements.txt
├── .env.example
│
├── models/                        # Trained ML models (saved here after training)
│   ├── cnn_disease_model.h5
│   ├── yield_model.pkl
│   └── irrigation_model.pkl
│
├── data/                          # Dataset folder (download from Kaggle)
│   ├── PlantVillage/              # Plant disease images
│   ├── indian_agriculture.csv     # Yield dataset
│   └── crop_recommendation.csv   # Irrigation dataset
│
├── src/
│   ├── __init__.py
│   ├── preprocess.py             # Image preprocessing pipeline
│   ├── disease_model.py          # CNN model training & prediction
│   ├── yield_model.py            # Yield prediction (Random Forest/XGBoost)
│   ├── irrigation_model.py       # Smart irrigation recommendation
│   ├── health_score.py           # Health score calculator
│   └── weather_api.py            # Weather data fetcher
│
├── train/
│   ├── train_disease.py          # Script to train CNN
│   ├── train_yield.py            # Script to train yield model
│   └── train_irrigation.py       # Script to train irrigation model
│
├── app/
│   ├── __init__.py
│   ├── routes.py                 # Flask routes
│   └── templates/
│       ├── landing.html          # Landing page
│       ├── input.html            # Input form page
│       └── dashboard.html        # Results dashboard
│
├── static/
│   ├── css/
│   │   └── style.css
│   ├── js/
│   │   └── main.js
│   └── uploads/                  # Temp uploaded images
│
└── run.py                        # Main Flask app entry point
```

## Setup & Run Instructions

### Step 1: Clone / Create Project Folder
```bash
mkdir farmar_crop_care
cd farmar_crop_care
```

### Step 2: Create Virtual Environment
```bash
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (Mac/Linux)
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Download Datasets from Kaggle
1. Install Kaggle CLI: `pip install kaggle`
2. Add your kaggle.json API key to `~/.kaggle/`
3. Run:
```bash
# PlantVillage (disease detection)
kaggle datasets download -d emmarex/plantdisease -p data/PlantVillage --unzip

# Indian Agriculture (yield prediction)
kaggle datasets download -d vineetkukreti/indian-agriculture-dataset -p data --unzip

# Crop Recommendation (irrigation)
kaggle datasets download -d atharvaingle/crop-recommendation-dataset -p data --unzip
```

### Step 5: Train Models (One-time)
```bash
python train/train_disease.py
python train/train_yield.py
python train/train_irrigation.py
```
> Models will be saved in `models/` folder

### Step 6: Set Up Environment Variables
```bash
cp .env.example .env
# Edit .env and add your OpenWeatherMap API key
```

### Step 7: Run the App
```bash
python run.py
```
Open browser: `http://127.0.0.1:5000`

---

## API Keys Required
- **OpenWeatherMap**: Free at https://openweathermap.org/api
- (Optional) **Gemini/OpenAI** for fallback AI disease diagnosis
