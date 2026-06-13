# app/routes.py
"""
Flask Routes for Farmar Crop Care
Pages: / (landing) → /input → /analyze (POST) → /dashboard
"""

import os
import io
import json
import base64
import numpy as np
from flask import Blueprint, render_template, request, jsonify, redirect, url_for, session
from werkzeug.utils import secure_filename
from PIL import Image

from src.preprocess import preprocess_for_prediction
from src.disease_model import full_disease_pipeline, load_disease_model, load_class_labels
from src.health_score import calculate_health_score, decision_gate
from src.yield_model import get_yield_predictor
from src.irrigation_model import calculate_water_requirement
from src.weather_api import get_weather_by_city

bp = Blueprint('main', __name__)


def sanitize(obj):
    """
    Recursively convert all NumPy / non-JSON-serializable types to plain
    Python types so Flask can store the result dict in its session (JSON).

    Handles:
      numpy.float32 / float64  → float
      numpy.int32  / int64     → int
      numpy.bool_              → bool
      numpy.ndarray            → list
      dict / list              → recurse
      everything else          → unchanged
    """
    import numpy as np
    if isinstance(obj, dict):
        return {k: sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v) for v in obj]
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj

UPLOAD_FOLDER = "static/uploads"
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp'}

# Cache loaded models (loaded once, reused)
_disease_model = None
_class_labels = None


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def get_models():
    global _disease_model, _class_labels

    try:
        if _disease_model is None:
            _disease_model = load_disease_model()
            _class_labels = load_class_labels()
    except Exception as e:
        print(f"Model loading failed: {e}")
        _disease_model = None
        _class_labels = None

    return _disease_model, _class_labels


@bp.route('/')
def landing():
    """Landing page."""
    return render_template('landing.html')


@bp.route('/input')
def input_page():
    """Input form page."""
    return render_template('input.html')


@bp.route('/analyze', methods=['POST'])
def analyze():
    """
    Main analysis endpoint.
    Accepts: leaf image + environment data
    Returns: disease detection + health score + yield prediction + irrigation recommendation
    """
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)

    # ---- Get uploaded image ----
    if 'leaf_image' not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files['leaf_image']
    if file.filename == '' or not allowed_file(file.filename):
        return jsonify({"error": "Invalid file. Please upload JPG/PNG."}), 400

    # Read image bytes
    image_bytes = file.read()

    # ---- Get form data ----
    crop_type = request.form.get('crop_type', 'rice')
    state = request.form.get('state', 'Maharashtra')
    season = request.form.get('season', 'Kharif')
    area = float(request.form.get('area', 1.0))
    soil_type = request.form.get('soil_type', 'loamy')
    city = request.form.get('city', '')

    # Manual environment inputs (or from weather API)
    temperature = float(request.form.get('temperature', 28.0))
    humidity = float(request.form.get('humidity', 65.0))
    rainfall = float(request.form.get('rainfall', 5.0))
    nitrogen = float(request.form.get('nitrogen', 80.0))
    phosphorus = float(request.form.get('phosphorus', 40.0))
    potassium = float(request.form.get('potassium', 40.0))
    ph = float(request.form.get('ph', 6.5))

    # ---- Fetch weather data (if city provided) ----
    weather_data = {}
    if city.strip():
        weather_data = get_weather_by_city(city.strip())
        if weather_data.get('success'):
            temperature = weather_data.get('temperature', temperature)
            humidity = weather_data.get('humidity', humidity)
            rainfall = weather_data.get('rainfall_mm', rainfall)

    # ---- Step 1: Preprocess image ----
    preprocessed = preprocess_for_prediction(image_bytes, remove_bg=False)

    # Convert to base64 for potential fallback AI
    image_b64 = base64.b64encode(image_bytes).decode('utf-8')

    # ---- Step 2: CNN Disease Detection ----
    model, class_labels = get_models()

    if model is None:
        # Use mock data if model not trained yet
        disease_result = _mock_disease_result()
    else:
        disease_result = full_disease_pipeline(preprocessed, image_b64, model, class_labels)

    # ---- Step 3: Health Score Calculation ----
    health_info = calculate_health_score(disease_result['predictions'])
    health_score = health_info['health_score']

    # ---- Step 4: Yield Prediction ----
    annual_rainfall = rainfall * 365
    yield_result = {}
    predictor = get_yield_predictor()
    if predictor is None:
        yield_result = {
            "error": "Model not trained yet",
            "note":  "Run: python train/train_yield.py then restart the app",
            "predicted_yield_kg_per_ha": None,
            "predicted_total_production_tons": None
        }
    else:
        try:
            yield_result = predictor.predict({
                'health_score': health_score,
                'temperature':  temperature,
                'rainfall':     annual_rainfall,
                'humidity':     humidity,
                'area':         area,
                'fertilizer':   100.0,
                'pesticide':    10.0,
                'crop_type':    crop_type,
                'season':       season,
                'state':        state
            })
        except Exception as e:
            yield_result = {
                "error": str(e),
                "note":  "Prediction failed — check model files",
                "predicted_yield_kg_per_ha": None,
                "predicted_total_production_tons": None
            }

    # ---- Step 5: Smart Irrigation ----
    irrigation_result = calculate_water_requirement(
        crop_type=crop_type,
        health_score=health_score,
        temperature=temperature,
        humidity=humidity,
        rainfall=rainfall,
        soil_type=soil_type,
        area_hectares=area
    )

    # ---- Compile dashboard data ----
    dashboard_data = {
        "crop_type": crop_type,
        "state": state,
        "season": season,
        "area": area,
        "soil_type": soil_type,
        "weather": weather_data,
        "environment": {
            "temperature": temperature,
            "humidity": humidity,
            "rainfall": rainfall,
            "nitrogen": nitrogen,
            "phosphorus": phosphorus,
            "potassium": potassium,
            "ph": ph,
            "city": city
        },
        "disease": disease_result,
        "health": health_info,
        "yield": yield_result,
        "irrigation": irrigation_result
    }

    # Sanitize all NumPy types → plain Python before JSON-serialising into session
    session['results'] = sanitize(dashboard_data)
    return redirect(url_for('main.dashboard'))


@bp.route('/dashboard')
def dashboard():
    """Results dashboard page."""
    results = session.get('results', None)
    if not results:
        return redirect(url_for('main.input_page'))
    return render_template('dashboard.html', data=results)


@bp.route('/api/weather', methods=['GET'])
def api_weather():
    """
    Weather API endpoint called by the Fetch Live Weather button.
    GET /api/weather?city=Nagpur
    Returns JSON with temperature, humidity, rainfall_mm etc.
    """
    city = request.args.get('city', '').strip()
    if not city:
        return jsonify({"error": "City name is required", "success": False}), 400

    weather = get_weather_by_city(city)
    return jsonify(weather)


@bp.route('/api/analyze', methods=['POST'])
def api_analyze():
    """JSON API endpoint (same as /analyze but returns JSON)."""
    return jsonify({"message": "Use /analyze for form submission"})


def _mock_disease_result():
    """Mock disease result when model isn't trained yet (for demo/testing)."""
    return {
        "predictions": {
            "Tomato___Late_blight": 0.72,
            "Tomato___Early_blight": 0.15,
            "healthy": 0.08,
            "Tomato___Bacterial_spot": 0.05
        },
        "dominant_disease": "Tomato___Late_blight",
        "dominant_probability": 72.0,
        "confidence_accepted": False,
        "source": "mock_demo",
        "fallback_result": {
            "disease_name": "Late Blight (Phytophthora infestans)",
            "confidence_percentage": 78,
            "severity": "High",
            "treatment_recommendations": [
                "Apply copper-based fungicide immediately",
                "Remove and destroy infected leaves",
                "Improve air circulation around plants",
                "Avoid overhead watering"
            ],
            "source": "mock_fallback"
        }
    }
