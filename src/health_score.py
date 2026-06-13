# src/health_score.py
"""
Crop Health Score Calculator
Formula: Health Score = Σ (Probability of Diseaseᵢ × Weightᵢ)
Higher weight = more severe disease
Final score is inverted: 100 = perfectly healthy, 0 = critically diseased
"""

# Disease severity weights (0.0 = harmless, 1.0 = critical)
# Based on PlantVillage class names — covers tomato, potato, pepper, apple, etc.
DISEASE_WEIGHTS = {
    # ---- HEALTHY (weight = 0) ----
    "healthy": 0.0,

    # ---- LOW SEVERITY (0.1 - 0.3) ----
    "Tomato_Leaf_Mold": 0.2,
    "Pepper__bell___Bacterial_spot": 0.25,
    "Potato___Early_blight": 0.25,
    "Tomato__Target_Spot": 0.2,
    "Tomato_Septoria_leaf_spot": 0.25,
    "Tomato__Tomato_mosaic_virus": 0.3,

    # ---- MODERATE SEVERITY (0.4 - 0.6) ----
    "Tomato___Early_blight": 0.4,
    "Apple___Apple_scab": 0.45,
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": 0.45,
    "Corn_(maize)__Common_rust": 0.5,
    "Tomato___Bacterial_spot": 0.5,
    "Grape___Black_rot": 0.5,
    "Tomato___Spider_mites Two-spotted_spider_mite": 0.5,
    "Squash___Powdery_mildew": 0.45,
    "Strawberry___Leaf_scorch": 0.4,
    "Peach___Bacterial_spot": 0.5,
    "Apple___Cedar_apple_rust": 0.45,

    # ---- HIGH SEVERITY (0.7 - 0.85) ----
    "Tomato___Late_blight": 0.75,
    "Potato___Late_blight": 0.80,
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": 0.7,
    "Apple___Black_rot": 0.75,
    "Corn_(maize)___Northern_Leaf_Blight": 0.7,
    "Tomato___Leaf_Mold": 0.65,
    "Grape___Esca_(Black_Measles)": 0.75,

    # ---- CRITICAL SEVERITY (0.9 - 1.0) ----
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": 0.95,
    "Potato___Late_blight": 1.0,
    "Corn_(maize)___Common_rust": 0.9,
    "Tomato__Tomato_YellowLeaf__Curl_Virus": 0.95,
}

DEFAULT_WEIGHT = 0.5  # For unknown diseases


def get_disease_weight(disease_name: str) -> float:
    """Get severity weight for a disease class name."""
    for key, weight in DISEASE_WEIGHTS.items():
        if key.lower() in disease_name.lower() or disease_name.lower() in key.lower():
            return weight
    return DEFAULT_WEIGHT


def calculate_health_score(predictions: dict) -> dict:
    """
    Calculate crop health score from CNN predictions.

    Args:
        predictions: dict of {disease_name: probability (0-1)}
                     e.g., {"Tomato___Late_blight": 0.85, "healthy": 0.10, ...}

    Returns:
        dict with:
            - health_score (0-100, 100 = perfectly healthy)
            - disease_impact_score (raw weighted score)
            - severity_level: "Healthy" / "Mild" / "Moderate" / "Severe" / "Critical"
            - dominant_disease: name of the most probable disease
            - dominant_probability: confidence of dominant disease
            - weighted_breakdown: per-disease contribution
    """
    if not predictions:
        return {"health_score": 0, "error": "No predictions provided"}

    weighted_sum = 0.0
    total_probability = sum(predictions.values())
    weighted_breakdown = {}

    for disease_name, probability in predictions.items():
        weight = get_disease_weight(disease_name)
        contribution = probability * weight
        weighted_sum += contribution
        weighted_breakdown[disease_name] = {
            "probability": round(probability * 100, 2),
            "weight": weight,
            "contribution": round(contribution, 4)
        }

    # Normalize to [0, 1] range
    disease_impact = min(weighted_sum, 1.0)

    # Invert: 100 = healthy, 0 = critically diseased
    health_score = round((1.0 - disease_impact) * 100, 1)

    # Determine severity level
    if health_score >= 85:
        severity = "Healthy"
        severity_color = "#2ecc71"
    elif health_score >= 70:
        severity = "Mild"
        severity_color = "#f1c40f"
    elif health_score >= 50:
        severity = "Moderate"
        severity_color = "#e67e22"
    elif health_score >= 30:
        severity = "Severe"
        severity_color = "#e74c3c"
    else:
        severity = "Critical"
        severity_color = "#8e44ad"

    # Get dominant disease (highest probability)
    dominant_disease = max(predictions, key=predictions.get)
    dominant_probability = predictions[dominant_disease]

    return {
        "health_score": health_score,
        "disease_impact_score": round(disease_impact, 4),
        "severity_level": severity,
        "severity_color": severity_color,
        "dominant_disease": dominant_disease,
        "dominant_probability": round(dominant_probability * 100, 2),
        "weighted_breakdown": weighted_breakdown
    }


def decision_gate(dominant_probability: float, threshold: float = 0.85) -> str:
    """
    Decision gate:
    - confidence >= 85% → accept CNN result
    - confidence < 85%  → send to fallback AI model
    """
    if dominant_probability >= threshold:
        return "accept"
    else:
        return "fallback"
