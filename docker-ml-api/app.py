"""
MLOps Assignment - Flask API for ML Model
Serves predictions from a trained Random Forest model.
Endpoints:
  GET  /         -> health check / welcome
  GET  /health   -> health status
  POST /predict  -> get prediction for input features
"""

import pickle
import os
from flask import Flask, request, jsonify

app = Flask(__name__)

# ─── Load Model at Startup ────────────────────────────────────────────────────
MODEL_PATH = "model.pkl"

def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file '{MODEL_PATH}' not found. "
            "Please run train_model.py first."
        )
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)

try:
    model_data = load_model()
    model        = model_data["model"]
    feature_names = model_data["feature_names"]
    class_names   = model_data["class_names"]
    print("✅ Model loaded successfully.")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    model = None


# ─── Endpoint 1: Root / Welcome ───────────────────────────────────────────────
@app.route("/", methods=["GET"])
def index():
    return jsonify({
        "message": "MLOps Assignment - ML API",
        "model":   "Random Forest Classifier (Iris Dataset)",
        "endpoints": {
            "GET  /":        "This welcome message",
            "GET  /health":  "Health check",
            "POST /predict": "Get a prediction"
        },
        "predict_example": {
            "url":    "POST /predict",
            "body":   {
                "sepal_length": 5.1,
                "sepal_width":  3.5,
                "petal_length": 1.4,
                "petal_width":  0.2
            }
        }
    })


# ─── Endpoint 2: Health Check ─────────────────────────────────────────────────
@app.route("/health", methods=["GET"])
def health():
    status = "healthy" if model is not None else "unhealthy - model not loaded"
    return jsonify({
        "status":       status,
        "model_loaded": model is not None,
        "classes":      class_names if model else None
    }), 200 if model else 503


# ─── Endpoint 3: Predict ─────────────────────────────────────────────────────
@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({"error": "Model not loaded"}), 503

    data = request.get_json(force=True)
    if not data:
        return jsonify({"error": "No JSON body provided"}), 400

    # Accept either dict with named keys or list of 4 values
    if isinstance(data, dict) and "features" in data:
        features = data["features"]
    elif isinstance(data, dict):
        try:
            features = [
                data["sepal_length"],
                data["sepal_width"],
                data["petal_length"],
                data["petal_width"],
            ]
        except KeyError as e:
            return jsonify({
                "error": f"Missing field: {e}",
                "required_fields": ["sepal_length", "sepal_width", "petal_length", "petal_width"]
            }), 400
    else:
        return jsonify({"error": "Invalid input format"}), 400

    if len(features) != 4:
        return jsonify({"error": "Exactly 4 features required"}), 400

    try:
        features_2d       = [features]
        prediction_idx    = model.predict(features_2d)[0]
        prediction_proba  = model.predict_proba(features_2d)[0].tolist()
        predicted_class   = class_names[prediction_idx]

        return jsonify({
            "prediction": predicted_class,
            "prediction_index": int(prediction_idx),
            "confidence": round(max(prediction_proba) * 100, 2),
            "probabilities": {
                cls: round(prob * 100, 2)
                for cls, prob in zip(class_names, prediction_proba)
            },
            "input_features": {
                name: val
                for name, val in zip(feature_names, features)
            }
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ─── Run ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
