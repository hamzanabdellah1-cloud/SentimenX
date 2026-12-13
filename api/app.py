"""
app.py — Flask REST API for SentimentX
"""
import os, sys
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))
from flask import Flask, jsonify, request, send_from_directory
from inference import SentimentPredictor

STATIC_DIR = os.path.join(os.path.dirname(__file__), "..", "static")
app = Flask(__name__, static_folder=STATIC_DIR, static_url_path="")
predictor = SentimentPredictor()


@app.route("/")
def index():
    return send_from_directory(STATIC_DIR, "index.html")


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "model": predictor.model_name,
        "dataset_mode": predictor.dataset_mode,
    })


@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    text = data.get("review", "").strip()
    if not text:
        return jsonify({"error": "Field 'review' is required and cannot be empty."}), 400
    if len(text) > 10000:
        return jsonify({"error": "Review too long (max 10 000 characters)."}), 400
    return jsonify(predictor.predict(text))


@app.route("/api/predict/batch", methods=["POST"])
def predict_batch():
    data = request.get_json(silent=True) or {}
    reviews = data.get("reviews", [])
    if not isinstance(reviews, list) or not reviews:
        return jsonify({"error": "'reviews' must be a non-empty list."}), 400
    if len(reviews) > 100:
        return jsonify({"error": "Batch limited to 100 reviews."}), 400
    return jsonify({"results": predictor.predict_batch(reviews)})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
