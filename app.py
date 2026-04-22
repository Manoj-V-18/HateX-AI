# ============================================
# app.py
# Flask Web Dashboard for Hate Speech Detection
# Run: python app.py
# Then open: http://localhost:5000
# ============================================

import os
import json
import joblib
import pandas as pd
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
from dotenv import load_dotenv
from src.preprocessor import TextPreprocessor
from src.predictor import HateSpeechPredictor

load_dotenv()

# Support templates in root folder OR templates/ subfolder
import pathlib
_root = pathlib.Path(__file__).parent
_tmpl = _root / "templates"
if not _tmpl.exists():
    _tmpl = _root
app = Flask(__name__, template_folder=str(_tmpl))
CORS(app)

# Load model at startup
MODEL_PATH = None
predictor = None

def load_model():
    global predictor, MODEL_PATH
    model_dir = "models/"
    if os.path.exists(model_dir):
        pkls = [f for f in os.listdir(model_dir) if f.endswith(".pkl")]
        if pkls:
            MODEL_PATH = os.path.join(model_dir, pkls[0])
            try:
                predictor = HateSpeechPredictor(MODEL_PATH)
                print(f"[APP] Model loaded: {MODEL_PATH}")
            except Exception as e:
                print(f"[APP] Could not load model: {e}")

load_model()


@app.route("/")
def index():
    return render_template("index.html", model_loaded=(predictor is not None))


@app.route("/api/predict", methods=["POST"])
def predict():
    """Predict hate speech for a single comment."""
    data = request.get_json()
    comment = data.get("comment", "").strip()

    if not comment:
        return jsonify({"error": "No comment provided"}), 400

    if not predictor:
        return jsonify({"error": "No model loaded. Train a model first."}), 503

    result = predictor.predict_single(comment)
    return jsonify(result)


@app.route("/api/predict_batch", methods=["POST"])
def predict_batch():
    """Predict hate speech for multiple comments."""
    data = request.get_json()
    comments = data.get("comments", [])

    if not comments:
        return jsonify({"error": "No comments provided"}), 400

    if not predictor:
        return jsonify({"error": "No model loaded. Train a model first."}), 503

    results_df = predictor.predict_batch(comments)
    return jsonify(results_df.to_dict(orient="records"))


@app.route("/api/fetch_and_predict", methods=["POST"])
def fetch_and_predict():
    """Fetch YouTube comments and predict hate speech."""
    data = request.get_json()
    video_url = data.get("video_url", "").strip()
    max_comments = data.get("max_comments", 100)

    if not video_url:
        return jsonify({"error": "No video URL provided"}), 400

    try:
        from src.youtube_fetcher import YouTubeCommentFetcher
        fetcher = YouTubeCommentFetcher()
        df = fetcher.fetch_comments(video_url, max_comments=max_comments)

        if not predictor:
            return jsonify({"error": "No model loaded. Train a model first."}), 503

        results_df = predictor.predict_dataframe(df, text_col="comment")
        results = results_df[["author", "comment", "label", "label_code", "confidence", "likes"]].to_dict(orient="records")

        hate_count = sum(1 for r in results if r["label_code"] == 1)
        safe_count = len(results) - hate_count
        total = len(results)

        # Confidence distribution buckets (0-20, 20-40, 40-60, 60-80, 80-100)
        buckets = [0, 0, 0, 0, 0]
        for r in results:
            c = r.get("confidence") or 0
            idx = min(int(c * 5), 4)
            buckets[idx] += 1

        # Top 5 authors by hate comment count
        from collections import Counter
        hate_authors = Counter(
            r["author"] for r in results if r["label_code"] == 1
        ).most_common(5)

        # Avg confidence per label
        hate_confs = [r["confidence"] for r in results if r["label_code"] == 1 and r["confidence"]]
        safe_confs = [r["confidence"] for r in results if r["label_code"] == 0 and r["confidence"]]
        avg_hate_conf = round(sum(hate_confs) / len(hate_confs) * 100, 1) if hate_confs else 0
        avg_safe_conf = round(sum(safe_confs) / len(safe_confs) * 100, 1) if safe_confs else 0

        return jsonify({
            "video_url": video_url,
            "total": total,
            "hate_count": hate_count,
            "safe_count": safe_count,
            "hate_percentage": round(hate_count / total * 100, 1),
            "avg_hate_confidence": avg_hate_conf,
            "avg_safe_confidence": avg_safe_conf,
            "confidence_buckets": buckets,
            "top_hate_authors": [{"author": a, "count": c} for a, c in hate_authors],
            "results": results
        })

    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": f"Unexpected error: {str(e)}"}), 500


@app.route("/api/model_status")
def model_status():
    return jsonify({
        "loaded": predictor is not None,
        "model_path": MODEL_PATH
    })


if __name__ == "__main__":
    print("\n🚀 Starting Hate Speech Detection Dashboard")
    print("   Open: http://localhost:5000\n")
    app.run(debug=True, host="0.0.0.0", port=5000)
