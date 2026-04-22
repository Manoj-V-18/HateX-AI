# ============================================
# src/predictor.py
# Load trained model & predict hate speech
# ============================================

import os
import joblib
import pandas as pd
from src.preprocessor import TextPreprocessor


class HateSpeechPredictor:
    """
    Load a trained model and predict hate speech on new comments.
    
    Usage:
        predictor = HateSpeechPredictor("models/hate_speech_svm.pkl")
        result = predictor.predict_single("I hate you!")
        print(result)
        # → {'comment': 'I hate you!', 'label': 'Hate Speech', 'confidence': 0.92}
    """

    LABEL_MAP = {0: "✅ Not Hate Speech", 1: "🚨 Hate Speech"}

    def __init__(self, model_path: str):
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model not found: {model_path}\n"
                "Run model_trainer.py first to train and save a model."
            )
        print(f"[INFO] Loading model from: {model_path}")
        self.model = joblib.load(model_path)
        self.preprocessor = TextPreprocessor()
        print("[INFO] Model loaded successfully!")

    def predict_single(self, comment: str) -> dict:
        """
        Predict hate speech for a single comment.

        Returns:
            dict with keys: comment, cleaned, label, label_code, confidence
        """
        cleaned = self.preprocessor.preprocess(comment)

        if not cleaned.strip():
            return {
                "comment": comment,
                "cleaned": cleaned,
                "label": "⚪ Unable to Classify",
                "label_code": -1,
                "confidence": 0.0
            }

        prediction = self.model.predict([cleaned])[0]

        # Get confidence if model supports probability
        confidence = None
        if hasattr(self.model, "predict_proba"):
            proba = self.model.predict_proba([cleaned])[0]
            confidence = float(max(proba))
        elif hasattr(self.model, "decision_function"):
            decision = self.model.decision_function([cleaned])[0]
            # Normalize decision function to 0-1 range roughly
            confidence = float(1 / (1 + abs(decision)))

        return {
            "comment": comment,
            "cleaned": cleaned,
            "label": self.LABEL_MAP.get(int(prediction), "Unknown"),
            "label_code": int(prediction),
            "confidence": round(confidence, 4) if confidence else None
        }

    def predict_batch(self, comments: list) -> pd.DataFrame:
        """
        Predict hate speech for a list of comments.

        Returns:
            DataFrame with prediction results
        """
        results = [self.predict_single(c) for c in comments]
        return pd.DataFrame(results)

    def predict_dataframe(self, df: pd.DataFrame, text_col: str = "comment") -> pd.DataFrame:
        """
        Add prediction columns to an existing DataFrame.

        Returns:
            Original DataFrame + new columns: label, label_code, confidence
        """
        print(f"[INFO] Running predictions on {len(df)} comments...")
        df = df.copy()
        predictions = self.predict_batch(df[text_col].tolist())
        df["label"] = predictions["label"].values
        df["label_code"] = predictions["label_code"].values
        df["confidence"] = predictions["confidence"].values
        df["cleaned_comment"] = predictions["cleaned"].values

        hate_count = (df["label_code"] == 1).sum()
        total = len(df)
        print(f"[INFO] Predictions complete!")
        print(f"[INFO] 🚨 Hate Speech   : {hate_count} ({hate_count/total*100:.1f}%)")
        print(f"[INFO] ✅ Not Hate Speech: {total - hate_count} ({(total-hate_count)/total*100:.1f}%)")
        return df

    def generate_report(self, df: pd.DataFrame, output_path: str = "data/prediction_report.csv"):
        """Save prediction results to CSV."""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        df.to_csv(output_path, index=False, encoding="utf-8-sig")
        print(f"[INFO] Report saved: {output_path}")


# ─── Demo ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Load best model (must be trained first)
    predictor = HateSpeechPredictor("models/hate_speech_svm.pkl")

    # Test single predictions
    test_comments = [
        "This video is amazing, keep up the great work!",
        "I hate these kinds of people, they should all be eliminated!",
        "Great tutorial, very helpful for beginners.",
        "You're such an idiot, why do you even exist?",
        "Love the content, subscribed! 😊",
    ]

    print("\n=== Single Predictions ===\n")
    for comment in test_comments:
        result = predictor.predict_single(comment)
        print(f"Comment   : {result['comment']}")
        print(f"Label     : {result['label']}")
        print(f"Confidence: {result['confidence']}\n")
