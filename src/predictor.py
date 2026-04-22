# ============================================
# src/predictor.py
# Load trained model & predict hate speech
# ============================================

import os
import joblib
import pandas as pd
from .preprocessor import TextPreprocessor


class HateSpeechPredictor:
    LABEL_MAP = {0: "✅ Not Hate Speech", 1: "🚨 Hate Speech"}

    def __init__(self, model_path: str):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}\nRun main.py --mode train first.")
        print(f"[INFO] Loading model from: {model_path}")
        self.model = joblib.load(model_path)
        self.preprocessor = TextPreprocessor()
        print("[INFO] Model loaded successfully!")

    def predict_single(self, comment: str) -> dict:
        cleaned = self.preprocessor.preprocess(comment)
        if not cleaned.strip():
            return {"comment": comment, "cleaned": cleaned, "label": "⚪ Unable to Classify", "label_code": -1, "confidence": 0.0}

        prediction = self.model.predict([cleaned])[0]
        confidence = None
        if hasattr(self.model, "predict_proba"):
            proba = self.model.predict_proba([cleaned])[0]
            confidence = float(max(proba))
        elif hasattr(self.model, "decision_function"):
            decision = self.model.decision_function([cleaned])[0]
            confidence = float(1 / (1 + abs(decision)))

        return {
            "comment": comment,
            "cleaned": cleaned,
            "label": self.LABEL_MAP.get(int(prediction), "Unknown"),
            "label_code": int(prediction),
            "confidence": round(confidence, 4) if confidence else None
        }

    def predict_batch(self, comments: list) -> pd.DataFrame:
        results = [self.predict_single(c) for c in comments]
        return pd.DataFrame(results)

    def predict_dataframe(self, df: pd.DataFrame, text_col: str = "comment") -> pd.DataFrame:
        print(f"[INFO] Running predictions on {len(df)} comments...")
        df = df.copy()
        predictions = self.predict_batch(df[text_col].tolist())
        df["label"] = predictions["label"].values
        df["label_code"] = predictions["label_code"].values
        df["confidence"] = predictions["confidence"].values
        df["cleaned_comment"] = predictions["cleaned"].values
        hate_count = (df["label_code"] == 1).sum()
        total = len(df)
        print(f"[INFO] 🚨 Hate Speech   : {hate_count} ({hate_count/total*100:.1f}%)")
        print(f"[INFO] ✅ Not Hate Speech: {total - hate_count} ({(total-hate_count)/total*100:.1f}%)")
        return df

    def generate_report(self, df: pd.DataFrame, output_path: str = "data/prediction_report.csv"):
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        df.to_csv(output_path, index=False, encoding="utf-8-sig")
        print(f"[INFO] Report saved: {output_path}")
