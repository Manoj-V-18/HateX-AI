# ============================================
# src/model_trainer.py
# Train & Evaluate Hate Speech Detection Models
# ============================================

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, f1_score, roc_auc_score
)
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_class_weight


class HateSpeechModelTrainer:
    """
    Trains multiple ML models for hate speech detection.
    
    Supported Models:
        - naive_bayes   : Fast, good baseline
        - svm           : Strong text classifier
        - logistic      : Interpretable, reliable
        - random_forest : Ensemble, robust
        - gradient_boost: High accuracy
    
    Usage:
        trainer = HateSpeechModelTrainer()
        trainer.load_data("data/labeled_comments.csv")
        trainer.train_all_models()
        trainer.evaluate_all()
        trainer.save_best_model("models/")
    """

    LABEL_MAP = {0: "Not Hate Speech", 1: "Hate Speech"}

    def __init__(self, test_size: float = 0.2, random_state: int = 42):
        self.test_size = test_size
        self.random_state = random_state
        self.models = {}
        self.results = {}
        self.best_model_name = None
        self.best_model = None
        self.X_train = self.X_test = self.y_train = self.y_test = None

    def load_data(self, filepath: str, text_col: str = "cleaned_comment", label_col: str = "label"):
        """
        Load preprocessed dataset.
        
        Expected CSV columns:
            cleaned_comment : Preprocessed text
            label           : 0 = Not Hate, 1 = Hate Speech
        """
        print(f"[INFO] Loading data from: {filepath}")
        df = pd.read_csv(filepath)
        df.dropna(subset=[text_col, label_col], inplace=True)

        X = df[text_col].values
        y = df[label_col].values

        print(f"[INFO] Total samples: {len(X)}")
        print(f"[INFO] Class distribution:\n  {pd.Series(y).value_counts().to_dict()}")

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=self.test_size,
            random_state=self.random_state, stratify=y
        )
        print(f"[INFO] Train: {len(self.X_train)} | Test: {len(self.X_test)}")

    def _build_pipeline(self, classifier):
        """Wrap classifier with TF-IDF vectorizer in a Pipeline."""
        return Pipeline([
            ("tfidf", TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=50000,
                sublinear_tf=True,
                min_df=2
            )),
            ("clf", classifier)
        ])

    def _define_models(self):
        """Define all model configurations."""
        return {
            "naive_bayes": MultinomialNB(alpha=0.1),
            "svm": LinearSVC(C=1.0, max_iter=2000, class_weight="balanced"),
            "logistic": LogisticRegression(
                C=1.0, max_iter=1000, class_weight="balanced",
                random_state=self.random_state
            ),
            "random_forest": RandomForestClassifier(
                n_estimators=200, class_weight="balanced",
                random_state=self.random_state, n_jobs=-1
            ),
            "gradient_boost": GradientBoostingClassifier(
                n_estimators=200, learning_rate=0.1,
                random_state=self.random_state
            ),
        }

    def train_all_models(self):
        """Train all defined models and store them."""
        model_defs = self._define_models()
        print(f"\n[INFO] Training {len(model_defs)} models...\n")

        for name, clf in model_defs.items():
            print(f"  → Training: {name.upper()}")
            pipeline = self._build_pipeline(clf)
            pipeline.fit(self.X_train, self.y_train)
            self.models[name] = pipeline
            print(f"    ✓ Done")

        print(f"\n[INFO] All models trained successfully!")

    def evaluate_model(self, model_name: str) -> dict:
        """Evaluate a single model on the test set."""
        model = self.models[model_name]
        y_pred = model.predict(self.X_test)

        acc = accuracy_score(self.y_test, y_pred)
        f1 = f1_score(self.y_test, y_pred, average="weighted")
        report = classification_report(self.y_test, y_pred,
                                       target_names=["Not Hate", "Hate Speech"])
        cm = confusion_matrix(self.y_test, y_pred)

        result = {"accuracy": acc, "f1_score": f1, "report": report, "confusion_matrix": cm}
        self.results[model_name] = result
        return result

    def evaluate_all(self):
        """Evaluate all trained models and identify the best."""
        print("\n" + "=" * 60)
        print("MODEL EVALUATION RESULTS")
        print("=" * 60)

        best_f1 = 0
        for name in self.models:
            result = self.evaluate_model(name)
            print(f"\n📊 {name.upper()}")
            print(f"   Accuracy : {result['accuracy']:.4f}")
            print(f"   F1 Score : {result['f1_score']:.4f}")
            print(f"\n{result['report']}")

            if result["f1_score"] > best_f1:
                best_f1 = result["f1_score"]
                self.best_model_name = name
                self.best_model = self.models[name]

        print("=" * 60)
        print(f"🏆 BEST MODEL: {self.best_model_name.upper()} (F1: {best_f1:.4f})")
        print("=" * 60)

    def plot_confusion_matrix(self, model_name: str = None, save_path: str = None):
        """Plot and optionally save confusion matrix."""
        name = model_name or self.best_model_name
        cm = self.results[name]["confusion_matrix"]

        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Reds",
                    xticklabels=["Not Hate", "Hate Speech"],
                    yticklabels=["Not Hate", "Hate Speech"], ax=ax)
        ax.set_title(f"Confusion Matrix — {name.upper()}", fontsize=14, fontweight="bold")
        ax.set_xlabel("Predicted", fontsize=12)
        ax.set_ylabel("Actual", fontsize=12)
        plt.tight_layout()

        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=150)
            print(f"[INFO] Confusion matrix saved: {save_path}")
        plt.show()

    def plot_model_comparison(self, save_path: str = None):
        """Bar chart comparing all models by accuracy and F1 score."""
        names = list(self.results.keys())
        accuracies = [self.results[n]["accuracy"] for n in names]
        f1_scores = [self.results[n]["f1_score"] for n in names]

        x = np.arange(len(names))
        width = 0.35

        fig, ax = plt.subplots(figsize=(10, 6))
        bars1 = ax.bar(x - width/2, accuracies, width, label="Accuracy", color="#e74c3c")
        bars2 = ax.bar(x + width/2, f1_scores, width, label="F1 Score", color="#c0392b")

        ax.set_xlabel("Models", fontsize=12)
        ax.set_ylabel("Score", fontsize=12)
        ax.set_title("Model Performance Comparison", fontsize=14, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([n.replace("_", " ").title() for n in names])
        ax.legend()
        ax.set_ylim(0, 1.1)

        for bar in bars1 + bars2:
            ax.annotate(f"{bar.get_height():.3f}",
                        xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150)
            print(f"[INFO] Comparison chart saved: {save_path}")
        plt.show()

    def save_best_model(self, output_dir: str = "models/"):
        """Save the best model to disk."""
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, f"hate_speech_{self.best_model_name}.pkl")
        joblib.dump(self.best_model, path)
        print(f"[INFO] Best model saved: {path}")
        return path

    def save_model(self, model_name: str, output_dir: str = "models/"):
        """Save a specific model to disk."""
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, f"hate_speech_{model_name}.pkl")
        joblib.dump(self.models[model_name], path)
        print(f"[INFO] Model saved: {path}")
        return path


# ─── Demo ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    trainer = HateSpeechModelTrainer()
    trainer.load_data("data/labeled_comments.csv")
    trainer.train_all_models()
    trainer.evaluate_all()
    trainer.plot_model_comparison(save_path="data/model_comparison.png")
    trainer.plot_confusion_matrix(save_path="data/confusion_matrix.png")
    trainer.save_best_model("models/")
