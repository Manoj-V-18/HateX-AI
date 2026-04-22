# ============================================
# main.py
# Full End-to-End Hate Speech Detection Pipeline
# ============================================
#
# Usage:
#   python main.py --mode fetch    --video_url "https://youtube.com/watch?v=VIDEO_ID"
#   python main.py --mode train    --data data/labeled_comments.csv
#   python main.py --mode predict  --video_url "https://youtube.com/watch?v=VIDEO_ID"
#   python main.py --mode demo     (runs on sample data)
# ============================================

import os
import argparse
import pandas as pd
from dotenv import load_dotenv

load_dotenv()


def run_fetch(video_url: str, max_comments: int = 500):
    """Step 1: Fetch YouTube comments."""
    from src.youtube_fetcher import YouTubeCommentFetcher
    print("\n" + "="*60)
    print("STEP 1: FETCHING YOUTUBE COMMENTS")
    print("="*60)

    fetcher = YouTubeCommentFetcher()
    df = fetcher.fetch_comments(video_url, max_comments=max_comments)
    fetcher.save_comments(df, "data/raw_comments.csv")
    print(f"\n✓ {len(df)} comments fetched and saved to data/raw_comments.csv")
    return df


def run_preprocess(df: pd.DataFrame = None, filepath: str = "data/raw_comments.csv"):
    """Step 2: Preprocess comments."""
    from src.preprocessor import TextPreprocessor
    print("\n" + "="*60)
    print("STEP 2: PREPROCESSING COMMENTS")
    print("="*60)

    if df is None:
        df = pd.read_csv(filepath)

    preprocessor = TextPreprocessor()
    df = preprocessor.preprocess_dataframe(df, text_col="comment")
    df.to_csv("data/cleaned_comments.csv", index=False, encoding="utf-8-sig")
    print(f"\n✓ Preprocessed data saved to data/cleaned_comments.csv")
    return df


def run_train(data_path: str = "data/labeled_comments.csv"):
    """Step 3: Train models on labeled data."""
    from src.model_trainer import HateSpeechModelTrainer
    print("\n" + "="*60)
    print("STEP 3: TRAINING MODELS")
    print("="*60)

    if not os.path.exists(data_path):
        print(f"\n⚠️  No labeled data found at {data_path}")
        print("   You need to label your data first.")
        print("   See: notebooks/01_labeling_guide.ipynb")
        print("   OR use the auto-labeling script: python scripts/auto_label.py")
        return

    trainer = HateSpeechModelTrainer()
    trainer.load_data(data_path)
    trainer.train_all_models()
    trainer.evaluate_all()
    trainer.plot_confusion_matrix(save_path="data/confusion_matrix.png")
    trainer.plot_model_comparison(save_path="data/model_comparison.png")
    model_path = trainer.save_best_model("models/")
    print(f"\n✓ Best model saved: {model_path}")
    return model_path


def run_predict(video_url: str = None, model_path: str = None):
    """Step 4: Predict hate speech on new video comments."""
    from src.youtube_fetcher import YouTubeCommentFetcher
    from src.preprocessor import TextPreprocessor
    from src.predictor import HateSpeechPredictor
    print("\n" + "="*60)
    print("STEP 4: PREDICTING HATE SPEECH")
    print("="*60)

    # Auto-detect model
    if not model_path:
        model_files = [f for f in os.listdir("models/") if f.endswith(".pkl")]
        if not model_files:
            print("⚠️  No trained models found. Run: python main.py --mode train first.")
            return
        model_path = os.path.join("models/", model_files[0])
        print(f"[INFO] Auto-selected model: {model_path}")

    predictor = HateSpeechPredictor(model_path)

    # Fetch or load comments
    if video_url:
        fetcher = YouTubeCommentFetcher()
        df = fetcher.fetch_comments(video_url, max_comments=200)
    elif os.path.exists("data/cleaned_comments.csv"):
        df = pd.read_csv("data/cleaned_comments.csv")
    else:
        df = pd.read_csv("data/raw_comments.csv")
        preprocessor = TextPreprocessor()
        df = preprocessor.preprocess_dataframe(df)

    # Run predictions
    results = predictor.predict_dataframe(df, text_col="comment")
    predictor.generate_report(results, "data/prediction_report.csv")

    # Summary
    hate = results[results["label_code"] == 1]
    print(f"\n{'='*60}")
    print(f"PREDICTION SUMMARY")
    print(f"{'='*60}")
    print(f"Total Comments   : {len(results)}")
    print(f"🚨 Hate Speech   : {len(hate)} ({len(hate)/len(results)*100:.1f}%)")
    print(f"✅ Safe Comments : {len(results)-len(hate)}")
    print(f"\nTop 5 Most Hateful Comments:")
    for _, row in hate.head(5).iterrows():
        print(f"  • {row['comment'][:100]}...")
    print(f"\n✓ Full report saved: data/prediction_report.csv")
    return results


def run_demo():
    """Run a demo with sample data (no API key needed)."""
    from src.preprocessor import TextPreprocessor
    print("\n" + "="*60)
    print("DEMO MODE — Hate Speech Detection")
    print("="*60)

    # Sample comments
    sample_data = {
        "comment": [
            "This is a wonderful video, love the content!",
            "I hate these people, they should all be wiped out!",
            "Great tutorial, very helpful. Thanks!",
            "You're all stupid idiots, go die!",
            "Interesting perspective, I learned a lot today.",
            "Kill all the [group], they're destroying society!",
            "Such an amazing creator, always inspiring me!",
            "These disgusting people don't deserve rights.",
            "Best explanation I've seen on this topic!",
            "Your mother should have never had you.",
        ],
        "label": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
    }

    df = pd.DataFrame(sample_data)
    preprocessor = TextPreprocessor()
    df = preprocessor.preprocess_dataframe(df, text_col="comment")
    os.makedirs("data", exist_ok=True)
    df.to_csv("data/labeled_comments.csv", index=False)
    print("\n✓ Sample dataset created: data/labeled_comments.csv")
    print("  (In real use, you need hundreds/thousands of labeled examples)")

    model_path = run_train("data/labeled_comments.csv")

    if model_path:
        from src.predictor import HateSpeechPredictor
        predictor = HateSpeechPredictor(model_path)
        new_comments = [
            "You're amazing, keep it up!",
            "All of you deserve to die.",
            "Really insightful video today.",
        ]
        print("\n=== New Comment Predictions ===\n")
        for c in new_comments:
            r = predictor.predict_single(c)
            print(f"  Comment : {r['comment']}")
            print(f"  Result  : {r['label']} (conf: {r['confidence']})\n")


# ─── CLI Entry Point ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Hate Speech Detection using NLP",
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--mode", required=True,
                        choices=["fetch", "preprocess", "train", "predict", "demo"],
                        help=(
                            "fetch      : Fetch YouTube comments\n"
                            "preprocess : Clean and prepare text\n"
                            "train      : Train ML models\n"
                            "predict    : Predict on new comments\n"
                            "demo       : Run demo without API key"
                        ))
    parser.add_argument("--video_url", type=str, help="YouTube video URL")
    parser.add_argument("--data", type=str, default="data/labeled_comments.csv",
                        help="Path to labeled dataset (for training)")
    parser.add_argument("--model", type=str, help="Path to trained model .pkl file")
    parser.add_argument("--max_comments", type=int, default=500,
                        help="Max comments to fetch (default 500)")

    args = parser.parse_args()
    os.makedirs("models", exist_ok=True)
    os.makedirs("data", exist_ok=True)

    if args.mode == "fetch":
        if not args.video_url:
            parser.error("--video_url is required for fetch mode")
        run_fetch(args.video_url, args.max_comments)

    elif args.mode == "preprocess":
        run_preprocess()

    elif args.mode == "train":
        run_train(args.data)

    elif args.mode == "predict":
        run_predict(args.video_url, args.model)

    elif args.mode == "demo":
        run_demo()
