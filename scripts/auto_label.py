# ============================================
# scripts/auto_label.py
# Auto-label comments using keyword matching
# (Use as a starting point — manual review recommended)
# ============================================

import os
import re
import pandas as pd

# ─── Hate Speech Keyword Sets ──────────────────────────────────────────────
# WARNING: These are used for detection research purposes only.
# Extend this list based on your specific use case.

HATE_KEYWORDS = [
    # Violence
    "kill", "murder", "die", "death", "shoot", "bomb", "attack", "destroy",
    # Slurs (masked — add actual slurs for your context)
    "slur1", "slur2",  # Replace with actual slurs relevant to your dataset
    # Threatening language
    "threat", "gonna get you", "you'll pay", "i will find you",
    # Dehumanization
    "subhuman", "vermin", "parasite", "filth", "disgusting",
    # Extreme negativity
    "worthless", "useless", "trash", "garbage", "idiot", "stupid",
    # Calls for harm
    "should die", "deserve to die", "get rid of", "wipe out",
]

CONTEXT_AMPLIFIERS = [
    "all", "every", "these people", "those people", "you all", "they",
    "them", "those", "your kind"
]


def keyword_score(text: str) -> float:
    """
    Calculate a hate score based on keyword presence.
    Returns a value between 0 and 1.
    """
    text_lower = text.lower()
    score = 0.0

    for keyword in HATE_KEYWORDS:
        if re.search(r"\b" + re.escape(keyword) + r"\b", text_lower):
            score += 0.3

    for amplifier in CONTEXT_AMPLIFIERS:
        if re.search(r"\b" + re.escape(amplifier) + r"\b", text_lower):
            score += 0.1

    return min(score, 1.0)


def auto_label(df: pd.DataFrame, text_col: str = "comment",
               threshold: float = 0.3) -> pd.DataFrame:
    """
    Automatically label comments as hate (1) or not hate (0).

    Args:
        df: DataFrame with comments
        text_col: Column name containing text
        threshold: Score threshold above which = hate speech
    
    Returns:
        DataFrame with 'auto_label' and 'hate_score' columns added
    """
    print(f"[INFO] Auto-labeling {len(df)} comments...")
    df = df.copy()
    df["hate_score"] = df[text_col].apply(lambda x: keyword_score(str(x)))
    df["label"] = (df["hate_score"] >= threshold).astype(int)

    hate_count = df["label"].sum()
    print(f"[INFO] Labeled {hate_count} as hate speech ({hate_count/len(df)*100:.1f}%)")
    print(f"[INFO] ⚠️  Recommendation: Manually review labels before training!")
    return df


def create_sample_dataset(output_path: str = "data/labeled_comments.csv"):
    """Create a sample labeled dataset for testing."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    sample_comments = [
        # Not hate (label=0)
        ("This is such an amazing video, really learned a lot!", 0),
        ("Great content as always, keep it up!", 0),
        ("I disagree with this but respect your opinion.", 0),
        ("Can you make more videos on this topic?", 0),
        ("This helped me understand the concept better.", 0),
        ("Excellent explanation, very clear and concise.", 0),
        ("First time watching your channel, already subscribed!", 0),
        ("This is really informative, thank you for sharing.", 0),
        ("I have a different perspective but interesting video.", 0),
        ("The production quality has improved so much!", 0),
        ("Thanks for covering this important topic.", 0),
        ("Love how you explained step by step.", 0),
        ("This deserves way more views!", 0),
        ("Best channel on this topic, keep it up!", 0),
        ("Shared this with my class, very useful.", 0),
        # Hate speech (label=1)
        ("I hate these people, they should all die!", 1),
        ("You're absolutely worthless and disgusting.", 1),
        ("All of them should be eliminated from society.", 1),
        ("These idiots deserve every bad thing that happens.", 1),
        ("Kill yourself, nobody wants you here.", 1),
        ("You're such a stupid moron, go away forever.", 1),
        ("These disgusting people don't deserve to breathe.", 1),
        ("I will find you and make you pay for this.", 1),
        ("Filthy animals, get out of our country!", 1),
        ("Everyone hates people like you, trash.", 1),
        ("You're subhuman garbage and everyone knows it.", 1),
        ("They should all be wiped out, vermin!", 1),
        ("Worthless piece of trash, die already.", 1),
        ("Go back where you came from, we don't want you!", 1),
        ("You don't deserve to live, nobody likes you.", 1),
    ]

    df = pd.DataFrame(sample_comments, columns=["comment", "label"])
    df["comment_id"] = [f"sample_{i}" for i in range(len(df))]
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"[INFO] Sample dataset created: {output_path} ({len(df)} rows)")
    print(f"[INFO] Class balance: {dict(df['label'].value_counts())}")
    return df


# ─── Entry Point ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Auto-label comments for hate speech")
    parser.add_argument("--input", type=str, default="data/cleaned_comments.csv",
                        help="Input CSV file with comments")
    parser.add_argument("--output", type=str, default="data/labeled_comments.csv",
                        help="Output CSV file with labels")
    parser.add_argument("--threshold", type=float, default=0.3,
                        help="Hate score threshold (0.0–1.0)")
    parser.add_argument("--sample", action="store_true",
                        help="Create sample dataset for testing")
    args = parser.parse_args()

    if args.sample:
        create_sample_dataset(args.output)
    else:
        if not os.path.exists(args.input):
            print(f"[ERROR] Input file not found: {args.input}")
            print("  Run python main.py --mode fetch first, then preprocess.")
        else:
            df = pd.read_csv(args.input)
            labeled_df = auto_label(df, threshold=args.threshold)
            os.makedirs("data", exist_ok=True)
            labeled_df.to_csv(args.output, index=False, encoding="utf-8-sig")
            print(f"[INFO] Labeled dataset saved: {args.output}")
