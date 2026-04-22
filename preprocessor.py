# ============================================
# src/preprocessor.py
# Text Cleaning & Preprocessing for NLP
# ============================================

import re
import string
import nltk
import emoji
import contractions
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Download required NLTK data (run once)
def download_nltk_data():
    packages = ["punkt", "stopwords", "wordnet", "averaged_perceptron_tagger"]
    for pkg in packages:
        try:
            nltk.download(pkg, quiet=True)
        except Exception:
            pass

download_nltk_data()


class TextPreprocessor:
    """
    Comprehensive text preprocessing pipeline for hate speech detection.
    
    Pipeline Steps:
        1. Lowercase
        2. Expand contractions (don't → do not)
        3. Convert emojis to text (:thumbs_up:)
        4. Remove URLs, mentions, hashtags
        5. Remove special characters & punctuation
        6. Remove extra whitespace
        7. Tokenize
        8. Remove stopwords
        9. Lemmatize
    """

    def __init__(self, remove_stopwords: bool = True, lemmatize: bool = True):
        self.remove_stopwords = remove_stopwords
        self.lemmatize = lemmatize
        self.stop_words = set(stopwords.words("english"))
        self.lemmatizer = WordNetLemmatizer()

        # Keep hate-speech-related words that are stopwords
        keep_words = {"not", "no", "never", "against", "hate", "kill", "die"}
        self.stop_words -= keep_words

    def expand_contractions(self, text: str) -> str:
        """Expand contractions: don't → do not"""
        try:
            return contractions.fix(text)
        except Exception:
            return text

    def convert_emojis(self, text: str) -> str:
        """Convert emojis to text representation"""
        return emoji.demojize(text, delimiters=(" ", " "))

    def remove_urls(self, text: str) -> str:
        """Remove HTTP/HTTPS URLs"""
        return re.sub(r"http\S+|www\.\S+", " ", text)

    def remove_mentions_hashtags(self, text: str) -> str:
        """Remove @mentions and #hashtags"""
        text = re.sub(r"@\w+", " ", text)
        text = re.sub(r"#\w+", " ", text)
        return text

    def remove_special_chars(self, text: str) -> str:
        """Remove punctuation and special characters, keeping letters and numbers"""
        text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
        return text

    def remove_numbers(self, text: str) -> str:
        """Remove standalone numbers"""
        return re.sub(r"\b\d+\b", " ", text)

    def remove_extra_spaces(self, text: str) -> str:
        """Normalize whitespace"""
        return re.sub(r"\s+", " ", text).strip()

    def tokenize_and_filter(self, text: str) -> str:
        """Tokenize, remove stopwords, and lemmatize."""
        tokens = word_tokenize(text)

        if self.remove_stopwords:
            tokens = [t for t in tokens if t not in self.stop_words]

        if self.lemmatize:
            tokens = [self.lemmatizer.lemmatize(t) for t in tokens]

        return " ".join(tokens)

    def preprocess(self, text: str) -> str:
        """Full preprocessing pipeline for a single text string."""
        if not isinstance(text, str) or not text.strip():
            return ""

        text = text.lower()
        text = self.expand_contractions(text)
        text = self.convert_emojis(text)
        text = self.remove_urls(text)
        text = self.remove_mentions_hashtags(text)
        text = self.remove_special_chars(text)
        text = self.remove_numbers(text)
        text = self.remove_extra_spaces(text)
        text = self.tokenize_and_filter(text)
        return text

    def preprocess_dataframe(self, df: pd.DataFrame, text_col: str = "comment") -> pd.DataFrame:
        """
        Apply preprocessing to an entire DataFrame column.

        Args:
            df: Input DataFrame
            text_col: Name of the column containing raw text

        Returns:
            DataFrame with new column 'cleaned_comment'
        """
        print(f"[INFO] Preprocessing {len(df)} comments...")
        df = df.copy()
        df["cleaned_comment"] = df[text_col].apply(self.preprocess)

        # Drop empty rows after cleaning
        before = len(df)
        df = df[df["cleaned_comment"].str.strip() != ""].reset_index(drop=True)
        after = len(df)
        print(f"[INFO] Removed {before - after} empty/invalid comments.")
        print(f"[INFO] Preprocessing complete. {after} comments ready.")
        return df


# ─── Demo ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    sample_texts = [
        "I hate you so much!!! 😡 You're disgusting!!",
        "This is a great video, thanks for sharing! 😊",
        "Kill all the [group]!! They don't deserve to live! @user #hate",
        "Check out http://example.com for more info",
        "lol don't be such an idiot you're literally brain dead",
    ]

    preprocessor = TextPreprocessor()

    print("=== Preprocessing Demo ===\n")
    for text in sample_texts:
        cleaned = preprocessor.preprocess(text)
        print(f"RAW   : {text}")
        print(f"CLEAN : {cleaned}\n")
