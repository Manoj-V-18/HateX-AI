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

def download_nltk_data():
    packages = ["punkt", "punkt_tab", "stopwords", "wordnet", "averaged_perceptron_tagger"]
    for pkg in packages:
        try:
            nltk.download(pkg, quiet=True)
        except Exception:
            pass

download_nltk_data()


class TextPreprocessor:
    def __init__(self, remove_stopwords: bool = True, lemmatize: bool = True):
        self.remove_stopwords = remove_stopwords
        self.lemmatize = lemmatize
        self.stop_words = set(stopwords.words("english"))
        self.lemmatizer = WordNetLemmatizer()
        keep_words = {"not", "no", "never", "against", "hate", "kill", "die"}
        self.stop_words -= keep_words

    def expand_contractions(self, text: str) -> str:
        try:
            return contractions.fix(text)
        except Exception:
            return text

    def convert_emojis(self, text: str) -> str:
        return emoji.demojize(text, delimiters=(" ", " "))

    def remove_urls(self, text: str) -> str:
        return re.sub(r"http\S+|www\.\S+", " ", text)

    def remove_mentions_hashtags(self, text: str) -> str:
        text = re.sub(r"@\w+", " ", text)
        text = re.sub(r"#\w+", " ", text)
        return text

    def remove_special_chars(self, text: str) -> str:
        return re.sub(r"[^a-zA-Z0-9\s]", " ", text)

    def remove_numbers(self, text: str) -> str:
        return re.sub(r"\b\d+\b", " ", text)

    def remove_extra_spaces(self, text: str) -> str:
        return re.sub(r"\s+", " ", text).strip()

    def tokenize_and_filter(self, text: str) -> str:
        tokens = word_tokenize(text)
        if self.remove_stopwords:
            tokens = [t for t in tokens if t not in self.stop_words]
        if self.lemmatize:
            tokens = [self.lemmatizer.lemmatize(t) for t in tokens]
        return " ".join(tokens)

    def preprocess(self, text: str) -> str:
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
        print(f"[INFO] Preprocessing {len(df)} comments...")
        df = df.copy()
        df["cleaned_comment"] = df[text_col].apply(self.preprocess)
        before = len(df)
        df = df[df["cleaned_comment"].str.strip() != ""].reset_index(drop=True)
        after = len(df)
        print(f"[INFO] Removed {before - after} empty/invalid comments.")
        print(f"[INFO] Preprocessing complete. {after} comments ready.")
        return df
