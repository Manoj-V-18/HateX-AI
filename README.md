# 🛡️ Hate Speech Detection Using NLP
### YouTube Comment Analysis Project

---

## 📁 Project Structure

```
hate_speech_detection/
│
├── 📄 main.py                    ← Main pipeline runner (start here)
├── 📄 app.py                     ← Flask web dashboard
├── 📄 requirements.txt           ← Python dependencies
├── 📄 .env.example               ← Environment config template
│
├── 📂 src/
│   ├── youtube_fetcher.py        ← Fetch YouTube comments via API
│   ├── preprocessor.py           ← Clean & prepare text for NLP
│   ├── model_trainer.py          ← Train & evaluate ML models
│   └── predictor.py              ← Load model & predict
│
├── 📂 scripts/
│   └── auto_label.py             ← Auto-label fetched comments
│
├── 📂 templates/
│   └── index.html                ← Web dashboard UI
│
├── 📂 data/                      ← (auto-created) Data files
├── 📂 models/                    ← (auto-created) Saved models
└── 📂 notebooks/                 ← Jupyter notebooks (optional)
```

---

## 🚀 Step-by-Step Implementation Guide

---

### STEP 0 — Setup Environment

```bash
# 1. Clone or create the project folder
cd hate_speech_detection

# 2. Create virtual environment
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (Mac/Linux)
source venv/bin/activate

# 3. Install all dependencies
pip install -r requirements.txt
```

---

### STEP 1 — Get YouTube API Key

1. Go to → https://console.developers.google.com/
2. Click **"Create Project"** → Give it a name
3. Click **"Enable APIs and Services"**
4. Search for **"YouTube Data API v3"** → Enable it
5. Go to **"Credentials"** → **"Create Credentials"** → **"API Key"**
6. Copy your API key

```bash
# Create your .env file from template
cp .env.example .env

# Edit .env and paste your key:
# YOUTUBE_API_KEY=AIza...your_key_here
```

---

### STEP 2 — Fetch YouTube Comments

```bash
# Fetch comments from any YouTube video
python main.py --mode fetch --video_url "https://www.youtube.com/watch?v=VIDEO_ID"

# Example:
python main.py --mode fetch --video_url "https://www.youtube.com/watch?v=dQw4w9WgXcQ" --max_comments 300

# → Saves to: data/raw_comments.csv
```

**What happens here:**
- Connects to YouTube Data API v3
- Fetches up to 500 comments per video
- Saves raw comments to CSV with: author, comment, likes, date

---

### STEP 3 — Preprocess Comments

```bash
python main.py --mode preprocess

# → Saves to: data/cleaned_comments.csv
```

**What the preprocessor does:**
| Step | Example |
|------|---------|
| Lowercase | `"I HATE You"` → `"i hate you"` |
| Expand contractions | `"don't"` → `"do not"` |
| Convert emojis | `"😡"` → `"angry face"` |
| Remove URLs | `"check http://..."` → `"check"` |
| Remove @mentions/#hashtags | `"@user #hate"` → `""` |
| Remove special chars | `"you!!!"` → `"you"` |
| Tokenize & lemmatize | `"hating"` → `"hate"` |
| Remove stopwords | `"the", "is", "a"` removed |

---

### STEP 4 — Label Your Data

You have **two options**:

#### Option A: Auto-Label (Quick Start)
```bash
# Auto-label using keyword matching
python scripts/auto_label.py --input data/cleaned_comments.csv --output data/labeled_comments.csv

# Create a sample dataset for testing (no API key needed)
python scripts/auto_label.py --sample
```

#### Option B: Manual Labeling (Better Accuracy)
1. Open `data/cleaned_comments.csv` in Excel/Google Sheets
2. Add a column named `label`
3. Set: `0 = Not Hate Speech`, `1 = Hate Speech`
4. Label at least 500–1000 comments for good results
5. Save as `data/labeled_comments.csv`

> ⚠️ **The more high-quality labeled data you have, the better your model performs!**

---

### STEP 5 — Train Models

```bash
python main.py --mode train --data data/labeled_comments.csv
```

**Models trained automatically:**
| Model | Speed | Accuracy |
|-------|-------|----------|
| Naive Bayes | ⚡ Very Fast | Good baseline |
| SVM (LinearSVC) | ⚡ Fast | **Best for text** |
| Logistic Regression | Fast | Interpretable |
| Random Forest | Medium | Robust |
| Gradient Boosting | Slow | High accuracy |

**Output:**
- Accuracy & F1 Score for each model
- Confusion matrix chart → `data/confusion_matrix.png`
- Model comparison chart → `data/model_comparison.png`
- Best model saved → `models/hate_speech_MODEL.pkl`

---

### STEP 6 — Predict on New Videos

```bash
# Predict hate speech in a new YouTube video
python main.py --mode predict --video_url "https://www.youtube.com/watch?v=VIDEO_ID"

# → Saves results to: data/prediction_report.csv
```

**Output includes:**
- Each comment labeled as ✅ Safe or 🚨 Hate Speech
- Confidence score per prediction
- Summary statistics

---

### STEP 7 — Launch Web Dashboard

```bash
python app.py
# Open: http://localhost:5000
```

**Dashboard features:**
- 💬 **Single Comment Analyzer** — Paste any comment and get instant prediction
- 📹 **YouTube Video Analyzer** — Enter a URL and analyze all comments at once
- 📊 **Statistics** — Hate % breakdown, confidence scores
- 🔍 **Filter** — View only hate or only safe comments

---

### STEP 8 — Run Demo (No API Key Needed)

```bash
# Quick demo with sample data
python main.py --mode demo
```

This creates sample data, trains a model, and runs predictions — all without needing a YouTube API key.

---

## 🧪 Model Evaluation Metrics

| Metric | Description |
|--------|-------------|
| **Accuracy** | Overall correct predictions |
| **Precision** | Of predicted hate, how many are actually hate |
| **Recall** | Of actual hate, how many did we catch |
| **F1 Score** | Balance between precision and recall |
| **Confusion Matrix** | True/False Positives and Negatives |

---

## 🔧 Configuration

Edit `.env` to customize:

```ini
YOUTUBE_API_KEY=your_key_here
MAX_COMMENTS=500
MODEL_TYPE=svm           # naive_bayes, svm, logistic, random_forest
CONFIDENCE_THRESHOLD=0.7
```

---

## 📊 Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.10+ |
| NLP | NLTK, scikit-learn, TF-IDF |
| ML Models | Naive Bayes, SVM, Logistic Regression, Random Forest |
| YouTube API | Google API Python Client |
| Web Dashboard | Flask |
| Visualization | Matplotlib, Seaborn |

---

## 🛠️ Troubleshooting

**"YouTube API Key not found"**
→ Make sure `.env` file exists with `YOUTUBE_API_KEY=your_key`

**"No model loaded"**
→ Run `python main.py --mode train` first

**"Comments disabled"**
→ The video has comments turned off. Try another video.

**Low accuracy?**
→ Add more labeled training data (aim for 1000+ examples, balanced)

---

## 🎓 Project Flow Summary

```
YouTube Video URL
      ↓
[STEP 2] Fetch Comments (YouTube API v3)
      ↓
[STEP 3] Preprocess Text (NLTK cleaning)
      ↓
[STEP 4] Label Data (auto or manual)
      ↓
[STEP 5] Train ML Models (TF-IDF + Classifier)
      ↓
[STEP 6] Predict Hate Speech
      ↓
[STEP 7] View Results on Dashboard
```

---

*Built for Educational Research | Hate Speech Detection NLP Project*
