# Mental Health Risk Detector from Social Media Text

A machine learning project that analyzes social media posts and classifies them into mental health risk levels — **low risk**, **moderate risk**, and **high risk**. The system combines NLP preprocessing, TF-IDF vectorization, and classical classifiers, with an interactive Streamlit web app for real-time and batch predictions.

---

## Problem Statement

Social media platforms generate vast amounts of user-generated text that may contain signals of emotional distress, anxiety, or crisis. Manually screening this content at scale is impractical. This project explores whether traditional NLP and machine learning techniques can automatically flag posts that warrant closer attention, serving as an educational prototype for text-based mental health risk screening.

---

## Features

- **Three-class risk classification** — `low_risk`, `moderate_risk`, and `high_risk`
- **End-to-end ML pipeline** — preprocessing, TF-IDF vectorization, and model training in one workflow
- **Multi-model comparison** — Logistic Regression, Multinomial Naive Bayes, and Linear SVM evaluated side by side
- **Interactive Streamlit app** — single-text and batch CSV prediction modes
- **Confidence scores & probability charts** — gauge and bar charts for class probabilities
- **Keyword highlighting** — surfaces influential terms driving each prediction
- **Model performance dashboard** — comparison table, metrics chart, and confusion matrix
- **Prediction history** — tracks the last five predictions in the current session
- **Exportable results** — download prediction reports (JSON) and batch results (CSV)
- **Exploratory analysis notebook** — EDA with class distribution, word clouds, and ROC curves

---

## Dataset

| Property | Details |
|---|---|
| **Default dataset** | `dataset/reddit_mental_health_demo.csv` |
| **Rows** | 5,400 (1,800 per class) |
| **Columns** | `text` (social media post), `label` (risk class) |
| **Classes** | `low_risk`, `moderate_risk`, `high_risk` |
| **Source** | Synthetic demo dataset for local development |

The included demo dataset is intentionally noisy and overlapping so evaluation metrics remain realistic. You can regenerate it with:

```bash
python generate_dataset.py
```

For production-style experiments, replace it with the [Reddit Mental Health Dataset on Kaggle](https://www.kaggle.com) and place the CSV in the `dataset/` folder. If your CSV uses different column names, pass them to `train.py` with `--text-column` and `--label-column`.

---

## Tech Stack

| Category | Tools |
|---|---|
| **Language** | Python 3 |
| **Data & ML** | pandas, NumPy, scikit-learn |
| **NLP** | NLTK (tokenization, stopwords, lemmatization) |
| **Visualization** | Matplotlib, Seaborn, Plotly |
| **Web App** | Streamlit |
| **Analysis** | Jupyter Notebook |
| **Model Persistence** | pickle |

---

## ML Pipeline

The project follows a standard text-classification pipeline in three stages:

```
Raw Text  →  Preprocessing  →  TF-IDF Vectorization  →  Classification
```

### 1. Preprocessing

Each post is cleaned before training or inference:

1. Convert to lowercase
2. Remove punctuation
3. Tokenize into words
4. Remove English stopwords
5. Lemmatize tokens to root forms

This logic lives in `preprocess.py` and is shared by `train.py`, `app.py`, and the analysis notebook.

### 2. Vectorization

Cleaned text is converted into numerical features using **TF-IDF** (Term Frequency–Inverse Document Frequency):

- Up to **12,000** features
- **Unigrams and bigrams** (`ngram_range=(1, 2)`)
- `min_df=2`, `max_df=0.95` to filter rare and overly common terms

### 3. Classification

Three classifiers are trained and compared on an 80/20 stratified train–test split:

| Model | Configuration |
|---|---|
| **Logistic Regression** | `max_iter=2000`, balanced class weights |
| **Multinomial Naive Bayes** | Default parameters |
| **Linear SVM** | Linear kernel, balanced class weights, calibrated probabilities |

The model with the highest **weighted F1-score** on the test set is saved to `models/best_model.pkl`.

---

## Model Performance

Results on the held-out test set (20% split, `random_state=42`):

| Model | Accuracy | F1-Score |
|---|---|---|
| Logistic Regression | 89.7% | 89.7% |
| Multinomial Naive Bayes | 89.7% | 89.7% |
| SVM | 89.7% | 89.7% |

**Best model:** Logistic Regression (selected by F1-score)

> Metrics are stored in `models/model_metrics.json` and `models/model_comparison.csv` after each training run. Re-run `train.py` to refresh these values if you change the dataset.

---

## How to Run

### Prerequisites

- Python 3.10 or later
- pip

### Step 1 — Clone or download the project

```bash
cd "Mental Health Risk Detector from Social Media Text"
```

### Step 2 — Create and activate a virtual environment (recommended)

**Windows (PowerShell):**

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python -m venv .venv
source .venv/bin/activate
```

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

NLTK corpora (`stopwords`, `wordnet`) are downloaded automatically on first use.

### Step 4 — Prepare the dataset

The demo dataset is already included. To regenerate it:

```bash
python generate_dataset.py
```

Or place your own CSV in `dataset/` with `text` and `label` columns.

### Step 5 — Train the models

```bash
python train.py --dataset dataset/reddit_mental_health_demo.csv
```

Custom columns example:

```bash
python train.py --dataset dataset/your_file.csv --text-column post --label-column risk
```

Training outputs:

- `models/best_model.pkl` — best classifier artifact
- `models/model_comparison.csv` — side-by-side metrics
- `models/model_metrics.json` — full evaluation details

### Step 6 — Launch the Streamlit app

```bash
streamlit run app.py
```

Open the URL shown in the terminal (typically `http://localhost:8501`). Paste text or upload a CSV with a `text` column to get predictions.

### Step 7 — (Optional) Run exploratory analysis

Open and run all cells in `mental_health_analysis.ipynb` for EDA, word clouds, confusion matrices, and ROC-AUC curves.

---

## Project Structure

```
Mental Health Risk Detector from Social Media Text/
├── app.py                          # Streamlit web application
├── train.py                        # Model training and evaluation
├── preprocess.py                   # Text preprocessing utilities
├── generate_dataset.py             # Synthetic dataset generator
├── mental_health_analysis.ipynb    # EDA and visualization notebook
├── requirements.txt                # Python dependencies
├── dataset/
│   └── reddit_mental_health_demo.csv
└── models/
    ├── best_model.pkl              # Saved best model (after training)
    ├── model_comparison.csv        # Model metrics comparison
    └── model_metrics.json          # Detailed evaluation results
```

---

## Screenshots

> Add screenshots of the app and notebook outputs here after running the project locally.

| Screenshot | Description |
|---|---|
| ![App Home](docs/screenshots/app-home.png) | Streamlit app — single prediction view |
| ![Batch Prediction](docs/screenshots/batch-prediction.png) | Batch CSV upload and results |
| ![Model Dashboard](docs/screenshots/model-dashboard.png) | Model performance comparison |
| ![EDA Notebook](docs/screenshots/eda-notebook.png) | Exploratory data analysis notebook |

*Placeholder paths — replace with your own screenshots in a `docs/screenshots/` folder.*

Author
Vinay Gopalam

GitHub: https://github.com/Vinaygopalam

Live Demo
https://mental-health-risk-detector-8kqr.onrender.com/

---

## Disclaimer

**This project is for educational and research purposes only.**

It is **not** a medical device, diagnostic tool, or substitute for professional mental health care. Predictions are based on pattern matching in text and may be inaccurate, biased, or misleading. Do not use this system to make clinical decisions, screen individuals without consent, or replace qualified mental health professionals.

If you or someone you know is in crisis, please contact a licensed mental health provider or a local emergency helpline immediately.

---

## License

This project is intended for learning and demonstration. Review dataset licenses separately if you use third-party data sources such as Kaggle.
