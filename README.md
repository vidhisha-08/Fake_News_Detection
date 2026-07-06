# Fake News Detector v2
### WELFake + SHAP + MySQL

A desktop application for fake news detection built using Logistic Regression, TF-IDF, SHAP Explainability, Tkinter, and MySQL.

# Dataset

> **Note:** `WELFake_Dataset.csv` is NOT included in this repository because it exceeds GitHub's 100 MB file size limit.

Download the dataset from:
https://www.kaggle.com/datasets/saurabhshahane/fake-news-classification

After downloading, place `WELFake_Dataset.csv` in the project root directory before retraining the model.

------------------------------

# Quick Start

### Install dependencies

```bash
pip install scikit-learn matplotlib shap pillow mysql-connector-python
```

### Configure MySQL
Follow the setup instructions below.

### Place the following files in the same folder as `fake_news_app.py`

- model_v2.pkl
- tfidf_v2.pkl
- nb_v2.pkl
- label_stats_v2.pkl
- shap_bg_v2.pkl

### Edit `DB_CONFIG` inside `fake_news_app.py`

### Run the application

```bash
python fake_news_app.py
```

### To retrain the model

1. Download `WELFake_Dataset.csv` from the link above.
2. Place it in the project folder.
3. Run

```bash
python train_model_v2.py
```

------------------------------

# Project Files

### Main Application

- `fake_news_app.py` – Tkinter GUI application
- `train_model_v2.py` – Offline training pipeline

### Trained Models

- `model_v2.pkl` – Logistic Regression model (96% accuracy)
- `tfidf_v2.pkl` – TF-IDF Vectorizer (25K features)
- `nb_v2.pkl` – Naive Bayes model
- `label_stats_v2.pkl` – Training statistics
- `shap_bg_v2.pkl` – SHAP background matrix

### Evaluation Plots

```
plots_v2/
├── confusion_matrices.png
├── model_comparison.png
└── label_distribution.png
```

------------------------------

# 🗄 MySQL Setup

Run the following commands:

```sql
CREATE DATABASE fakenews_db;

CREATE USER 'fakenews'@'localhost'
IDENTIFIED BY 'your_password';

GRANT ALL PRIVILEGES
ON fakenews_db.*
TO 'fakenews'@'localhost';

FLUSH PRIVILEGES;
```

Update `DB_CONFIG` inside `fake_news_app.py`

```python
DB_CONFIG = {
    "host": "localhost",
    "port": 3306,
    "user": "fakenews",
    "password": "your_password",
    "database": "fakenews_db",
}
```

The application automatically creates and updates the database table on first launch.

------------------------------

# Database Schema

```sql
CREATE TABLE predictions (
    id INT AUTO_INCREMENT PRIMARY KEY,
    ts DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    input_txt TEXT NOT NULL,
    source VARCHAR(20),
    label VARCHAR(10),
    confidence FLOAT,
    sentiment VARCHAR(30),
    sens_score INT,
    read_score FLOAT,
    word_count INT,
    INDEX idx_ts (ts),
    INDEX idx_label (label)
);
```

------------------------------

# OCR Support (Optional)

Install dependencies

```bash
pip install opencv-python-headless pytesseract pillow
```

Install Tesseract OCR

- Windows: https://github.com/UB-Mannheim/tesseract/wiki
- Ubuntu:

```bash
sudo apt install tesseract-ocr
```

- macOS

```bash
brew install tesseract
```

------------------------------

# Features

### Fake News Analysis

- Predicts **REAL** or **FAKE**
- Confidence score
- Sentiment Analysis
- Sensationalism Score
- Readability Score
- Word Count
- Six-point reasoning panel

------------------------------

### SHAP Explainability

- Waterfall visualization
- Word-level feature importance
- Scrollable feature contribution table

------------------------------

### Prediction History

Stored in MySQL with

- Timestamp
- Input Source
- Prediction
- Confidence
- Sentiment
- Sensationalism
- Word Count

------------------------------

### Analytics Dashboard

Includes

- Dataset Distribution
- Model Comparison
- User Prediction Breakdown
- Confidence Histogram

---

### About Page

Displays

- Model Information
- Performance Statistics
- Database Status

-------------------------------

# Model Performance

Dataset:
**WELFake (72,134 news articles)**

Train/Test Split:
**80 : 20**

## Logistic Regression

- Accuracy: **96.01%**
- Precision: **96.02%**
- Recall: **96.01%**
- F1 Score: **96.01%**

## Naive Bayes

- Accuracy: **86.83%**
- F1 Score: **86.82%**

---------------------------------

# Note

The WELFake dataset primarily contains political and U.S. news articles.

Neutral articles (finance, sports, science, etc.) may receive lower confidence scores (50–65%), which is expected.

------------------------------

# Label Mapping

Original dataset labels

```
0 → REAL Journalism
1 → FAKE / Clickbait
```

The training pipeline flips the labels

```
1 → REAL
0 → FAKE
```

------------------------------

# Dependencies

### Required

- scikit-learn >= 1.3
- numpy
- pandas
- matplotlib
- shap
- mysql-connector-python
- pillow

### Optional

- opencv-python-headless
- pytesseract
- easyocr
