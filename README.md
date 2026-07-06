══════════════════════════════════════════════════════════════
  FAKE NEWS DETECTOR v2  —  WELFake + SHAP + MySQL
══════════════════════════════════════════════════════════════

QUICK START
───────────
  1. pip install scikit-learn matplotlib shap pillow mysql-connector-python
  2. Set up MySQL (see section below)
  3. Place ALL .pkl files in the same folder as fake_news_app.py
  4. Edit DB_CONFIG at the top of fake_news_app.py
  5. python fake_news_app.py

  If you want to retrain from scratch:
  6. Place WELFake_Dataset.csv in the same folder
  7. python train_model_v2.py    (generates new .pkl files)


FILES IN THIS PACKAGE
─────────────────────
  fake_news_app.py        Main Tkinter application
  train_model_v2.py       Offline training pipeline (run once)

  model_v2.pkl            Logistic Regression (balanced, 96% acc)
  tfidf_v2.pkl            TF-IDF vectorizer (25k features)
  nb_v2.pkl               Naive Bayes (comparison, 87% acc)
  label_stats_v2.pkl      Training metrics for the app dashboard
  shap_bg_v2.pkl          500-sample SHAP background matrix

  plots_v2/               Evaluation charts
    confusion_matrices.png
    model_comparison.png
    label_distribution.png


MYSQL SETUP
───────────
  Run these commands in your MySQL shell (e.g. mysql -u root -p):

    CREATE DATABASE fakenews_db;
    CREATE USER 'fakenews'@'localhost' IDENTIFIED BY 'your_password';
    GRANT ALL PRIVILEGES ON fakenews_db.* TO 'fakenews'@'localhost';
    FLUSH PRIVILEGES;

  Then edit DB_CONFIG in fake_news_app.py:

    DB_CONFIG = {
        "host":     "localhost",
        "port":     3306,
        "user":     "fakenews",
        "password": "your_password",     ← change this
        "database": "fakenews_db",
    }

  The app auto-creates the table on first launch.
  If you had an older version: the app auto-migrates (adds new columns).


MYSQL TABLE SCHEMA
──────────────────
  CREATE TABLE predictions (
      id          INT AUTO_INCREMENT PRIMARY KEY,
      ts          DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
      input_txt   TEXT     NOT NULL,
      source      VARCHAR(20),    -- 'text' or 'image'
      label       VARCHAR(10),    -- 'REAL' or 'FAKE'
      confidence  FLOAT,
      sentiment   VARCHAR(30),    -- 'Positive ↑' / 'Negative ↓' / 'Neutral →'
      sens_score  INT,            -- sensationalism 0-100
      read_score  FLOAT,          -- Flesch-Kincaid score
      word_count  INT,
      INDEX idx_ts (ts),
      INDEX idx_label (label)
  );


OPTIONAL: IMAGE / OCR
─────────────────────
  pip install opencv-python-headless pytesseract pillow
  Install Tesseract:
    Windows : https://github.com/UB-Mannheim/tesseract/wiki
    Ubuntu  : sudo apt install tesseract-ocr
    macOS   : brew install tesseract


APP FEATURES
────────────
  🔎 Analyse   — Paste article text or upload an image
                 → Verdict (REAL / FAKE) with confidence bar
                 → 4 metric cards: Sentiment, Sensationalism,
                   Readability, Word Count
                 → 6-point reasoning panel explaining WHY

  🧩 SHAP      — Per-word contribution waterfall chart
                 → Shows which words pushed toward REAL/FAKE
                 → Scrollable feature breakdown table

  🕒 History   — Scrollable MySQL-backed prediction log
                 → Columns: time, source, verdict, confidence,
                   sentiment, sensationalism, word count, preview

  📊 Analytics — Live charts from MySQL data:
                 → Training dataset distribution
                 → Model performance comparison (LR vs NB)
                 → Your prediction breakdown (pie chart)
                 → Confidence distribution histogram

  ℹ️  About    — Model stats, pipeline info, DB status


MODEL RESULTS  (WELFake 72,134 articles, 80/20 split)
──────────────────────────────────────────────────────
  Logistic Regression (balanced)
    Accuracy  : 96.01%
    Precision : 96.02%
    Recall    : 96.01%
    F1-Score  : 96.01%

  Naive Bayes
    Accuracy  : 86.83%
    F1-Score  : 86.82%

  NOTE on borderline predictions:
  WELFake training data is dominated by political/US news.
  Neutral factual articles (finance, science, sports) may
  show lower confidence (50-65%) — this is expected.
  The model is most reliable for clearly sensational/
  clickbait content vs. structured news reporting.


LABEL CONVENTION
────────────────
  WELFake raw labels are counter-intuitive:
    original 0 = Reuters/NYT/AP style = REAL journalism
    original 1 = Partisan/clickbait   = FAKE content

  train_model_v2.py flips them (label_fixed = 1 - label):
    model output 1 = REAL
    model output 0 = FAKE


DEPENDENCIES
────────────
  Required:
    scikit-learn >= 1.3
    matplotlib >= 3.7
    numpy
    pandas
    shap
    mysql-connector-python

  Optional (OCR):
    opencv-python-headless
    pytesseract
    pillow
    Tesseract OCR binary

  Install all:
    pip install scikit-learn matplotlib numpy pandas shap \
                mysql-connector-python pillow \
                opencv-python-headless pytesseract easyocr
