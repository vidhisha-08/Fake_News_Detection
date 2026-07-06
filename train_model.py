"""
=============================================================
  FAKE NEWS DETECTOR — TRAINING PIPELINE  v2
  Dataset : WELFake_Dataset.csv
  Run once (offline) to produce:
      model_v2.pkl        — Logistic Regression (balanced)
      tfidf_v2.pkl        — TF-IDF vectorizer
      nb_v2.pkl           — Naive Bayes (comparison)
      label_stats_v2.pkl  — evaluation metrics for the app
      shap_bg_v2.pkl      — SHAP background sample
      plots_v2/           — evaluation charts
=============================================================
  pip install scikit-learn matplotlib seaborn shap pandas numpy
=============================================================

  LABEL NOTE — WELFake ground truth
  ──────────────────────────────────
  WELFake original labels are counter-intuitive:
    0 = Real journalism (Reuters, NYT, AP)
    1 = Fake/partisan/clickbait content
  We flip them so our model outputs:
    1 = REAL  (credible)
    0 = FAKE  (misinformation)
"""

import os, re, time, pickle, warnings
import pandas as pd
import numpy as np
import scipy.sparse as sp
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

try:
    import shap
    SHAP_OK = True
except ImportError:
    SHAP_OK = False
    print("[WARN] shap not installed — shap_bg_v2.pkl will not be created.")

# ──────────────────────────────────────────────
# PATHS  ← adjust DATASET_PATH if needed
# ──────────────────────────────────────────────
DATASET_PATH = "WELFake_Dataset.csv"   # put in same folder, or give full path
OUT_DIR      = os.path.dirname(os.path.abspath(__file__))
PLOT_DIR     = os.path.join(OUT_DIR, "plots_v2")
os.makedirs(PLOT_DIR, exist_ok=True)

MODEL_P  = os.path.join(OUT_DIR, "model_v2.pkl")
TFIDF_P  = os.path.join(OUT_DIR, "tfidf_v2.pkl")
NB_P     = os.path.join(OUT_DIR, "nb_v2.pkl")
STATS_P  = os.path.join(OUT_DIR, "label_stats_v2.pkl")
SHAP_P   = os.path.join(OUT_DIR, "shap_bg_v2.pkl")

# ──────────────────────────────────────────────
# STEP 1 — LOAD & CLEAN
# ──────────────────────────────────────────────
print("=" * 60)
print("  FAKE NEWS DETECTOR — TRAINING PIPELINE v2")
print("=" * 60)
print("\n[1/6] Loading dataset …")

df = pd.read_csv(DATASET_PATH)
df["title"] = df["title"].fillna("")
df["text"]  = df["text"].fillna("")
df["content"] = df["title"].str.strip() + " " + df["text"].str.strip()
df = df[df["label"].isin([0, 1])].copy()
print(f"      Rows: {len(df):,}  |  Original label counts:")
print(f"      label=0 (REAL journalism): {(df['label']==0).sum():,}")
print(f"      label=1 (FAKE clickbait) : {(df['label']==1).sum():,}")

# Flip labels so: 1=REAL (credible), 0=FAKE (misinformation)
df["label_fixed"] = 1 - df["label"]
print(f"\n      After flip — REAL(1): {(df['label_fixed']==1).sum():,}  "
      f"FAKE(0): {(df['label_fixed']==0).sum():,}")

# ──────────────────────────────────────────────
# STEP 2 — PREPROCESS
# ──────────────────────────────────────────────
print("\n[2/6] Preprocessing text …")

def preprocess(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = re.sub(r"http\S+|www\S+", " ", text.lower())
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return " ".join(w for w in text.split() if len(w) > 2)

t0 = time.time()
df["clean"] = df["content"].apply(preprocess)
df = df[df["clean"].str.strip().ne("")].copy()
print(f"      Done in {time.time()-t0:.1f}s  |  Rows remaining: {len(df):,}")

# ──────────────────────────────────────────────
# STEP 3 — TF-IDF + SPLIT
# ──────────────────────────────────────────────
print("\n[3/6] TF-IDF vectorisation + 80/20 split …")

X_train, X_test, y_train, y_test = train_test_split(
    df["clean"], df["label_fixed"],
    test_size=0.20, random_state=42, stratify=df["label_fixed"]
)

vectorizer = TfidfVectorizer(
    max_features=25_000,
    sublinear_tf=True,
    min_df=3,
)
X_train_v = vectorizer.fit_transform(X_train)
X_test_v  = vectorizer.transform(X_test)
print(f"      Vocabulary: {len(vectorizer.vocabulary_):,}  |  "
      f"Train matrix: {X_train_v.shape}")

# ──────────────────────────────────────────────
# STEP 4 — TRAIN MODELS
# ──────────────────────────────────────────────
print("\n[4/6] Training models …")

print("      → Logistic Regression (class_weight='balanced') …")
t0 = time.time()
lr_model = LogisticRegression(
    max_iter=500, C=1.0, solver="saga",
    class_weight="balanced"
)
lr_model.fit(X_train_v, y_train)
print(f"         Done in {time.time()-t0:.1f}s  |  "
      f"intercept: {lr_model.intercept_[0]:+.3f}")

print("      → Naive Bayes …")
t0 = time.time()
nb_model = MultinomialNB(alpha=0.1)
nb_model.fit(X_train_v, y_train)
print(f"         Done in {time.time()-t0:.1f}s")

# ──────────────────────────────────────────────
# STEP 5 — EVALUATE
# ──────────────────────────────────────────────
print("\n[5/6] Evaluating …")

def evaluate(model, X, y, name):
    preds = model.predict(X)
    acc   = accuracy_score(y, preds)
    prec  = precision_score(y, preds, average="weighted")
    rec   = recall_score(y, preds, average="weighted")
    f1    = f1_score(y, preds, average="weighted")
    cm    = confusion_matrix(y, preds)
    print(f"\n  ── {name} ──────────────────────")
    print(f"     Accuracy  : {acc:.4f}")
    print(f"     Precision : {prec:.4f}")
    print(f"     Recall    : {rec:.4f}")
    print(f"     F1-Score  : {f1:.4f}")
    print(classification_report(y, preds, target_names=["FAKE", "REAL"]))
    return dict(name=name, acc=acc, prec=prec, rec=rec, f1=f1, cm=cm)

lr_res = evaluate(lr_model, X_test_v, y_test, "Logistic Regression")
nb_res = evaluate(nb_model, X_test_v, y_test, "Naive Bayes")

# ──────────────────────────────────────────────
# STEP 6 — SAVE & PLOT
# ──────────────────────────────────────────────
print("\n[6/6] Saving artifacts & generating plots …")

# Models + vectorizer
pickle.dump(lr_model,   open(MODEL_P, "wb"))
pickle.dump(vectorizer, open(TFIDF_P, "wb"))
pickle.dump(nb_model,   open(NB_P,    "wb"))

# Stats dict for the app dashboard
counts = df["label_fixed"].value_counts()
stats  = {
    "fake_count"  : int(counts.get(0, 0)),
    "real_count"  : int(counts.get(1, 0)),
    "total"       : len(df),
    "lr_acc"      : lr_res["acc"],
    "lr_f1"       : lr_res["f1"],
    "nb_acc"      : nb_res["acc"],
    "nb_f1"       : nb_res["f1"],
    "vocab_size"  : len(vectorizer.vocabulary_),
}
pickle.dump(stats, open(STATS_P, "wb"))

# SHAP background (500-sample sparse subset of training data)
if SHAP_OK:
    rng = np.random.default_rng(42)
    idx = rng.choice(X_train_v.shape[0], 500, replace=False)
    bg  = X_train_v[idx]
    pickle.dump(bg, open(SHAP_P, "wb"))
    print(f"      shap_bg_v2.pkl saved  ({bg.shape})")

# ── Plots ──────────────────────────────────────
BG   = "#0D1117"; SRF = "#161B22"; SRF2 = "#21262D"
TXT  = "#E6EDF3"; TXT2 = "#8B949E"
REAL = "#3FB950"; FAKE = "#F85149"; ACC = "#58A6FF"

# Plot A — confusion matrices
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.patch.set_facecolor(BG)
for ax, res in zip(axes, [lr_res, nb_res]):
    ax.set_facecolor(SRF)
    sns.heatmap(res["cm"], annot=True, fmt="d", cmap="Blues",
                xticklabels=["FAKE","REAL"], yticklabels=["FAKE","REAL"],
                ax=ax, cbar=False, linewidths=0.5, linecolor=BG)
    ax.set_title(f"{res['name']}  —  Accuracy: {res['acc']:.4f}",
                 color=TXT, fontsize=12, pad=10)
    ax.set_xlabel("Predicted", color=TXT)
    ax.set_ylabel("Actual",    color=TXT)
    ax.tick_params(colors=TXT)
plt.tight_layout(pad=2)
fig.savefig(os.path.join(PLOT_DIR,"confusion_matrices.png"), dpi=130, bbox_inches="tight")
plt.close()

# Plot B — model performance comparison
fig, ax = plt.subplots(figsize=(10, 5))
fig.patch.set_facecolor(BG); ax.set_facecolor(SRF)
metrics = ["acc", "prec", "rec", "f1"]
labels  = ["Accuracy","Precision","Recall","F1-Score"]
x = np.arange(len(metrics)); w = 0.35
b1 = ax.bar(x-w/2, [lr_res[m] for m in metrics], w, color=ACC,
            label="Logistic Regression", edgecolor="none")
b2 = ax.bar(x+w/2, [nb_res[m] for m in metrics], w, color="#FF9800",
            label="Naive Bayes", edgecolor="none")
for bar, v in list(zip(b1,[lr_res[m] for m in metrics])) + \
              list(zip(b2,[nb_res[m] for m in metrics])):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.003,
            f"{v:.3f}", ha="center", color=TXT, fontsize=9)
ax.set_xticks(x); ax.set_xticklabels(labels, color=TXT)
ax.set_ylim(0.7, 1.0); ax.tick_params(colors=TXT)
ax.legend(facecolor=SRF2, labelcolor=TXT, fontsize=10)
ax.set_title("Model Performance Comparison (v2 — Corrected Labels)",
             color=TXT, fontsize=12)
for sp_obj in ax.spines.values(): sp_obj.set_color("#30363D")
plt.tight_layout()
fig.savefig(os.path.join(PLOT_DIR,"model_comparison.png"), dpi=130, bbox_inches="tight")
plt.close()

# Plot C — dataset distribution
fig, ax = plt.subplots(figsize=(6, 4))
fig.patch.set_facecolor(BG); ax.set_facecolor(SRF)
bars = ax.bar(["FAKE","REAL"],
              [stats["fake_count"], stats["real_count"]],
              color=[FAKE, REAL], edgecolor="none", width=0.5)
for bar, v in zip(bars, [stats["fake_count"], stats["real_count"]]):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+300,
            f"{v:,}", ha="center", color=TXT, fontsize=11)
ax.set_title("WELFake Dataset — Label Distribution", color=TXT, fontsize=12)
ax.set_ylabel("Articles", color=TXT2)
ax.tick_params(colors=TXT)
for sp_obj in ax.spines.values(): sp_obj.set_color("#30363D")
plt.tight_layout()
fig.savefig(os.path.join(PLOT_DIR,"label_distribution.png"), dpi=130, bbox_inches="tight")
plt.close()

# ── Final summary ───────────────────────────────
print("\n" + "=" * 60)
print("  TRAINING COMPLETE!")
print(f"  model_v2.pkl       → {MODEL_P}")
print(f"  tfidf_v2.pkl       → {TFIDF_P}")
print(f"  nb_v2.pkl          → {NB_P}")
print(f"  label_stats_v2.pkl → {STATS_P}")
if SHAP_OK:
    print(f"  shap_bg_v2.pkl     → {SHAP_P}")
print(f"  Plots              → {PLOT_DIR}/")
print()
print(f"  LR  Accuracy: {lr_res['acc']:.4f}  F1: {lr_res['f1']:.4f}")
print(f"  NB  Accuracy: {nb_res['acc']:.4f}  F1: {nb_res['f1']:.4f}")
print("=" * 60)
print("\n  Next step: python fake_news_app.py")