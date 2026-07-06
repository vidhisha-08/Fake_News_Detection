"""
=============================================================
  FAKE NEWS DETECTOR
  • Improved dark UI with sidebar navigation
  • Detailed verdict reasoning panel
  • MySQL persistence
  • OCR image input (optional)
=============================================================
  pip install scikit-learn matplotlib pillow mysql-connector-python
  OCR (optional, pure pip — no binary needed):
    pip install easyocr              ← recommended
    pip install pillow pytesseract   ← alternative (needs Tesseract binary)
=============================================================
"""

import os, re, pickle, threading, warnings
import tkinter as tk
from tkinter import ttk, scrolledtext, filedialog, messagebox
from datetime import datetime

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np

try:
    import mysql.connector
    from mysql.connector import Error as MySQLError
    MYSQL_AVAILABLE = True
except ImportError:
    MYSQL_AVAILABLE = False
    MySQLError = Exception

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

# OCR — three tiers (all pure-pip, no binary needed for easyocr)
#   Tier 1: easyocr  (pip install easyocr)         ← recommended, no binary
#   Tier 2: pytesseract (needs Tesseract binary)
#   Tier 3: neither  → button shows install hint
try:
    import easyocr as _easyocr
    from PIL import Image as _PilImage
    _ocr_reader = None          # lazy-init on first use (slow to load)
    OCR_ENGINE  = "easyocr"
    OCR_AVAILABLE = True
except ImportError:
    try:
        import pytesseract
        from PIL import Image as _PilImage
        OCR_ENGINE    = "tesseract"
        OCR_AVAILABLE = True
    except ImportError:
        OCR_ENGINE    = "none"
        OCR_AVAILABLE = False

# ─────────────────────────────────────────────────────────────
#  MYSQL CONFIG  ← edit
# ─────────────────────────────────────────────────────────────
DB_CONFIG = {
    "host":     "localhost",
    "port":     3306,
    "user":     "root",
    "password": "Ganesh@05",
    "database": "fakenews_db",
}

# ─────────────────────────────────────────────────────────────
#  PATHS
# ─────────────────────────────────────────────────────────────
BASE     = os.path.dirname(os.path.abspath(__file__))
MODEL_P  = os.path.join(BASE, "model_v2.pkl")
TFIDF_P  = os.path.join(BASE, "tfidf_v2.pkl")
NB_P     = os.path.join(BASE, "nb_v2.pkl")
STATS_P  = os.path.join(BASE, "label_stats_v2.pkl")

# ─────────────────────────────────────────────────────────────
#  DESIGN TOKENS
# ─────────────────────────────────────────────────────────────
# Palette
C_BG        = "#0D1117"   # page background
C_SURFACE   = "#161B22"   # card / sidebar
C_SURFACE2  = "#21262D"   # input fields, table rows
C_BORDER    = "#30363D"   # subtle borders
C_ACCENT    = "#58A6FF"   # blue – primary action
C_REAL      = "#3FB950"   # green – real
C_FAKE      = "#F85149"   # red  – fake
C_WARN      = "#D29922"   # amber – warning / neutral
C_TEXT      = "#E6EDF3"   # primary text
C_TEXT2     = "#8B949E"   # secondary text
C_TEXT3     = "#484F58"   # placeholder / disabled

# Fonts
FH  = ("Segoe UI", 22, "bold")
FS  = ("Segoe UI", 13, "bold")
FB  = ("Segoe UI", 11)
FM  = ("Segoe UI", 10)
FMB = ("Segoe UI", 10, "bold")
FT  = ("Courier New", 10)
FBB = ("Segoe UI", 36, "bold")

# ─────────────────────────────────────────────────────────────
#  NLP HELPERS
# ─────────────────────────────────────────────────────────────
STOPWORDS = set(
    "i me my myself we our ours ourselves you your yours yourself he him his "
    "himself she her hers herself it its itself they them their theirs themselves "
    "what which who whom this that these those am is are was were be been being "
    "have has had having do does did doing a an the and but if or because as "
    "until while of at by for with about against between into through during "
    "before after above below to from up down in out on off over under again "
    "further then once here there when where why how all both each few more most "
    "other some such no nor not only own same so than too very just now will "
    "said would could should may might shall can cannot dont doesnt didnt wasnt "
    "werent havent hadnt wont wouldnt couldnt shouldnt its thats ll ve re".split()
)

def preprocess(text: str) -> str:
    if not isinstance(text, str): return ""
    text = re.sub(r"http\S+|www\S+", " ", text.lower())
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return " ".join(w for w in text.split() if w not in STOPWORDS and len(w) > 2)

# Expanded sentiment lexicons
POS = set(
    "good great excellent amazing wonderful brilliant outstanding fantastic "
    "superb positive confirmed verified accurate correct proven true official "
    "legitimate authentic reliable credible factual real valid trustworthy "
    "accurate informed transparent objective balanced".split()
)
NEG = set(
    "bad terrible awful horrible fake false wrong lie lies fraud hoax "
    "misleading exaggerated distorted biased manipulated conspiracy debunked "
    "unverified mislead propaganda clickbait sensational fabricated invented "
    "deceptive dishonest corrupted illegitimate untrustworthy absurd".split()
)

def sentiment(text: str):
    words = text.lower().split()
    pos   = sum(1 for w in words if w in POS)
    neg   = sum(1 for w in words if w in NEG)
    t     = pos + neg or 1
    s     = (pos - neg) / t
    if   s >  0.1: return "Positive ↑", s,  C_REAL
    elif s < -0.1: return "Negative ↓", s,  C_FAKE
    else:          return "Neutral  →", s,  C_WARN

# Readability — approximate Flesch–Kincaid grade
def readability(text: str) -> tuple:
    sentences = max(1, len(re.findall(r"[.!?]+", text)))
    words     = text.split()
    if not words: return 0, "—"
    syllables = sum(max(1, len(re.findall(r"[aeiou]", w.lower()))) for w in words)
    score     = 206.835 - 1.015*(len(words)/sentences) - 84.6*(syllables/len(words))
    score     = max(0, min(100, score))
    if   score >= 70: level = "Easy"
    elif score >= 50: level = "Standard"
    else:             level = "Complex"
    return round(score, 1), level

# Sensationalism score — ALL CAPS words, exclamation marks, clickbait phrases
CLICKBAIT = re.compile(
    r"\b(shocking|breaking|must.?see|unbelievable|you won't believe|"
    r"secret|exposed|banned|they don't want|wake up|share before|deleted|"
    r"censored|urgent|exclusive|bombshell)\b", re.I
)
def sensationalism(text: str) -> tuple:
    words     = text.split()
    caps_pct  = sum(1 for w in words if w.isupper() and len(w) > 2) / max(1, len(words))
    excl      = text.count("!")
    cb_hits   = len(CLICKBAIT.findall(text))
    score     = min(100, int(caps_pct * 200 + excl * 5 + cb_hits * 15))
    if   score >= 60: level, color = "High",   C_FAKE
    elif score >= 25: level, color = "Medium", C_WARN
    else:             level, color = "Low",    C_REAL
    return score, level, color

# ─────────────────────────────────────────────────────────────
#  MYSQL DATABASE LAYER
# ─────────────────────────────────────────────────────────────
CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS predictions (
    id          INT            AUTO_INCREMENT PRIMARY KEY,
    ts          DATETIME       NOT NULL DEFAULT CURRENT_TIMESTAMP,
    input_txt   TEXT           NOT NULL,
    source      VARCHAR(20)    NOT NULL DEFAULT 'text',
    label       VARCHAR(10)    NOT NULL,
    confidence  FLOAT          NOT NULL,
    sentiment   VARCHAR(30)    NOT NULL,
    sens_score  INT            DEFAULT 0,
    read_score  FLOAT          DEFAULT 0,
    word_count  INT            DEFAULT 0,
    INDEX idx_ts    (ts),
    INDEX idx_label (label)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
"""

# Columns added in v2 — applied via ALTER TABLE if missing
MIGRATIONS = [
    "ALTER TABLE predictions ADD COLUMN sens_score INT DEFAULT 0",
    "ALTER TABLE predictions ADD COLUMN read_score FLOAT DEFAULT 0",
    "ALTER TABLE predictions ADD COLUMN word_count INT DEFAULT 0",
]

class DB:
    def __init__(self, cfg):
        self.cfg = cfg
        self.ok  = False
        self.err = ""
        self._init()

    def _conn(self): return mysql.connector.connect(**self.cfg)

    def _init(self):
        if not MYSQL_AVAILABLE:
            self.err = "mysql-connector-python not installed.\npip install mysql-connector-python"
            return
        try:
            c = self._conn(); cur = c.cursor()
            # Create table (safe if already exists)
            cur.execute(CREATE_TABLE); c.commit()
            # Run migrations — ignore error if column already exists (errno 1060)
            for sql in MIGRATIONS:
                try:
                    cur.execute(sql); c.commit()
                except MySQLError as me:
                    if me.errno != 1060:   # 1060 = Duplicate column name — safe to ignore
                        raise
            cur.close(); c.close(); self.ok = True
        except MySQLError as e:
            self.err = f"MySQL: {e}\nCheck DB_CONFIG in fake_news_app.py"

    def insert(self, txt, src, label, conf, sent, sens, read, wc):
        if not self.ok: return False
        sql = ("INSERT INTO predictions "
               "(input_txt,source,label,confidence,sentiment,sens_score,read_score,word_count) "
               "VALUES (%s,%s,%s,%s,%s,%s,%s,%s)")
        try:
            c = self._conn(); cur = c.cursor()
            cur.execute(sql, (txt[:1000], src, label, round(conf,6), sent, sens, read, wc))
            c.commit(); cur.close(); c.close(); return True
        except MySQLError as e:
            print(f"[DB insert] {e}"); return False

    def recent(self, n=200):
        if not self.ok: return []
        try:
            c = self._conn(); cur = c.cursor()
            cur.execute(
                "SELECT ts,source,label,confidence,sentiment,sens_score,word_count,input_txt "
                "FROM predictions ORDER BY id DESC LIMIT %s", (n,))
            rows = cur.fetchall(); cur.close(); c.close(); return rows
        except MySQLError as e:
            print(f"[DB recent] {e}"); return []

    def agg(self):
        if not self.ok: return 0,0,0,0.0
        try:
            c = self._conn(); cur = c.cursor()
            cur.execute("SELECT COUNT(*), SUM(label='REAL'), SUM(label='FAKE'), AVG(confidence) FROM predictions")
            r = cur.fetchone(); cur.close(); c.close()
            return r if r else (0,0,0,0.0)
        except: return 0,0,0,0.0

    def conf_vals(self):
        if not self.ok: return []
        try:
            c = self._conn(); cur = c.cursor()
            cur.execute("SELECT confidence FROM predictions")
            rows = cur.fetchall(); cur.close(); c.close()
            return [float(r[0]) for r in rows]
        except: return []

    def clear(self):
        if not self.ok: return
        try:
            c = self._conn(); cur = c.cursor()
            cur.execute("DELETE FROM predictions"); c.commit()
            cur.close(); c.close()
        except: pass


# ─────────────────────────────────────────────────────────────
#  MAIN APP
# ─────────────────────────────────────────────────────────────
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Fake News Detector")
        self.geometry("1400x880")
        self.minsize(1200, 760)
        self.configure(bg=C_BG)

        self._load_models()
        self.db   = DB(DB_CONFIG)
        self._cur = None          # current analysis result dict

        if not self.db.ok:
            messagebox.showwarning("MySQL", self.db.err +
                                   "\n\nApp runs but results won't be saved.")

        self._build()

    # ── model loading ──────────────────────────────────────
    def _load_models(self):
        try:
            self.model  = pickle.load(open(MODEL_P, "rb"))
            self.vec    = pickle.load(open(TFIDF_P, "rb"))
            self.nb     = pickle.load(open(NB_P,    "rb")) if os.path.exists(NB_P)    else None
            self.stats  = pickle.load(open(STATS_P, "rb")) if os.path.exists(STATS_P) else {}
            self.explainer = None
            self.ok = True
        except FileNotFoundError as e:
            messagebox.showerror("Model missing", f"{e}\nRun train_model.py first.")
            self.ok = False
            self.model = self.vec = self.nb = None
            self.stats = {}; self.explainer = None

    # ────────────────────────────────────────────────────────
    #  LAYOUT  :  sidebar  |  main content
    # ────────────────────────────────────────────────────────
    def _build(self):
        self.rowconfigure(0, weight=1)
        self.columnconfigure(1, weight=1)

        # Sidebar
        self._sidebar = tk.Frame(self, bg=C_SURFACE, width=200)
        self._sidebar.grid(row=0, column=0, sticky="ns")
        self._sidebar.grid_propagate(False)
        self._build_sidebar()

        # Content area (stack of frames, one visible at a time)
        self._content = tk.Frame(self, bg=C_BG)
        self._content.grid(row=0, column=1, sticky="nsew")
        self._content.rowconfigure(0, weight=1)
        self._content.columnconfigure(0, weight=1)

        self._pages = {}

        # Always include predict page first
        pages = ["predict"]

        # Add remaining pages
        pages += ["history", "analytics", "about"]

        # Create frames
        for name in pages:
            f = tk.Frame(self._content, bg=C_BG)
            f.grid(row=0, column=0, sticky="nsew")
            self._pages[name] = f
        print(self._pages.keys())
        self._build_predict_page()
        self._build_history_page()
        self._build_analytics_page()
        self._build_about_page()
        self._show_page("predict")

    # ── SIDEBAR ────────────────────────────────────────────
    NAV = [
    ("predict",   "🔎", "Analyse"),
    ]

    NAV += [
    ("history",   "🕒", "History"),
    ("analytics", "📊", "Analytics"),
    ("about",     "ℹ️",  "About"),
    ]

    def _build_sidebar(self):
        sb = self._sidebar
        # Logo area
        tk.Label(sb, text="📰", font=("Segoe UI", 28), bg=C_SURFACE,
                 fg=C_ACCENT).pack(pady=(28, 2))
        tk.Label(sb, text="Fake News\nDetector", font=("Segoe UI", 11, "bold"),
                 bg=C_SURFACE, fg=C_TEXT, justify="center").pack(pady=(0, 6))
        tk.Label(sb, text="v2.0  ·  WELFake", font=FM,
                 bg=C_SURFACE, fg=C_TEXT3).pack(pady=(0, 20))
        ttk.Separator(sb, orient="horizontal").pack(fill="x", padx=16, pady=4)

        self._nav_btns = {}
        for key, icon, label in self.NAV:
            btn = tk.Button(
                sb, text=f"  {icon}  {label}", anchor="w",
                font=FB, fg=C_TEXT2, bg=C_SURFACE,
                activebackground=C_SURFACE2, activeforeground=C_TEXT,
                relief="flat", bd=0, padx=16, pady=10, cursor="hand2",
                command=lambda k=key: self._show_page(k)
            )
            btn.pack(fill="x", pady=1)
            self._nav_btns[key] = btn

        ttk.Separator(sb, orient="horizontal").pack(fill="x", padx=16, pady=12)

        # DB status badge
        db_txt = "🗄 MySQL ✅" if self.db.ok else "🗄 MySQL ❌"
        db_clr = C_REAL if self.db.ok else C_FAKE
        tk.Label(sb, text=db_txt, font=FM, bg=C_SURFACE, fg=db_clr).pack(pady=2)

        ml_txt = "🤖 Model ✅" if self.ok else "🤖 Model ❌"
        ml_clr = C_REAL if self.ok else C_FAKE
        tk.Label(sb, text=ml_txt, font=FM, bg=C_SURFACE, fg=ml_clr).pack(pady=2)

    def _show_page(self, key):
        self._pages[key].lift()
        for k, btn in self._nav_btns.items():
            if k == key:
                btn.config(fg=C_ACCENT, bg=C_SURFACE2,
                           font=("Segoe UI", 11, "bold"))
            else:
                btn.config(fg=C_TEXT2, bg=C_SURFACE,
                           font=FB)

    # ── helper widgets ─────────────────────────────────────
    def _card(self, parent, **kw):
        f = tk.Frame(parent, bg=C_SURFACE, bd=0, **kw)
        return f

    def _label(self, parent, text, font=FB, fg=C_TEXT, **kw):
        return tk.Label(parent, text=text, font=font, fg=fg,
                        bg=parent.cget("bg"), **kw)

    def _btn_primary(self, parent, text, cmd):
        return tk.Button(parent, text=text, command=cmd,
                         font=FMB, fg="white", bg=C_ACCENT,
                         activebackground="#79C0FF", activeforeground="white",
                         relief="flat", padx=18, pady=9, cursor="hand2")

    def _btn_ghost(self, parent, text, cmd):
        return tk.Button(parent, text=text, command=cmd,
                         font=FM, fg=C_TEXT2, bg=C_SURFACE2,
                         activebackground=C_BORDER, activeforeground=C_TEXT,
                         relief="flat", padx=12, pady=7, cursor="hand2")

    def _section_title(self, parent, text):
        row = tk.Frame(parent, bg=parent.cget("bg"))
        row.pack(fill="x", pady=(14, 4))
        tk.Label(row, text=text, font=FS, fg=C_TEXT,
                 bg=parent.cget("bg")).pack(side="left")
        tk.Frame(row, bg=C_BORDER, height=1).pack(
            side="left", fill="x", expand=True, padx=(10, 0), pady=6)
        return row

    # ════════════════════════════════════════════════════════
    #  PAGE 1 — PREDICT
    # ════════════════════════════════════════════════════════
    def _build_predict_page(self):
        p = self._pages["predict"]
        p.columnconfigure(0, weight=3)
        p.columnconfigure(1, weight=2)
        p.rowconfigure(0, weight=1)

        # ── Left column ──────────────────────────────────
        left = tk.Frame(p, bg=C_BG)
        left.grid(row=0, column=0, sticky="nsew", padx=(18, 8), pady=18)
        left.rowconfigure(1, weight=1)
        left.columnconfigure(0, weight=1)

        # Header row
        hdr = tk.Frame(left, bg=C_BG)
        hdr.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        tk.Label(hdr, text="Analyse Article", font=FH,
                 fg=C_TEXT, bg=C_BG).pack(side="left")
        # Model selector
        mf = tk.Frame(hdr, bg=C_BG)
        mf.pack(side="right")
        tk.Label(mf, text="Model:", font=FM, fg=C_TEXT2, bg=C_BG).pack(side="left", padx=(0,6))
        self.model_var = tk.StringVar(value="Logistic Regression")
        for m in ("Logistic Regression", "Naive Bayes"):
            tk.Radiobutton(mf, text=m, variable=self.model_var, value=m,
                           font=FM, fg=C_TEXT, bg=C_BG, selectcolor=C_SURFACE2,
                           activebackground=C_BG).pack(side="left", padx=6)

        # Text input area
        input_card = self._card(left)
        input_card.grid(row=1, column=0, sticky="nsew")
        input_card.rowconfigure(0, weight=1)
        input_card.columnconfigure(0, weight=1)

        self.txt = scrolledtext.ScrolledText(
            input_card, wrap="word", font=("Segoe UI", 11),
            bg=C_SURFACE2, fg=C_TEXT, insertbackground=C_TEXT,
            relief="flat", bd=0, padx=14, pady=14,
            selectbackground=C_ACCENT
        )
        self.txt.grid(row=0, column=0, sticky="nsew", padx=2, pady=2)
        self.txt.insert("1.0", "Paste the news article here…")
        self.txt.config(fg=C_TEXT3)

        def _focus_in(e):
            if self.txt.get("1.0","end").strip() == "Paste the news article here…":
                self.txt.delete("1.0","end"); self.txt.config(fg=C_TEXT)
        def _focus_out(e):
            if not self.txt.get("1.0","end").strip():
                self.txt.insert("1.0","Paste the news article here…"); self.txt.config(fg=C_TEXT3)
        self.txt.bind("<FocusIn>", _focus_in)
        self.txt.bind("<FocusOut>", _focus_out)

        # Buttons
        btn_row = tk.Frame(left, bg=C_BG)
        btn_row.grid(row=2, column=0, sticky="ew", pady=(10, 0))
        self._btn_primary(btn_row, "🔍  Analyse Article", self._analyse).pack(side="left", padx=(0,8))
        self._btn_ghost(btn_row,   "🖼  From Image",    self._from_image).pack(side="left", padx=(0,8))
        self._btn_ghost(btn_row,   "🗑  Clear",          self._clear).pack(side="left")

        # OCR status label
        self.ocr_lbl = tk.Label(left, text="", font=FM, fg=C_TEXT2, bg=C_BG,
                                 wraplength=500, justify="left")
        self.ocr_lbl.grid(row=3, column=0, sticky="w", pady=(4,0))

        # ── Right column ──────────────────────────────────
        right = tk.Frame(p, bg=C_BG)
        right.grid(row=0, column=1, sticky="nsew", padx=(8, 18), pady=18)
        right.columnconfigure(0, weight=1)

        # Verdict banner
        self.verdict_card = self._card(right)
        self.verdict_card.pack(fill="x", pady=(0, 10))

        self.v_emoji  = tk.Label(self.verdict_card, text="⏳", font=("Segoe UI",44),
                                  fg=C_TEXT3, bg=C_SURFACE)
        self.v_emoji.pack(pady=(20, 4))
        self.v_label  = tk.Label(self.verdict_card, text="Awaiting input",
                                  font=("Segoe UI", 26, "bold"), fg=C_TEXT3, bg=C_SURFACE)
        self.v_label.pack()
        self.v_conf   = tk.Label(self.verdict_card, text="", font=FB, fg=C_TEXT2, bg=C_SURFACE)
        self.v_conf.pack(pady=(2,4))

        # Confidence bar
        self.v_bar_bg = tk.Canvas(self.verdict_card, height=10, bg=C_SURFACE2,
                                   highlightthickness=0)
        self.v_bar_bg.pack(fill="x", padx=20, pady=(0,20))

        # Metrics strip  (4 mini cards)
        strip = tk.Frame(right, bg=C_BG)
        strip.pack(fill="x", pady=(0, 10))
        strip.columnconfigure((0,1,2,3), weight=1)

        self._metrics = {}
        for col, (key, title) in enumerate([
            ("sentiment", "Sentiment"),
            ("sensational","Sensational"),
            ("readability","Readability"),
            ("word_count", "Words"),
        ]):
            mc = self._card(strip)
            mc.grid(row=0, column=col, padx=3, sticky="nsew")
            tk.Label(mc, text=title, font=FM, fg=C_TEXT3, bg=C_SURFACE).pack(pady=(10,2))
            lbl = tk.Label(mc, text="—", font=FMB, fg=C_TEXT2, bg=C_SURFACE)
            lbl.pack(pady=(0,10))
            self._metrics[key] = lbl

        # Reasoning panel
        self.reason_card = self._card(right)
        self.reason_card.pack(fill="both", expand=True)

        tk.Label(self.reason_card, text="🧠  Why is it Real / Fake?",
                 font=FS, fg=C_TEXT, bg=C_SURFACE).pack(anchor="w", padx=16, pady=(14,4))

        self.reason_box = scrolledtext.ScrolledText(
            self.reason_card, wrap="word", font=("Segoe UI", 10),
            bg=C_SURFACE2, fg=C_TEXT, relief="flat", bd=0,
            padx=12, pady=10, state="disabled", height=10
        )
        self.reason_box.pack(fill="both", expand=True, padx=8, pady=(0,12))
        # Text tags for colouring inline
        self.reason_box.tag_config("green",  foreground=C_REAL)
        self.reason_box.tag_config("red",    foreground=C_FAKE)
        self.reason_box.tag_config("yellow", foreground=C_WARN)
        self.reason_box.tag_config("blue",   foreground=C_ACCENT)
        self.reason_box.tag_config("bold",   font=("Segoe UI", 10, "bold"))
        self.reason_box.tag_config("dim",    foreground=C_TEXT2)

    
    # ════════════════════════════════════════════════════════
    #  PAGE 3 — HISTORY
    # ════════════════════════════════════════════════════════
    def _build_history_page(self):
        p = self._pages["history"]
        p.rowconfigure(1, weight=1)
        p.columnconfigure(0, weight=1)

        hdr = tk.Frame(p, bg=C_BG)
        hdr.grid(row=0, column=0, sticky="ew", padx=20, pady=(18,8))
        tk.Label(hdr, text="Prediction History", font=FH, fg=C_TEXT, bg=C_BG).pack(side="left")
        self._btn_ghost(hdr, "🔄 Refresh",  self._refresh_history).pack(side="right", padx=4)
        self._btn_ghost(hdr, "🗑 Clear All", self._clear_history).pack(side="right", padx=4)

        cols = ("Time","Source","Verdict","Confidence","Sentiment","Sensational","Words","Preview")
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Custom.Treeview",
                        background=C_SURFACE2, foreground=C_TEXT,
                        fieldbackground=C_SURFACE2, rowheight=28, font=FB)
        style.configure("Custom.Treeview.Heading",
                        background=C_SURFACE, foreground=C_TEXT2,
                        font=FMB, relief="flat")
        style.map("Custom.Treeview", background=[("selected", C_ACCENT)])

        self.tree = ttk.Treeview(p, columns=cols, show="headings",
                                  style="Custom.Treeview")
        for col, w in zip(cols, [145,70,80,105,110,100,60,500]):
            self.tree.heading(col, text=col)
            self.tree.column(col, width=w, anchor="center" if w<200 else "w")
        self.tree.tag_configure("REAL", foreground=C_REAL)
        self.tree.tag_configure("FAKE", foreground=C_FAKE)

        sb = ttk.Scrollbar(p, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.grid(row=1, column=0, sticky="nsew", padx=(20,0), pady=4)
        sb.grid(row=1, column=1, sticky="ns", pady=4, padx=(0,8))
        p.columnconfigure(1, weight=0)

        self._refresh_history()

    def _refresh_history(self):
        for r in self.tree.get_children(): self.tree.delete(r)
        for row in self.db.recent(200):
            ts,src,label,conf,sent,sens,wc,txt = row
            preview = str(txt).replace("\n"," ")[:80]
            self.tree.insert("","0",
                values=(ts,src,label,f"{float(conf):.1%}",sent,sens,wc,preview),
                tags=(label,))

    def _clear_history(self):
        if messagebox.askyesno("Clear","Delete ALL records from MySQL?"):
            self.db.clear(); self._refresh_history()

    # ════════════════════════════════════════════════════════
    #  PAGE 4 — ANALYTICS
    # ════════════════════════════════════════════════════════
    def _build_analytics_page(self):
        p = self._pages["analytics"]
        p.rowconfigure(1, weight=1)
        p.columnconfigure(0, weight=1)

        hdr = tk.Frame(p, bg=C_BG)
        hdr.grid(row=0, column=0, sticky="ew", padx=20, pady=(18,8))
        tk.Label(hdr, text="Analytics Dashboard", font=FH, fg=C_TEXT, bg=C_BG).pack(side="left")
        self._btn_ghost(hdr, "🔄 Refresh", self._draw_analytics).pack(side="right")

        self.analytics_frame = tk.Frame(p, bg=C_BG)
        self.analytics_frame.grid(row=1, column=0, sticky="nsew", padx=20, pady=(0,18))
        self._draw_analytics()

    def _draw_analytics(self):
        for w in self.analytics_frame.winfo_children(): w.destroy()

        sd              = self.stats
        total,rc,fc,_   = self.db.agg()
        confs           = self.db.conf_vals()

        fig, axes = plt.subplots(2, 2, figsize=(13, 7))
        fig.patch.set_facecolor(C_BG)
        for ax in axes.flat:
            ax.set_facecolor(C_SURFACE)
            ax.tick_params(colors=C_TEXT)
            for sp in ax.spines.values(): sp.set_color(C_BORDER)

        def fmt(ax, title):
            ax.set_title(title, color=C_TEXT, fontsize=11, pad=8)

        # 1) Training distribution
        ax = axes[0][0]
        if sd:
            vals = [sd.get("fake_count",0), sd.get("real_count",0)]
            bars = ax.bar(["Fake","Real"], vals,
                          color=[C_FAKE, C_REAL], edgecolor="none", width=0.5)
            for bar,v in zip(bars,vals):
                ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()*1.02,
                        f"{v:,}", ha="center", color=C_TEXT, fontsize=9)
        fmt(ax, "WELFake — Training Set"); ax.set_ylabel("Articles",color=C_TEXT2)

        # 2) Model scores
        ax = axes[0][1]
        if sd:
            cats = ["LR Acc","LR F1","NB Acc","NB F1"]
            vals = [sd.get("lr_acc",0), sd.get("lr_f1",0),
                    sd.get("nb_acc",0), sd.get("nb_f1",0)]
            clrs = [C_ACCENT,C_ACCENT,"#FF9800","#FF9800"]
            bars = ax.bar(cats, vals, color=clrs, edgecolor="none", width=0.5)
            for bar,v in zip(bars,vals):
                ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
                        f"{v:.3f}", ha="center", color=C_TEXT, fontsize=9)
            ax.set_ylim(0.7,1.0)
        fmt(ax, "Model Performance Comparison"); ax.set_ylabel("Score",color=C_TEXT2)

        # 3) User predictions pie
        ax = axes[1][0]
        if total and int(total)>0:
            ax.pie([fc or 0, rc or 0], labels=["Fake","Real"],
                   colors=[C_FAKE, C_REAL], autopct="%1.1f%%", startangle=90,
                   textprops={"color": C_TEXT}, wedgeprops={"edgecolor":"none"})
            fmt(ax, f"Your Predictions  (n={int(total)})")
        else:
            ax.text(0.5,0.5,"No predictions yet",ha="center",va="center",
                    color=C_TEXT2, transform=ax.transAxes)
            fmt(ax, "Your Predictions")

        # 4) Confidence histogram
        ax = axes[1][1]
        if confs:
            ax.hist(confs, bins=20, color=C_ACCENT, edgecolor="none", alpha=0.85)
            m = float(np.mean(confs))
            ax.axvline(m, color=C_WARN, linestyle="--", linewidth=1.5,
                       label=f"Mean {m:.1%}")
            ax.legend(facecolor=C_SURFACE, labelcolor=C_TEXT, fontsize=9)
            ax.set_xlabel("Confidence",color=C_TEXT2)
        else:
            ax.text(0.5,0.5,"No predictions yet",ha="center",va="center",
                    color=C_TEXT2, transform=ax.transAxes)
        fmt(ax, "Confidence Distribution")

        plt.tight_layout(pad=2.5)
        canvas = FigureCanvasTkAgg(fig, master=self.analytics_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)

    # ════════════════════════════════════════════════════════
    #  PAGE 5 — ABOUT
    # ════════════════════════════════════════════════════════
    def _build_about_page(self):
        p = self._pages["about"]
        outer = tk.Frame(p, bg=C_BG)
        outer.pack(fill="both", expand=True, padx=40, pady=24)

        tk.Label(outer, text="🧠  About Fake News Detector v2.0",
                 font=FH, fg=C_TEXT, bg=C_BG).pack(anchor="w", pady=(0,18))

        sd = self.stats
        sections = [
            ("Dataset",      [
                ("Source",    "WELFake (72,134 labelled news articles)"),
                ("Labels",    f"Fake: {sd.get('fake_count','—'):,}   Real: {sd.get('real_count','—'):,}" if sd else "—"),
                ("Vocabulary",f"{sd.get('vocab_size','—'):,} TF-IDF unigram features" if sd else "—"),
            ]),
            ("Model Results",[
                ("LR Accuracy",  f"{sd.get('lr_acc',0):.4f}  ({sd.get('lr_acc',0):.2%})" if sd else "—"),
                ("LR F1-Score",  f"{sd.get('lr_f1',0):.4f}" if sd else "—"),
                ("NB Accuracy",  f"{sd.get('nb_acc',0):.4f}  ({sd.get('nb_acc',0):.2%})" if sd else "—"),
                ("NB F1-Score",  f"{sd.get('nb_f1',0):.4f}" if sd else "—"),
            ]),
            ("System",[
                ("Pipeline",     "CSV → Preprocess → TF-IDF → LR / NB → Predict"),
                ("Sentiment",    "Rule-based POS/NEG lexicon (no NLTK required)"),
                ("Sensationalism","CAPS ratio + exclamation count + clickbait regex"),
                ("Readability",  "Flesch–Kincaid approximation"),
                ("Image input",  "EasyOCR (pip) or Tesseract → OpenCV pre-process → NLP pipeline"),
                ("Database",     f"MySQL · {DB_CONFIG['host']}:{DB_CONFIG['port']} / {DB_CONFIG['database']}"),
                ("DB Status",    "✅ Connected" if self.db.ok else f"❌ {self.db.err.splitlines()[0]}"),
            ]),
        ]

        for sec_title, items in sections:
            tk.Frame(outer, bg=C_BORDER, height=1).pack(fill="x", pady=10)
            tk.Label(outer, text=sec_title, font=FS, fg=C_ACCENT, bg=C_BG).pack(anchor="w", pady=(0,6))
            for k, v in items:
                row = tk.Frame(outer, bg=C_BG)
                row.pack(fill="x", pady=2)
                tk.Label(row, text=f"{k}:", font=FMB, fg=C_TEXT2, bg=C_BG,
                         width=18, anchor="e").pack(side="left")
                tk.Label(row, text=v, font=FB, fg=C_TEXT, bg=C_BG,
                         anchor="w").pack(side="left", padx=10)

    # ════════════════════════════════════════════════════════
    #  PREDICTION LOGIC
    # ════════════════════════════════════════════════════════
    def _analyse(self):
        text = self.txt.get("1.0","end").strip()
        if not text or text == "Paste the news article here…":
            messagebox.showwarning("Empty","Please paste a news article first.")
            return
        # Reset UI
        self.v_emoji.config(text="⏳", fg=C_TEXT3)
        self.v_label.config(text="Analysing…", fg=C_TEXT3)
        self.v_conf.config(text="")
        self._write_reason("")
        threading.Thread(target=self._run, args=(text,"text"), daemon=True).start()

    def _from_image(self):
        if not OCR_AVAILABLE:
            messagebox.showerror(
                "OCR not installed",
                "No OCR engine found.\n\n"
                "Install one of these (pure pip — no binary needed):\n"
                "  pip install easyocr          ← recommended\n"
                "  pip install pillow pytesseract  (also needs Tesseract binary)\n\n"
                "After installing, restart the app."
            )
            return
        path = filedialog.askopenfilename(
            title="Select image",
            filetypes=[("Images","*.png *.jpg *.jpeg *.bmp *.tiff")])
        if not path: return
        self.ocr_lbl.config(text=f"⏳  Loading OCR engine ({OCR_ENGINE})…")
        threading.Thread(target=self._run_ocr, args=(path,), daemon=True).start()

    def _run_ocr(self, path):
        """Extract text from an image using easyocr or pytesseract."""
        try:
            img_pil = _PilImage.open(path).convert("RGB")

            # Optional: OpenCV pre-processing for better accuracy
            img_np = np.array(img_pil)
            if CV2_AVAILABLE:
                gray    = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
                _, proc = cv2.threshold(gray, 0, 255,
                                        cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                img_np  = proc

            # ── Tier 1: easyocr ──────────────────────────────
            if OCR_ENGINE == "easyocr":
                global _ocr_reader
                if _ocr_reader is None:
                    self.after(0, lambda: self.ocr_lbl.config(
                        text="⏳  Initialising EasyOCR (first run may take ~30s)…"))
                    _ocr_reader = _easyocr.Reader(["en"], gpu=False, verbose=False)
                results = _ocr_reader.readtext(img_np, detail=0, paragraph=True)
                text    = " ".join(results).strip()

            # ── Tier 2: pytesseract ──────────────────────────
            elif OCR_ENGINE == "tesseract":
                proc_img = _PilImage.fromarray(img_np) if CV2_AVAILABLE else img_pil
                text     = pytesseract.image_to_string(proc_img).strip()

            else:
                text = ""

            if not text:
                self.after(0, lambda: messagebox.showwarning(
                    "OCR failed",
                    "No text could be extracted from the image.\n"
                    "Try a clearer image with larger text."))
                self.after(0, lambda: self.ocr_lbl.config(text=""))
                return

            preview = text[:200] + ("…" if len(text) > 200 else "")
            self.after(0, lambda p=preview: self.ocr_lbl.config(
                text=f"✅  OCR ({OCR_ENGINE}): {p}"))
            self._run(text, "image")

        except Exception as e:
            err_msg = str(e)
            self.after(0, lambda msg=err_msg: messagebox.showerror("OCR error", msg))
            self.after(0, lambda: self.ocr_lbl.config(text=""))

    def _run(self, text: str, source: str):
        if not self.ok: return

        use_lr   = self.model_var.get() == "Logistic Regression"
        model    = self.model if use_lr else self.nb
        cleaned  = preprocess(text)
        v        = self.vec.transform([cleaned])
        pred     = model.predict(v)[0]
        proba    = model.predict_proba(v)[0]
        conf     = float(proba[pred])
        # v2 model trained with corrected labels:
        #   1 = REAL (credible/factual journalism)
        #   0 = FAKE (partisan/clickbait/misinformation)
        label    = "REAL" if pred == 1 else "FAKE"

        feature_names = self.vec.get_feature_names_out()
        indices = v.nonzero()[1]

        top_words = sorted(
            [(feature_names[i], float(v[0, i])) for i in indices],
            key=lambda x: x[1],
            reverse=True
        )[:8]
        # Extra signals
        sent_label, sent_score, sent_color = sentiment(text)
        sens_score, sens_level, sens_color = sensationalism(text)
        read_score, read_level             = readability(text)
        word_count                         = len(text.split())

        # Build reasoning text
        reason = self._build_reason(
            label, conf, top_words,
            sent_label, sent_score,
            sens_score, sens_level,
            read_score, read_level,
            word_count, text
        )

        # Persist
        self.db.insert(text, source, label, conf, sent_label,
                       sens_score, round(read_score,1), word_count)

        self.after(0, self._update_ui, label, conf, sent_label, sent_color,
           sens_level, sens_color, read_score, read_level,
           word_count, reason, None, None, None)

    def _build_reason(self, label, conf, top_words,
                  sent_label, sent_score,
                  sens_score, sens_level,
                  read_score, read_level,
                  word_count, text):
        """
        Returns a list of (text, tag) tuples for the coloured reason box.
        """
        lines = []
        verdict_tag = "green" if label=="REAL" else "red"
        lines.append((f"VERDICT: {label}  ({conf:.1%} confidence)\n\n", ("bold", verdict_tag)))

        # 1) Confidence interpretation
        if conf >= 0.90:
            lines.append(("① Confidence: ", "bold"))
            lines.append((f"Very high ({conf:.1%}). The model is strongly certain.\n", verdict_tag))
        elif conf >= 0.70:
            lines.append(("① Confidence: ", "bold"))
            lines.append((f"Moderate ({conf:.1%}). The model leans {label} but with some uncertainty.\n", "yellow"))
        else:
            lines.append(("① Confidence: ", "bold"))
            lines.append((f"Low ({conf:.1%}). Treat this result with caution.\n", "yellow"))

        # 2) Important words (TF-IDF based)
        lines.append(("\n② Important words in article: ", "bold"))

        if top_words:
            lines.append((", ".join([w for w, _ in top_words]), "blue"))
        else:
            lines.append(("(none detected)", "dim"))

        lines.append(("\n", None))

        # 3) Sentiment signal
        lines.append(("\n③ Sentiment: ", "bold"))
        s_tag = "green" if sent_score>0.1 else ("red" if sent_score<-0.1 else "yellow")
        if label=="REAL" and sent_score >= 0:
            lines.append((f"{sent_label} — Neutral or positive tone aligns with factual reporting.\n", s_tag))
        elif label=="REAL" and sent_score < 0:
            lines.append((f"{sent_label} — Negative tone, but content pattern still suggests real.\n", "yellow"))
        elif label=="FAKE" and sent_score < 0:
            lines.append((f"{sent_label} — Negative / alarming tone is common in misinformation.\n", "red"))
        else:
            lines.append((f"{sent_label} — Tone alone is not conclusive.\n", "yellow"))

        # 4) Sensationalism
        lines.append(("\n④ Sensationalism: ", "bold"))
        sens_tag = "red" if sens_level=="High" else ("yellow" if sens_level=="Medium" else "green")
        if sens_level == "High":
            lines.append((f"HIGH ({sens_score}/100) — Contains excessive caps, exclamation marks, "
                          f"or clickbait phrases. Real journalism rarely uses these.\n", "red"))
        elif sens_level == "Medium":
            lines.append((f"MEDIUM ({sens_score}/100) — Some sensational language detected. "
                          f"Be cautious.\n", "yellow"))
        else:
            lines.append((f"LOW ({sens_score}/100) — Language is measured and calm, "
                          f"consistent with credible reporting.\n", "green"))

        # 5) Readability
        lines.append(("\n⑤ Readability: ", "bold"))
        if read_level == "Easy":
            lines.append((f"Easy (FK score {read_score}) — Very simple language; "
                          f"may be oversimplified or aimed at emotional impact.\n", "yellow"))
        elif read_level == "Standard":
            lines.append((f"Standard (FK score {read_score}) — Normal journalistic prose.\n", "green"))
        else:
            lines.append((f"Complex (FK score {read_score}) — Academic or technical writing style.\n", "blue"))

        # 6) Length signal
        lines.append(("\n⑥ Article length: ", "bold"))
        if word_count < 60:
            lines.append((f"{word_count} words — Very short. Credible news typically has more context.\n", "yellow"))
        elif word_count < 200:
            lines.append((f"{word_count} words — Brief article. Limited context available.\n", "dim"))
        else:
            lines.append((f"{word_count} words — Sufficient length for detailed analysis.\n", "green"))

        # 7) Overall summary
        lines.append(("\n─────────────────────────────────\n", "dim"))
        lines.append(("\U0001f4cb Summary: ", "bold"))

        # Low-confidence borderline warning
        if conf < 0.65:
            lines.append((
                f"\u26a0\ufe0f  BORDERLINE ({conf:.1%}) — The model is uncertain. "
                f"Neutral factual news (finance, science, sport) is underrepresented "
                f"in WELFake training data. Verify manually.\n\n",
                "yellow"
            ))

        if label == "REAL":
            signals_ok = sum([conf >= 0.70, sens_level in ("Low","Medium"),
                              read_level == "Standard", word_count >= 100])
            strength = ("Strong evidence." if conf >= 0.85
                        else "Moderate confidence — verify with a trusted source."
                        if conf >= 0.65 else "Low confidence — treat with caution.")
            lines.append((
                f"Verdict: REAL  ({conf:.1%} confidence). "
                f"{signals_ok}/4 supporting signals align with real news. {strength}",
                "green"
            ))
        else:
            signals_bad = sum([conf >= 0.70, sens_level == "High",
                               sent_score < -0.1, word_count < 100])
            strength = ("Multiple strong indicators of misinformation." if conf >= 0.85
                        else "Several risk signals — cross-check before sharing."
                        if conf >= 0.65 else "Low confidence — model is uncertain.")
            lines.append((
                f"Verdict: FAKE  ({conf:.1%} confidence). "
                f"{signals_bad}/4 misinformation risk signals detected. {strength}",
                "red"
            ))

        lines.append(("\n\n\u26a0\ufe0f  Note: Trained on WELFake (political/US news). "
                      "Accuracy may vary for science, finance or sports articles.", "dim"))

        return lines

    def _write_reason(self, lines_or_str):
        self.reason_box.config(state="normal")
        self.reason_box.delete("1.0","end")
        if isinstance(lines_or_str, str):
            self.reason_box.insert("end", lines_or_str)
        else:
            for item in lines_or_str:
                text_part, tags = item
                if tags is None:
                    self.reason_box.insert("end", text_part)
                elif isinstance(tags, tuple):
                    self.reason_box.insert("end", text_part, tags)
                else:
                    self.reason_box.insert("end", text_part, (tags,))
        self.reason_box.config(state="disabled")

    def _update_ui(self, label, conf, sent_label, sent_color,
                   sens_level, sens_color, read_score, read_level,
                   word_count, reason, shap_vals, feature_names, vec_text):
        # Verdict
        color = C_REAL if label=="REAL" else C_FAKE
        emoji = "✅" if label=="REAL" else "🚫"
        self.v_emoji.config(text=emoji, fg=color)
        self.v_label.config(text=label,  fg=color)
        self.v_conf.config(text=f"Confidence: {conf:.2%}  |  "
                                f"{'Logistic Regression' if self.model_var.get()=='Logistic Regression' else 'Naive Bayes'}",
                           fg=C_TEXT2)
        # Confidence bar
        self.verdict_card.config(bg=C_SURFACE)
        w = self.v_bar_bg.winfo_width() or 360
        self.v_bar_bg.delete("all")
        self.v_bar_bg.create_rectangle(0,0,w,10, fill=C_SURFACE2, outline="")
        self.v_bar_bg.create_rectangle(0,0,int(w*conf),10, fill=color, outline="")

        # Metrics
        self._metrics["sentiment"].config(text=sent_label.split()[0], fg=sent_color)
        self._metrics["sensational"].config(text=sens_level, fg=sens_color)
        read_c = C_REAL if read_level=="Standard" else C_WARN
        self._metrics["readability"].config(text=f"{read_score} ({read_level})", fg=read_c)
        self._metrics["word_count"].config(text=str(word_count),
                                            fg=C_WARN if word_count < 100 else C_TEXT)

        # Reasoning
        self._write_reason(reason)

        # Refresh data pages
        self._refresh_history()

    # ── Clear ──────────────────────────────────────────────
    def _clear(self):
        self.txt.delete("1.0","end")
        self.txt.insert("1.0","Paste the news article here…")
        self.txt.config(fg=C_TEXT3)
        self.v_emoji.config(text="⏳", fg=C_TEXT3)
        self.v_label.config(text="Awaiting input", fg=C_TEXT3)
        self.v_conf.config(text="")
        self.v_bar_bg.delete("all")
        self.ocr_lbl.config(text="")
        for lbl in self._metrics.values():
            lbl.config(text="—", fg=C_TEXT2)
        self._write_reason("")
        self._cur = None

# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app = App()
    app.mainloop()