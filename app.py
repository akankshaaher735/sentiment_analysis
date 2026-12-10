"""
SentiGlow AI - Sentiment Analysis Web Application
-------------------------------------------------
Uses two pre-trained files (no retraining, files are never modified):
  * vectorize.pkl  -> TfidfVectorizer (5000 features)
  * sentiment.pkl  -> MultinomialNB classifier (negative / positive)

Preprocessing mirrors how the vectorizer vocabulary was built:
  lowercase -> strip HTML/URLs -> keep letters only -> remove English
  stopwords -> WordNet lemmatization.

Run locally :  python app.py
Render start:  gunicorn app:app   (host/port handled automatically)
"""

import logging
import os
import pickle
import re
import socket

import numpy as np
from flask import Flask, Response, jsonify, request

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VECTORIZER_PATH = os.path.join(BASE_DIR, "vectorize.pkl")
MODEL_PATH = os.path.join(BASE_DIR, "sentiment.pkl")

MAX_CHARS = 5000
# The model is binary (negative / positive). When the model is not confident
# enough (or the text has no known words) the result is shown as Neutral.
NEUTRAL_THRESHOLD = float(os.environ.get("NEUTRAL_THRESHOLD", "0.60"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("sentiglow")

app = Flask(__name__)
app.config["JSON_SORT_KEYS"] = False

# --------------------------------------------------------------------------
# Model loading
# --------------------------------------------------------------------------


def load_pickle(path):
    """Load a pickle file (joblib first, plain pickle as fallback)."""
    try:
        import joblib

        return joblib.load(path)
    except Exception:  # noqa: BLE001
        with open(path, "rb") as fh:
            return pickle.load(fh)


vectorizer = load_pickle(VECTORIZER_PATH)
model = load_pickle(MODEL_PATH)
VOCAB = getattr(vectorizer, "vocabulary_", {}) or {}
try:
    FEATURE_NAMES = np.asarray(vectorizer.get_feature_names_out())
except Exception:  # noqa: BLE001
    FEATURE_NAMES = None
log.info("Loaded vectorizer (%s features) and model (%s)", len(VOCAB), type(model).__name__)
log.info("Model classes: %s", list(getattr(model, "classes_", [])))

# --------------------------------------------------------------------------
# Text preprocessing
# --------------------------------------------------------------------------
# NLTK English stopword list embedded so no download is needed.
STOPWORDS = set(
    """i me my myself we our ours ourselves you you're you've you'll you'd your yours
    yourself yourselves he him his himself she she's her hers herself it it's its
    itself they them their theirs themselves what which who whom this that that'll
    these those am is are was were be been being have has had having do does did
    doing a an the and but if or because as until while of at by for with about
    against between into through during before after above below to from up down in
    out on off over under again further then once here there when where why how all
    any both each few more most other some such no nor not only own same so than too
    very s t can will just don don't should should've now d ll m o re ve y ain aren
    aren't couldn couldn't didn didn't doesn doesn't hadn hadn't hasn hasn't haven
    haven't isn isn't ma mightn mightn't mustn mustn't needn needn't shan shan't
    shouldn shouldn't wasn wasn't weren weren't won won't wouldn wouldn't""".split()
)

HTML_RE = re.compile(r"<[^>]+>")
URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
NON_ALPHA_RE = re.compile(r"[^a-z\s]")
SPACE_RE = re.compile(r"\s+")


def _build_lemmatizer():
    """WordNet lemmatizer (as used for training). Falls back to a light
    vocabulary-aware rule based lemmatizer if WordNet cannot be fetched."""
    try:
        import socket as _socket

        import nltk
        from nltk.stem import WordNetLemmatizer

        nltk_dir = os.environ.get("NLTK_DATA_DIR", "/tmp/nltk_data")
        os.makedirs(nltk_dir, exist_ok=True)
        if nltk_dir not in nltk.data.path:
            nltk.data.path.insert(0, nltk_dir)

        lemmatizer = WordNetLemmatizer()
        try:
            lemmatizer.lemmatize("tests")
        except LookupError:
            old_timeout = _socket.getdefaulttimeout()
            _socket.setdefaulttimeout(20)
            try:
                nltk.download("wordnet", download_dir=nltk_dir, quiet=True)
            finally:
                _socket.setdefaulttimeout(old_timeout)
            lemmatizer = WordNetLemmatizer()
            lemmatizer.lemmatize("tests")  # raises if still unavailable
        log.info("Using NLTK WordNet lemmatizer")
        return lemmatizer.lemmatize
    except Exception as exc:  # noqa: BLE001
        log.warning("WordNet unavailable (%s) - using fallback lemmatizer", exc)
        return _fallback_lemmatize


_SUFFIX_RULES = [
    ("ies", "y"), ("ves", "f"), ("ses", "s"), ("xes", "x"), ("zes", "z"),
    ("ches", "ch"), ("shes", "sh"), ("men", "man"), ("s", ""),
]


def _fallback_lemmatize(word):
    if word in VOCAB:
        return word
    for suffix, repl in _SUFFIX_RULES:
        if word.endswith(suffix) and len(word) > len(suffix) + 1:
            cand = word[: -len(suffix)] + repl
            if cand in VOCAB:
                return cand
    return word


lemmatize = _build_lemmatizer()


def preprocess(text):
    text = text.lower()
    text = HTML_RE.sub(" ", text)
    text = URL_RE.sub(" ", text)
    text = NON_ALPHA_RE.sub(" ", text)
    text = SPACE_RE.sub(" ", text).strip()
    tokens = [t for t in text.split() if t not in STOPWORDS]
    tokens = [lemmatize(t) for t in tokens]
    return " ".join(tokens)


# --------------------------------------------------------------------------
# Prediction
# --------------------------------------------------------------------------
POSITIVE_KEYS = {"positive", "pos", "1", "true", "good"}
NEGATIVE_KEYS = {"negative", "neg", "0", "false", "bad", "-1"}
NEUTRAL_KEYS = {"neutral", "neu", "2"}


def normalize_label(label):
    key = str(label).strip().lower()
    if key in POSITIVE_KEYS:
        return "positive"
    if key in NEGATIVE_KEYS:
        return "negative"
    if key in NEUTRAL_KEYS:
        return "neutral"
    return key


def influential_words(X, class_index_pos, class_index_neg, limit=4):
    """Top words pushing the prediction towards positive / negative
    (works for Naive Bayes style models; silently skipped otherwise)."""
    try:
        if FEATURE_NAMES is None or not hasattr(model, "feature_log_prob_"):
            return [], []
        coo = X.tocoo()
        scored = []
        for col, val in zip(coo.col, coo.data):
            diff = float(
                model.feature_log_prob_[class_index_pos, col]
                - model.feature_log_prob_[class_index_neg, col]
            )
            scored.append((str(FEATURE_NAMES[col]), diff * float(val)))
        pos = [w for w, s in sorted(scored, key=lambda x: -x[1]) if s > 0][:limit]
        neg = [w for w, s in sorted(scored, key=lambda x: x[1]) if s < 0][:limit]
        return pos, neg
    except Exception:  # noqa: BLE001
        return [], []


def analyze(text):
    cleaned = preprocess(text)
    X = vectorizer.transform([cleaned])
    known_words = int(X.nnz)

    classes = list(model.classes_)
    labels = [normalize_label(c) for c in classes]

    if hasattr(model, "predict_proba"):
        proba = np.asarray(model.predict_proba(X)[0], dtype=float)
    else:  # decision-function style fallback
        scores = np.asarray(model.decision_function(X)).ravel()
        if scores.size == 1:
            scores = np.array([-scores[0], scores[0]])
        exp = np.exp(scores - scores.max())
        proba = exp / exp.sum()

    probs = {labels[i]: float(proba[i]) for i in range(len(labels))}
    top_idx = int(np.argmax(proba))
    sentiment = labels[top_idx]
    confidence = float(proba[top_idx])

    # Binary model -> derive "neutral" from low confidence / unknown text.
    if "neutral" not in probs and (confidence < NEUTRAL_THRESHOLD or known_words == 0):
        sentiment = "neutral"
        confidence = 1.0 - abs(probs.get("positive", 0.5) - probs.get("negative", 0.5))
        if known_words == 0:
            confidence = 1.0

    pos_words, neg_words = [], []
    if "positive" in labels and "negative" in labels:
        pos_words, neg_words = influential_words(X, labels.index("positive"), labels.index("negative"))

    return {
        "sentiment": sentiment,
        "confidence": round(confidence * 100, 1),
        "probabilities": {
            "positive": round(probs.get("positive", 0.0) * 100, 1),
            "negative": round(probs.get("negative", 0.0) * 100, 1),
            "neutral": round(probs.get("neutral", 0.0) * 100, 1) if "neutral" in probs else None,
        },
        "known_words": known_words,
        "total_words": len(text.split()),
        "positive_words": pos_words,
        "negative_words": neg_words,
    }


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------
@app.route("/")
def index():
    return Response(PAGE, mimetype="text/html")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or request.form.get("text") or "").strip()
    if not text:
        return jsonify({"error": "Please type or paste some text to analyze."}), 400
    if len(text) > MAX_CHARS:
        return jsonify({"error": f"Text is too long. Please keep it under {MAX_CHARS} characters."}), 400
    try:
        return jsonify(analyze(text))
    except Exception as exc:  # noqa: BLE001
        log.exception("Prediction failed")
        return jsonify({"error": "Something went wrong while analyzing the text.", "detail": str(exc)}), 500


@app.route("/health")
def health():
    return jsonify({"status": "ok", "app": "SentiGlow AI"})


# --------------------------------------------------------------------------
# Front-end (single page, no external build step)
# --------------------------------------------------------------------------
PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SentiGlow AI - Sentiment Analysis</title>
<meta name="description" content="SentiGlow AI analyzes any review, feedback or message and reveals its sentiment instantly.">
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'%3E%3Ctext y='.9em' font-size='90'%3E%E2%9C%A8%3C/text%3E%3C/svg%3E">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&family=Playfair+Display:wght@700;800&display=swap" rel="stylesheet">
<style>
:root{
  --rose:#CB7087;
  --blush:#EDBECA;
  --pink:#FFD6DC;
  --cream:#FFF1E4;
  --coral:#CB7087;
  --ink:#4a1f2d;
  --ink-soft:#8a4a5e;
  --card:rgba(255,241,228,.68);
  --radius:26px;
}
*{box-sizing:border-box;margin:0;padding:0}
html{scroll-behavior:smooth}
body{
  font-family:'Poppins',system-ui,-apple-system,'Segoe UI',Roboto,sans-serif;
  color:var(--ink);
  min-height:100vh;
  background:linear-gradient(125deg,#FFF1E4,#FFD6DC,#EDBECA,#CB7087,#EDBECA,#FFD6DC,#FFF1E4);
  background-size:400% 400%;
  animation:bgShift 18s ease infinite;
  overflow-x:hidden;
  position:relative;
}
@keyframes bgShift{0%{background-position:0% 50%}50%{background-position:100% 50%}100%{background-position:0% 50%}}

/* floating blobs & emojis */
.blob{position:fixed;border-radius:50%;filter:blur(60px);opacity:.55;z-index:0;pointer-events:none;animation:float 14s ease-in-out infinite}
.b1{width:380px;height:380px;background:#FFD6DC;top:-120px;left:-100px}
.b2{width:320px;height:320px;background:#CB7087;bottom:-100px;right:-80px;animation-delay:-5s}
.b3{width:260px;height:260px;background:#EDBECA;top:40%;left:55%;animation-delay:-9s}
@keyframes float{0%,100%{transform:translate(0,0) scale(1)}50%{transform:translate(30px,-40px) scale(1.12)}}
/* twinkling stars, soft lights & shooting stars */
.sky{position:fixed;inset:0;z-index:0;pointer-events:none;overflow:hidden}
.star{position:absolute;width:var(--s);height:var(--s);animation:twinkle var(--d) ease-in-out infinite;animation-delay:var(--dl)}
.star::before,.star::after{content:"";position:absolute;left:50%;top:50%;border-radius:50%;background:var(--c);transform:translate(-50%,-50%);box-shadow:0 0 calc(var(--s)*.9) var(--g)}
.star::before{width:100%;height:14%}
.star::after{width:14%;height:100%}
.dot{position:absolute;width:var(--s);height:var(--s);border-radius:50%;background:var(--c);box-shadow:0 0 calc(var(--s)*3) var(--g);animation:twinkle var(--d) ease-in-out infinite;animation-delay:var(--dl)}
@keyframes twinkle{0%,100%{opacity:.2;transform:scale(.55) rotate(0deg)}50%{opacity:1;transform:scale(1.15) rotate(45deg)}}
.light{position:absolute;width:var(--s);height:var(--s);border-radius:50%;
  background:radial-gradient(circle,rgba(255,255,255,.9) 0%,rgba(255,241,228,.55) 32%,rgba(255,214,220,0) 70%);
  animation:glowPulse var(--d) ease-in-out infinite,drift var(--dr) ease-in-out infinite;animation-delay:var(--dl)}
@keyframes glowPulse{0%,100%{opacity:.25}50%{opacity:.9}}
@keyframes drift{0%,100%{translate:0 0}50%{translate:26px -34px}}
.shoot{position:absolute;width:150px;height:2px;border-radius:2px;opacity:0;
  background:linear-gradient(90deg,#fff,rgba(255,241,228,.7) 35%,rgba(255,214,220,0));
  box-shadow:0 0 10px 2px rgba(255,255,255,.9),0 0 18px rgba(203,112,135,.55);
  animation:shoot var(--d) linear infinite;animation-delay:var(--dl)}
@keyframes shoot{0%{opacity:0;transform:translate(0,0) rotate(-35deg)}4%{opacity:1}22%{opacity:0;transform:translate(-460px,322px) rotate(-35deg)}100%{opacity:0;transform:translate(-460px,322px) rotate(-35deg)}}

.wrap{position:relative;z-index:1;max-width:980px;margin:0 auto;padding:34px 18px 60px}

/* header */
header{text-align:center;margin-bottom:28px}
.logo-gif{width:92px;height:92px;object-fit:contain;filter:drop-shadow(0 8px 18px rgba(203,112,135,.55));animation:bob 3s ease-in-out infinite}
.logo-fallback{font-size:72px;display:none;animation:bob 3s ease-in-out infinite}
@keyframes bob{0%,100%{transform:translateY(0)}50%{transform:translateY(-10px)}}
h1{
  font-family:'Playfair Display',Georgia,serif;
  font-size:clamp(2.4rem,7vw,4.3rem);
  font-weight:800;letter-spacing:.5px;line-height:1.1;margin-top:4px;
  background:linear-gradient(90deg,#CB7087,#7d3349,#CB7087);
  background-size:200% auto;animation:shine 5s linear infinite;
  -webkit-background-clip:text;background-clip:text;color:transparent;
  text-shadow:none;
  filter:drop-shadow(0 0 16px rgba(255,241,228,.95)) drop-shadow(0 4px 20px rgba(203,112,135,.45));
}
h1 .ai{
  background:linear-gradient(90deg,#4a1f2d,#CB7087,#4a1f2d);
  background-size:200% auto;
  -webkit-background-clip:text;background-clip:text;color:transparent;
  animation:shine 3.5s linear infinite;
}
@keyframes shine{to{background-position:200% center}}
.tagline{margin-top:10px;font-size:clamp(.95rem,2.4vw,1.15rem);color:var(--ink);font-weight:500;text-shadow:0 1px 10px rgba(255,241,228,.9)}
.badges{display:flex;gap:10px;justify-content:center;flex-wrap:wrap;margin-top:16px}
.badge{padding:7px 16px;border-radius:999px;background:rgba(255,255,255,.35);border:1px solid rgba(255,255,255,.65);backdrop-filter:blur(8px);font-size:.8rem;font-weight:600;color:var(--ink);transition:.3s}
.badge:hover{transform:translateY(-3px);background:rgba(255,255,255,.6);box-shadow:0 8px 20px rgba(203,112,135,.35)}

/* cards */
.card{
  background:var(--card);
  backdrop-filter:blur(18px);-webkit-backdrop-filter:blur(18px);
  border:1.5px solid rgba(255,255,255,.75);
  border-radius:var(--radius);
  padding:28px;
  box-shadow:0 18px 50px rgba(203,112,135,.35),0 4px 14px rgba(203,112,135,.18),inset 0 0 0 1px rgba(255,255,255,.35);
  transition:transform .4s ease,box-shadow .4s ease;
  animation:cardIn .9s cubic-bezier(.2,.8,.2,1) both;
}
.card:hover{transform:translateY(-4px);box-shadow:0 26px 64px rgba(203,112,135,.48),0 0 38px rgba(237,190,202,.55)}
@keyframes cardIn{from{opacity:0;transform:translateY(40px) scale(.97)}to{opacity:1;transform:none}}
.card h2{font-size:1.15rem;font-weight:700;margin-bottom:14px;display:flex;align-items:center;gap:10px}

textarea{
  width:100%;min-height:170px;resize:vertical;
  padding:18px 20px;border-radius:20px;
  border:2px solid rgba(203,112,135,.35);
  background:rgba(255,255,255,.85);
  font:500 1rem/1.6 'Poppins',sans-serif;color:var(--ink);
  outline:none;transition:.3s;
  box-shadow:inset 0 2px 10px rgba(237,190,202,.5);
}
textarea::placeholder{color:#b8708a}
textarea:focus{border-color:var(--coral);box-shadow:0 0 0 5px rgba(203,112,135,.2),0 0 28px rgba(237,190,202,.8)}
.meta{display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;margin:10px 4px 0;font-size:.82rem;color:var(--ink-soft);font-weight:500}
.chips{display:flex;flex-wrap:wrap;gap:8px;margin:14px 0 4px}
.chip{
  cursor:pointer;border:none;font:600 .78rem 'Poppins',sans-serif;color:var(--ink);
  padding:8px 14px;border-radius:999px;background:linear-gradient(135deg,#fff,#EDBECA);
  box-shadow:0 4px 12px rgba(203,112,135,.28);transition:.25s;
}
.chip:hover{transform:translateY(-3px) scale(1.04);background:#CB7087;color:#fff;box-shadow:0 8px 20px rgba(203,112,135,.5)}
.actions{display:flex;gap:12px;flex-wrap:wrap;margin-top:18px}
.btn{
  position:relative;overflow:hidden;cursor:pointer;border:none;
  font:700 1.05rem 'Poppins',sans-serif;letter-spacing:.4px;
  padding:15px 34px;border-radius:999px;transition:.3s;
}
.btn-main{
  flex:1 1 220px;color:#fff;
  background:linear-gradient(135deg,#CB7087 0%,#b45f78 50%,#CB7087 100%);
  background-size:200% 200%;animation:btnGlow 4s ease infinite,pulse 2.4s ease-in-out infinite;
  box-shadow:0 10px 28px rgba(203,112,135,.55);
}
.btn-main::after{content:"";position:absolute;top:0;left:-120%;width:60%;height:100%;background:linear-gradient(90deg,transparent,rgba(255,255,255,.6),transparent);transform:skewX(-20deg);transition:.7s}
.btn-main:hover::after{left:140%}
.btn-main:hover{transform:translateY(-3px) scale(1.02);box-shadow:0 16px 38px rgba(203,112,135,.75),0 0 30px rgba(237,190,202,.9)}
.btn-main:active{transform:scale(.98)}
.btn-main:disabled{opacity:.7;cursor:not-allowed;animation:none}
.btn-ghost{background:rgba(255,255,255,.7);color:var(--rose);border:2px solid var(--rose)}
.btn-ghost:hover{background:#fff;transform:translateY(-3px);box-shadow:0 10px 24px rgba(203,112,135,.4)}
@keyframes btnGlow{0%,100%{background-position:0% 50%}50%{background-position:100% 50%}}
@keyframes pulse{0%,100%{box-shadow:0 10px 28px rgba(203,112,135,.5)}50%{box-shadow:0 10px 44px rgba(203,112,135,.85),0 0 30px rgba(237,190,202,.8)}}

.error{display:none;margin-top:14px;padding:12px 16px;border-radius:14px;background:rgba(203,112,135,.14);border:1.5px solid var(--coral);color:#a3153b;font-weight:600;font-size:.9rem;animation:shake .45s}
@keyframes shake{25%{transform:translateX(-7px)}50%{transform:translateX(7px)}75%{transform:translateX(-4px)}}

/* loader */
.loader{display:none;text-align:center;margin-top:26px;padding:30px 20px}
.loader.show{display:block;animation:cardIn .5s both}
.orb{width:90px;height:90px;margin:0 auto 14px;position:relative}
.orb i{position:absolute;inset:0;border-radius:50%;border:5px solid transparent;border-top-color:var(--coral);animation:spin 1.1s linear infinite}
.orb i:nth-child(2){inset:12px;border-top-color:var(--blush);animation-duration:1.6s;animation-direction:reverse}
.orb i:nth-child(3){inset:25px;border-top-color:var(--rose);animation-duration:.9s}
.orb b{position:absolute;inset:0;display:grid;place-items:center;font-size:30px;animation:bob 1.2s ease-in-out infinite}
@keyframes spin{to{transform:rotate(360deg)}}
.loader p{font-weight:600;color:var(--rose)}
.dots span{animation:blink 1.4s infinite both}
.dots span:nth-child(2){animation-delay:.2s}.dots span:nth-child(3){animation-delay:.4s}
@keyframes blink{0%,80%,100%{opacity:.15}40%{opacity:1}}

/* result */
.result{display:none;margin-top:26px}
.result.show{display:block}
.res-inner{
  position:relative;border-radius:24px;padding:28px 22px;text-align:center;color:#fff;overflow:hidden;
  animation:pop .7s cubic-bezier(.2,1.3,.4,1) both;
}
@keyframes pop{from{opacity:0;transform:scale(.7) translateY(30px)}to{opacity:1;transform:none}}
.res-inner.positive{background:linear-gradient(135deg,#FFD6DC,#EDBECA);color:var(--ink);box-shadow:0 14px 44px rgba(237,190,202,.95),0 0 50px rgba(255,214,220,1),0 0 0 3px rgba(255,255,255,.7) inset}
.res-inner.negative{background:linear-gradient(135deg,#CB7087,#a85570);color:#fff;box-shadow:0 14px 44px rgba(203,112,135,.75),0 0 46px rgba(203,112,135,.65)}
.res-inner.neutral{background:linear-gradient(135deg,#FFF1E4,#FFD6DC);color:var(--ink);box-shadow:0 14px 44px rgba(237,190,202,.9),0 0 40px rgba(255,241,228,1)}
.res-inner::before{content:"";position:absolute;inset:-60%;background:conic-gradient(from 0deg,transparent,rgba(255,255,255,.35),transparent 30%);animation:spin 6s linear infinite}
.res-inner>*{position:relative}
.emoji-gif{width:120px;height:120px;object-fit:contain;filter:drop-shadow(0 8px 16px rgba(0,0,0,.22));animation:bob 2.4s ease-in-out infinite}
.emoji-fallback{font-size:92px;line-height:1.2;display:none;animation:bob 2.4s ease-in-out infinite}
.verdict{font-family:'Playfair Display',serif;font-size:clamp(1.9rem,6vw,2.8rem);font-weight:800;margin-top:6px;text-shadow:0 3px 16px rgba(0,0,0,.18)}
.verdict-sub{font-weight:500;opacity:.95;margin-top:4px}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:16px;margin-top:20px}
.stat{background:rgba(255,255,255,.78);border-radius:20px;padding:18px;border:1.5px solid rgba(255,255,255,.9);box-shadow:0 8px 24px rgba(203,112,135,.25);transition:.3s}
.stat:hover{transform:translateY(-4px);box-shadow:0 14px 32px rgba(203,112,135,.42)}
.stat h3{font-size:.82rem;text-transform:uppercase;letter-spacing:1.2px;color:var(--ink-soft);font-weight:700;margin-bottom:12px}
.big{font-size:2.3rem;font-weight:800;background:linear-gradient(90deg,#CB7087,#8f3d56);-webkit-background-clip:text;background-clip:text;color:transparent}
.bar-row{margin-bottom:12px}
.bar-row:last-child{margin-bottom:0}
.bar-label{display:flex;justify-content:space-between;font-size:.85rem;font-weight:600;margin-bottom:5px}
.bar{height:13px;border-radius:99px;background:rgba(237,190,202,.65);overflow:hidden}
.fill{height:100%;width:0;border-radius:99px;transition:width 1.2s cubic-bezier(.2,.8,.2,1);position:relative}
.fill::after{content:"";position:absolute;inset:0;background:linear-gradient(90deg,transparent,rgba(255,255,255,.55),transparent);animation:sweep 2s linear infinite}
@keyframes sweep{from{transform:translateX(-100%)}to{transform:translateX(100%)}}
.fill.pos{background:linear-gradient(90deg,#EDBECA,#CB7087)}
.fill.neg{background:linear-gradient(90deg,#CB7087,#a85570)}
.fill.neu{background:linear-gradient(90deg,#FFD6DC,#EDBECA)}
.fill.conf{background:linear-gradient(90deg,#EDBECA,#CB7087)}
.words{display:flex;flex-wrap:wrap;gap:7px;margin-top:6px}
.word{padding:5px 12px;border-radius:999px;font-size:.78rem;font-weight:700;animation:pop .5s both}
.word.p{background:linear-gradient(135deg,#EDBECA,#CB7087);color:#fff;box-shadow:0 3px 10px rgba(203,112,135,.45)}
.word.n{background:linear-gradient(135deg,#CB7087,#a85570);color:#fff;box-shadow:0 3px 10px rgba(203,112,135,.45)}
.none{font-size:.82rem;color:var(--ink-soft)}

/* sparkle burst */
.spark{position:fixed;pointer-events:none;z-index:50;font-size:22px;animation:burst 1.3s ease-out forwards}
@keyframes burst{from{opacity:1;transform:translate(0,0) scale(.4)}to{opacity:0;transform:translate(var(--dx),var(--dy)) scale(1.5) rotate(200deg)}}

footer{text-align:center;margin-top:34px;color:var(--ink-soft);font-weight:500;font-size:.88rem;text-shadow:0 1px 10px rgba(255,241,228,.9)}
footer b{color:var(--ink)}

@media (max-width:600px){
  .card{padding:20px 16px}
  .btn{width:100%}
  .emoji-gif{width:96px;height:96px}
}
@media (prefers-reduced-motion:reduce){
  *,*::before,*::after{animation-duration:.01ms!important;animation-iteration-count:1!important;transition-duration:.01ms!important}
}
</style>
</head>
<body>
<div class="blob b1"></div><div class="blob b2"></div><div class="blob b3"></div>
<div class="sky" id="sky" aria-hidden="true"></div>

<div class="wrap">
  <header>
    <img class="logo-gif" alt="" src="https://fonts.gstatic.com/s/e/notoemoji/latest/1f31f/512.gif"
         onerror="this.style.display='none';this.nextElementSibling.style.display='block'">
    <div class="logo-fallback">&#127775;</div>
    <h1>SentiGlow <span class="ai">AI</span></h1>
    <p class="tagline">Paste any review, feedback or message &mdash; watch its mood light up &#10024;</p>
    <div class="badges">
      <span class="badge">&#9889; Instant analysis</span>
      <span class="badge">&#128161; Works on any text</span>
      <span class="badge">&#127775; Confidence insights</span>
    </div>
  </header>

  <main class="card" style="animation-delay:.15s">
    <h2>&#9997;&#65039; Tell us what&rsquo;s on your mind</h2>
    <textarea id="text" maxlength="5000" aria-label="Text to analyze"
      placeholder="Type or paste any review, feedback, comment or message here... (movies, products, services, apps, restaurants, anything!)"></textarea>
    <div class="meta">
      <span>&#128161; Tip: press <b>Ctrl + Enter</b> to analyze</span>
      <span id="count">0 / 5000</span>
    </div>

    <div class="chips" aria-label="Try an example">
      <button class="chip" data-t="Absolutely loved it! The quality is outstanding and the team was incredibly helpful and friendly. Highly recommended.">&#128154; Happy feedback</button>
      <button class="chip" data-t="Terrible experience. The service was slow, the staff was rude and the whole thing was a complete waste of money. Very disappointed.">&#128546; Unhappy review</button>
      <button class="chip" data-t="The package arrived on Tuesday and it contains the items listed in the order.">&#128528; Plain statement</button>
      <button class="chip" data-t="What a fantastic movie! Brilliant acting, a beautiful story and a wonderful ending. I enjoyed every minute of it.">&#127916; Movie review</button>
    </div>

    <div class="actions">
      <button class="btn btn-main" id="analyze">&#10024; Analyze Sentiment</button>
      <button class="btn btn-ghost" id="clear">&#128465;&#65039; Clear</button>
    </div>
    <div class="error" id="error" role="alert"></div>

    <div class="loader" id="loader" aria-live="polite">
      <div class="orb"><i></i><i></i><i></i><b>&#10024;</b></div>
      <p>Reading the vibes<span class="dots"><span>.</span><span>.</span><span>.</span></span></p>
    </div>

    <section class="result" id="result" aria-live="polite">
      <div class="res-inner" id="resInner">
        <img class="emoji-gif" id="emojiGif" alt="" src="">
        <div class="emoji-fallback" id="emojiFb"></div>
        <div class="verdict" id="verdict"></div>
        <div class="verdict-sub" id="verdictSub"></div>
      </div>

      <div class="stats">
        <div class="stat">
          <h3>Confidence</h3>
          <div class="big" id="confBig">0%</div>
          <div class="bar" style="margin-top:10px"><div class="fill conf" id="confFill"></div></div>
        </div>
        <div class="stat">
          <h3>Sentiment breakdown</h3>
          <div id="breakdown"></div>
        </div>
        <div class="stat">
          <h3>Glow-words &#10024;</h3>
          <div class="none" id="kwInfo"></div>
          <div class="words" id="kwPos"></div>
          <div class="words" id="kwNeg" style="margin-top:8px"></div>
        </div>
      </div>
    </section>
  </main>

  <footer>Made with &#128151; &mdash; <b>SentiGlow AI</b> &middot; Sentiment Analysis powered by Machine Learning</footer>
</div>

<script>
(function(){
  var $ = function(id){return document.getElementById(id)};
  var text=$('text'), btn=$('analyze'), loader=$('loader'), result=$('result'), errBox=$('error');

  var GIF = function(code){return 'https://fonts.gstatic.com/s/e/notoemoji/latest/'+code+'/512.gif'};
  var THEME = {
    positive:{cls:'positive',gif:GIF('1f60d'),emoji:'\uD83D\uDE0D',title:'Positive',sub:'This text radiates good vibes!',spark:['\u2728','\u2B50','\uD83C\uDF1F','\uD83D\uDCAB']},
    negative:{cls:'negative',gif:GIF('1f62d'),emoji:'\uD83D\uDE22',title:'Negative',sub:'This text carries a heavy mood.',spark:['\uD83D\uDC94','\uD83C\uDF27\uFE0F','\u26A1']},
    neutral :{cls:'neutral', gif:GIF('1f610'),emoji:'\uD83D\uDE10',title:'Neutral', sub:'Balanced or mixed feelings \u2014 no strong emotion detected.',spark:['\uD83D\uDCAD','\u2728','\u2B50']}
  };

  /* twinkling stars, glowing lights & shooting stars */
  var sky=$('sky');
  function rnd(a,b){ return a+Math.random()*(b-a); }
  function place(el,vars){
    el.style.left=rnd(0,100)+'%'; el.style.top=rnd(0,100)+'%';
    for(var k in vars){ el.style.setProperty(k,vars[k]); }
    sky.appendChild(el);
    return el;
  }
  var STAR_STYLES=[
    {c:'#ffffff',g:'rgba(203,112,135,1)'},
    {c:'#CB7087',g:'rgba(203,112,135,.8)'},
    {c:'#FFF1E4',g:'rgba(237,190,202,.95)'}
  ];
  var i,el,st;
  for(i=0;i<56;i++){
    st=STAR_STYLES[i%STAR_STYLES.length];
    el=document.createElement('div'); el.className='star';
    place(el,{'--s':rnd(12,30)+'px','--c':st.c,'--g':st.g,'--d':rnd(2.6,6.5)+'s','--dl':(-rnd(0,7))+'s'});
  }
  for(i=0;i<34;i++){
    st=STAR_STYLES[i%STAR_STYLES.length];
    el=document.createElement('div'); el.className='dot';
    place(el,{'--s':rnd(2,5)+'px','--c':st.c,'--g':st.g,'--d':rnd(2,5)+'s','--dl':(-rnd(0,5))+'s'});
  }
  for(i=0;i<9;i++){
    el=document.createElement('div'); el.className='light';
    place(el,{'--s':rnd(110,260)+'px','--d':rnd(4,9)+'s','--dr':rnd(14,26)+'s','--dl':(-rnd(0,14))+'s'});
  }
  for(i=0;i<3;i++){
    el=document.createElement('div'); el.className='shoot';
    place(el,{'--d':rnd(7,12)+'s','--dl':(-rnd(0,10))+'s'});
    el.style.left=rnd(45,100)+'%'; el.style.top=rnd(0,35)+'%';
  }

  function updateCount(){ $('count').textContent = text.value.length+' / 5000'; }
  text.addEventListener('input', updateCount);

  document.querySelectorAll('.chip').forEach(function(c){
    c.addEventListener('click', function(){
      text.value=c.getAttribute('data-t'); updateCount(); text.focus();
    });
  });

  $('clear').addEventListener('click', function(){
    text.value=''; updateCount(); result.classList.remove('show'); hideError(); text.focus();
  });

  text.addEventListener('keydown', function(e){
    if((e.ctrlKey||e.metaKey) && e.key==='Enter'){ e.preventDefault(); run(); }
  });
  btn.addEventListener('click', run);

  function showError(m){ errBox.textContent=m; errBox.style.display='block'; errBox.style.animation='none'; void errBox.offsetWidth; errBox.style.animation=''; }
  function hideError(){ errBox.style.display='none'; }
  function esc(s){ var d=document.createElement('div'); d.textContent=s; return d.innerHTML; }

  function barRow(label, value, cls){
    return '<div class="bar-row"><div class="bar-label"><span>'+label+'</span><span>'+value+'%</span></div>'+
           '<div class="bar"><div class="fill '+cls+'" data-w="'+value+'"></div></div></div>';
  }

  function burst(list){
    var rect=$('resInner').getBoundingClientRect();
    var cx=rect.left+rect.width/2, cy=rect.top+rect.height/2;
    for(var i=0;i<14;i++){
      var s=document.createElement('span'); s.className='spark';
      s.textContent=list[i%list.length];
      var a=Math.random()*Math.PI*2, d=90+Math.random()*130;
      s.style.left=cx+'px'; s.style.top=cy+'px';
      s.style.setProperty('--dx',Math.cos(a)*d+'px'); s.style.setProperty('--dy',Math.sin(a)*d+'px');
      document.body.appendChild(s);
      (function(el){ setTimeout(function(){ el.remove(); },1400); })(s);
    }
  }

  function render(d){
    var t=THEME[d.sentiment]||THEME.neutral;
    var inner=$('resInner'); inner.className='res-inner '+t.cls;
    var g=$('emojiGif'), fb=$('emojiFb');
    fb.textContent=t.emoji; fb.style.display='none'; g.style.display='inline-block';
    g.onerror=function(){ g.style.display='none'; fb.style.display='block'; };
    g.src=t.gif;
    $('verdict').textContent=t.title;
    $('verdictSub').textContent=t.sub;

    $('confBig').textContent=d.confidence+'%';

    var rows=barRow('\uD83D\uDC9A Positive', d.probabilities.positive,'pos')+barRow('\uD83D\uDC94 Negative', d.probabilities.negative,'neg');
    if(d.probabilities.neutral!==null && d.probabilities.neutral!==undefined){ rows+=barRow('\uD83D\uDE10 Neutral', d.probabilities.neutral,'neu'); }
    $('breakdown').innerHTML=rows;

    var kp=$('kwPos'), kn=$('kwNeg'); kp.innerHTML=''; kn.innerHTML='';
    d.positive_words.forEach(function(w,i){ kp.innerHTML+='<span class="word p" style="animation-delay:'+(i*80)+'ms">+ '+esc(w)+'</span>'; });
    d.negative_words.forEach(function(w,i){ kn.innerHTML+='<span class="word n" style="animation-delay:'+(i*80)+'ms">&minus; '+esc(w)+'</span>'; });
    $('kwInfo').textContent = (d.positive_words.length||d.negative_words.length)
      ? 'Words that shaped the result ('+d.known_words+' recognised):'
      : 'No strong sentiment words were recognised in this text.';

    result.classList.add('show');
    var cf=$('confFill'); cf.style.width='0';
    setTimeout(function(){
      cf.style.width=d.confidence+'%';
      document.querySelectorAll('#breakdown .fill').forEach(function(f){ f.style.width=f.getAttribute('data-w')+'%'; });
    },80);
    setTimeout(function(){ result.scrollIntoView({behavior:'smooth',block:'center'}); burst(t.spark); },250);
  }

  function run(){
    hideError();
    var value=text.value.trim();
    if(!value){ showError('Please type or paste some text to analyze first \u2728'); text.focus(); return; }
    result.classList.remove('show');
    loader.classList.add('show');
    btn.disabled=true; btn.textContent='Analyzing...';
    var started=Date.now();

    fetch('/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text:value})})
      .then(function(r){ return r.json().then(function(j){ return {ok:r.ok,data:j}; }); })
      .then(function(res){
        var wait=Math.max(0,900-(Date.now()-started));  /* let the loading animation breathe */
        setTimeout(function(){
          loader.classList.remove('show');
          if(!res.ok){ showError(res.data.error||'Something went wrong.'); }
          else { render(res.data); }
        },wait);
      })
      .catch(function(){
        loader.classList.remove('show');
        showError('Could not reach the server. Please try again in a moment.');
      })
      .then(function(){
        setTimeout(function(){ btn.disabled=false; btn.innerHTML='\u2728 Analyze Sentiment'; },950);
      });
  }
})();
</script>
</body>
</html>
"""

# --------------------------------------------------------------------------
# Entry point (Render sets PORT; gunicorn is used in production)
# --------------------------------------------------------------------------
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port, debug=False)
