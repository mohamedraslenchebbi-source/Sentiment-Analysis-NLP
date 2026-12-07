"""Text cleaning and feature extraction helpers."""
import re
import html
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
HTML_RE = re.compile(r"<.*?>")
NON_WORD_RE = re.compile(r"[^a-zA-Z\s']")

def clean_text(text: str) -> str:
    """Normalize English text while preserving negation words."""
    text = html.unescape(str(text))
    text = text.lower()
    text = URL_RE.sub(" ", text)
    text = HTML_RE.sub(" ", text)
    text = NON_WORD_RE.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()

def prepare_dataframe(df: pd.DataFrame, text_col="text", label_col="sentiment"):
    """Validate and normalize a dataset with text and sentiment columns."""
    missing = {text_col, label_col} - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    out = df[[text_col, label_col]].copy()
    out.columns = ["text", "sentiment"]
    out = out.dropna()
    out["text"] = out["text"].astype(str).map(clean_text)
    out["sentiment"] = out["sentiment"].astype(str).str.strip().str.lower()
    out = out[(out["text"].str.len() > 0) & (out["sentiment"].str.len() > 0)]
    return out.reset_index(drop=True)
