"""
triage.py - AI-Based Triage Engine Module
Performs:
  1. TF-IDF text feature extraction
  2. Machine learning risk scoring
  3. Anomaly detection (Isolation Forest)
  4. Event prioritization output
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import MinMaxScaler


# ──────────────────────────────────────────────
# SUSPICIOUS KEYWORD LIST
# Keywords that raise the risk score of a message
# ──────────────────────────────────────────────

SUSPICIOUS_KEYWORDS = [
    # Deletion / hiding evidence
    "delete", "deleted", "remove", "erase", "clear", "wipe",
    "destroy", "hide", "hidden", "cover", "trace", "traces",

    # Secrecy / coordination
    "secret", "private", "nobody", "don't tell", "keep quiet",
    "don't let", "no one", "between us", "just us", "careful",
    "be careful", "watch out", "suspicious",

    # Financial / criminal
    "transfer", "payment", "cash", "money", "amount", "send",
    "receive", "account", "transaction", "wire",

    # Meeting / planning
    "meet", "meeting", "tonight", "location", "place", "arrive",
    "bring", "confirm", "confirmed", "plan", "planned",

    # Access / files
    "files", "document", "access", "login", "password", "credential",
    "data", "leak", "copy", "share",
]


# ──────────────────────────────────────────────
# STEP 1: TF-IDF FEATURE EXTRACTION
# ──────────────────────────────────────────────

def extract_tfidf_features(messages):
    """
    Convert list of message strings into a TF-IDF feature matrix.
    Returns the vectorizer and the feature matrix.
    """
    vectorizer = TfidfVectorizer(
        max_features=100,
        stop_words="english",
        ngram_range=(1, 2)   # unigrams + bigrams
    )

    # Handle edge case: very small datasets
    if len(messages) < 2:
        messages = messages + ["placeholder message for vectorizer"]

    tfidf_matrix = vectorizer.fit_transform(messages)
    return vectorizer, tfidf_matrix


# ──────────────────────────────────────────────
# STEP 2: KEYWORD-BASED RISK SCORING
# ──────────────────────────────────────────────

def compute_keyword_risk(messages):
    """
    Assign a keyword-based risk score (0.0 to 1.0) to each message.
    More suspicious keywords = higher score.
    """
    scores = []
    for msg in messages:
        msg_lower = msg.lower()
        hit_count = sum(1 for kw in SUSPICIOUS_KEYWORDS if kw in msg_lower)
        # Normalize: cap at 5 hits = max score
        score = min(hit_count / 5.0, 1.0)
        scores.append(score)
    return np.array(scores)


# ──────────────────────────────────────────────
# STEP 3: ANOMALY DETECTION (Isolation Forest)
# ──────────────────────────────────────────────

def detect_anomalies(tfidf_matrix):
    """
    Use Isolation Forest to detect anomalous messages.
    Returns array: 1 = anomaly, 0 = normal
    """
    # Need at least 2 samples for Isolation Forest
    n_samples = tfidf_matrix.shape[0]
    if n_samples < 2:
        return np.zeros(n_samples)

    model = IsolationForest(
        contamination=0.2,   # assume ~20% events may be suspicious
        random_state=42,
        n_estimators=50
    )
    predictions = model.fit_predict(tfidf_matrix.toarray())

    # Convert: IsolationForest returns -1 for anomaly, 1 for normal
    anomaly_flags = np.where(predictions == -1, 1, 0)
    return anomaly_flags


# ──────────────────────────────────────────────
# STEP 4: COMBINED RISK SCORE + PRIORITIZATION
# ──────────────────────────────────────────────

def compute_final_risk(keyword_scores, anomaly_flags, tfidf_matrix):
    """
    Combine keyword score + anomaly score + TF-IDF magnitude
    into a single final risk score (0.0 to 1.0).
    """
    # TF-IDF row magnitude (measures how "unique" a message is)
    tfidf_magnitudes = np.array(
        tfidf_matrix.toarray().sum(axis=1)
    ).flatten()

    # Normalize TF-IDF magnitudes to 0–1
    if tfidf_magnitudes.max() > 0:
        tfidf_norm = tfidf_magnitudes / tfidf_magnitudes.max()
    else:
        tfidf_norm = tfidf_magnitudes

    # Weighted combination:
    # 50% keyword match, 30% anomaly flag, 20% TF-IDF uniqueness
    final_scores = (
        0.50 * keyword_scores +
        0.30 * anomaly_flags.astype(float) +
        0.20 * tfidf_norm
    )

    # Normalize final scores to 0–1 range
    scaler = MinMaxScaler()
    if final_scores.max() > 0:
        final_scores = scaler.fit_transform(
            final_scores.reshape(-1, 1)
        ).flatten()

    return np.round(final_scores, 4)


# ──────────────────────────────────────────────
# STEP 5: RISK LABEL ASSIGNMENT
# ──────────────────────────────────────────────

def assign_risk_label(score):
    """Convert numeric risk score to a human-readable label."""
    if score >= 0.70:
        return "HIGH"
    elif score >= 0.35:
        return "MEDIUM"
    else:
        return "LOW"


# ──────────────────────────────────────────────
# MAIN ENTRY POINT
# ──────────────────────────────────────────────

def run_triage(df):
    """
    Run the full AI triage pipeline on a structured event DataFrame.

    Input:  DataFrame with columns [event_id, timestamp, sender, message, source]
    Output: Same DataFrame with added columns:
            - keyword_score   : raw keyword risk score
            - anomaly_flag    : 1 if anomalous, 0 if normal
            - risk_score      : final combined risk score (0.0–1.0)
            - risk_label      : HIGH / MEDIUM / LOW
            - priority_rank   : rank by risk (1 = most suspicious)
    """
    df = df.copy()
    messages = df["message"].tolist()

    # Step 1: TF-IDF feature extraction
    vectorizer, tfidf_matrix = extract_tfidf_features(messages)

    # Step 2: Keyword risk scoring
    keyword_scores = compute_keyword_risk(messages)

    # Step 3: Anomaly detection
    # Use only first len(messages) rows (in case placeholder was added)
    anomaly_flags = detect_anomalies(tfidf_matrix[:len(messages)])

    # Step 4: Final combined risk score
    final_scores = compute_final_risk(
        keyword_scores,
        anomaly_flags,
        tfidf_matrix[:len(messages)]
    )

    # Step 5: Assign labels and ranks
    df["keyword_score"] = np.round(keyword_scores, 4)
    df["anomaly_flag"]  = anomaly_flags
    df["risk_score"]    = final_scores
    df["risk_label"]    = df["risk_score"].apply(assign_risk_label)
    df["priority_rank"] = df["risk_score"].rank(
        ascending=False, method="first"
    ).astype(int)

    # Sort by priority rank
    df = df.sort_values("priority_rank").reset_index(drop=True)

    return df
