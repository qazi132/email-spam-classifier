"""
train_model.py
==============
Standalone script to train and save the spam classification model.
Run this FIRST before launching the Streamlit app.

Usage:
    python train_model.py

Output:
    - spam_model.pkl      (trained pipeline)
    - label_encoder.pkl   (label encoder)
    - model_report.txt    (classification report)
"""

import os
import pickle
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import VotingClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    roc_auc_score,
)
from sklearn.preprocessing import LabelEncoder

# ──────────────────────────────────────────────
# 1.  SAMPLE DATASET  (replace with your own CSV)
# ──────────────────────────────────────────────
SPAM_SAMPLES = [
    ("Congratulations! You've won a $1,000 Walmart gift card. Click here NOW!", "spam"),
    ("URGENT: Your account has been suspended. Verify immediately to avoid closure.", "spam"),
    ("FREE iPhone 15 Pro! Limited offer. Act fast before it expires!", "spam"),
    ("Make $5000 per week working from home. No experience needed!", "spam"),
    ("You have been selected for a special prize. Call 1-800-WIN-NOW!", "spam"),
    ("CLICK HERE to claim your lottery winnings of $500,000!", "spam"),
    ("Lose 30 pounds in 30 days! Miracle pill doctors don't want you to know!", "spam"),
    ("Your PayPal account needs immediate attention. Login now to secure it.", "spam"),
    ("Meet singles in your area! Hot girls waiting for you right now!", "spam"),
    ("Earn easy money online! No investment required. 100% guaranteed!", "spam"),
    ("Buy cheap meds online! Viagra, Cialis, no prescription needed.", "spam"),
    ("Get rich quick with crypto! Invest $100, earn $10,000 in a week!", "spam"),
    ("You owe taxes. Immediate payment required or face legal action.", "spam"),
    ("Nigerian prince needs your help to transfer $10 million. Reply ASAP.", "spam"),
    ("Exclusive deal! 90% off luxury watches. Limited stock available.", "spam"),
    ("Your computer is infected! Download our free antivirus immediately.", "spam"),
    ("WINNER! You are our lucky customer. Collect your prize today.", "spam"),
    ("Increase your credit score by 200 points overnight. Guaranteed!", "spam"),
    ("Hot stock tip! Buy now before it skyrockets 1000%!", "spam"),
    ("Work from home and earn $500 daily. No skills required.", "spam"),
    ("Detox your body with our amazing herbal supplements. Order now!", "spam"),
    ("Free vacation package! Just pay shipping and handling.", "spam"),
    ("Your invoice is overdue. Pay $299 immediately or face consequences.", "spam"),
    ("Singles near you want to meet! Join free today.", "spam"),
    ("Claim your unclaimed package from FedEx. Click here.", "spam"),
    ("You qualify for a $10,000 personal loan. Apply in minutes!", "spam"),
    ("Special offer for you only! 80% discount expires tonight!", "spam"),
    ("Earn passive income! Join our MLM program today for free.", "spam"),
    ("Limited time offer. Luxury handbags at 95% off. Shop now!", "spam"),
    ("Your Apple ID has been locked. Verify now to unlock it.", "spam"),
    # Ham samples
    ("Hi, can we reschedule our meeting to 3 PM tomorrow?", "ham"),
    ("Please review the attached quarterly report before Monday.", "ham"),
    ("The team lunch is confirmed for Friday at noon.", "ham"),
    ("Could you send me the updated project timeline?", "ham"),
    ("Thanks for your help with the presentation yesterday.", "ham"),
    ("I'll be working from home tomorrow. Let me know if you need anything.", "ham"),
    ("The client approved the proposal. We can start next week.", "ham"),
    ("Here are the minutes from today's meeting. Please review.", "ham"),
    ("Happy birthday! Hope you have a wonderful day.", "ham"),
    ("Let me know your availability for a call this week.", "ham"),
    ("I've finished the code review. A few minor suggestions in the comments.", "ham"),
    ("The server maintenance is scheduled for Saturday night.", "ham"),
    ("Your flight is confirmed. Boarding pass attached.", "ham"),
    ("Can you cover the afternoon shift on Thursday?", "ham"),
    ("Great work on the presentation! The client loved it.", "ham"),
    ("The groceries have been delivered. They're at the front door.", "ham"),
    ("Reminder: dentist appointment tomorrow at 10 AM.", "ham"),
    ("The kids had a great day at school today.", "ham"),
    ("Could you pick up some milk on your way home?", "ham"),
    ("Just checking in — how are you feeling after the surgery?", "ham"),
    ("I'm running 10 minutes late. See you soon.", "ham"),
    ("The library book is due back by Friday.", "ham"),
    ("Your package has been shipped and will arrive Wednesday.", "ham"),
    ("Dinner reservation confirmed for 7 PM at Olive Garden.", "ham"),
    ("Please find the invoice attached for last month's services.", "ham"),
    ("The new software update is ready for testing.", "ham"),
    ("We need to discuss the budget for next quarter.", "ham"),
    ("Your order has been refunded. It may take 3–5 business days.", "ham"),
    ("Can we move the standup to 9:30 tomorrow?", "ham"),
    ("Looking forward to the conference next month!", "ham"),
]


def build_dataset(extra_csv: str = None) -> pd.DataFrame:
    """Return a DataFrame with 'text' and 'label' columns."""
    df = pd.DataFrame(SPAM_SAMPLES, columns=["text", "label"])

    if extra_csv and os.path.exists(extra_csv):
        external = pd.read_csv(extra_csv)
        # Expect columns: text, label  (label values: spam / ham)
        df = pd.concat([df, external[["text", "label"]]], ignore_index=True)
        print(f"Loaded {len(external)} extra samples from {extra_csv}")

    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    return df


def train(extra_csv: str = None):
    print("=" * 60)
    print("  EMAIL SPAM CLASSIFIER — MODEL TRAINING")
    print("=" * 60)

    # ── Data ──────────────────────────────────────────────────────
    df = build_dataset(extra_csv)
    print(f"\nDataset size : {len(df)} samples")
    print(f"Spam         : {(df.label == 'spam').sum()}")
    print(f"Ham          : {(df.label == 'ham').sum()}")

    le = LabelEncoder()
    y = le.fit_transform(df["label"])   # ham=0, spam=1
    X = df["text"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # ── Model ─────────────────────────────────────────────────────
    tfidf = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=10_000,
        sublinear_tf=True,
        strip_accents="unicode",
        analyzer="word",
        token_pattern=r"\w{1,}",
        stop_words="english",
    )

    nb  = MultinomialNB(alpha=0.1)
    lr  = LogisticRegression(C=5, max_iter=1000, random_state=42)

    ensemble = VotingClassifier(
        estimators=[("nb", nb), ("lr", lr)],
        voting="soft",
        weights=[1, 2],
    )

    pipeline = Pipeline([("tfidf", tfidf), ("clf", ensemble)])

    # ── Cross-validation ──────────────────────────────────────────
    cv_scores = cross_val_score(pipeline, X, y, cv=5, scoring="f1")
    print(f"\nCross-val F1 : {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

    # ── Fit & evaluate ────────────────────────────────────────────
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    acc     = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)
    report  = classification_report(y_test, y_pred, target_names=le.classes_)
    cm      = confusion_matrix(y_test, y_pred)

    print(f"\nTest Accuracy : {acc:.4f}")
    print(f"ROC-AUC       : {roc_auc:.4f}")
    print("\nClassification Report:\n", report)
    print("Confusion Matrix:\n", cm)

    # ── Save ──────────────────────────────────────────────────────
    with open("spam_model.pkl", "wb") as f:
        pickle.dump(pipeline, f)
    with open("label_encoder.pkl", "wb") as f:
        pickle.dump(le, f)

    report_txt = (
        f"Accuracy  : {acc:.4f}\n"
        f"ROC-AUC   : {roc_auc:.4f}\n\n"
        f"Classification Report:\n{report}\n\n"
        f"Confusion Matrix:\n{cm}\n"
    )
    with open("model_report.txt", "w") as f:
        f.write(report_txt)

    print("\n✅ Saved  →  spam_model.pkl, label_encoder.pkl, model_report.txt")
    print("=" * 60)


if __name__ == "__main__":
    # Optional: pass a CSV path with extra labelled data
    # e.g. train(extra_csv="my_emails.csv")
    train()
