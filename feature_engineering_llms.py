

"""
Feature Engineering with LLMs: A New Paradigm
================================================

This script demonstrates:
1. Traditional feature engineering with TF-IDF
2. Modern feature engineering with LLM embeddings
3. LLMs as structured feature generators (via prompting)

Dataset: IMDb movie reviews (from Hugging Face Datasets)

Author: Qasim Ali
Date: 2025-08-24
"""

# ----------------------------
# Imports
# ----------------------------
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.feature_extraction.text import TfidfVectorizer

from sentence_transformers import SentenceTransformer
from datasets import load_dataset

# Optional: Uncomment if you want to use OpenAI for structured features
# from openai import OpenAI
# client = OpenAI()


# ----------------------------
# Load Dataset
# ----------------------------
def load_imdb_dataset(sample_size=5000):
    """
    Load IMDb dataset from Hugging Face and sample it for speed.
    """
    dataset = load_dataset("imdb")
    df = pd.DataFrame(dataset["train"])  # use training split only
    df = df.sample(sample_size, random_state=42)
    return df["text"].tolist(), df["label"].tolist()


# ----------------------------
# Traditional TF-IDF Features
# ----------------------------
def run_tfidf_baseline(X_train, X_test, y_train, y_test):
    vectorizer = TfidfVectorizer(max_features=5000)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    clf = LogisticRegression(max_iter=200)
    clf.fit(X_train_tfidf, y_train)
    preds = clf.predict(X_test_tfidf)

    print("\n===== TF-IDF Baseline =====")
    print(classification_report(y_test, preds))


# ----------------------------
# LLM Embeddings Features
# ----------------------------
def run_embedding_features(X_train, X_test, y_train, y_test):
    model = SentenceTransformer("all-MiniLM-L6-v2")

    X_train_emb = model.encode(X_train, show_progress_bar=True, batch_size=64)
    X_test_emb = model.encode(X_test, show_progress_bar=True, batch_size=64)

    clf = LogisticRegression(max_iter=200)
    clf.fit(X_train_emb, y_train)
    preds = clf.predict(X_test_emb)

    print("\n===== Embedding Features =====")
    print(classification_report(y_test, preds))


# ----------------------------
# LLM as Structured Feature Generator
# ----------------------------
def example_structured_features(text):
    """
    Example: Prompting an LLM to extract features like sentiment, subject, urgency.
    NOTE: Requires OpenAI API key set as environment variable OPENAI_API_KEY.
    """
    prompt = f"Extract features: sentiment (positive/negative/neutral), subject, urgency (low/medium/high). Text: {text}"

    # Uncomment if you want to run
    # response = client.chat.completions.create(
    #     model="gpt-4o-mini",
    #     messages=[{"role": "user", "content": prompt}]
    # )
    # return response.choices[0].message.content

    # Placeholder example without API call
    return {"sentiment": "negative", "subject": "movie quality", "urgency": "medium"}


# ----------------------------
# Main
# ----------------------------
if __name__ == "__main__":
    # Load data
    texts, labels = load_imdb_dataset(sample_size=5000)

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42
    )

    # Run TF-IDF baseline
    run_tfidf_baseline(X_train, X_test, y_train, y_test)

    # Run embeddings
    run_embedding_features(X_train, X_test, y_train, y_test)

    # Example structured features
    example_text = "The food arrived cold and late, very disappointed!"
    structured = example_structured_features(example_text)
    print("\n===== Structured Features Example =====")
    print(structured)
