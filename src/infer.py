import joblib
import numpy as np
import pandas as pd
import argparse 

import config

def load_model():
    vectorizer = joblib.load(config.VECTORIZER_PATH)
    classifier = joblib.load(config.CLASSIFIER_PATH)
    return vectorizer, classifier

def predict_single(message, vectorizer, classifier):
    X = vectorizer.transform([message])
    probabilities = classifier.predict_proba(X)[0]
    classes = classifier.classes_

    top_index = np.argmax(probabilities)
    predicted_label = classes[top_index]
    confidence = float(probabilities[top_index])

    return predicted_label, confidence, probabilities, classes

def get_top_k_candidates(probabilities, classes, k=3):
    ranked_indices = np.argsort(probabilities)[::-1]  # argsort is ascending so reverse to rank by highest probability first
    top_indices = ranked_indices[:k]

    candidates = []
    for idx in top_indices:
        candidates.append({
            "label": classes[idx],
            "probability": float(probabilities[idx]),
        })
    return candidates


# def needs_human_review(confidence):
#     return confidence < config.CONFIDENCE_THRESHOLD

def needs_human_review(probabilities, margin_threshold=None):
    if margin_threshold is None:
        margin_threshold = config.CONFIDENCE_MARGIN_THRESHOLD
    sorted_probs = np.sort(probabilities)[::-1]
    top_margin = sorted_probs[0] - sorted_probs[1]
    return top_margin < margin_threshold

def classify_log_entry(message, vectorizer, classifier):
    predicted_label, confidence, probabilities, classes = predict_single(
        message, vectorizer, classifier
    )
    top_candidates = get_top_k_candidates(probabilities, classes, k=3)
    flagged = needs_human_review(probabilities)

    return {
        "log_message": message,
        "predicted_label": predicted_label,
        "confidence": round(confidence, 4),
        "needs_review": flagged,
        "top_candidates": top_candidates,
    }

def load_log_messages_from_csv(filepath):
    df = pd.read_csv(filepath)
    if "log_message" not in df.columns:
        raise ValueError("CSV must contain a 'log_message' column")
    return df

def classify_batch(messages, vectorizer, classifier):
    results = []
    for message in messages:
        result = classify_log_entry(message, vectorizer, classifier)
        results.append(result)
    return results

def results_to_dataframe(results):
    rows = []
    for r in results:
        rows.append({
            "log_message": r["log_message"],
            "predicted_label": r["predicted_label"],
            "confidence": r["confidence"],
            "needs_review": r["needs_review"],
        })
    return pd.DataFrame(rows)

def print_classification_summary(results_df):
    print(results_df.to_string(index=False))
    flagged_count = results_df["needs_review"].sum()
    total = len(results_df)
    print(f"\n{flagged_count}/{total} predictions flagged for human review (confidence below threshold)")




def main():
    parser = argparse.ArgumentParser(description="Classify log entries into root cause categories")
    parser.add_argument("--input", type=str, help="A single log message to classify")
    parser.add_argument("--file", type=str, help="Path to a CSV file with a log_message column")
    args = parser.parse_args()

    vectorizer, classifier = load_model()

    if args.input:
        result = classify_log_entry(args.input, vectorizer, classifier)
        print(f"Predicted: {result['predicted_label']}  (confidence: {result['confidence']:.3f})")
        print(f"Needs review: {result['needs_review']}")
        print("Top candidates:", result["top_candidates"])

    elif args.file:
        df = load_log_messages_from_csv(args.file)
        results = classify_batch(df["log_message"].tolist(), vectorizer, classifier)
        results_df = results_to_dataframe(results)
        print_classification_summary(results_df)

    else:
        parser.print_help()


if __name__ == "__main__":
    main()