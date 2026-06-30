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


def classify_with_routing(message, vectorizer, classifier, label_meta):
    # deferred import avoids circular dependency since compare_llm imports from this module
    from src.compare_llm import classify_with_zero_shot_llm

    local_result = classify_log_entry(message, vectorizer, classifier)

    if not local_result["needs_review"]:
        return {**local_result, "routed_to": "local"}

    llm_result = classify_with_zero_shot_llm(message, label_meta)

    if llm_result["label"] is not None:
        return {
            "log_message": message,
            "predicted_label": llm_result["label"],
            "confidence": local_result["confidence"],
            "needs_review": local_result["needs_review"],
            "top_candidates": local_result["top_candidates"],
            "llm_reasoning": llm_result["reasoning"],
            "routed_to": "llm",
        }

    return {**local_result, "routed_to": "llm_failed_fallback_local"}


def run_infer(input_message=None, filepath=None):
    vectorizer, classifier = load_model()

    if input_message:
        result = classify_log_entry(input_message, vectorizer, classifier)
        print(f"Predicted: {result['predicted_label']}  (confidence: {result['confidence']:.3f})")
        print(f"Needs review: {result['needs_review']}")
        print("Top candidates:", result["top_candidates"])

    elif filepath:
        df = load_log_messages_from_csv(filepath)
        results = classify_batch(df["log_message"].tolist(), vectorizer, classifier)
        results_df = results_to_dataframe(results)
        print_classification_summary(results_df)

    else:
        print('Provide --input "<log message>" or --file <path.csv>')


def run_hybrid_eval():
    import json
    import pandas as pd
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
    from src.dataloader import load_label_metadata

    if not config.ANTHROPIC_API_KEY:
        print("Warning: ANTHROPIC_API_KEY not set. Flagged predictions will fall back to the "
              "local model and appear as llm_failed_fallback_local in the routing breakdown.\n")

    test_path = config.OUTPUTS_DIR / "held_out_test_set.csv"
    if not test_path.exists():
        print("No held-out test set found. Run `python main.py train` first.")
        return

    test_df = pd.read_csv(test_path)
    label_meta = load_label_metadata()
    vectorizer, classifier = load_model()

    print(f"Running hybrid inference on {len(test_df)} held-out rows...\n")

    y_true, y_pred = [], []
    routing_counts = {}
    for _, row in test_df.iterrows():
        result = classify_with_routing(row["log_message"], vectorizer, classifier, label_meta)
        y_true.append(row["root_cause_label"])
        y_pred.append(result["predicted_label"])
        routing_counts[result["routed_to"]] = routing_counts.get(result["routed_to"], 0) + 1

    print("Routing breakdown:")
    for dest, count in sorted(routing_counts.items()):
        print(f"  {dest}: {count} / {len(test_df)}\n")

    print(classification_report(y_true, y_pred, zero_division=0))

    acc = accuracy_score(y_true, y_pred)
    p_mac, r_mac, f1_mac, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    p_w, r_w, f1_w, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)

    print(f"Overall accuracy:      {acc:.3f}")
    print(f"Macro    P/R/F1:       {p_mac:.3f} / {r_mac:.3f} / {f1_mac:.3f}")
    print(f"Weighted P/R/F1:       {p_w:.3f} / {r_w:.3f} / {f1_w:.3f}")

    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = config.OUTPUTS_DIR / "hybrid_results.json"
    with open(out_path, "w") as f:
        json.dump({
            "routing_breakdown": routing_counts,
            "metrics": {
                "accuracy": float(acc),
                "macro":    {"precision": float(p_mac), "recall": float(r_mac), "f1": float(f1_mac)},
                "weighted": {"precision": float(p_w),   "recall": float(r_w),   "f1": float(f1_w)},
            },
        }, f, indent=2)
    print(f"\nSaved -> {out_path}")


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