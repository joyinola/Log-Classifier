from src.infer import classify_log_entry
from src.summarizer import call_llm_api

import json
from src.infer import load_model
from src.dataloader import load_label_metadata
import config
import joblib
import config
from src.dataloader import load_raw_dataset

def get_edge_case_log_messages(n=5):

    df = load_raw_dataset()
    vectorizer = joblib.load(config.VECTORIZER_PATH)
    classifier = joblib.load(config.CLASSIFIER_PATH)

    X = vectorizer.transform(df["log_message"])
    probabilities = classifier.predict_proba(X)
    top_confidence = probabilities.max(axis=1)

    df = df.copy()
    df["model_confidence"] = top_confidence
    lowest_confidence_rows = df.sort_values("model_confidence").head(n)

    return lowest_confidence_rows[["log_message", "root_cause_label"]].to_dict("records")


def classify_with_local_model(message, vectorizer, classifier):
    result = classify_log_entry(message, vectorizer, classifier)
    return {
        "label": result["predicted_label"],
        "confidence": result["confidence"],
        "top_candidates": result["top_candidates"],
    }

def build_zero_shot_prompt(message, label_meta):
    category_list = "\n".join(
        f"- {label_id}: {meta['label']} — {meta['description']}"
        for label_id, meta in sorted(label_meta.items())
    )

    prompt = f"""You are classifying a system error log into exactly one root cause category.

Categories:
{category_list}

Log message: "{message}"

Respond with exactly two lines:
Label: <the category id, e.g. RC-03>
Reasoning: <one sentence explaining your choice>"""

    return prompt

def classify_with_zero_shot_llm(message, label_meta):
    try:
        prompt = build_zero_shot_prompt(message, label_meta)
        response_text = call_llm_api(prompt)
    except Exception as e:
        return {"label": None, "reasoning": f"LLM call failed: {type(e).__name__}: {e}"}

    label = None
    reasoning = None
    for line in response_text.strip().split("\n"):
        line_stripped = line.strip()
        if line_stripped.lower().startswith("label:"):
            label = line_stripped[len("label:"):].strip()
        elif line_stripped.lower().startswith("reasoning:"):
            reasoning = line_stripped[len("reasoning:"):].strip()

    return {"label": label, "reasoning": reasoning}

def run_comparison():
    vectorizer, classifier = load_model()
    label_meta = load_label_metadata()
    edge_cases = get_edge_case_log_messages()

    records = []
    for case in edge_cases:
        message = case["log_message"]
        true_label = case["root_cause_label"]

        local_result = classify_with_local_model(message, vectorizer, classifier)
        llm_result = classify_with_zero_shot_llm(message, label_meta)

        records.append({
            "log_message": message,
            "true_label": true_label,
            "local_model": local_result,
            "local_model_correct": local_result["label"] == true_label,
            "zero_shot_llm": llm_result,
            "zero_shot_llm_correct": llm_result["label"] == true_label,
        })

    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.OUTPUTS_DIR / "qualitative_comparison.json", "w") as f:
        json.dump(records, f, indent=2)

    print(f"Saved -> {config.OUTPUTS_DIR / 'qualitative_comparison.json'}")
    print("Note: these 5 rows are the lowest confidence predictions in the entire dataset, "
          "selected deliberately to stress test the boundary. They are not representative "
          "of normal flagging behavior. See the README for dataset wide flagging rates.\n")
    for r in records:
        print(f"\nLog: {r['log_message']}")
        print(f"  True label:     {r['true_label']}")
        print(f"  Local model:    {r['local_model']['label']} "
              f"(confidence: {r['local_model']['confidence']:.2f}, "
              f"correct: {r['local_model_correct']})")
        print(f"  Zero-shot LLM:  {r['zero_shot_llm']['label']} "
              f"(correct: {r['zero_shot_llm_correct']}) "
              f"{r['zero_shot_llm']['reasoning']}")

    return records

def run_three_way_comparison():
    import json
    import pandas as pd
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support
    from src.infer import load_model, classify_log_entry, classify_with_routing

    if not config.ANTHROPIC_API_KEY:
        print("No ANTHROPIC_API_KEY set — zero-shot LLM and hybrid paths require a live API call. "
              "Set ANTHROPIC_API_KEY and re-run.")
        return

    test_path = config.OUTPUTS_DIR / "held_out_test_set.csv"
    if not test_path.exists():
        print("No held-out test set found. Run `python main.py train` first.")
        return

    test_df = pd.read_csv(test_path)
    label_meta = load_label_metadata()
    vectorizer, classifier = load_model()

    print(f"Running three-way comparison on {len(test_df)} held-out rows...\n")

    rows = []
    for _, row in test_df.iterrows():
        message = row["log_message"]
        true_label = row["root_cause_label"]
        local = classify_log_entry(message, vectorizer, classifier)
        llm = classify_with_zero_shot_llm(message, label_meta)
        hybrid = classify_with_routing(message, vectorizer, classifier, label_meta)
        rows.append({
            "true_label": true_label,
            "local_pred": local["predicted_label"],
            "llm_pred": llm["label"] or "",
            "hybrid_pred": hybrid["predicted_label"],
            "routed_to": hybrid["routed_to"],
        })

    y_true = [r["true_label"] for r in rows]
    y_local = [r["local_pred"] for r in rows]
    y_llm = [r["llm_pred"] for r in rows]
    y_hybrid = [r["hybrid_pred"] for r in rows]

    def _metrics(yt, yp):
        acc = accuracy_score(yt, yp)
        p, r, f1, _ = precision_recall_fscore_support(yt, yp, average="macro", zero_division=0)
        return float(acc), float(p), float(r), float(f1)

    lm = _metrics(y_true, y_local)
    zm = _metrics(y_true, y_llm)
    hm = _metrics(y_true, y_hybrid)

    routing_counts = {}
    for r in rows:
        routing_counts[r["routed_to"]] = routing_counts.get(r["routed_to"], 0) + 1

    print("Hybrid routing breakdown:")
    for dest, count in sorted(routing_counts.items()):
        print(f"  {dest}: {count} / {len(rows)}")

    print(f"\n{'Metric':<20} {'Local':>8}  {'Zero-shot LLM':>14}  {'Hybrid':>8}")
    print(f"{'Accuracy':<20} {lm[0]:>8.3f}  {zm[0]:>14.3f}  {hm[0]:>8.3f}")
    print(f"{'Macro Precision':<20} {lm[1]:>8.3f}  {zm[1]:>14.3f}  {hm[1]:>8.3f}")
    print(f"{'Macro Recall':<20} {lm[2]:>8.3f}  {zm[2]:>14.3f}  {hm[2]:>8.3f}")
    print(f"{'Macro F1':<20} {lm[3]:>8.3f}  {zm[3]:>14.3f}  {hm[3]:>8.3f}")

    disagreements = [r for r in rows if not (r["local_pred"] == r["llm_pred"] == r["hybrid_pred"])]
    if disagreements:
        print(f"\nRows where approaches disagree ({len(disagreements)}):")
        print(f"  {'True':<8} {'Local':<8} {'LLM':<8} {'Hybrid':<8} Route")
        for r in disagreements:
            print(f"  {r['true_label']:<8} {r['local_pred']:<8} {r['llm_pred']:<8} "
                  f"{r['hybrid_pred']:<8} {r['routed_to']}")

    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = config.OUTPUTS_DIR / "comparison_results.json"
    with open(out_path, "w") as f:
        json.dump({
            "metrics": {
                "local":         {"accuracy": lm[0], "macro_precision": lm[1], "macro_recall": lm[2], "macro_f1": lm[3]},
                "zero_shot_llm": {"accuracy": zm[0], "macro_precision": zm[1], "macro_recall": zm[2], "macro_f1": zm[3]},
                "hybrid":        {"accuracy": hm[0], "macro_precision": hm[1], "macro_recall": hm[2], "macro_f1": hm[3]},
            },
            "routing_breakdown": routing_counts,
            "rows": rows,
        }, f, indent=2)
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    run_comparison()