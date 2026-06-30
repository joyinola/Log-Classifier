from src.infer import classify_log_entry
from src.summarizer import call_llm_api

import json
import config
import joblib
import config

from src.dataloader import load_raw_dataset
from src.infer import load_model
from src.dataloader import load_label_metadata
from src.infer import classify_log_entry
from src.summarizer import call_llm_api

def get_edge_case_log_messages(n=5):
   
    df = load_raw_dataset()
    vectorizer = joblib.load(config.VECTORIZER_PATH)
    classifier = joblib.load(config.CLASSIFIER_PATH)

    X = vectorizer.transform(df["log_message"])
    probabilities = classifier.predict_proba(X)
    top_confidence = probabilities.max(axis=1)

    df = df.copy()
    df["model_confidence"] = top_confidence
    # lowest confidence rows are the most ambiguous cases and best reveal disagreements between the two approaches
    lowest_confidence_rows = df.sort_values("model_confidence").head(n)

    return lowest_confidence_rows["log_message"].tolist()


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
    prompt = build_zero_shot_prompt(message, label_meta)
    response_text = call_llm_api(prompt)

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
    for message in edge_cases:
        local_result = classify_with_local_model(message, vectorizer, classifier)
        llm_result = classify_with_zero_shot_llm(message, label_meta)

        records.append({
            "log_message": message,
            "local_model": local_result,
            "zero_shot_llm": llm_result,
        })

    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.OUTPUTS_DIR / "qualitative_comparison.json", "w") as f:
        json.dump(records, f, indent=2)

    print(f"Saved -> {config.OUTPUTS_DIR / 'qualitative_comparison.json'}")
    for r in records:
        print(f"\nLog: {r['log_message']}")
        print(f"  Local model:    {r['local_model']['label']} (confidence: {r['local_model']['confidence']:.2f})")
        print(f"  Zero-shot LLM:  {r['zero_shot_llm']['label']} — {r['zero_shot_llm']['reasoning']}")

    return records

if __name__ == "__main__":
    run_comparison()
