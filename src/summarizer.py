import re
import config 
from anthropic import Anthropic
import argparse

import logging
from src.utils import extract_log_context, format_summary_for_display

logger = logging.getLogger(__name__)


import config
from src.infer import load_model, classify_log_entry
from src.dataloader import load_label_metadata
from src.utils import extract_log_context,format_summary_for_display

def build_template_summary(log_message, classification_result, label_meta):
    context = extract_log_context(log_message)
    predicted_label = classification_result["predicted_label"]
    meta = label_meta.get(predicted_label, {})

    issue_parts = []
    if context["service"]:
        issue_parts.append(f"Service '{context['service']}'")
    if context["status_code"]:
        issue_parts.append(f"returned status {context['status_code']}")
    issue_line = " ".join(issue_parts) if issue_parts else "An error was logged"

    return {
        "issue": issue_line,
        "likely_cause": meta.get("description", "No description available"),
        "suggested_action": meta.get("typical_resolution", "No resolution available"),
        "confidence": classification_result["confidence"],
        "source": "template",
    }

def build_llm_prompt(log_message, classification_result, label_meta):
    predicted_label = classification_result["predicted_label"]
    meta = label_meta.get(predicted_label, {})

    prompt = f"""You are an AIOps assistant summarizing a system error log for an operations engineer.

Log message: "{log_message}"

A classifier has predicted this log's root cause as: {predicted_label} ({meta.get('label', 'Unknown')})
Category description: {meta.get('description', 'N/A')}
Typical resolution for this category: {meta.get('typical_resolution', 'N/A')}
Classifier confidence: {classification_result['confidence']:.2f}

Write a concise, structured summary with exactly these four fields, each on its own line:
Issue: <one sentence describing what happened, grounded in the actual log message>
Likely Cause: <one sentence, informed by the category description but specific to this log>
Suggested Action: <one sentence, specific and actionable>
Confidence: <restate the classifier confidence as a percentage>

Do not include any other text, headers, or explanation outside these four lines."""

    return prompt

def parse_llm_response(response_text):
    fields = {"issue": None, "likely_cause": None, "suggested_action": None, "confidence_text": None}
    field_map = {
        "issue:": "issue",
        "likely cause:": "likely_cause",
        "suggested action:": "suggested_action",
        "confidence:": "confidence_text",
    }

    for line in response_text.strip().split("\n"):
        line_lower = line.strip().lower()
        for prefix, key in field_map.items():
            if line_lower.startswith(prefix):
                fields[key] = line.strip()[len(prefix):].strip()
                break

    return fields

def is_valid_llm_response(fields):
    required = ["issue", "likely_cause", "suggested_action"]
    return all(fields.get(key) for key in required)

def call_llm_api(prompt):
    client = Anthropic(api_key=config.ANTHROPIC_API_KEY)
    response = client.messages.create(
        model=config.ANTHROPIC_MODEL,
        max_tokens=config.LLM_MAX_TOKENS,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.content[0].text

def build_llm_summary(log_message, classification_result, label_meta):
    try:
        prompt = build_llm_prompt(log_message, classification_result, label_meta)
        response_text = call_llm_api(prompt)
        fields = parse_llm_response(response_text)

        if not is_valid_llm_response(fields):
            logger.warning("LLM response did not match expected format, falling back to template")
            return build_template_summary(log_message, classification_result, label_meta)

        return {
            "issue": fields["issue"],
            "likely_cause": fields["likely_cause"],
            "suggested_action": fields["suggested_action"],
            "confidence": classification_result["confidence"],
            "source": "llm",
        }

    except Exception as e:
        logger.warning(f"LLM summarizer unavailable ({type(e).__name__}: {e}), falling back to template")
        return build_template_summary(log_message, classification_result, label_meta)
    
def summarize(log_message, classification_result, label_meta):
    # prefer LLM summary when API key is configured, fall back to rule based template otherwise
    if config.ANTHROPIC_API_KEY:
        return build_llm_summary(log_message, classification_result, label_meta)
    else:
        return build_template_summary(log_message, classification_result, label_meta)
    

def run_summarize(message):
    vectorizer, classifier = load_model()
    classification_result = classify_log_entry(message, vectorizer, classifier)
    label_meta = load_label_metadata()

    print(f"Predicted root cause: {classification_result['predicted_label']}  "
          f"(confidence: {classification_result['confidence']:.3f})\n")

    summary = summarize(message, classification_result, label_meta)
    print(format_summary_for_display(summary))


def run_hybrid_infer(message):
    # deferred import avoids circular dependency at module load time
    from src.infer import classify_with_routing

    if not config.ANTHROPIC_API_KEY:
        print("Warning: ANTHROPIC_API_KEY not set. Flagged predictions will fall back to the local model.\n")

    vectorizer, classifier = load_model()
    label_meta = load_label_metadata()
    result = classify_with_routing(message, vectorizer, classifier, label_meta)

    print(f"Predicted:    {result['predicted_label']}")
    print(f"Confidence:   {result['confidence']:.3f}")
    print(f"Needs review: {result['needs_review']}")
    print(f"Routed to:    {result['routed_to']}")
    if result.get("llm_reasoning"):
        print(f"LLM reasoning: {result['llm_reasoning']}")
    print(f"Top candidates: {result['top_candidates']}\n")

    summary = summarize(message, result, label_meta)
    print(format_summary_for_display(summary))


def main():
    parser = argparse.ArgumentParser(description="Generate a structured summary for a log entry")
    parser.add_argument("--input", type=str, required=True, help="A single log message to summarize")
    args = parser.parse_args()

    vectorizer, classifier = load_model()
    classification_result = classify_log_entry(args.input, vectorizer, classifier)
    label_meta = load_label_metadata()

    print(f"Predicted root cause: {classification_result['predicted_label']}  "
          f"(confidence: {classification_result['confidence']:.3f})\n")

    summary = summarize(args.input, classification_result, label_meta)
    print(format_summary_for_display(summary))


if __name__ == "__main__":
    main()