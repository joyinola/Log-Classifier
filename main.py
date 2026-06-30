"""
Single CLI entrypoint for the whole pipeline. Wraps every stage (train,
evaluate, infer, summarize, compare) behind one command so the demo video
is a handful of clean commands rather than a tour through source files.
"""
import argparse
import sys

import config


def cmd_train(args):
    from src.train import main as train_main
    train_main()


def cmd_evaluate(args):
    from src.evaluate import main as evaluate_main
    evaluate_main()


def cmd_infer(args):
    from src.infer import load_model, classify_log_entry, load_log_messages_from_csv, \
        classify_batch, results_to_dataframe, print_classification_summary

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
        print("Provide --input \"<log message>\" or --file <path.csv>")


def cmd_summarize(args):
    from src.infer import load_model, classify_log_entry
    from src.dataloader import load_label_metadata
    from src.summarizer import summarize
    from src.utils import format_summary_for_display

    vectorizer, classifier = load_model()
    classification_result = classify_log_entry(args.input, vectorizer, classifier)
    label_meta = load_label_metadata()

    print(f"Predicted root cause: {classification_result['predicted_label']}  "
          f"(confidence: {classification_result['confidence']:.3f})\n")

    summary = summarize(args.input, classification_result, label_meta)
    print(format_summary_for_display(summary))


def cmd_compare(args):
    if not config.ANTHROPIC_API_KEY:
        print("No ANTHROPIC_API_KEY set — the qualitative comparison requires a live LLM call "
              "and has no offline fallback (unlike the summarizer). Set ANTHROPIC_API_KEY and re-run.")
        return
    from src.compare_llm import run_comparison
    run_comparison()


def cmd_demo(args):
    print("=" * 70)
    print("DEMO — full pipeline walkthrough")
    print("=" * 70)

    print("\n[1/4] Training the model...\n")
    cmd_train(args)

    print("\n[2/4] Evaluating against the held-out test set...\n")
    cmd_evaluate(args)

    sample_message = (
        "ERROR [query-executor] Failed to acquire DB connection from pool: "
        "all 15 connections exhausted."
    )
    print(f"\n[3/4] Running inference on a sample log message:\n  \"{sample_message}\"\n")
    args.input = sample_message
    args.file = None
    cmd_infer(args)

    print(f"\n[4/4] Generating a structured summary for the same message:\n")
    cmd_summarize(args)

    print("\nDemo complete.")


def build_parser():
    parser = argparse.ArgumentParser(
        description="AIOps log classifier and summarizer — CLI entrypoint"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("train", help="Train the classifier and run cross-validation")
    subparsers.add_parser("evaluate", help="Score the held-out test set and generate reports")

    infer_parser = subparsers.add_parser("infer", help="Classify a log message or CSV of messages")
    infer_parser.add_argument("--input", type=str, help="A single log message to classify")
    infer_parser.add_argument("--file", type=str, help="Path to a CSV file with a log_message column")

    summarize_parser = subparsers.add_parser("summarize", help="Classify and summarize a log message")
    summarize_parser.add_argument("--input", type=str, required=True, help="A single log message")

    subparsers.add_parser("compare", help="Run the qualitative local-model vs zero-shot-LLM comparison")

    demo_parser = subparsers.add_parser("demo", help="Run train -> evaluate -> infer -> summarize in sequence")

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    commands = {
        "train": cmd_train,
        "evaluate": cmd_evaluate,
        "infer": cmd_infer,
        "summarize": cmd_summarize,
        "compare": cmd_compare,
        "demo": cmd_demo,
    }

    commands[args.command](args)


if __name__ == "__main__":
    main()