"""
Single CLI entrypoint for the whole pipeline. Wraps every stage (train,
evaluate, infer, summarize, compare) behind one command so the demo video
is a handful of clean commands rather than a tour through source files.
"""
import argparse

import config


def cmd_train(args):
    from src.train import main as train_main
    train_main()


def cmd_evaluate(args):
    from src.evaluate import main as evaluate_main
    evaluate_main()


def cmd_infer(args):
    from src.infer import run_infer
    run_infer(input_message=args.input, filepath=args.file)


def cmd_summarize(args):
    from src.summarizer import run_summarize
    run_summarize(args.input)


def cmd_compare(args):
    from src.compare_llm import run_three_way_comparison
    run_three_way_comparison()


def cmd_hybrid(args):
    infer_msg = getattr(args, "infer", None)
    if infer_msg:
        from src.summarizer import run_hybrid_infer
        run_hybrid_infer(infer_msg)
    else:
        from src.infer import run_hybrid_eval
        run_hybrid_eval()


def cmd_demo(args):
    sample_message = (
        "ERROR [query-executor] Failed to acquire DB connection from pool: "
        "all 15 connections exhausted."
    )
    print("\n[1/4] Training the model...\n")
    cmd_train(args)

    print("\n[2/4] Evaluating against the held-out test set...\n")
    cmd_evaluate(args)

    print(f"\n[3/4] Running inference on a sample log message:\n  \"{sample_message}\"\n")
    args.input = sample_message
    args.file = None
    cmd_infer(args)

    print("\n[4/4] Generating a structured summary for the same message:\n")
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

    subparsers.add_parser("compare", help="Three-way metrics comparison: local model vs zero-shot LLM vs hybrid routing")

    hybrid_parser = subparsers.add_parser("hybrid", help="Run classify_with_routing on the held-out test set and report its metrics")
    hybrid_parser.add_argument("--infer", type=str, metavar="LOG_MESSAGE",
                               help="Classify and summarize a single log message using the hybrid routing pipeline")

    subparsers.add_parser("demo", help="Run train -> evaluate -> infer -> summarize in sequence")

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    commands = {
        "train":    cmd_train,
        "evaluate": cmd_evaluate,
        "infer":    cmd_infer,
        "summarize": cmd_summarize,
        "compare":  cmd_compare,
        "hybrid":   cmd_hybrid,
        "demo":     cmd_demo,
    }

    commands[args.command](args)


if __name__ == "__main__":
    main()
