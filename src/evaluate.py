import joblib
import config
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_recall_fscore_support

import matplotlib; matplotlib.use("Agg")  # Agg backend renders figures to file without requiring a display or GUI
import matplotlib.pyplot as plt
import seaborn as sns

from collections import Counter
from src.dataloader import load_raw_dataset

import json
from src.dataloader import load_label_metadata

def load_artifacts():
    vectorizer = joblib.load(config.VECTORIZER_PATH)
    classifier = joblib.load(config.CLASSIFIER_PATH)
    return vectorizer, classifier

def evaluate_on_test_set(test_df: pd.DataFrame) -> dict:
    vectorizer, classifier = load_artifacts()
    X_test = vectorizer.transform(test_df["log_message"])
    y_true = test_df["root_cause_label"].values
    y_pred = classifier.predict(X_test)

    labels = sorted(set(y_true) | set(y_pred))
    report_dict = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    report_text = classification_report(y_true, y_pred, labels=labels, zero_division=0)

    acc = accuracy_score(y_true, y_pred)
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    precision_w, recall_w, f1_w, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    cm = confusion_matrix(y_true, y_pred, labels=labels)

    return {
        "labels": labels,
        "y_true": list(y_true),
        "y_pred": list(y_pred),
        "accuracy": float(acc),
        "macro": {"precision": float(precision_macro), "recall": float(recall_macro), "f1": float(f1_macro)},
        "weighted": {"precision": float(precision_w), "recall": float(recall_w), "f1": float(f1_w)},
        "per_class_report": report_dict,
        "report_text": report_text,
        "confusion_matrix": cm.tolist(),
    }


def save_confusion_matrix_plot(cm, labels, label_meta, path):
    display_labels = [f"{l}\n{label_meta.get(l, {}).get('label', '')}" for l in labels]
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=display_labels, yticklabels=display_labels, ax=ax, cbar=True,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix — Root Cause Classification (held-out test set)")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=8)
    plt.setp(ax.get_yticklabels(), rotation=0, fontsize=8)
    plt.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

def generate_error_analysis(results: dict, test_df: pd.DataFrame, label_meta: dict) -> str:
    y_true = results["y_true"]
    y_pred = results["y_pred"]
    messages = test_df["log_message"].tolist()
    ids = test_df["log_id"].tolist()

    mistakes = [
        (ids[i], messages[i], y_true[i], y_pred[i])
        for i in range(len(y_true)) if y_true[i] != y_pred[i]
    ]

    lines = []
    lines.append(f"Held-out test set: {len(y_true)} examples, {len(mistakes)} misclassified.\n")

    if not mistakes:
        lines.append("No misclassifications on the held-out test set. With only "
                    f"{len(y_true)} test examples this is encouraging but should be read "
                    "alongside the cross-validation results, which are more statistically "
                    "informative at this sample size.")
        return "\n".join(lines)

    lines.append("Misclassified examples:")
    for log_id, msg, true_label, pred_label in mistakes:
        true_name = label_meta.get(true_label, {}).get("label", true_label)
        pred_name = label_meta.get(pred_label, {}).get("label", pred_label)
        lines.append(f"  - {log_id}: true={true_label} ({true_name}) -> predicted={pred_label} ({pred_name})")
        lines.append(f"      \"{msg}\"")

    from collections import Counter
    pair_counts = Counter((t, p) for _, _, t, p in mistakes)
    recurring = [pair for pair, c in pair_counts.items() if c > 1]
    lines.append("")
    if recurring:
        for (t, p) in recurring:
            t_name = label_meta.get(t, {}).get("label", t)
            p_name = label_meta.get(p, {}).get("label", p)
            lines.append(f"Systematic confusion: {t} ({t_name}) is repeatedly mistaken for {p} ({p_name}). "
                        "This is worth a targeted look at the vocabulary overlap between these two "
                        "categories rather than treating it as random noise.")
    else:
        lines.append("Each mistake involves a different category pair — consistent with isolated "
                    "edge cases (e.g. ambiguous wording, a message that genuinely straddles two root "
                    "causes) rather than a systematic blind spot in the model.")

    return "\n".join(lines)
    
def save_per_class_f1_chart(metrics_summary, label_meta, path):
    labels = list(metrics_summary["per_class"].keys())
    f1_scores = [metrics_summary["per_class"][l]["f1"] for l in labels]
    display_names = [f"{l}\n{label_meta.get(l, {}).get('label', '')}" for l in labels]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(display_names, f1_scores, color="#4a6fa5")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("F1 score")
    ax.set_title("Per-Class F1 Score — Held-out Test Set")
    ax.axhline(metrics_summary["macro"]["f1"], color="#d9534f", linestyle="--", linewidth=1,
               label=f"Macro F1 avg ({metrics_summary['macro']['f1']:.2f})")
    ax.legend()
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=8)
    plt.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

def main():
    

    test_path = config.OUTPUTS_DIR / "held_out_test_set.csv"
    if not test_path.exists():
        raise FileNotFoundError(
            "No held-out test set found. Run `python main.py train` first."
        )
    test_df = pd.read_csv(test_path)
    label_meta = load_label_metadata()

    print("Scoring model against held-out test set...\n")
    results = evaluate_on_test_set(test_df)

    print(results["report_text"])
    print(f"\nOverall accuracy:      {results['accuracy']:.3f}")
    print(f"Macro    P/R/F1:       {results['macro']['precision']:.3f} / {results['macro']['recall']:.3f} / {results['macro']['f1']:.3f}")
    print(f"Weighted P/R/F1:       {results['weighted']['precision']:.3f} / {results['weighted']['recall']:.3f} / {results['weighted']['f1']:.3f}")

    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    with open(config.OUTPUTS_DIR / "classification_report.txt", "w") as f:
        f.write(results["report_text"])
        f.write(f"\n\nOverall accuracy: {results['accuracy']:.3f}\n")
        f.write(f"Macro P/R/F1:     {results['macro']['precision']:.3f} / {results['macro']['recall']:.3f} / {results['macro']['f1']:.3f}\n")
        f.write(f"Weighted P/R/F1:  {results['weighted']['precision']:.3f} / {results['weighted']['recall']:.3f} / {results['weighted']['f1']:.3f}\n")

    save_confusion_matrix_plot(
        results["confusion_matrix"], results["labels"], label_meta,
        config.OUTPUTS_DIR / "confusion_matrix.png",
    )

    error_analysis = generate_error_analysis(results, test_df, label_meta)
    with open(config.OUTPUTS_DIR / "error_analysis.txt", "w") as f:
        f.write(error_analysis)

    metrics_summary = {
        "accuracy": results["accuracy"],
        "macro": results["macro"],
        "weighted": results["weighted"],
        "per_class": {
            label: {
                "precision": results["per_class_report"][label]["precision"],
                "recall": results["per_class_report"][label]["recall"],
                "f1": results["per_class_report"][label]["f1-score"],
                "support": results["per_class_report"][label]["support"],
            }
            for label in results["labels"]
        },
    }
    with open(config.OUTPUTS_DIR / "metrics.json", "w") as f:
        json.dump(metrics_summary, f, indent=2)
        save_per_class_f1_chart(metrics_summary, label_meta, config.OUTPUTS_DIR / "per_class_f1.png")

    print(f"\nSaved -> {config.OUTPUTS_DIR / 'classification_report.txt'}")
    print(f"Saved -> {config.OUTPUTS_DIR / 'confusion_matrix.png'}")
    print(f"Saved -> {config.OUTPUTS_DIR / 'error_analysis.txt'}")
    print(f"Saved -> {config.OUTPUTS_DIR / 'metrics.json'}")
    print("\n--- Error analysis ---\n")
    print(error_analysis)


if __name__ == "__main__":
    main()