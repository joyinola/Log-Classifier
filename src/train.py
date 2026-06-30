
import json

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

import config
from src.dataloader import load_raw_dataset, stratified_split


def build_pipeline():
    vectorizer = TfidfVectorizer(**config.TFIDF_PARAMS)
    classifier = LogisticRegression(**config.LOGREG_PARAMS)
    return vectorizer, classifier


def run_cross_validation(df) -> dict:
    X = df["log_message"].values
    y = df["root_cause_label"].values

    # pipeline ensures the vectorizer is refit on each fold so test vocabulary cannot leak into training
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(**config.TFIDF_PARAMS)),
        ("clf", LogisticRegression(**config.LOGREG_PARAMS)),
    ])

    skf = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_SEED)

    scores = {}
    for metric in ["accuracy", "f1_macro", "f1_weighted"]:
        cv_scores = cross_val_score(pipe, X, y, cv=skf, scoring=metric)
        scores[metric] = {
            "mean": float(np.mean(cv_scores)),
            "std": float(np.std(cv_scores)),
            "folds": [float(s) for s in cv_scores],
        }
    return scores


def train_final_model(train_df):
    vectorizer, classifier = build_pipeline()
    X_train = vectorizer.fit_transform(train_df["log_message"])
    y_train = train_df["root_cause_label"]
    classifier.fit(X_train, y_train)
    return vectorizer, classifier


def main():
    print("=" * 70)
    print("STEP 1/3 — Loading dataset")
    print("=" * 70)
    df = load_raw_dataset()
    print(f"Loaded {len(df)} log entries, {df['root_cause_label'].nunique()} root cause categories\n")

    print("=" * 70)
    print(f"STEP 2/3 — Stratified {config.CV_FOLDS}-fold cross-validation (full dataset, n={len(df)})")
    print("=" * 70)
    cv_scores = run_cross_validation(df)
    for metric, vals in cv_scores.items():
        print(f"  {metric:14s}: {vals['mean']:.3f} +/- {vals['std']:.3f}  (folds: {[round(f,3) for f in vals['folds']]})")
    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.OUTPUTS_DIR / "cv_results.json", "w") as f:
        json.dump(cv_scores, f, indent=2)
    print(f"\nSaved -> {config.OUTPUTS_DIR / 'cv_results.json'}\n")

    print("=" * 70)
    print("STEP 3/3 — Fitting final model on train split, holding out test split")
    print("=" * 70)
    train_df, test_df = stratified_split(df)
    print(f"Train: {len(train_df)} rows | Held-out test: {len(test_df)} rows")
    vectorizer, classifier = train_final_model(train_df)

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, config.VECTORIZER_PATH)
    joblib.dump(classifier, config.CLASSIFIER_PATH)
    test_df.to_csv(config.OUTPUTS_DIR / "held_out_test_set.csv", index=False)

    print(f"Saved vectorizer -> {config.VECTORIZER_PATH}")
    print(f"Saved classifier -> {config.CLASSIFIER_PATH}")
    print(f"Saved held-out test set -> {config.OUTPUTS_DIR / 'held_out_test_set.csv'}")
    print("\nTraining complete. Run `python main.py evaluate` to score the held-out set,")
    print("or `python main.py infer` to classify new log lines.")


if __name__ == "__main__":
    main()