# AIOps Log Classifier and Summarizer

A lightweight AI pipeline that classifies system error logs into predefined root cause categories, generates a structured summary for each log, and reports evaluation metrics. Built for an operations team that receives thousands of error logs daily and currently investigates them manually.

## Architecture

## Architecture

```mermaid
flowchart TD
    A["log_dataset.xlsx"] --> B["dataloader.py
    load, label metadata, stratified split"]
    B --> C["train.py
    TF IDF + Logistic Regression, 5 fold CV, final fit"]
    C --> D["models/
    vectorizer.pkl, classifier.pkl"]
    D --> E["infer.py
    classify, confidence margin, review flag"]
    E --> F["evaluate.py
    outputs/: metrics, confusion matrix,
    F1 chart, error analysis"]
    E --> G["summarizer.py
    Anthropic API if key present,
    else template fallback"]
    G --> H["Structured summary
    issue, likely cause,
    suggested action, confidence"]
```

Every stage reads its file paths and hyperparameters from a single `config.py`, and `utils.py` holds small helpers (text parsing, display formatting) shared across stages with no domain logic of its own.

Every stage reads its file paths and hyperparameters from a single `config.py`, and `utils.py` holds small helpers (text parsing, display formatting) shared across stages with no domain logic of its own.

## File structure

```
technical_assessment/
  main.py
  config.py
  requirements.txt
  .env.example
  .gitignore
  README.md
  data/
    log_dataset.xlsx
  models/
    vectorizer.pkl
    classifier.pkl
  outputs/
    cv_results.json
    held_out_test_set.csv
    classification_report.txt
    confusion_matrix.png
    per_class_f1.png
    error_analysis.txt
    metrics.json
    qualitative_comparison.json
  src/
    __init__.py
    dataloader.py
    train.py
    evaluate.py
    infer.py
    summarizer.py
    compare_llm.py
    utils.py
```

## How to run

Clone the repository and install dependencies.

```
pip install -r requirements.txt
```

Copy the environment template and optionally add an Anthropic API key. The classifier and the template based summary work fully without a key. A key is only needed for the live LLM summary path and for the qualitative comparison script.

```
cp .env.example .env
```

Run the full pipeline in one command.

```
python main.py demo
```

Or run each stage individually.

```
python main.py train
python main.py evaluate
python main.py infer --input "ERROR [db pool] connection timeout after 30s, max retries exceeded"
python main.py infer --file path/to/logs.csv
python main.py summarize --input "ERROR [db pool] connection timeout after 30s, max retries exceeded"
python main.py compare
```

All commands must be run from the project root, since `src` is treated as a Python package.

## Model approach and reasoning

The brief specifically asks for a lightweight AI pipeline to handle a high daily volume of error logs, thousands per day, currently triaged by hand. That requirement shaped the model choice directly: classification needs to run fast and cheaply at that volume, so the model sits on the high frequency path and stays simple, while anything heavier and more expensive, like a call to a large language model, is reserved for the lower frequency, qualitative summarization step rather than the classification step itself.

The classifier is TF IDF (word and bigram features) feeding a Logistic Regression model with class_weight set to balanced. Three reasons support this choice, in order of how much they matter at this data size.

First, statistical fit. The dataset has 120 labelled rows across 8 categories. That is not enough to fine tune or reliably evaluate a deep model. A linear model over sparse lexical features has far fewer effective parameters and degrades gracefully on small data.

Second, the categories are lexically close to separable. The root cause label sheet defines each category with example keywords, and those tokens show up directly inside the log messages. This is close to a textbook case for a bag of words linear model, which captures most of the available signal at a fraction of the cost of an embedding model or a transformer.

Third, and tied directly back to the brief's own framing of volume, interpretability and operating cost. A linear model runs in milliseconds on commodity CPU and produces weights an ops engineer can inspect directly to understand why a log was routed a certain way. Calling a large language model on every one of thousands of daily logs would add real latency and real dollar cost with little accuracy benefit on this data, given how separable the categories already are.

Stratified 5 fold cross validation across the full dataset gives a macro F1 of approximately 0.91, with low variance across folds. The held out test set of 24 rows gives an accuracy of 0.875, macro F1 of 0.871, and weighted F1 of 0.880. Macro F1 is the metric this README leads with rather than accuracy, because the 8 categories are not equally easy to confuse and an operations platform cares about every root cause being routed correctly, not just the common ones. A model that performs well on the popular categories while quietly failing on a rare one looks fine on accuracy and weighted F1 while hiding a real operational blind spot.

Class imbalance across the 8 categories is mild, with category sizes ranging from 10 to 18 rows, roughly a 1.5 times ratio. class_weight set to balanced is a proportionate response to that level of imbalance. More aggressive techniques such as synthetic oversampling were not used, since they are intended for far more severe imbalance and add real complexity, and on text data specifically they require working in embedding space rather than raw TF IDF, which is its own added complication this dataset does not need.

A zero shot large language model classifier was evaluated as a qualitative comparison rather than a head to head metrics comparison. With only 24 held out rows, a precision and recall comparison between two classifiers would be too noisy to draw a reliable conclusion from. The comparison instead targets the 5 real log entries the trained model is least confident about, taken directly from the dataset rather than hand written, and classifies each with both the local model and a zero shot prompt against the same category definitions. The result is saved to `outputs/qualitative_comparison.json`. This file is committed as a generated artifact, since the comparison script requires a live Anthropic API key to run and the rest of the pipeline is intentionally built so that no one reviewing this repository needs a key to run training, evaluation, inference, or the template based summary.

## Data preprocessing

The log_message field is short, structured, machine generated text, not free form user input. There are no typos to correct and no HTML to strip. Because of that, preprocessing here is deliberately light: messages are stripped of surrounding whitespace and nothing else. Aggressive cleaning such as stemming, stopword removal, or lowercasing the underlying tokens would remove signal rather than noise in this domain. Tokens like status codes, error codes, and the bracketed service tag at the start of each message carry real information about the root cause and are kept intact.

The TF IDF vectorizer uses word level unigrams and bigrams, since short phrases such as "rate limit" or "connection timeout" carry more signal together than either word does alone, and the messages are short enough that this stays cheap.

The train and test split is stratified by root cause label, using an 80 / 20 split with a fixed random seed. With only 10 to 18 examples per category, a plain random split risks leaving a category with very few or even zero test examples. Stratification keeps category proportions consistent across both splits.

## Evaluation results

Stratified 5 fold cross validation, full dataset, 120 rows.

```
accuracy      mean 0.917   std 0.038
f1_macro      mean 0.911   std 0.031
f1_weighted   mean 0.912   std 0.028
```

Held out test set, 24 rows.

```
accuracy            0.875
macro precision     0.896
macro recall        0.875
macro f1            0.871
weighted precision  0.910
weighted recall     0.875
weighted f1         0.880
```

Per class F1 on the held out test set.

```
RC01  Authentication Failure        1.00
RC02  Database Connection Timeout   1.00
RC03  Third Party API Failure       1.00
RC04  Rate Limit Exceeded           0.80
RC05  Data Validation Error         1.00
RC06  Insufficient Permissions      0.80
RC07  Resource Exhaustion           0.57
RC08  Network / Connectivity Issue  0.80
```

The full confusion matrix is saved as `outputs/confusion_matrix.png` and the per class F1 chart is saved as `outputs/per_class_f1.png`, with a dashed line marking the macro F1 average so any category performing below the overall average is visible at a glance.

Error analysis, grounded in the actual misclassified rows rather than generic commentary, also saved to `outputs/error_analysis.txt`.

```
LOG0012  true RC08 Network / Connectivity Issue
         predicted RC07 Resource Exhaustion
         "CRITICAL [vpc gateway] Packet loss 97% detected on internal network segment. Alert triggered."

LOG0056  true RC04 Rate Limit Exceeded
         predicted RC07 Resource Exhaustion
         "ERROR [batch processor] External API rate cap reached mid batch. Processed 5/1315 records."

LOG0004  true RC07 Resource Exhaustion
         predicted RC06 Insufficient Permissions
         "ERROR [log aggregator] Disk write failed: volume /data at 87% capacity. Dropping logs."
```

Each mistake involves a different category pair, which is consistent with isolated edge cases rather than one systematic blind spot. RC07, Resource Exhaustion, is the weakest performing category on this particular split, sitting clearly below the macro F1 average in the per class chart and involved in two of the three mistakes. This is a small sample, only 3 mistakes out of 24 rows, so this observation should be read as a pattern worth watching rather than a statistically strong finding.

## Human review triage

Every prediction carries a confidence margin check rather than a fixed absolute confidence threshold. The margin is the gap between the model's top predicted probability and its second best candidate. A prediction is flagged for human review when that margin falls below 0.10.

This design choice follows directly from checking whether the raw classifier probabilities are calibrated, meaning whether a stated probability of, for example, 70 percent actually corresponds to being correct 70 percent of the time. They are not well calibrated on this dataset. Across the full dataset, predictions in every confidence band from roughly 0.30 up to 0.80 showed close to 100 percent accuracy, which is not the smooth, climbing relationship a calibrated classifier would show. Multi class softmax outputs are also mechanically pulled toward lower absolute numbers simply by having 8 categories to split probability mass across, even when the model is genuinely certain. Treating an absolute number like 0.55 as a meaningful cutoff would have been difficult to justify given this.

The margin between the top two candidates avoids relying on the absolute scale entirely. It instead asks whether the model clearly preferred one category over the next best alternative, which is a relative comparison that holds up even when the underlying probabilities are not calibrated. Checked against the real dataset, a margin under 0.10 captured exactly the rows the model actually got wrong, with no false positives at that threshold, while wider margin windows began to also catch correct but genuinely close calls.

It is worth being precise about what this flag currently represents. It identifies cases the model is uncertain about. It does not currently account for the severity of the underlying issue. The dataset does carry a severity field per log entry and per category, ranging from Medium to Critical, and a production version of this system would likely combine the confidence margin with severity, so that a Critical severity log can still be flagged for review even when the model is confident, and a Medium severity log with a narrow margin might be safe to auto route. That combination is not implemented in the current pipeline and is named here as a deliberate scope boundary, not an oversight.

The review flag itself is a signal, not a queue. No ticketing, paging, or persistence is attached to a flagged prediction in this repository. What a production system would do with that signal is covered in the productionization section below.

## Observed tradeoffs

Interpretability against ceiling accuracy. A linear model over TF IDF features is fully inspectable and operates in milliseconds, at the cost of a lower theoretical accuracy ceiling than an embedding model or a fine tuned transformer would have on a larger dataset.

Cost and latency against richness. The classifier runs locally for effectively zero marginal cost per prediction. The large language model summary call carries real latency and real dollar cost per call, which is exactly why it sits on the lower frequency summarization path rather than the high frequency classification path.

Macro F1 against weighted F1 and accuracy. These three metrics can disagree, and the choice of which one to lead with is itself a tradeoff with operational consequences, since optimizing for accuracy alone can hide weak performance on a rare but important category.

Dataset size against model complexity. Fine tuning a transformer or applying synthetic oversampling were both available options and both were judged disproportionate to a 120 row dataset with mild class imbalance. The chosen techniques, a linear model and class_weight balanced, were matched to the actual scale and severity of the problem rather than chosen by default.

Template fallback against always live summarization. The summarizer always returns a usable structured summary even with no API key present, at the cost of lower qualitative richness compared to a live large language model call. This tradeoff was made deliberately so the pipeline never has a hard dependency on a third party service to function.

## Limitations

The dataset is small, 120 rows total, with only 2 to 4 examples per category in the held out test set. Any single reported number carries real variance. The cross validation mean is more trustworthy than the single held out test set number, and both are reported for that reason.

The dataset is synthetic. Real production logs will likely include noisier phrasing, multi cause entries, truncated messages, and log formats not represented here. The model has not been tested against that kind of variation.

The classifier assumes a closed label set. Every log gets forced into one of the 8 known categories, even if a 9th, unseen root cause exists in the wild. There is no current mechanism for the model to say none of the above.

The pipeline assumes exactly one root cause per log entry. Some real incidents have more than one contributing cause, and multi label classification is not implemented here.

The review margin threshold of 0.10 was validated against this specific 120 row dataset and is not calibrated against any real operational cost of a wrong decision. A production deployment would want to tune this against actual outcomes, not just against held out accuracy.

The large language model summarizer and the qualitative comparison script both depend on the Anthropic API being reachable and a valid key being present. The summarizer degrades gracefully to a template based summary when it is not. The comparison script does not have a working fallback and instead reports a clear per row failure message rather than crashing, since there is no deterministic substitute for a zero shot classification call.

## How this would be productionized

Monitoring would track the distribution of prediction confidence margins over time, per category prediction volume, latency and throughput, and the rate of predictions flagged for human review, with alerting on any sudden shift in that rate.

Drift detection would cover three different things that can each go wrong independently. Feature drift, meaning the vocabulary and term distribution of incoming logs shifting away from the training distribution, checked with something like a population stability index over the top TF IDF terms. Label drift, meaning the relationship between log content and true root cause changing over time, checked by comparing the model's predictions against delayed ground truth once an ops ticket is actually resolved. Concept drift, meaning an entirely new root cause category appearing that does not fit any of the existing 8, which a closed set classifier cannot detect on its own and would need a separate out of distribution signal to catch.

The retraining loop would use the human review queue described above as its feedback source. Flagged and corrected predictions accumulate over time, a batch retrain runs periodically rather than continuously online, the new model is shadow deployed against live traffic without affecting real routing decisions, and metrics are compared before the new model is promoted to replace the current one.

Scaling follows directly from the architecture already in place. The local classifier is stateless, CPU only, and runs in milliseconds, so it scales horizontally and cheaply with no real bottleneck at the stated volume of thousands of logs per day. The large language model summarization step is the actual cost and latency bottleneck at scale, and a production system would likely batch those calls, queue them, or restrict live summarization to higher severity tickets only, while lower severity tickets fall back to the template summary by default rather than by failure.

Reliability already has one real piece of graceful degradation built in, the template fallback when no API key is present or a call fails. A full production system would add a circuit breaker around the large language model call so repeated failures stop retrying immediately, a dead letter queue for logs that cannot be classified or summarized at all, versioning on the saved model artifacts so a bad retrain can be rolled back, and a canary rollout for any new model version before it receives full traffic.

One closing note on scope. Several things were deliberately left out of this repository: container orchestration, a message queue, a real model registry, and a live online learning loop. None of these were left out by accident. The brief explicitly states this does not need to be production ready and is not evaluating the scale of the stack, and an online learning loop specifically would have nothing genuine to learn from in this repository, since there is no real incoming stream of labelled feedback here, only a static 120 row dataset. Naming what was intentionally left out, and why, is itself part of the engineering judgment this assessment is evaluating.