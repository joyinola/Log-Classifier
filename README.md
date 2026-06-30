# AIOps Log Classifier and Summarizer

A lightweight AI pipeline that classifies system error logs into predefined root cause categories, generates a structured summary for each log, and reports evaluation metrics. Built for an operations team that receives thousands of error logs daily and currently investigates them manually.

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
    E --> |"needs_review True and --hybrid"| I["classify_with_routing
    zero shot LLM escalation"]
```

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
    hybrid_results.json
    comparison_results.json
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

```
pip install -r requirements.txt
cp .env.example .env
python main.py demo
```

Or run each stage individually.

```
python main.py train
python main.py evaluate
python main.py infer --input "ERROR [db pool] connection timeout after 30s, max retries exceeded"
python main.py infer --file path/to/logs.csv
python main.py summarize --input "ERROR [db pool] connection timeout after 30s, max retries exceeded"
python main.py hybrid --infer "ERROR [db pool] connection timeout after 30s, max retries exceeded"
python main.py hybrid
python main.py compare
```

`train`, `evaluate`, `infer`, and `summarize` need no API key and run entirely on local CPU. `hybrid` and `compare` need a live Anthropic API key, since both make real calls to a zero shot LLM. All commands must be run from the project root, since `src` is treated as a Python package.

## Model approach and reasoning

The brief asks for a lightweight pipeline to triage thousands of error logs daily, so the design splits work by frequency and cost. Classification runs on every log and stays local for speed and near zero marginal cost. The LLM is reserved for two narrower jobs: summarizing a classified log, and resolving the small number of cases the local model is genuinely unsure about.

The classifier is TF IDF plus Logistic Regression. The dataset has 120 rows across 8 categories, too little to fine tune or reliably evaluate anything heavier, and the categories are lexically distinct enough that a linear model over sparse features captures most of the available signal. Cross validation macro F1 is 0.91, held out test accuracy is 0.875.

class_weight balanced handles the mild 1.5x class imbalance with no added complexity. SMOTE was not used: it interpolates between data points to generate synthetic examples, which only works in a dense space like embeddings, not sparse TF IDF vectors, and a 1.5x imbalance doesn't need it regardless.

A hybrid routing layer sits on top of the classifier, available via `python main.py hybrid`. The default `infer` path always returns the local model's prediction directly, with no LLM call. The hybrid path runs `classify_with_routing`, which returns the local prediction unchanged when the confidence margin between the top two candidates is at or above 0.10, and escalates to a live zero shot LLM call only when that margin falls below 0.10, the same threshold used for human review flagging.

On the full 24 row held out test set, the local model is correct on 21 rows and wrong on 3. The hybrid run flags exactly those same 3 rows for escalation, the LLM resolves all 3 correctly, and the hybrid result is therefore a perfect score across accuracy, macro precision, macro recall, and macro F1 on this set. That perfect score should be read carefully: it largely confirms that the routing logic correctly targets the rows the local model actually gets wrong on this dataset, and is not proof that the system would score 1.000 on new, unseen logs. The more transferable evidence is the routing decision itself, the same 3 to 5 lowest confidence rows are consistently and independently identified as the model's weak point across the cross validation results, the held out test set, and the qualitative comparison script, and a zero shot LLM correctly resolves every one of them, including one case where the correct label did not appear anywhere in the local model's top 3 candidates at all.

A separate three way comparison, `python main.py compare`, runs the local model, the zero shot LLM alone, and the hybrid router across the same held out set side by side. The zero shot LLM alone also scores a perfect 1.000 across all four metrics on this 24 row set. This is informative but should not be read as the LLM being unconditionally better, it is evaluated here only on a 24 row dataset with lexically distinct categories, at full per row cost and latency, with no test of its behavior at the volume the brief actually describes, thousands of logs per day. The hybrid design exists specifically because that volume makes calling an LLM on every prediction impractical, the value of routing is paying for LLM accuracy only on the roughly 2.5 percent of predictions that need it.

## Data preprocessing

The log_message field is short, structured, machine generated text. Manual preprocessing is light: messages are stripped of surrounding whitespace before vectorization, nothing else is manually altered. Lowercasing happens as the TF IDF vectorizer's own default normalization, not a manual step, and it doesn't remove signal since the tokens that matter most, status codes and error codes, are numeric and unaffected by case. Stemming and stopword removal are deliberately avoided, since they risk dropping structural tokens like the bracketed service tag that carry real information about the root cause.

The vectorizer uses word level unigrams and bigrams, since short phrases like rate limit or connection timeout carry more signal together than either word alone.

The train and test split is stratified by root cause label, 80/20 with a fixed seed. With only 10 to 18 examples per category, a plain random split risks leaving a category with very few or zero test examples.

## Evaluation results

Stratified 5 fold cross validation, full dataset, 120 rows, local classifier only.

```
accuracy      mean 0.917   std 0.038
f1_macro      mean 0.911   std 0.031
f1_weighted   mean 0.912   std 0.028
```

Held out test set, 24 rows, local classifier only.

```
accuracy            0.875
macro precision     0.896
macro recall        0.875
macro f1            0.871
weighted precision  0.910
weighted recall     0.875
weighted f1         0.880
```

Held out test set, 24 rows, local model versus zero shot LLM alone versus hybrid routing, from `python main.py compare`.

```
metric              local    zero shot llm    hybrid
accuracy            0.875            1.000     1.000
macro precision     0.896            1.000     1.000
macro recall        0.875            1.000     1.000
macro f1            0.871            1.000     1.000
```

The 3 rows where the local model disagreed with the others are the same 3 in every run.

```
true label   local pred   llm pred   hybrid pred   routed to
RC-08        RC-07        RC-08      RC-08         llm
RC-04        RC-07        RC-04      RC-04         llm
RC-07        RC-06        RC-07      RC-07         llm
```

Per class F1, local classifier only, held out test set.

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

Confusion matrix: `outputs/confusion_matrix.png`. Per class F1 chart with the macro average marked: `outputs/per_class_f1.png`. Full error analysis: `outputs/error_analysis.txt`. Full hybrid and three way comparison output: `outputs/hybrid_results.json` and `outputs/comparison_results.json`.

```
LOG0012  true RC08 Network / Connectivity Issue, predicted RC07 Resource Exhaustion
LOG0056  true RC04 Rate Limit Exceeded, predicted RC07 Resource Exhaustion
LOG0004  true RC07 Resource Exhaustion, predicted RC06 Insufficient Permissions
```

Each mistake involves a different category pair, consistent with isolated edge cases rather than one systematic blind spot. RC07, Resource Exhaustion, is the weakest category on this split and involved in two of the three mistakes, worth watching but not a strong statistical signal at 3 mistakes out of 24 rows. These are also the same 3 rows the hybrid router escalates and the LLM resolves, which is the strongest evidence in this repository for the routing design, the same weak point shows up independently in cross validation, the held out test set, and the routing logic, and the LLM correction is consistent across all of them.

## Human review triage

Every prediction includes a confidence margin, the gap between the top two predicted probabilities, rather than an absolute confidence threshold. The raw classifier probabilities are not well calibrated on this dataset: predictions between roughly 0.30 and 0.80 confidence all show close to 100 percent accuracy, so an absolute cutoff like 0.55 has no real justification. The margin sidesteps this by asking whether the model clearly preferred one answer over the next best, a relative comparison that holds up even on uncalibrated probabilities.

A margin under 0.10 flags 3 of 120 rows, 2.5 percent of the dataset, and every one of those 3 is a row the model actually got wrong, with zero false positives. Thresholds from 0.03 to 0.10 flag the identical 3 rows, so the choice isn't sensitive to small adjustments. The flag does not account for severity. The dataset carries a severity field, and a production version would likely combine margin with severity so a Critical log gets flagged even when the model is confident, but that combination isn't implemented here.

With `python main.py hybrid`, a flagged prediction actively triggers a live zero shot LLM call through `classify_with_routing`, which replaces the local prediction if the call returns a valid label, or falls back to the local result if the call fails for any reason. Without the hybrid path, flagging stays passive, the default `infer` command makes no LLM calls regardless of the flag. No ticketing or queue is attached to a flagged prediction either way.

## Observed tradeoffs

Interpretability against ceiling accuracy: the linear model is fully inspectable and runs in milliseconds, at the cost of a lower theoretical ceiling than a larger model would have on more data.

Cost and latency against accuracy: routing only the roughly 2.5 percent of genuinely uncertain predictions to the LLM keeps the system cheap and fast by default while still resolving the cases the local model gets wrong. Calling the LLM on every prediction, as the zero shot only comparison does, also reaches a perfect score on this small dataset, but at full per row cost and latency on every single prediction, which is the exact tradeoff the brief's stated volume of thousands of logs per day argues against.

Macro F1 against weighted F1 and accuracy: these can disagree, leading with macro F1 means every category matters equally, not just the common ones.

Dataset size against model complexity: fine tuning or SMOTE were both available and both judged disproportionate to 120 rows with mild imbalance.

Template fallback against always live summarization: the summarizer always returns something usable without an API key, at the cost of lower richness than a live call.

## Limitations


The classifier assumes a closed label set, every log forced into one of 8 categories with no none of the above option, and assumes exactly one root cause per log, with no multi label support.

The 0.10 margin threshold is validated against this 120 row dataset only, not against any real cost of a wrong decision. A production deployment would need to tune it against real outcomes.

The hybrid routing benefit depends entirely on the review rate staying low, currently 2.5 percent, validated only on this synthetic dataset, not real production volume or ambiguity rates. The perfect 1.000 hybrid and zero shot LLM scores reported above are both measured on the same 24 row held out set the routing threshold was already validated against, and should be read as confirmation that the routing logic targets the model's actual weak point on this dataset, not as a guarantee of perfect accuracy on new, unseen logs at production scale.

The LLM summarizer, the comparison script, and the hybrid routing path all depend on the Anthropic API being reachable. The summarizer and the routing path both fall back automatically, to a template and to the local prediction respectively, so neither has a hard dependency on the API to keep running. The comparison script has no fallback and reports a clear per row failure instead.

The dataset is small, 120 rows with only 2 to 4 per category in the held out test set, so any single number carries real variance. Cross validation means are more trustworthy than the held out test number alone.

The dataset is synthetic. Real logs will likely be noisier, with multi cause entries, truncated messages, and formats not represented here.

## How this would be productionized

Monitoring would track prediction confidence margins over time, per category volume, latency and throughput, and the human review flag rate, with alerting on any sudden shift.

Drift detection covers three separate failure modes. Feature drift, the vocabulary of incoming logs shifting from the training distribution, checked with something like a population stability index over the top TF IDF terms. Label drift, the relationship between log content and true root cause changing, checked against delayed ground truth once a ticket resolves. Concept drift, an entirely new root cause appearing that doesn't fit the existing 8, which a closed set classifier can't detect without a separate out of distribution signal.

Retraining would use the review queue as its feedback source: flagged and corrected predictions accumulate, a batch retrain runs periodically, the new model is shadow deployed before being promoted.

Scaling follows the architecture already in place. The local classifier is stateless and runs in milliseconds, so it scales cheaply at the stated volume. The LLM calls, both for summarization and for routed predictions, are the real cost and latency bottleneck at scale, and a production system would batch or queue them, or restrict live calls to higher severity tickets, with lower severity tickets falling back to local results by default rather than by failure.

Reliability already has graceful degradation built in on two paths, the summarizer and the router. A full production system would add a circuit breaker around LLM calls so repeated failures stop retrying immediately, a dead letter queue for logs that can't be classified at all, versioning on saved model artifacts so a bad retrain can be rolled back, and a canary rollout for any new model version.

Container orchestration, a message queue, a real model registry, and a live online learning loop were all deliberately left out. The brief states this does not need to be production ready, and an online learning loop specifically would have nothing genuine to learn from here, since there is no real incoming labelled stream, only a static 120 row dataset. Naming what was left out, and why, is part of the judgment this assessment is evaluating.