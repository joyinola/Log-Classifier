import os
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

# Paths
ROOT_DIR = Path(__file__).resolve().parent
DATA_PATH = ROOT_DIR / "data" / "Flutterwave AI Engineer Assessment Dataset (1).xlsx" 
MODELS_DIR = ROOT_DIR / "models"
OUTPUTS_DIR = ROOT_DIR / "outputs"

VECTORIZER_PATH = MODELS_DIR / "vectorizer.pkl"
CLASSIFIER_PATH = MODELS_DIR / "classifier.pkl"

 
# Reproducibility
 
RANDOM_SEED = 42

 
# Train / evaluation
 
TEST_SIZE = 0.2
CV_FOLDS = 5

TFIDF_PARAMS = dict(
    lowercase=True,
    ngram_range=(1, 2),
    min_df=1,
    max_df=0.95,
    sublinear_tf=True,  # log scaling dampens the effect of very high frequency terms
)

LOGREG_PARAMS = dict(
    max_iter=2000,
    class_weight="balanced",  # adjusts per-class weights inversely proportional to frequency to handle imbalance
    C=2.0,
    random_state=RANDOM_SEED,
)

# CONFIDENCE_THRESHOLD = 0.55  # predictions below this value are flagged for human review
CONFIDENCE_MARGIN_THRESHOLD = 0.10
 
# LLM-powered summarizer
 
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_SUMMARY_MODEL", "claude-sonnet-4-6")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
LLM_MAX_TOKENS = 300