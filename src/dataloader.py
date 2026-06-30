import pandas as pd
import config
from sklearn.model_selection import train_test_split

def load_raw_dataset() -> pd.DataFrame:
    df = pd.read_excel(config.DATA_PATH, sheet_name="log_dataset")
    df["log_message"] = df["log_message"].astype(str).str.strip()
    return df

def load_label_metadata() -> dict:
    labels_df = pd.read_excel(config.DATA_PATH, sheet_name="root_cause_labels")
    meta = {}
    for _, row in labels_df.iterrows():
        meta[row["id"]] = {
            "label": row["label"],
            "description": row["description"],
            "example_keywords": row["example_keywords"],
            "severity": row["severity"],
            "typical_resolution": row["typical_resolution"],
        }
    return meta

def stratified_split(df: pd.DataFrame):
    train_df, test_df = train_test_split(
        df,
        test_size=config.TEST_SIZE,
        stratify=df["root_cause_label"],
        random_state=config.RANDOM_SEED,
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)



if __name__ == "__main__":
    df = load_raw_dataset()
    print(f"Loaded {len(df)} log entries across {df['root_cause_label'].nunique()} categories")
    train_df, test_df = stratified_split(df)
    print(f"Train: {len(train_df)} | Test: {len(test_df)}")
    print(train_df["root_cause_label"].value_counts().sort_index())

