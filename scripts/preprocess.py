import os
import re
import argparse
import pandas as pd
from datasets import load_dataset

def clean_text(text: str) -> str:
    """
    Cleans raw review text by removing HTML tags, URLs, and duplicate spaces.
    """
    if not isinstance(text, str):
        return ""
    
    # Remove HTML tags (e.g., <br />)
    text = re.sub(r'<[^>]+>', ' ', text)
    
    # Remove URLs
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    
    # Replace multiple spaces/newlines with a single space
    text = re.sub(r'\s+', ' ', text)
    
    return text.strip()

def preprocess_data(train_limit: int, test_limit: int):
    """
    Loads IMDb dataset, cleans text, downsamples if specified, and saves to CSV files.
    """
    print("Loading IMDb dataset from Hugging Face...")
    # Load the IMDb dataset
    dataset = load_dataset("stanfordnlp/imdb")
    
    train_df = pd.DataFrame(dataset["train"])
    test_df = pd.DataFrame(dataset["test"])
    
    # Clean text column
    print("Cleaning review texts...")
    train_df["text"] = train_df["text"].apply(clean_text)
    test_df["text"] = test_df["text"].apply(clean_text)
    
    # Remove empty or invalid rows
    train_df = train_df[train_df["text"].str.strip() != ""]
    test_df = test_df[test_df["text"].str.strip() != ""]
    
    # Keep only text and label columns
    train_df = train_df[["text", "label"]]
    test_df = test_df[["text", "label"]]
    
    # Downsample if limits are positive
    if train_limit > 0 and train_limit < len(train_df):
        print(f"Downsampling train set to {train_limit} samples...")
        pos_df = train_df[train_df["label"] == 1].sample(min(len(train_df[train_df["label"] == 1]), train_limit // 2), random_state=42)
        neg_df = train_df[train_df["label"] == 0].sample(min(len(train_df[train_df["label"] == 0]), train_limit // 2), random_state=42)
        train_df = pd.concat([pos_df, neg_df])
        
    if test_limit > 0 and test_limit < len(test_df):
        print(f"Downsampling test set to {test_limit} samples...")
        pos_df = test_df[test_df["label"] == 1].sample(min(len(test_df[test_df["label"] == 1]), test_limit // 2), random_state=42)
        neg_df = test_df[test_df["label"] == 0].sample(min(len(test_df[test_df["label"] == 0]), test_limit // 2), random_state=42)
        test_df = pd.concat([pos_df, neg_df])
    
    # Shuffle datasets
    train_df = train_df.sample(frac=1, random_state=42).reset_index(drop=True)
    test_df = test_df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Create target directories
    processed_dir = os.path.join("data", "processed")
    os.makedirs(processed_dir, exist_ok=True)
    
    train_path = os.path.join(processed_dir, "train.csv")
    test_path = os.path.join(processed_dir, "test.csv")
    
    # Save to CSV
    print(f"Saving preprocessed data to {train_path} and {test_path}...")
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    
    print(f"Preprocessing completed. Train shape: {train_df.shape}, Test shape: {test_df.shape}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess dataset for BERT Sentiment Analysis")
    parser.add_argument(
        "--train-limit", 
        type=int, 
        default=2000, 
        help="Maximum number of training samples to save (default: 2000, use -1 for full dataset)"
    )
    parser.add_argument(
        "--test-limit", 
        type=int, 
        default=500, 
        help="Maximum number of test/evaluation samples to save (default: 500, use -1 for full dataset)"
    )
    
    args = parser.parse_args()
    preprocess_data(args.train_limit, args.test_limit)
