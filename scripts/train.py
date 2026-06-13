import os
import json
import argparse
import pandas as pd
import numpy as np
from dotenv import load_dotenv

import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    TrainerCallback
)
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

# Load environment variables
load_dotenv()

def compute_metrics(eval_pred):
    """
    Computes accuracy, precision, recall, and F1 score for binary classification.
    """
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    
    # Calculate precision, recall, f1
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="binary", zero_division=0
    )
    acc = accuracy_score(labels, predictions)
    
    return {
        "accuracy": float(acc),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1)
    }

def main():
    parser = argparse.ArgumentParser(description="Fine-tune BERT on preprocessed sentiment data")
    parser.add_argument(
        "--model-name", 
        type=str, 
        default=os.getenv("MODEL_NAME", "distilbert-base-uncased"),
        help="Pre-trained HF model name (default: distilbert-base-uncased)"
    )
    parser.add_argument(
        "--epochs", 
        type=int, 
        default=int(os.getenv("TRAIN_EPOCHS", 1)),
        help="Number of training epochs (default: 1)"
    )
    parser.add_argument(
        "--batch-size", 
        type=int, 
        default=int(os.getenv("BATCH_SIZE", 16)),
        help="Training batch size per device (default: 16)"
    )
    parser.add_argument(
        "--learning-rate", 
        type=float, 
        default=float(os.getenv("LEARNING_RATE", 2e-5)),
        help="Learning rate (default: 2e-5)"
    )
    
    args = parser.parse_args()
    
    print(f"CUDA Available: {torch.cuda.is_available()}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    train_path = os.path.join("data", "processed", "train.csv")
    test_path = os.path.join("data", "processed", "test.csv")
    
    if not os.path.exists(train_path) or not os.path.exists(test_path):
        raise FileNotFoundError(
            "Processed train.csv and test.csv not found in data/processed/. Please run scripts/preprocess.py first."
        )
        
    print("Loading processed datasets...")
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    
    # Ensure proper column types and drop nulls
    train_df = train_df.dropna(subset=["text", "label"])
    test_df = test_df.dropna(subset=["text", "label"])
    train_df["label"] = train_df["label"].astype(int)
    test_df["label"] = test_df["label"].astype(int)
    
    # Convert to HF Dataset objects
    train_dataset = Dataset.from_pandas(train_df)
    test_dataset = Dataset.from_pandas(test_df)
    
    print(f"Initializing tokenizer for model: {args.model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    
    def tokenize_function(examples):
        return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=128)
        
    print("Tokenizing datasets...")
    tokenized_train = train_dataset.map(tokenize_function, batched=True)
    tokenized_test = test_dataset.map(tokenize_function, batched=True)
    
    print(f"Loading pre-trained model: {args.model_name}...")
    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=2)
    
    # Define training arguments
    # We output to a temporary dir and then copy/save weights explicitly to model_output
    training_args = TrainingArguments(
        output_dir="./tmp_trainer_results",
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=args.learning_rate,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="f1_score",
        logging_steps=50,
        disable_tqdm=False,
        report_to="none"  # Disable external logging for speed and simplicity
    )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_test,
        compute_metrics=compute_metrics,
    )
    
    print("Starting fine-tuning...")
    trainer.train()
    
    print("Evaluating model...")
    eval_metrics = trainer.evaluate()
    
    # Extract clean metric names
    final_metrics = {
        "accuracy": eval_metrics["eval_accuracy"],
        "precision": eval_metrics["eval_precision"],
        "recall": eval_metrics["eval_recall"],
        "f1_score": eval_metrics["eval_f1_score"]
    }
    
    # Save metrics.json
    results_dir = "results"
    os.makedirs(results_dir, exist_ok=True)
    metrics_path = os.path.join(results_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(final_metrics, f, indent=2)
    print(f"Saved evaluation metrics to {metrics_path}")
    
    # Save run_summary.json (hyperparameters + final metrics)
    run_summary = {
        "hyperparameters": {
            "model_name": args.model_name,
            "learning_rate": args.learning_rate,
            "batch_size": args.batch_size,
            "num_epochs": args.epochs
        },
        "final_metrics": {
            "accuracy": final_metrics["accuracy"],
            "f1_score": final_metrics["f1_score"]
        }
    }
    summary_path = os.path.join(results_dir, "run_summary.json")
    with open(summary_path, "w") as f:
        json.dump(run_summary, f, indent=2)
    print(f"Saved run summary to {summary_path}")
    
    # Save model artifacts (weights, config, tokenizer) to model_output/
    model_output_dir = "model_output"
    os.makedirs(model_output_dir, exist_ok=True)
    print(f"Saving final fine-tuned model and tokenizer to {model_output_dir}...")
    trainer.model.save_pretrained(model_output_dir)
    tokenizer.save_pretrained(model_output_dir)
    
    # Ensure pytorch_model.bin is generated from model.safetensors if needed
    safetensors_path = os.path.join(model_output_dir, "model.safetensors")
    pytorch_bin_path = os.path.join(model_output_dir, "pytorch_model.bin")
    if os.path.exists(safetensors_path) and not os.path.exists(pytorch_bin_path):
        print("Converting model.safetensors to pytorch_model.bin for compliance...")
        from safetensors.torch import load_file
        sd = load_file(safetensors_path)
        torch.save(sd, pytorch_bin_path)
        
    # Ensure vocab.txt is generated for compliance
    vocab_path = os.path.join(model_output_dir, "vocab.txt")
    if not os.path.exists(vocab_path):
        print("Generating vocab.txt from tokenizer...")
        vocab = tokenizer.get_vocab()
        vocab_sorted = sorted(vocab.items(), key=lambda x: x[1])
        with open(vocab_path, "w", encoding="utf-8") as f:
            f.write("\n".join([t for t, _ in vocab_sorted]))
            
    print("Model saving complete.")

if __name__ == "__main__":
    main()
