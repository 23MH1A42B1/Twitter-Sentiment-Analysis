import os
import argparse
import pandas as pd
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

def main():
    parser = argparse.ArgumentParser(description="Run batch prediction on text CSV file using fine-tuned model")
    parser.add_argument(
        "--input-file", 
        type=str, 
        required=True, 
        help="Path to input CSV file (must have 'text' column)"
    )
    parser.add_argument(
        "--output-file", 
        type=str, 
        required=True, 
        help="Path to save output prediction CSV"
    )
    parser.add_argument(
        "--model-dir", 
        type=str, 
        default="model_output", 
        help="Path to fine-tuned model directory (default: model_output)"
    )
    parser.add_argument(
        "--batch-size", 
        type=int, 
        default=32, 
        help="Batch size for predictions (default: 32)"
    )
    
    args = parser.parse_args()
    
    # Verify model dir
    if not os.path.exists(args.model_dir):
        raise FileNotFoundError(
            f"Model directory not found at '{args.model_dir}'. Please run scripts/train.py first."
        )
        
    # Verify input file
    if not os.path.exists(args.input-file if hasattr(args, 'input-file') else args.input_file):
        # Handle dash in arg vs python attribute
        input_path = getattr(args, 'input_file')
    else:
        input_path = args.input_file
        
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file not found at '{input_path}'.")
        
    print(f"Loading model and tokenizer from '{args.model_dir}'...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    print(f"Model loaded on {device}.")
    
    print(f"Reading input CSV: '{input_path}'...")
    df = pd.read_csv(input_path)
    
    if "text" not in df.columns:
        raise ValueError("Input CSV file must contain a 'text' column.")
        
    texts = df["text"].fillna("").astype(str).tolist()
    total_samples = len(texts)
    print(f"Loaded {total_samples} texts for prediction. Processing in batches of {args.batch_size}...")
    
    sentiments = []
    confidences = []
    
    # Map index to class label
    label_map = {0: "negative", 1: "positive"}
    
    # Process in batches
    for i in range(0, total_samples, args.batch_size):
        batch_texts = texts[i:i + args.batch_size]
        
        # Tokenize batch
        inputs = tokenizer(
            batch_texts, 
            padding=True, 
            truncation=True, 
            max_length=128, 
            return_tensors="pt"
        )
        
        # Move tensors to device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
            # Apply softmax to get probabilities
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            
        # Extract predictions and confidences
        for prob in probs:
            pred_idx = int(np.argmax(prob))
            sentiment = label_map.get(pred_idx, "unknown")
            confidence = float(prob[pred_idx])
            
            sentiments.append(sentiment)
            confidences.append(confidence)
            
    # Add predicted columns to dataframe
    df["predicted_sentiment"] = sentiments
    df["confidence"] = confidences
    
    # Ensure parent output directory exists
    output_path = args.output_file
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        
    print(f"Saving prediction results to '{output_path}'...")
    df.to_csv(output_path, index=False)
    print("Batch prediction completed successfully.")

if __name__ == "__main__":
    main()
