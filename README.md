# Twitter Sentiment Analysis System with BERT Fine-Tuning

This repository implements a production-grade, containerized MLOps pipeline for sentiment analysis of text data. It includes data preprocessing, model fine-tuning using a pre-trained BERT-like Transformer, evaluation, experiment logging, deployment as a FastAPI REST API, and a Streamlit interactive web dashboard.

---

## Project Structure

```text
├── data/
│   ├── raw/             # Initial datasets (created dynamically)
│   └── processed/       # Preprocessed and cleaned train/test CSVs
├── model_output/        # Saved model artifacts (weights, configs, tokenizers)
├── results/             # Evaluation metrics and logs
│   ├── metrics.json     # Final model performance metrics
│   └── run_summary.json # Hyperparameters and training summary
├── scripts/
│   ├── preprocess.py    # Downloads and cleans the IMDb dataset
│   ├── train.py         # Trains the BERT model and saves artifacts
│   └── batch_predict.py # Standalone script for bulk text prediction
├── src/
│   ├── api.py           # FastAPI application serving prediction endpoints
│   └── ui.py            # Streamlit dashboard calling the FastAPI backend
├── Dockerfile.api       # Container definition for the FastAPI backend
├── Dockerfile.ui        # Container definition for the Streamlit UI
├── docker-compose.yml   # Docker Compose file orchestrating API and UI
├── .env.example         # Template configuration for environment variables
├── .gitignore           # Excludes local models, virtualenvs, and data from git
└── README.md            # Detailed documentation (this file)
```

---

## Model Selection & Rationale

We use **DistilBERT** (`distilbert-base-uncased`) as the default model.
- **Why DistilBERT?**: DistilBERT is a distilled version of BERT. It retains **97%** of BERT's language understanding capabilities while being **40% smaller** (268MB vs 440MB) and **60% faster** during inference. This makes it ideal for CPU-bound serving, reducing memory footprints and increasing throughput for real-world APIs.
- **Fast Training Option**: For development and testing in resource-constrained environments, you can configure the system to use a micro-BERT variant like `prajjwal1/bert-tiny` (only 17MB) via environment variables or command-line parameters.

---

## Setup & Local Execution

### 1. Prerequisites
- **Python**: 3.10 or newer
- **Docker & Docker Compose**: Installed and running

### 2. Install Dependencies Locally
Create a virtual environment and install the required Python packages:
```bash
# Create virtual environment
python -m venv .venv

# Activate virtual environment
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Environment Configuration
Copy the configuration template and create your `.env` file:
```bash
cp .env.example .env
```
Ensure the environment variables are set correctly:
* `API_PORT=8000`
* `MODEL_PATH=model_output`
* `API_HOST=localhost` (for local running) or `api` (when running inside docker-compose)
* `MODEL_NAME=distilbert-base-uncased` (or `prajjwal1/bert-tiny` for fast training)

---

## MLOps Pipeline Steps

### Step 1: Preprocess Data
Run the preprocessing script to download the IMDb dataset, clean the reviews (removes HTML tags, URLs, extra whitespaces), downsample the dataset (to keep training times fast), and split it:
```bash
python scripts/preprocess.py --train-limit 2000 --test-limit 500
```
This generates:
- `data/processed/train.csv` (contains columns `text` and `label` (0/1))
- `data/processed/test.csv` (contains columns `text` and `label` (0/1))

*Note: Use `--train-limit -1 --test-limit -1` to clean and use the full IMDb dataset.*

### Step 2: Model Fine-Tuning
Run the training script to load the cleaned data, tokenize it, fine-tune the model, evaluate the performance, and log metrics:
```bash
python scripts/train.py --model-name distilbert-base-uncased --epochs 1 --batch-size 16
```
This generates:
- Model weights and configuration in `model_output/` (including `pytorch_model.bin`, `config.json`, etc.)
- Model performance metrics in `results/metrics.json`
- Experiment details in `results/run_summary.json`

---

## API Service Documentation

Once the training script completes and the model is saved to `model_output/`, you can launch the API:

```bash
# Set environment variables and run
python src/api.py
```
By default, the server runs on `http://localhost:8000`.

### Endpoints:
#### 1. Health Check
* **Method**: `GET`
* **Path**: `/health`
* **Response (200 OK)**:
```json
{
  "status": "ok",
  "model_status": "loaded"
}
```

#### 2. Sentiment Prediction
* **Method**: `POST`
* **Path**: `/predict`
* **Headers**: `Content-Type: application/json`
* **Request Body**:
```json
{
  "text": "The film was an absolute masterpiece! Staggering performance by the cast."
}
```
* **Response (200 OK)**:
```json
{
  "sentiment": "positive",
  "confidence": 0.9854
}
```
* **Error Handling (400 Bad Request)**:
If you supply empty text or only whitespaces:
```json
{
  "detail": "Text cannot be empty or consist only of whitespace."
}
```

---

## Web Interface

Run the Streamlit application to open a user-friendly UI:
```bash
streamlit run src/ui.py
```
This opens `http://localhost:8501` in your browser. The UI allows you to:
- Enter any text to analyze.
- Run predictions in real-time with visual indicators.
- Check backend connectivity and model load status in the Operations Hub sidebar.
- Choose from pre-made positive, negative, and mixed templates.
- Track recent query histories.

---

## Batch Prediction Script

To run predictions on a CSV file containing multiple texts, use `scripts/batch_predict.py`:
```bash
python scripts/batch_predict.py --input-file data/unseen/predict_data.csv --output-file results/predictions.csv --batch-size 32
```
* **Input File Requirements**: A CSV file containing a header and a column named `text`.
* **Output File Layout**: Saves the original CSV columns, adding `predicted_sentiment` and `confidence` columns.

---

## Containerization with Docker Compose

To orchestrate the backend and frontend services inside isolated environments, use Docker Compose.

**Ensure `model_output/` is generated before building containers.** The API container copies the saved model weights directly into the image.

Run the service orchestra:
```bash
# Build and run containers in detached mode
docker-compose up --build -d
```

### Port Mapping:
- **FastAPI Backend**: `http://localhost:8000`
- **Streamlit Web UI**: `http://localhost:8501`

### Verifying Service Health:
To verify the containers are successfully launched and healthy, run:
```bash
docker ps
```
The output should list `sentiment_api` and `sentiment_ui` with status `Up ... (healthy)`.
You can stop the containers using:
```bash
docker-compose down
```
