# NeuroSync AI

NeuroSync AI is an AI-powered brain-computer interface prototype that simulates EEG brainwave windows, extracts multiband neural features, predicts cognitive state, and triggers adaptive recommendations through an interactive dashboard.

## What this project does

- simulates EEG-like signals across 4 channels
- extracts delta, theta, alpha, beta, and gamma bandpower features
- trains a cognitive-state classifier for Relaxed, Focused, and Stressed states
- generates predictions and adaptive response recommendations
- displays results in a Streamlit dashboard

## Folder structure

```text
neurosync-ai-fixed/
├── app/
│   └── streamlit_app.py
├── data/
│   ├── processed/
│   └── windows/
├── models/
├── outputs/
├── reports/
├── src/
│   ├── config.py
│   ├── data_generation.py
│   ├── feature_engineering.py
│   ├── train.py
│   ├── predict.py
│   ├── decision_engine.py
│   ├── pipeline.py
│   └── utils.py
├── requirements.txt
└── README.md
```

## Setup

Run these commands one by one from the project folder:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Run the full pipeline

```bash
python -m src.pipeline
```

If successful, you should see messages for:
- generating EEG windows
- extracting EEG features
- training model
- generating predictions and reports

## Launch the dashboard

```bash
streamlit run app/streamlit_app.py
```

Then open:

```text
http://localhost:8501
```

## Main outputs

- `models/cognitive_state_model.joblib`
- `outputs/predictions.csv`
- `outputs/session_trace.csv`
- `reports/session_summary.json`
- `reports/model_metrics.txt`
- `reports/feature_importance.csv`

## If Streamlit says files are missing

Run this first:

```bash
python -m src.pipeline
```

Then run Streamlit again.
