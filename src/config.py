from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / 'data'
RAW_DIR = DATA_DIR / 'raw'
PROCESSED_DIR = DATA_DIR / 'processed'
WINDOWS_DIR = DATA_DIR / 'windows'
MODELS_DIR = PROJECT_ROOT / 'models'
OUTPUTS_DIR = PROJECT_ROOT / 'outputs'
REPORTS_DIR = PROJECT_ROOT / 'reports'

RANDOM_STATE = 42
SAMPLE_RATE = 128
WINDOW_SECONDS = 2
WINDOW_SIZE = SAMPLE_RATE * WINDOW_SECONDS
N_CHANNELS = 4
N_WINDOWS = 600

WINDOWS_PATH = WINDOWS_DIR / 'eeg_windows.csv'
FEATURES_PATH = PROCESSED_DIR / 'eeg_features.csv'
MODEL_PATH = MODELS_DIR / 'cognitive_state_model.joblib'
PREDICTIONS_PATH = OUTPUTS_DIR / 'predictions.csv'
SESSION_TRACE_PATH = OUTPUTS_DIR / 'session_trace.csv'
SUMMARY_PATH = REPORTS_DIR / 'session_summary.json'
METRICS_PATH = REPORTS_DIR / 'model_metrics.txt'
FEATURE_IMPORTANCE_PATH = REPORTS_DIR / 'feature_importance.csv'
