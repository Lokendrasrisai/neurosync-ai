import json

import joblib
import pandas as pd

from src.config import FEATURES_PATH, MODEL_PATH, PREDICTIONS_PATH, SESSION_TRACE_PATH, SUMMARY_PATH, OUTPUTS_DIR, REPORTS_DIR
from src.decision_engine import recommend_action
from src.utils import ensure_directories


def main():
    ensure_directories([OUTPUTS_DIR, REPORTS_DIR])
    artifact = joblib.load(MODEL_PATH)
    model = artifact['model']
    features = artifact['features']

    df = pd.read_csv(FEATURES_PATH)
    proba = model.predict_proba(df[features])
    preds = model.predict(df[features])
    classes = list(model.classes_)

    df['predicted_state'] = preds
    df['confidence'] = proba.max(axis=1)
    df['recommended_action'] = [recommend_action(state, conf) for state, conf in zip(df['predicted_state'], df['confidence'])]

    for idx, cls in enumerate(classes):
        df[f'prob_{cls.lower()}'] = proba[:, idx]

    df.to_csv(PREDICTIONS_PATH, index=False)

    trace = df[['window_id', 'state', 'predicted_state', 'confidence', 'recommended_action']].copy()
    trace.to_csv(SESSION_TRACE_PATH, index=False)

    summary = {
        'total_windows': int(len(df)),
        'predicted_state_distribution': df['predicted_state'].value_counts().to_dict(),
        'average_confidence': float(df['confidence'].mean()),
        'top_recommendation': trace['recommended_action'].value_counts().idxmax(),
    }
    with open(SUMMARY_PATH, 'w') as f:
        json.dump(summary, f, indent=2)

    print(f'Saved predictions to: {PREDICTIONS_PATH}')
    print(f'Saved session trace to: {SESSION_TRACE_PATH}')
    print(f'Saved session summary to: {SUMMARY_PATH}')


if __name__ == '__main__':
    main()
