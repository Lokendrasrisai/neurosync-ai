import json

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from src.config import FEATURES_PATH, MODEL_PATH, METRICS_PATH, FEATURE_IMPORTANCE_PATH, MODELS_DIR, REPORTS_DIR, RANDOM_STATE
from src.utils import ensure_directories

TARGET = 'state'
FEATURES = [
    'delta_power_mean', 'delta_power_std',
    'theta_power_mean', 'theta_power_std',
    'alpha_power_mean', 'alpha_power_std',
    'beta_power_mean', 'beta_power_std',
    'gamma_power_mean', 'gamma_power_std',
    'signal_mean', 'signal_std', 'spectral_entropy',
    'beta_alpha_ratio', 'theta_beta_ratio', 'gamma_alpha_ratio'
]


def main():
    ensure_directories([MODELS_DIR, REPORTS_DIR])
    df = pd.read_csv(FEATURES_PATH)
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=2,
        random_state=RANDOM_STATE,
    )
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    acc = accuracy_score(y_test, preds)
    report = classification_report(y_test, preds)

    artifact = {'model': model, 'features': FEATURES}
    joblib.dump(artifact, MODEL_PATH)

    with open(METRICS_PATH, 'w') as f:
        f.write(f'Accuracy: {acc:.4f}\n\n')
        f.write(report)

    fi = pd.DataFrame({'feature': FEATURES, 'importance': model.feature_importances_}).sort_values('importance', ascending=False)
    fi.to_csv(FEATURE_IMPORTANCE_PATH, index=False)

    print(f'Saved model to: {MODEL_PATH}')
    print(f'Saved metrics to: {METRICS_PATH}')
    print(f'Accuracy: {acc:.4f}')
    print(report)
    print('\nTop feature importances:')
    print(fi.head(10).to_string(index=False))


if __name__ == '__main__':
    main()
