import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.signal import welch

from src.config import WINDOWS_PATH, FEATURES_PATH, SAMPLE_RATE, PROCESSED_DIR
from src.utils import ensure_directories

BANDS = {
    'delta': (0.5, 4),
    'theta': (4, 8),
    'alpha': (8, 13),
    'beta': (13, 30),
    'gamma': (30, 45),
}


def bandpower(signal, fs, low, high):
    freqs, psd = welch(signal, fs=fs, nperseg=min(len(signal), 128))
    mask = (freqs >= low) & (freqs <= high)
    if not np.any(mask):
        return 0.0
    return float(trapezoid(psd[mask], freqs[mask]))


def spectral_entropy(signal, fs):
    freqs, psd = welch(signal, fs=fs, nperseg=min(len(signal), 128))
    psd = np.maximum(psd, 1e-12)
    prob = psd / psd.sum()
    return float(-(prob * np.log(prob)).sum())


def extract_window_features(row):
    features = {'window_id': row['window_id'], 'state': row['state']}
    band_aggs = {band: [] for band in BANDS.keys()}
    means, stds, entropies = [], [], []

    for i in range(1, 5):
        signal = np.array([float(x) for x in str(row[f'ch{i}']).split(',')], dtype=float)
        means.append(float(np.mean(signal)))
        stds.append(float(np.std(signal)))
        entropies.append(spectral_entropy(signal, SAMPLE_RATE))
        for band, (low, high) in BANDS.items():
            band_aggs[band].append(bandpower(signal, SAMPLE_RATE, low, high))

    for band, values in band_aggs.items():
        features[f'{band}_power_mean'] = float(np.mean(values))
        features[f'{band}_power_std'] = float(np.std(values))

    features['signal_mean'] = float(np.mean(means))
    features['signal_std'] = float(np.mean(stds))
    features['spectral_entropy'] = float(np.mean(entropies))

    alpha = features['alpha_power_mean']
    beta = features['beta_power_mean']
    theta = features['theta_power_mean']
    gamma = features['gamma_power_mean']

    features['beta_alpha_ratio'] = float(beta / (alpha + 1e-6))
    features['theta_beta_ratio'] = float(theta / (beta + 1e-6))
    features['gamma_alpha_ratio'] = float(gamma / (alpha + 1e-6))
    return features


def main():
    ensure_directories([PROCESSED_DIR])
    df = pd.read_csv(WINDOWS_PATH)
    feats_df = pd.DataFrame([extract_window_features(row) for _, row in df.iterrows()])
    feats_df.to_csv(FEATURES_PATH, index=False)
    print(f'Saved extracted EEG features to: {FEATURES_PATH}')
    print(feats_df.head())


if __name__ == '__main__':
    main()
