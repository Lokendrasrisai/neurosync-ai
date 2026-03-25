import numpy as np
import pandas as pd

from src.config import WINDOWS_DIR, WINDOWS_PATH, SAMPLE_RATE, WINDOW_SIZE, N_WINDOWS, N_CHANNELS, RANDOM_STATE
from src.utils import ensure_directories

np.random.seed(RANDOM_STATE)

STATE_PARAMS = {
    'Relaxed': {'delta': 0.8, 'theta': 1.2, 'alpha': 2.8, 'beta': 0.9, 'gamma': 0.3, 'noise': 0.25},
    'Focused': {'delta': 0.5, 'theta': 0.8, 'alpha': 1.4, 'beta': 2.6, 'gamma': 0.8, 'noise': 0.30},
    'Stressed': {'delta': 0.4, 'theta': 0.6, 'alpha': 0.8, 'beta': 3.0, 'gamma': 1.1, 'noise': 0.38},
}


FREQS = {
    'delta': 2,
    'theta': 6,
    'alpha': 10,
    'beta': 20,
    'gamma': 35,
}


def simulate_signal(state: str, channel_shift: float = 0.0):
    p = STATE_PARAMS[state]
    t = np.arange(WINDOW_SIZE) / SAMPLE_RATE
    signal = np.zeros_like(t, dtype=float)
    for band, base_freq in FREQS.items():
        amp = p[band] * (1 + channel_shift)
        phase = np.random.uniform(0, 2 * np.pi)
        signal += amp * np.sin(2 * np.pi * base_freq * t + phase)
    signal += np.random.normal(0, p['noise'], size=len(t))
    return signal


def serialize(arr: np.ndarray) -> str:
    return ','.join(f'{x:.6f}' for x in arr)


def main():
    ensure_directories([WINDOWS_DIR])

    states = ['Relaxed', 'Focused', 'Stressed']
    rows = []
    per_state = N_WINDOWS // len(states)
    window_id = 0

    for state in states:
        for _ in range(per_state):
            row = {'window_id': window_id, 'state': state}
            for ch in range(1, N_CHANNELS + 1):
                sig = simulate_signal(state, channel_shift=np.random.uniform(-0.12, 0.12))
                row[f'ch{ch}'] = serialize(sig)
            rows.append(row)
            window_id += 1

    df = pd.DataFrame(rows)
    df.to_csv(WINDOWS_PATH, index=False)
    print(f'Saved simulated EEG windows to: {WINDOWS_PATH}')
    print(f'Total windows: {len(df)}')


if __name__ == '__main__':
    main()
