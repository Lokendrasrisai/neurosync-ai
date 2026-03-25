import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

import json
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from src.config import PREDICTIONS_PATH, SUMMARY_PATH, METRICS_PATH, FEATURE_IMPORTANCE_PATH

st.set_page_config(page_title='NeuroSync AI', layout='wide')
st.title('NeuroSync AI')
st.subheader('AI-Powered Brain-Computer Interface for Cognitive State Detection and Adaptive Response')

if not PREDICTIONS_PATH.exists():
    st.error('Missing output files. Run `python -m src.pipeline` first.')
    st.stop()

preds = pd.read_csv(PREDICTIONS_PATH)
with open(SUMMARY_PATH) as f:
    summary = json.load(f)
metrics_text = METRICS_PATH.read_text() if METRICS_PATH.exists() else 'Metrics file not found.'
fi = pd.read_csv(FEATURE_IMPORTANCE_PATH) if FEATURE_IMPORTANCE_PATH.exists() else pd.DataFrame()

col1, col2, col3 = st.columns(3)
col1.metric('Total EEG Windows', summary['total_windows'])
col2.metric('Average Confidence', f"{summary['average_confidence']:.2%}")
col3.metric('Most Common Predicted State', max(summary['predicted_state_distribution'], key=summary['predicted_state_distribution'].get))

st.markdown('### Predicted Cognitive State Distribution')
dist = pd.Series(summary['predicted_state_distribution']).sort_values(ascending=False)
st.bar_chart(dist)

left, right = st.columns([2, 1])
with left:
    st.markdown('### Session Trace')
    st.dataframe(preds[['window_id', 'state', 'predicted_state', 'confidence', 'recommended_action']].head(25), use_container_width=True)
with right:
    st.markdown('### Example Adaptive Recommendation')
    top_row = preds.sort_values('confidence', ascending=False).iloc[0]
    st.info(top_row['recommended_action'])
    st.write(f"Predicted state: **{top_row['predicted_state']}**")
    st.write(f"Confidence: **{top_row['confidence']:.2%}**")

st.markdown('### Model Metrics')
st.text(metrics_text)

if not fi.empty:
    st.markdown('### Top Feature Importances')
    top = fi.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(top['feature'], top['importance'])
    ax.set_xlabel('Importance')
    ax.set_ylabel('Feature')
    st.pyplot(fig)
