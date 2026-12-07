import pandas as pd
from pathlib import Path

import streamlit as st

SUMMARY_PATH = Path(__file__).resolve().parent.parent / 'results' / 'game_summaries.csv'

st.set_page_config(page_title='Steam Review Explorer', layout='wide', page_icon='🎮')
st.markdown(
    "<h1 style='text-align: center;'>Steam Review Explorer</h1>",
    unsafe_allow_html=True,
)

def load_summary(path):
    df = pd.read_csv(path)
    return df


if not SUMMARY_PATH.exists():
    st.error(
        "No game summary found. Run the training script first to generate it:\n\n"
        "```\npython src/train.py\n```\n\n"
        f"Expected file: `{SUMMARY_PATH}`"
    )
    st.stop()

summary = load_summary(str(SUMMARY_PATH))

if summary.empty:
    st.warning("The summary file is empty. Re-run `python src/train.py`.")
    st.stop()

# Game drop-down select
games_by_reviews = summary['game'].unique().tolist()
game = st.selectbox('Select a game', games_by_reviews)

entry = summary[summary['game'] == game]
pct = entry['pct_positive'].values[0]
n_reviews = entry['reviews'].values[0]

st.subheader(game)

top = st.columns([1, 2])
with top[0]:
    st.metric('Percent positive', f'{pct:.1f}%')
    st.caption(f'Based on {n_reviews:,} analyzed reviews')
with top[1]:
    st.write('Positivity')
    st.progress(min(max(pct / 100.0, 0.0), 1.0))

st.divider()

pros_col, cons_col = st.columns(2)
with pros_col:
    st.markdown('### 👍 Pros')
    if entry['pros'].any():
        for val in entry['pros'].values[0].split(', '):
            st.markdown(f'- {val}')
    else:
        st.caption('No distinctive positive terms found.')
with cons_col:
    st.markdown('### 👎 Cons')
    if entry['cons'].any():
        for val in entry['cons'].values[0].split(','):
            st.markdown(f'- {val}')
    else:
        st.caption('No distinctive negative terms found.')

st.caption(
    'Percent positive is the average model-predicted probability that a review '
    'recommends the game, from its text. Pros/cons are terms most associated '
    'with positive vs. negative reviews for this game.'
)
