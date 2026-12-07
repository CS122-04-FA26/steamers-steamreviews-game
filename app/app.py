import pandas as pd
from pathlib import Path

import streamlit as st

SUMMARY_PATH = Path(__file__).resolve().parent.parent / 'results' / 'game_summaries.csv'
ASPECT_PATH = Path(__file__).resolve().parent.parent / 'results' / 'aspect_table.csv'

st.set_page_config(page_title='Steam Review Explorer', layout='centered', page_icon='🎮')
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

# Display generated review summary
st.subheader('What players are saying')

summary_text = entry['summary'].values[0]

if pd.notna(summary_text):
    st.write(summary_text)
else:
    st.caption('No review summary available.')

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

# Review aspect distribution
st.divider()
st.subheader('Review Aspect Distribution')

if ASPECT_PATH.exists():
    aspects = pd.read_csv(ASPECT_PATH)

    # Filter aspects for the selected game
    game_aspects = aspects[aspects['game'] == game]

    # Only include aspects with enough mentions
    game_aspects = game_aspects[
        game_aspects['mentions'] >= 30
    ]

    if not game_aspects.empty:

        # Sort by number of mentions
        game_aspects = game_aspects.sort_values(
            'mentions', ascending=False
        )

        # Prepare chart data
        chart_data = game_aspects.set_index('aspect')[
            ['positive', 'negative']
        ]

        chart_data = chart_data.rename(columns={
            'positive': 'Positive',
            'negative': 'Negative'
        })

        # Display horizontal stacked bar chart
        st.bar_chart(
        chart_data,
        horizontal=True,
        stack=True,
        sort=False,
        color=['#2EAD68', '#D9534F'],
        x_label='Aspect',
        y_label='Number of mentions',
        height=max(350, len(chart_data) * 30)
        )

        st.caption(
            'Distribution of positive and negative aspect '
            'mentions classified by Logistic Regression.'
        )

    else:
        st.info('Not enough aspect mentions for this game.')

else:
    st.warning('Aspect analysis results not found.')


st.caption(
    'Percent positive is the average model-predicted probability that a review '
    'recommends the game, from its text. Pros/cons are terms most associated '
    'with positive vs. negative reviews for this game.'
)
