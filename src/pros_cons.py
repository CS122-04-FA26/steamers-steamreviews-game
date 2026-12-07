import re
import sys
import joblib
import pandas as pd
from pathlib import Path
from tqdm.auto import tqdm

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
sys.path.insert(0, str(SRC))
from aspects import find_aspects  # noqa: E402  (aspects.py lives next to this file)

DATA = ROOT / 'data' / 'clean' / 'clean_sample.csv'
MODEL = ROOT / 'models' / 'word_model.joblib'
RESULTS = ROOT / 'results'
RESULTS.mkdir(parents=True, exist_ok=True)

# Set to a number (e.g. 20_000) for a quick test run; None uses all reviews.
SAMPLE_N = None
MIN_MENTIONS = 30      # mentions an aspect needs to be a pro or con (big games)
MIN_MENTIONS_FLOOR = 10  # small games: allow as few as this many mentions
PRO_THRESHOLD = 0.70   # an aspect is a pro only if at least 70% of mentions are positive,
                       # and a con only if it is below that
TOP_K = 3              # how many pros and cons to show per game

# Split on sentence punctuation, line breaks, and " but " (so "great story but clunky combat"
# becomes two pieces with their own sentiment).
SENTENCE_SPLIT = re.compile(r"[.!?;\n]+|\s+but\s+", re.IGNORECASE)

df = pd.read_csv(DATA)
df = df.dropna(subset=['review', 'app_name'])
if SAMPLE_N is not None:
    df = df.sample(SAMPLE_N, random_state=42)
df['weighted_vote_score'] = df['weighted_vote_score'].fillna(0)

model = joblib.load(MODEL)
pos_col = list(model.classes_).index(True)   # which predict_proba column means "recommended"

# ---------- 1. Find every sentence that mentions an aspect ----------
sentences, rows = [], []   # sentences: unique texts to score; rows: (game, aspect, sentence index, weight)
for game, review, helpful in tqdm(
    zip(df['app_name'], df['review'], df['weighted_vote_score']),
    total=len(df), desc='finding aspect sentences',
):
    for piece in SENTENCE_SPLIT.split(str(review)):
        piece = piece.strip()
        if len(piece.split()) < 3:          # too short to judge
            continue
        aspects = find_aspects(piece)
        if not aspects:
            continue
        idx = len(sentences)
        sentences.append(piece)
        weight = 1 + helpful                # helpful reviews count more
        for aspect in aspects:
            rows.append((game, aspect, idx, weight))

print(f"Aspect sentences found: {len(sentences):,}")

# ---------- 2. Score all sentences with the word model in one batch ----------
probs = model.predict_proba(sentences)[:, pos_col]

mentions = pd.DataFrame(rows, columns=['game', 'aspect', 'sent_idx', 'weight'])
mentions['positive'] = probs[mentions['sent_idx']] >= 0.5
mentions['pos_weight'] = mentions['weight'].where(mentions['positive'], 0)
mentions['neg_weight'] = mentions['weight'].where(~mentions['positive'], 0)

# ---------- 3. Count positive vs negative mentions per game and aspect ----------
table = (
    mentions.groupby(['game', 'aspect'])
    .agg(mentions=('positive', 'size'),
         positive=('positive', 'sum'),
         pos_weight=('pos_weight', 'sum'),
         neg_weight=('neg_weight', 'sum'))
    .reset_index()
)
table['negative'] = table['mentions'] - table['positive']
table['pct_positive'] = table['pos_weight'] / (table['pos_weight'] + table['neg_weight'])
table['aspect_avg'] = table.groupby('aspect')['pct_positive'].transform('mean')
table['lift'] = table['pct_positive'] - table['aspect_avg']
table = table[['game', 'aspect', 'mentions', 'positive', 'negative', 'pct_positive', 'lift']]
table = table.sort_values(['game', 'mentions'], ascending=[True, False])
table.to_csv(RESULTS / 'aspect_table.csv', index=False)

# ---------- 4. Pick pros and cons and write a summary per game ----------
# Pros = the aspects players feel MOST positive about, cons = LEAST positive,
# compared within the same game, among aspects with enough mentions.
overall = df.groupby('app_name')['recommended'].agg(['mean', 'size'])


def join_words(words):
    words = list(words)
    if len(words) <= 1:
        return ''.join(words)
    return ', '.join(words[:-1]) + ' and ' + words[-1]


summaries = []
for game, g in table.groupby('game'):
    # small games have fewer mentions, so scale the minimum down (5% of the game's reviews)
    min_mentions = min(MIN_MENTIONS, max(MIN_MENTIONS_FLOOR, int(0.05 * overall.loc[game, 'size'])))
    eligible = g[g['mentions'] >= min_mentions]
    # each aspect is either a pro (mostly positive) or a con (not), never both
    pros = (eligible[eligible['pct_positive'] >= PRO_THRESHOLD]
            .sort_values(['lift', 'mentions'], ascending=[False, False]).head(TOP_K))
    cons = (eligible[eligible['pct_positive'] < PRO_THRESHOLD]
            .sort_values(['pct_positive', 'mentions'], ascending=[True, False]).head(TOP_K))

    pct = overall.loc[game, 'mean'] * 100
    n_reviews = int(overall.loc[game, 'size'])
    text = f"{game}: {pct:.0f}% positive ({n_reviews:,} reviews)."
    if len(pros):
        text += f" Players praise the {join_words(pros['aspect'])}."
    if len(cons):
        text += f" Common complaints include {join_words(cons['aspect'])}."
    elif len(eligible):
        text += " No major complaints found."
    if not len(eligible):
        text += " Not enough reviews to identify pros and cons."

    summaries.append({
        'game': game,
        'pct_positive': round(pct, 1),
        'reviews': n_reviews,
        'pros': ', '.join(pros['aspect']),
        'cons': ', '.join(cons['aspect']),
        'summary': text,
    })

summary_df = pd.DataFrame(summaries).sort_values('reviews', ascending=False)
summary_df.to_csv(RESULTS / 'game_summaries.csv', index=False)

print()
for s in summary_df['summary'].head(15):
    print('-', s)
print(f"\nSaved aspect_table.csv and game_summaries.csv to {RESULTS}")
