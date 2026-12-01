import duckdb
import pandas as pd
from pathlib import Path
from tqdm.auto import tqdm
from lingua import Language, LanguageDetectorBuilder

RAW_DATA = Path(__file__).resolve().parent.parent / 'data' / 'raw' / 'steam_reviews.csv'
DATA = Path(__file__).resolve().parent.parent / 'data' / 'clean'
DATA.mkdir(parents=True, exist_ok=True)

# Tunable thresholds for the conservative non-English filter.
MIN_DETECT_LEN = 25      # reviews shorter than this skip detection and are always kept
MIN_CONFIDENCE = 0.90    # drop only when the detector is at least this confident

# Second-opinion language detector. Restricted to English plus a set of common
# languages to bound detection speed and memory. Detection only runs on the
# already-sampled rows, so this stays feasible.
_detector = LanguageDetectorBuilder.from_languages(
    Language.ENGLISH,
    Language.RUSSIAN,
    Language.GERMAN,
    Language.FRENCH,
    Language.SPANISH,
    Language.ITALIAN,
    Language.PORTUGUESE,
    Language.POLISH,
    Language.DUTCH,
    Language.TURKISH,
    Language.CHINESE,
    Language.JAPANESE,
    Language.KOREAN,
).build()


def is_non_english(text):
    """Conservative keep/drop decision for a single review.

    Returns (drop, detected_lang, confidence). Short reviews bypass detection and
    are always kept (protects slang/typos). Otherwise the review is dropped only
    when the top detected language is not English AND confidence >= MIN_CONFIDENCE.
    """
    review = ' '.join(str(text).split())
    if len(review) < MIN_DETECT_LEN:
        return False, None, None

    values = _detector.compute_language_confidence_values(review)
    if not values:
        return False, None, None

    top = values[0]
    detected_lang = top.language.name
    confidence = top.value

    drop = top.language != Language.ENGLISH and confidence >= MIN_CONFIDENCE
    return drop, detected_lang, confidence


con = duckdb.connect()

eng_extr = con.execute(f"""
    CREATE OR REPLACE TABLE english_reviews AS
    SELECT review_id, 
        app_name,
        "author.num_reviews",
        "author.num_games_owned",
        recommended,
        votes_helpful, 
        "author.playtime_forever", 
        "author.playtime_last_two_weeks",
        "author.playtime_at_review",
        language, 
        weighted_vote_score,
        review
    FROM read_csv('{RAW_DATA}', max_line_size = 10000000)
    WHERE LOWER(TRIM(language)) = 'english'
        AND review IS NOT NULL
        AND TRIM(review) <> ''
        AND REGEXP_REPLACE(LOWER(CAST(review AS VARCHAR)), '[[:space:]]', '', 'g') NOT IN ('', 'nan', 'null', 'none')
        AND app_name IS NOT NULL
        AND recommended IS NOT NULL
    USING SAMPLE 500000 (reservoir, 42);
""")

trim = con.execute(r"""
    UPDATE english_reviews
    SET review = TRIM(REGEXP_REPLACE(review, '\s+', ' ', 'g')),
        language = TRIM(language);
""")

sample = con.execute(""" 
    SELECT  *
    FROM english_reviews
""").fetch_df()
con.close()

# Single pass: whitespace-normalize -> length gate -> (only if long) detect ->
# threshold -> route each review to kept vs dropped.
tqdm.pandas(desc='detecting language')
decisions = sample['review'].progress_apply(is_non_english)
drop_mask = decisions.apply(lambda d: d[0])
sample['_detected_lang'] = decisions.apply(lambda d: d[1])
sample['_detect_confidence'] = decisions.apply(lambda d: d[2])

original_cols = [c for c in sample.columns if c not in ('_detected_lang', '_detect_confidence')]

kept = sample.loc[~drop_mask, original_cols]
dropped = sample.loc[drop_mask]

kept.to_csv(DATA / 'clean_sample.csv', index=False)
dropped.to_csv(DATA / 'dropped_nonenglish.csv', index=False)

total = len(sample)
n_dropped = len(dropped)
n_kept = len(kept)
drop_rate = (n_dropped / total * 100) if total else 0.0
print(f"kept={n_kept} dropped={n_dropped} ({drop_rate:.1f}%)")

print("\nExample dropped reviews:")
for _, row in dropped.head(5).iterrows():
    print(f"  [{row['_detected_lang']} {row['_detect_confidence']:.2f}] {row['review'][:100]}")
