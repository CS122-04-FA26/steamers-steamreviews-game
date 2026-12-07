# Steam Review Sentiment Analysis

Classifies ~21 million Steam user reviews as recommended / not recommended, then
summarizes each game's pros and cons from what players actually wrote. Results are
browsable in a Streamlit app.

## Team members
- Huu Le
- Kaedan Solomon
- Sam Leonetti

## Dataset

Around 21 million user reviews of roughly 300 games on Steam (the
[Steam Reviews 2021](https://www.kaggle.com/datasets/najzeko/steam-reviews-2021)
dataset). Download instructions are in [`data/README.md`](data/README.md); the raw
CSV goes in `data/raw/steam_reviews.csv`. Raw data, cleaned samples, and trained
models are git-ignored.

## Pipeline

Each script reads the previous step's output and writes the next input. Run them in
order from the project root.

```
data/raw/steam_reviews.csv
        │  src/clean.py        filter to English, sample 500k, drop mislabeled non-English
        ▼
data/clean/clean_sample.csv
        │  src/vader_sentiment.py   add a VADER compound sentiment score per review
        ▼
data/clean/sample_with_vade.csv
        │  src/train.py        train tf-idf + logistic regression classifiers
        ▼
models/*.joblib
        │  src/pros_cons.py    score aspect sentences, build per-game pros/cons
        ▼
results/game_summaries.csv, results/aspect_table.csv
        │  app/app.py          Streamlit explorer
        ▼
       browser
```

### 1. `src/clean.py` — clean and sample

Uses DuckDB to pull reviews where `language == 'english'` with non-empty `review`,
`app_name`, and `recommended`, taking a 500k reservoir sample (seed 42). Whitespace
is normalized, then a conservative second pass with
[`lingua`](https://github.com/pemistahl/lingua-py) catches mislabeled non-English
reviews: a review is dropped only when it is at least `MIN_DETECT_LEN` (25) characters
**and** the detector is at least `MIN_CONFIDENCE` (0.90) confident the top language is
not English. Shorter reviews always pass, which protects slang and typos. Both
thresholds are tunable constants near the top of the file.

Outputs `data/clean/clean_sample.csv` (kept rows) and
`data/clean/dropped_nonenglish.csv` (dropped rows with detected language and
confidence, for inspection), and prints `kept=... dropped=... (X.X%)`.

### 2. `src/vader_sentiment.py` — VADER baseline score

Adds a `vader_score` column (VADER compound polarity) to every review and writes
`data/clean/sample_with_vade.csv`. This serves as a lexicon-based baseline to compare
the trained models against.

### 3. `src/train.py` — train the classifiers

Splits the data 80/20 (stratified, seed 42) and reports four approaches on the same
test set: a majority-class baseline, VADER (`compound >= 0.05`), and tf-idf +
logistic regression models. It trains:

- a **character n-gram** model (`char_wb`, 2–5 grams) robust to typos and slang, with
  balanced and unbalanced variants, saved to `models/char_model.joblib`;
- a **word/bigram** model (balanced) saved to `models/word_model.joblib`, whose
  coefficients are exported to `models/word_weights.csv` (terms that push toward
  recommended vs. not recommended).

The held-out test review ids are saved to `data/clean/test_review_ids.csv` so other
scripts can evaluate on the same split. Set `SAMPLE_N` to a number for a quick run.

### 4. `src/pros_cons.py` — per-game pros and cons

Splits reviews into sentences, tags each with topics from
[`src/aspects.py`](src/aspects.py) (performance, bugs, price, story, gameplay, and
more via keyword patterns), and scores each aspect sentence with the word model.
Per game and aspect it counts positive vs. negative mentions (weighted by review
helpfulness), then picks pros (mostly positive) and cons (least positive) relative to
each aspect's cross-game average. Writes `results/aspect_table.csv` and
`results/game_summaries.csv`.

### 5. `app/app.py` — Streamlit explorer

Reads the `results/` CSVs and lets you pick a game to see its percent positive,
highlights and low-rated aspects, auto-generated insights, and a stacked bar chart of
positive vs. negative aspect mentions.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Dependencies: `duckdb`, `pandas`, `tqdm`, `lingua-language-detector`,
`vaderSentiment`, `streamlit`, plus `scikit-learn` and `joblib` for training.

## Running

```bash
# with data/raw/steam_reviews.csv in place
python src/clean.py
python src/vader_sentiment.py
python src/train.py
python src/pros_cons.py
streamlit run app/app.py
```

## Project layout

```
app/app.py                  Streamlit review explorer
src/clean.py                English filtering, sampling, lingua non-English drop
src/vader_sentiment.py      VADER baseline sentiment score
src/train.py                tf-idf + logistic regression models, baselines
src/pros_cons.py            per-game pros/cons from aspect sentences
src/aspects.py              aspect keyword definitions and matcher
data/raw/                   place steam_reviews.csv here (git-ignored)
data/clean/                 cleaned samples and splits (git-ignored)
models/                     trained models and word weights (git-ignored)
results/                    aspect_table.csv, game_summaries.csv
notebooks/                  exploratory notebook
requirements.txt
```
