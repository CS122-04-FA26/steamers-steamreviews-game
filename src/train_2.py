import joblib
import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / 'data' / 'clean'
DATA = DATA_PATH / 'sample_with_vade.csv'
MODELS = ROOT / 'models'
MODELS.mkdir(parents=True, exist_ok=True)

# Set to a number (e.g. 50_000) for a quick test run; None uses all reviews.
SAMPLE_N = None

# load dataset
df = pd.read_csv(DATA)
df = df.dropna(subset=['review'])
if SAMPLE_N is not None:
    df = df.sample(SAMPLE_N, random_state=42)

X = df['review']
y = df['recommended'].astype(bool)

print(f"Reviews: {len(df):,}  |  not recommended: {(~y).mean():.1%}")

# split train and test (same split is used to evaluate VADER and both models)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# save the test review_ids so other notebooks can evaluate on exactly the same reviews
df.loc[X_test.index, ['review_id']].to_csv(DATA_PATH / 'test_review_ids.csv', index=False)


def report(name, y_true, y_pred):
    print(f"\n===== {name} =====")
    print(classification_report(y_true, y_pred, target_names=['not recommended', 'recommended'], digits=3))
    print("Confusion matrix (rows = actual, cols = predicted) [not rec, rec]:")
    print(confusion_matrix(y_true, y_pred, labels=[False, True]))


# ---------- Baseline: VADER on the same test set ----------
vader_pred = df.loc[X_test.index, 'vader_score'] >= 0.05
report("VADER baseline (compound >= 0.05)", y_test, vader_pred)


# ---------- Main model: character n-grams (robust to typos and slang spellings) ----------
char_pipe = Pipeline([
    ('tfidf', TfidfVectorizer(
        lowercase=True,
        analyzer='char_wb',      # chunks inside word boundaries
        ngram_range=(2, 5),
        min_df=5,                # drop chunks seen in fewer than 5 reviews
        max_features=200_000,    # cap the size so it fits in memory
        sublinear_tf=True,
    )),
    ('classifier', LogisticRegression(
        max_iter=1000,
        class_weight='balanced',  # give the rare negative reviews more weight
        random_state=42,
    )),
])

print("\nTraining character-level model...")
char_pipe.fit(X_train, y_train)
report("Classifier: TF-IDF char n-grams + logistic regression", y_test, char_pipe.predict(X_test))
joblib.dump(char_pipe, MODELS / 'char_model.joblib')


# ---------- Word-level model: readable word weights for the likes/dislikes step ----------
word_pipe = Pipeline([
    ('tfidf', TfidfVectorizer(
        lowercase=True,
        analyzer='word',
        ngram_range=(1, 2),      # single words and two-word phrases
        min_df=5,
        max_features=100_000,
        stop_words='english',
        sublinear_tf=True,
    )),
    ('classifier', LogisticRegression(
        max_iter=1000,
        class_weight='balanced',
        random_state=42,
    )),
])

print("\nTraining word-level model...")
word_pipe.fit(X_train, y_train)
report("Classifier: TF-IDF words/bigrams + logistic regression", y_test, word_pipe.predict(X_test))
joblib.dump(word_pipe, MODELS / 'word_model.joblib')

# Top words pushing toward recommended / not recommended.
# classes_ is [False, True], so positive weights point toward "recommended".
words = word_pipe.named_steps['tfidf'].get_feature_names_out()
weights = word_pipe.named_steps['classifier'].coef_[0]
word_weights = pd.DataFrame({'term': words, 'weight': weights}).sort_values('weight')
word_weights.to_csv(MODELS / 'word_weights.csv', index=False)

print("\nTop 25 terms predicting NOT recommended:")
print(word_weights.head(25).to_string(index=False))
print("\nTop 25 terms predicting recommended:")
print(word_weights.tail(25).iloc[::-1].to_string(index=False))

print(f"\nSaved models and word weights to {MODELS}")
