import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline


DATA_PATH = Path(__file__).resolve().parent.parent / 'data' / 'clean'
DATA = DATA_PATH / 'sample_with_vade.csv'

#load dataset
df = pd.read_csv(DATA)
df = df.dropna(subset=['review'])

X = df['review']
y = df['recommended']

#split train and test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


#initialize tf-idf
tfidf = TfidfVectorizer(
        lowercase=True,
        analyzer='char',
        ngram_range=(2,5),
        min_df=1,
        )

#evaluate VADER on the same test set
vader_scores = df.loc[X_test.index, 'vader_score']
vader_pred = vader_scores >= 0.05

print("VADER:")
print(classification_report(y_test, vader_pred))

#initialize logistic regression
lr = LogisticRegression(max_iter=1000, random_state=42)

pipe = Pipeline([('tfidf', tfidf), ('classifier', lr)])

#train logistic regression
pipe.fit(X_train, y_train)

#evaluate logistic regression
y_pred = pipe.predict(X_test)

print("Logistic Regression:")
print(classification_report(y_test, y_pred))


#initialize balanced logistic regression
balanced_lr = LogisticRegression(
    max_iter=1000,
    random_state=42,
    class_weight='balanced'
)

balanced_pipe = Pipeline([
    ('tfidf', tfidf),
    ('classifier', balanced_lr)
])

#train balanced logistic regression
balanced_pipe.fit(X_train, y_train)

#evaluate balanced logistic regression
balanced_pred = balanced_pipe.predict(X_test)

print("Balanced Logistic Regression:")
print(classification_report(y_test, balanced_pred))
