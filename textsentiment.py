import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

# Sample dataset
data = {
    'text': [
        "I love this product, it’s amazing!",
        "Terrible service, I’ll never come back.",
        "Quite good, satisfied with the purchase.",
        "Worst experience ever.",
        "Absolutely fantastic quality!",
        "Not bad, but could be better."
    ],
    'sentiment': [1, 0, 1, 0, 1, 0]
}

df = pd.DataFrame(data)

# Split data
X_train, X_test, y_train, y_test = train_test_split(df['text'], df['sentiment'], test_size=0.3, random_state=42)

# Text vectorization
tfidf = TfidfVectorizer(stop_words='english', ngram_range=(1,2), max_features=500)
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# Model
model = LogisticRegression(max_iter=500)
model.fit(X_train_tfidf, y_train)
y_pred = model.predict(X_test_tfidf)

# Evaluation
print(classification_report(y_test, y_pred))
