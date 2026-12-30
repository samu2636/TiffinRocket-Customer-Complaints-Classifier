
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

from reviews.classifier import load_reviews, find_theme, find_sentiment


# Load the dataset
reviews = load_reviews()

# Keep only reviews with both theme and sentiment labels
labelled = [
    review for review in reviews
    if review["theme"] and review["sentiment"]
]

texts = [review["text"] for review in labelled]
themes = [review["theme"] for review in labelled]
sentiments = [review["sentiment"] for review in labelled]

print("Total labelled reviews:", len(labelled))


# Split data into training and testing sets
X_train, X_test, y_theme_train, y_theme_test, y_sent_train, y_sent_test = (
    train_test_split(
        texts,
        themes,
        sentiments,
        test_size=0.25,
        random_state=42,
        stratify=themes
    )
)


# Create a machine-learning pipeline
def create_model():
    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                analyzer="char",
                ngram_range=(2, 5),
                min_df=2,
                sublinear_tf=True
            )
        ),
        (
            "classifier",
            LogisticRegression(
            max_iter=2000,
            class_weight="balanced"
)
        )
    ])


# Train the theme model
theme_model = create_model()
theme_model.fit(X_train, y_theme_train)

# Train the sentiment model
sentiment_model = create_model()
sentiment_model.fit(X_train, y_sent_train)


# Make predictions on unseen test reviews
theme_predictions = theme_model.predict(X_test)
sentiment_predictions = sentiment_model.predict(X_test)
# Evaluate keyword-based classifier on the same test data
# Evaluate keyword-based classifier on the same test data
keyword_predictions = [
    {
        "theme": find_theme(text),
        "sentiment": find_sentiment(text)
    }
    for text in X_test
]

keyword_theme_accuracy = accuracy_score(
    y_theme_test,
    [p["theme"] for p in keyword_predictions]
)

keyword_sentiment_accuracy = accuracy_score(
    y_sent_test,
    [p["sentiment"] for p in keyword_predictions]
)

print("\n--- FAIR COMPARISON ON SAME TEST DATA ---")
print("Keyword theme accuracy:",
      round(keyword_theme_accuracy * 100, 2), "%")
print("ML theme accuracy:",
      round(accuracy_score(y_theme_test, theme_predictions) * 100, 2), "%")

print("Keyword sentiment accuracy:",
      round(keyword_sentiment_accuracy * 100, 2), "%")
print("ML sentiment accuracy:",
      round(accuracy_score(y_sent_test, sentiment_predictions) * 100, 2), "%")

# Display accuracy
print("\n--- MACHINE LEARNING RESULTS ---")

theme_accuracy = accuracy_score(
    y_theme_test, theme_predictions
)

sentiment_accuracy = accuracy_score(
    y_sent_test, sentiment_predictions
)

print("Theme accuracy:", round(theme_accuracy * 100, 2), "%")
print("Sentiment accuracy:", round(sentiment_accuracy * 100, 2), "%")


# Display detailed results
print("\n--- THEME CLASSIFICATION REPORT ---")
print(classification_report(
    y_theme_test,
    theme_predictions,
    zero_division=0
))

print("\n--- SENTIMENT CLASSIFICATION REPORT ---")
print(classification_report(
    y_sent_test,
    sentiment_predictions,
    zero_division=0
))
