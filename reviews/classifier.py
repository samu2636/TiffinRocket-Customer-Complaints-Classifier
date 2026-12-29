
"""Theme and sentiment for TiffinRocket reviews, and the weekly report."""

from __future__ import annotations

import csv
import re
from pathlib import Path
from datetime import date, timedelta
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

THEMES = (
    "late_delivery",
    "cold_food",
    "wrong_item",
    "rude_staff",
    "price",
    "app_issue",
    "other",
)

SENTIMENTS = ("positive", "negative", "neutral")

DATA = Path(__file__).resolve().parents[1] / "data" / "reviews.csv"


def load_reviews(path: str | Path = DATA) -> list[dict]:
    """Load every review from the CSV file."""
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# Keywords and phrases for identifying complaint themes.
KEYWORDS = {
    "late_delivery": [
        "late delivery", "delivered late", "delivery late",
        "too late", "very late", "not delivered", "never arrived",
        "didn't arrive", "did not arrive", "delivery delay",
        "delayed", "delay", "forever", "90 minutes",
        "2 hours", "one hour", "late", "der se", "ushir",
        "60 min", "75 mins", "100 minutes",
        "abhi tak nahi aaya", "delivery took",
        "delay", "not arrived", "minutes late",
    ],

    "cold_food": [
        "cold food", "food was cold", "ice cold", "stone cold",
        "cold biryani", "cold pizza", "cold meal",
        "not hot", "got cold", "thanda", "thandi","bit cold", "a bit cold", "cold fries",
        "cold butter chicken", "thanda tha",
        "thanda bhi tha",
    ],

    "wrong_item": [
        "wrong item", "wrong order", "wrong food",
        "wrong dish", "missing item", "missing food",
        "forgot my", "not what i ordered", "different item",
        "incorrect order", "wrong product","missing", "instead of", "raita was missing",
        "got veg instead", "wrong order",
    ],

    "rude_staff": [
        "rude", "impolite", "bad behaviour", "bad behavior",
        "shouted", "yelled", "abused", "insulted",
        "staff attitude", "rider attitude", "delivery person was rude",
        "unprofessional", "misbehaved","bad language", "used bad language",
        "ylled", "yelled at me",
    ],

    "price": [
        "too expensive", "overpriced", "high price",
        "price is high", "prices are high", "costly",
        "extra charge", "hidden charge", "charged extra",
        "more than the price", "expensive", "price",
        "refund amount","rs ", "₹", "mehennnga", "mehenga",
        "taxes and fees", "fees doubled",
        "discount not given", "not worth the money",
    ],

    "app_issue": [
        "app crashed", "app crash", "app not working",
        "app doesn't work", "app does not work",
        "payment failed", "payment failure", "payment faiiiled",
        "login problem", "can't login", "cannot login",
        "unable to login", "checkout failed", "website crashed",
        "technical issue", "server error", "app issue",
        "bug", "glitch","coupon failed", "promo code",
        "discount not given", "logging me out",
        "app keeps logging me out", "code applied",
    ],
}


NEGATIVE_WORDS = [
    "bad", "worst", "terrible", "awful", "horrible",
    "disappointed", "disappointing", "angry", "hate",
    "poor", "pathetic", "unacceptable", "waste",
    "cold", "late", "rude", "wrong", "missing",
    "expensive", "overpriced", "failed", "crashed",
    "problem", "issue", "delay", "dirty", "stale",
    "disgusting", "never", "not working", "forever",
    "faiiiled", "complaint", "🤬", "😡", "😠","shouted","bakwas", "bekaar", "mehennnga",
    "mehenga", "uninstalling", "bad language",
    "ylled", "yelled", "not worth",
]

POSITIVE_WORDS = [
    "good", "great", "excellent", "amazing", "awesome",
    "love", "loved", "delicious", "tasty", "fresh",
    "perfect", "wonderful", "fantastic", "happy",
    "satisfied", "best", "nice", "thanks", "thank you",
    "😍", "😊", "😋", "❤️", "👍",
]


def find_theme(text: str) -> str:
    """Identify the complaint theme using keyword matching."""

    text = text.lower()
    matches = []

    for theme, words in KEYWORDS.items():
        for word in words:
            position = text.find(word)

            if position != -1:
                matches.append((position, theme))
                break

    if not matches:
        return "other"

    # Choose the theme mentioned first in the review.
    matches.sort(key=lambda item: item[0])
    return matches[0][1]



def find_sentiment(text: str) -> str:
    """Identify whether the customer is positive, negative or neutral."""

    text = text.lower()

    # Special cases
    if "not bad" in text:
        return "neutral"

    if "🤡" in text:
        return "negative"

    # Sarcastic praise followed by a complaint.
    if (
        re.search(r"\b(great|wonderful|amazing|fantastic)\b", text)
        and re.search(r"\b(late|delay|wrong|cold|missing|failed)\b", text)
    ):
        return "negative"

    negative_count = sum(
        1 for word in NEGATIVE_WORDS if word in text
    )

    positive_count = sum(
        1 for word in POSITIVE_WORDS if word in text
    )

    if negative_count > positive_count:
        return "negative"

    if positive_count > negative_count:
        return "positive"

    return "neutral"



# Store trained models so they are not trained again for every review.
_ML_MODELS = None


def get_ml_models():
    """Train theme and sentiment models using labelled reviews."""

    global _ML_MODELS

    if _ML_MODELS is not None:
        return _ML_MODELS

    try:
        reviews = load_reviews()

        labelled = [
            review for review in reviews
            if review.get("theme") in THEMES
            and review.get("sentiment") in SENTIMENTS
            and review.get("text")
        ]

        if len(labelled) < 10:
            return None

        texts = [review["text"] for review in labelled]
        themes = [review["theme"] for review in labelled]
        sentiments = [review["sentiment"] for review in labelled]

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

        theme_model = create_model()
        sentiment_model = create_model()

        theme_model.fit(texts, themes)
        sentiment_model.fit(texts, sentiments)

        _ML_MODELS = (theme_model, sentiment_model)

        return _ML_MODELS

    except (OSError, ValueError):
        return None


def classify(texts: list[str]) -> list[dict]:
    """Classify reviews using trained ML models."""

    if not texts:
        return []

    models = get_ml_models()

    # Use the keyword approach if ML training is unavailable.
    if models is None:
        return [
            {
                "theme": find_theme(text),
                "sentiment": find_sentiment(text)
            }
            for text in texts
        ]

    theme_model, sentiment_model = models

    theme_predictions = theme_model.predict(texts)
    sentiment_predictions = sentiment_model.predict(texts)

    results = []

    for theme, sentiment in zip(
        theme_predictions,
        sentiment_predictions
    ):
        results.append({
            "theme": str(theme),
            "sentiment": str(sentiment)
        })

    return results



def weekly_report(reviews: list[dict], week_start: str) -> list[dict]:
    """Return the top three negative complaint themes for a week."""

    start = date.fromisoformat(week_start)
    end = start + timedelta(days=6)

    # Keep reviews belonging to the selected seven-day period.
    selected = []

    for review in reviews:
        review_date = date.fromisoformat(review["date"])

        if start <= review_date <= end:
            selected.append(review)

    # Classify reviews only when existing labels are missing.
    missing_reviews = [
        review for review in selected
        if not review.get("theme") or not review.get("sentiment")
    ]

    predictions = classify([
        review["text"] for review in missing_reviews
    ])

    prediction_index = 0
    complaints = {}

    for review in selected:

        if review.get("theme") and review.get("sentiment"):
            theme = review["theme"]
            sentiment = review["sentiment"]

        else:
            prediction = predictions[prediction_index]
            prediction_index += 1

            theme = prediction["theme"]
            sentiment = prediction["sentiment"]

        # Count only negative complaints, excluding other.
        if sentiment == "negative" and theme != "other":

            if theme not in complaints:
                complaints[theme] = []

            complaints[theme].append(review)

    # Sort themes by count, then alphabetically.
    sorted_themes = sorted(
        complaints.items(),
        key=lambda item: (-len(item[1]), item[0])
    )

    report = []

    for theme, theme_reviews in sorted_themes[:3]:

        # Earliest date; original list order breaks date ties.
        earliest = min(
            theme_reviews,
            key=lambda review: review["date"]
        )

        report.append({
            "theme": theme,
            "count": len(theme_reviews),
            "example": earliest["text"],
        })

    return report
