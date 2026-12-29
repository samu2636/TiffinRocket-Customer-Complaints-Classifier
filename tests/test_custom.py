
"""Additional tests for tricky review-classification cases."""

from reviews import classify, weekly_report


def test_messy_reviews_return_valid_predictions():
    reviews = [
        "khana bilkul thanda tha",
        "Delivery took forevur 😡",
        "rider was very rude!!!",
        "app crash during payment"
    ]

    results = classify(reviews)

    assert len(results) == len(reviews)

    for result in results:
        assert result["theme"] in {
            "late_delivery", "cold_food", "wrong_item",
            "rude_staff", "price", "app_issue", "other"
        }
        assert result["sentiment"] in {
            "positive", "negative", "neutral"
        }


def test_weekly_report_sorts_ties_alphabetically():
    reviews = [
        {
            "date": "2026-10-06",
            "text": "Cold food",
            "theme": "cold_food",
            "sentiment": "negative"
        },
        {
            "date": "2026-10-05",
            "text": "Late delivery",
            "theme": "late_delivery",
            "sentiment": "negative"
        }
    ]

    result = weekly_report(reviews, "2026-10-05")

    assert result == [
        {"theme": "cold_food", "count": 1, "example": "Cold food"},
        {"theme": "late_delivery", "count": 1, "example": "Late delivery"}
    ]


def test_weekly_report_returns_empty_for_no_negative_complaints():
    reviews = [
        {
            "date": "2026-10-05",
            "text": "Food was delicious",
            "theme": "other",
            "sentiment": "positive"
        }
    ]

    assert weekly_report(reviews, "2026-10-05") == []
