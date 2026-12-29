
from reviews.classifier import load_reviews, classify
from collections import Counter

reviews = load_reviews()

labelled = [
    r for r in reviews
    if r["theme"] and r["sentiment"]
]

predictions = classify([r["text"] for r in labelled])

theme_errors = []
sentiment_errors = []

for actual, predicted in zip(labelled, predictions):

    if actual["theme"] != predicted["theme"]:
        theme_errors.append({
            "text": actual["text"],
            "actual": actual["theme"],
            "predicted": predicted["theme"]
        })

    if actual["sentiment"] != predicted["sentiment"]:
        sentiment_errors.append({
            "text": actual["text"],
            "actual": actual["sentiment"],
            "predicted": predicted["sentiment"]
        })

print("\nTHEME ERROR COUNTS")
print(Counter(
    (e["actual"], e["predicted"]) for e in theme_errors
))

print("\nFIRST 20 THEME MISTAKES")
for e in theme_errors[:20]:
    print(e)

print("\nFIRST 20 SENTIMENT MISTAKES")
for e in sentiment_errors[:20]:
    print(e)
