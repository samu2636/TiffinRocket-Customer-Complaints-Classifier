# Research note – AZ4C Campus Assignment, Level 2

## 1. What I compared

I compared two approaches using the 600 labelled reviews provided in the dataset:

1. **Keyword-based approach:** Used predefined keywords and simple rules to identify complaint themes and sentiment.
2. **Machine-learning approach:** Used TF-IDF with character n-grams and Logistic Regression to classify themes and sentiment.

### How I measured

I used a 75:25 train-test split on the 600 labelled reviews. This gave 450 training reviews and 150 testing reviews. I used `random_state=42` and stratified the split by theme so that the test data retained the theme distribution.

Both approaches were evaluated on the same 150 held-out reviews.

| Approach | Theme accuracy | Sentiment accuracy | Cost per 1,000 reviews (time, money) | Notes |
| --- | ---: | ---: | --- | --- |
| Keywords and rules | 66.00% | 66.67% | No API cost; local CPU processing. Runtime not separately benchmarked. | Simple and easy to understand, but struggles with spelling mistakes and variations in language. |
| Trained model – TF-IDF + Logistic Regression | 87.33% | 94.67% | No API cost; local CPU processing. Runtime not separately benchmarked. | Better accuracy on the held-out test data and handles text variations using character n-grams. |
| AI model | Not evaluated | Not evaluated | Not applicable | An external AI model was not used. |

Both implemented approaches run locally, so there are no paid API charges. Actual processing time depends on the computer and was not separately benchmarked.

## 2. Labels

I used the 600 labelled reviews provided in the dataset. I did not manually label additional reviews.

The remaining approximately 900 unlabelled reviews were not used for model training or accuracy measurement. The classifier can process reviews without existing labels when generating predictions.

I also noticed some inconsistencies in the supplied labels. For example, a review such as "Very late" was labelled as `other`, although it appears to describe a late delivery. Such inconsistencies can affect model training and evaluation.

## 3. What I chose and why

I selected TF-IDF with character n-grams and Logistic Regression because it performed better than the keyword-based approach on the same held-out test data. Character n-grams help identify words even when customers make spelling mistakes or use different variations. The model runs locally without paid API calls, making it a practical choice for processing approximately 2,000 reviews per week.

## 4. Where it goes wrong

The classifier can still make mistakes when the supplied labels are inconsistent or when a review is very short or ambiguous.

For example:
- "Very late" was labelled as `other` in the dataset, even though it describes a delivery delay.
- "App crash" was labelled as `wrong_item`, although it clearly relates to an application issue.
- "Wrong order" received a positive sentiment label in the dataset, even though it normally indicates a negative experience.

These examples show that noisy training labels can affect the model's predictions and evaluation.

## 5. One number that shows it works

The trained TF-IDF and Logistic Regression model achieved **87.33% theme accuracy and 94.67% sentiment accuracy on 150 held-out reviews** that were not used to train the models.

This was better than the keyword-based approach, which achieved 66.00% theme accuracy and 66.67% sentiment accuracy on the same test set.