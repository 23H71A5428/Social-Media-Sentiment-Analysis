
import pandas as pd
import os

# Step 1: Dataset file paths
dataset_path = "dataset/sentiment labelled sentences"

files = [
    "amazon_cells_labelled.txt",
    "imdb_labelled.txt",
    "yelp_labelled.txt"
]

# Step 2: Create empty list
data = []

# Step 3: Read all datasets
for file in files:

    file_path = os.path.join(dataset_path, file)

    df = pd.read_csv(
        file_path,
        sep="\t",
        header=None,
        names=["Review", "Sentiment"]
    )

    data.append(df)

# Step 4: Combine all datasets
reviews = pd.concat(data, ignore_index=True)

# Step 5: Display dataset
print("Dataset loaded successfully!")

print("\nFirst 5 Reviews:")
print(reviews.head())

print("\nDataset Shape:")
print(reviews.shape)

print("\nSentiment Count:")
print(reviews["Sentiment"].value_counts())


# STEP 7: DATA EXPLORATION

print("\n--- DATA EXPLORATION ---")

# Total number of reviews
print("Total Reviews:", len(reviews))

# Check missing values
print("\nMissing Values:")
print(reviews.isnull().sum())

# Check duplicate reviews
print("\nDuplicate Reviews:")
print(reviews.duplicated().sum())

# Positive and Negative reviews
print("\nSentiment Distribution:")
print(reviews["Sentiment"].value_counts())

# Review details
print("\nDataset Information:")
print(reviews.info())


# STEP 8: TEXT CLEANING

import re

# Convert text into lowercase
def clean_text(text):

    text = text.lower()

    # Remove special characters and numbers
    text = re.sub(r'[^a-z\s]', '', text)

    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()

    return text


# Apply cleaning to all reviews
reviews["Cleaned_Review"] = reviews["Review"].apply(clean_text)

# Display original and cleaned reviews
print("\n--- TEXT CLEANING RESULTS ---")

print(reviews[["Review", "Cleaned_Review"]].head(10))


# STEP 9: TOKENIZATION

# Split each cleaned review into words
reviews["Tokens"] = reviews["Cleaned_Review"].apply(
    lambda text: text.split()
)

# Display tokenization results
print("\n--- TOKENIZATION RESULTS ---")

print(reviews[["Cleaned_Review", "Tokens"]].head(10))

# Display first review tokens
print("\nFirst Review Tokens:")
print(reviews["Tokens"].iloc[0])


# STEP 10: REMOVE DUPLICATES

print("\n--- DUPLICATE REMOVAL ---")

# Count records before removing duplicates
print("Before removing duplicates:", len(reviews))

# Remove duplicate reviews
reviews = reviews.drop_duplicates(
    subset=["Review", "Sentiment"]
).reset_index(drop=True)

# Count records after removing duplicates
print("After removing duplicates:", len(reviews))

# Check remaining duplicates
print("Remaining duplicates:", reviews.duplicated(
    subset=["Review", "Sentiment"]
).sum())


# STEP 11: TF-IDF VECTORIZATION

from sklearn.feature_extraction.text import TfidfVectorizer

# Convert text reviews into numerical values
tfidf = TfidfVectorizer(
    max_features=5000
)

X = tfidf.fit_transform(reviews["Cleaned_Review"])

# Target variable
y = reviews["Sentiment"]

# Display results
print("\n--- TF-IDF RESULTS ---")

print("Feature Matrix Shape:", X.shape)

print("Target Shape:", y.shape)

print("\nFirst 5 Feature Names:")
print(tfidf.get_feature_names_out()[:5])


# STEP 12: TRAIN TEST SPLIT

from sklearn.model_selection import train_test_split

# Split dataset into 80% training and 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Display dataset sizes
print("\n--- TRAIN TEST SPLIT ---")

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)

print("Training Labels:", y_train.shape)
print("Testing Labels:", y_test.shape)


# STEP 13: MACHINE LEARNING MODEL TRAINING

from sklearn.linear_model import LogisticRegression

# Create Logistic Regression model
model = LogisticRegression(max_iter=1000)

# Train the model
model.fit(X_train, y_train)

print("\n--- MODEL TRAINING ---")
print("Logistic Regression model trained successfully!")


# STEP 14: SENTIMENT PREDICTION

# Predict sentiments using test data
y_pred = model.predict(X_test)

# Display actual and predicted results
print("\n--- SENTIMENT PREDICTION ---")

results = pd.DataFrame({
    "Actual Sentiment": y_test.values,
    "Predicted Sentiment": y_pred
})

print(results.head(10))

# Convert numerical labels into sentiment names
results["Predicted Sentiment"] = results[
    "Predicted Sentiment"
].map({
    1: "Positive",
    0: "Negative"
})

results["Actual Sentiment"] = results[
    "Actual Sentiment"
].map({
    1: "Positive",
    0: "Negative"
})

print("\nFinal Sentiment Results:")
print(results.head(10))


# STEP 15: MODEL EVALUATION

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Calculate evaluation metrics
accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(y_test, y_pred)

recall = recall_score(y_test, y_pred)

f1 = f1_score(y_test, y_pred)

# Display results
print("\n--- MODEL EVALUATION RESULTS ---")

print("Accuracy:", round(accuracy * 100, 2), "%")

print("Precision:", round(precision * 100, 2), "%")

print("Recall:", round(recall * 100, 2), "%")

print("F1-Score:", round(f1 * 100, 2), "%")

# Classification report
print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Negative", "Positive"]
))

# Confusion matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# STEP 16: DATA VISUALIZATION

import matplotlib.pyplot as plt
import seaborn as sns

# 1. Sentiment Distribution Graph
plt.figure(figsize=(6, 4))

sns.countplot(
    x="Sentiment",
    data=reviews,
    hue="Sentiment",
    palette="Set2",
    legend=False
)

plt.title("Sentiment Distribution")
plt.xlabel("Sentiment (0 = Negative, 1 = Positive)")
plt.ylabel("Number of Reviews")

plt.savefig("outputs/sentiment_distribution.png")
plt.show()


# 2. Confusion Matrix Heatmap
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 4))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Negative", "Positive"],
    yticklabels=["Negative", "Positive"]
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted Sentiment")
plt.ylabel("Actual Sentiment")

plt.savefig("outputs/confusion_matrix.png")
plt.show()

# STEP 17: TEST NEW CUSTOMER REVIEWS

def predict_sentiment(review):

    cleaned_review = clean_text(review)

    review_vector = tfidf.transform([cleaned_review])

    prediction = model.predict(review_vector)

    if prediction[0] == 1:
        return "Positive"
    else:
        return "Negative"


# Test Reviews
test_reviews = [
    "This product is very good and excellent",
    "Worst product, I wasted my money",
    "The quality is amazing",
    "I am not happy with this product"
]

print("\n--- NEW CUSTOMER REVIEW PREDICTIONS ---")

for review in test_reviews:
    result = predict_sentiment(review)
    print("Review:", review)
    print("Sentiment:", result)
    print()