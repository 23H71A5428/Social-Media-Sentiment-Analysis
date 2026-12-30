# Social Media Sentiment Analysis Using Python

## Project Overview
This project analyzes customer reviews and identifies whether the given review expresses a Positive or Negative sentiment using Machine Learning.

The project uses Natural Language Processing (NLP) techniques and Logistic Regression to classify customer reviews.

## Problem Statement
Customer reviews are generated in large amounts on social media and online shopping platforms. Manually analyzing every review is difficult and time-consuming. This project automatically classifies reviews into Positive and Negative categories.

## Objectives
- Analyze customer reviews.
- Clean and preprocess text data.
- Convert text into numerical features using TF-IDF.
- Train a Logistic Regression model.
- Predict sentiment for new customer reviews.
- Evaluate model performance.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- NLP
- TF-IDF
- Logistic Regression

## Project Workflow
1. Dataset Collection
2. Data Loading
3. Exploratory Data Analysis
4. Text Cleaning
5. Tokenization
6. Duplicate Removal
7. TF-IDF Vectorization
8. Train-Test Split
9. Model Training
10. Sentiment Prediction
11. Model Evaluation
12. Data Visualization
13. New Review Testing

## Dataset
UCI Sentiment Labelled Sentences Dataset containing Amazon, IMDb, and Yelp customer reviews.

- Label 0: Negative
- Label 1: Positive

## Model Performance

| Metric | Score |
|---|---:|
| Accuracy | 80.80% |
| Precision | 81.09% |
| Recall | 80.80% |
| F1-Score | 80.94% |

## How to Run the Project

1. Clone the repository.
2. Install the required libraries:

   `pip install -r requirements.txt`

3. Run the Python file:

   `python sentiment_analysis.py`

## Sample Predictions

- "This product is very good and excellent" – Positive
- "Worst product, I wasted my money" – Negative
- "The quality is amazing" – Positive

## Conclusion
This project demonstrates how Natural Language Processing and Machine Learning can be used to analyze customer reviews and classify their sentiments automatically.

## Author
KANDELA NAVYA