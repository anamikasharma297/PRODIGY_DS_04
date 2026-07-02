# Task 4 - Dataset

Original Source - https://www.kaggle.com/datasets/jp797498e/twitter-entity-sentiment-analysis
# PRODIGY_DS_04

## Task 4: Sentiment Analysis

### Objective
Analyze and visualize sentiment patterns in social media data to understand public opinion and attitudes using Twitter data.

### Dataset
- twitter_training.csv

### Libraries Used
- pandas
- matplotlib
- scikit-learn

### Steps Performed
1. Loaded the dataset.
2. Checked missing values.
3. Removed missing text records.
4. Converted text into numerical features using CountVectorizer.
5. Split the data into training and testing sets.
6. Trained a Multinomial Naive Bayes model.
7. Evaluated the model using Accuracy and Classification Report.
8. Visualized sentiment distribution using a bar chart.

### Result
- Model: Multinomial Naive Bayes
- Accuracy: **75%**

### Files
- task4.py
- twitter_training.csv
- README.md
- sentiment_distribution.png

### Author 
Anamika