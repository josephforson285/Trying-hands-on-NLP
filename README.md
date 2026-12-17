# Hands-on NLP: sentiment, classification and topic modelling

Learning projects in **natural language processing (NLP)**: teaching a computer to work with text. They cover three common tasks, using scikit-learn and PySpark.

| Notebook | Question | Method |
|---|---|---|
| [1. Airline tweet sentiment](notebooks/01_airline_tweet_sentiment.ipynb) | Is a tweet positive, neutral or negative? | TF-IDF + logistic regression (scikit-learn) |
| [2. Kickstarter classification](notebooks/02_kickstarter_classification_pyspark.ipynb) | Can a project's short description predict whether it gets funded? | Three text representations, eight classifiers (PySpark) |
| [3. Topic modelling: small example](notebooks/03_topic_modelling_toy_example_pyspark.ipynb) | How does topic modelling work, step by step? | LDA on six short sentences, then recipes (PySpark) |
| [4. Topic modelling: recipes](notebooks/04_topic_modelling_recipes_pyspark.ipynb) | What themes appear in Christmas recipes? | LDA, including choosing the number of topics (PySpark) |

Notebook 1 is my own project. Notebooks 2 to 4 work through guided course material.

## Results

### 1. Airline tweet sentiment

Trained on 11,712 labelled tweets about US airlines and tested on 2,928.

| Class | Precision | Recall | F1 | Test tweets |
|---|---:|---:|---:|---:|
| negative | 0.881 | 0.803 | 0.840 | 1,835 |
| neutral | 0.539 | 0.685 | 0.604 | 620 |
| positive | 0.689 | 0.679 | 0.684 | 473 |
| **Macro average** | 0.703 | 0.722 | **0.709** | 2,928 |

Accuracy is 75.8%. Always guessing "negative" would already score 62.7%, so macro F1, which weights the three classes equally, is the fairer measure.

<img src="figures/sentiment_confusion_matrix.png" alt="Confusion matrix for tweet sentiment" width="480">

The words the model relies on make sense: *delayed*, *worst* and *hold* for negative, *thank*, *awesome* and *love* for positive. It struggles with sarcasm: "oh great, another 3 hour delay. just what I wanted." is classed as positive.

### 2. Kickstarter classification

The best saved accuracy with hashed word counts is 64.2%, shared by logistic regression, one-vs-rest and Naive Bayes. Always guessing "failed" would score about 61% on this sample, so the models learned very little from the text. The notebook uses only 400 of about 210,000 rows to keep it fast, and only 20 text features.

### 3 and 4. Topic modelling

LDA found four topics in 1,429 recipe descriptions, but they are not clearly distinct: *christmas* and *recipe* each appear in two of them. Short descriptions that share a theme give the model little to separate.
