#SentiGlow AI — NLP-based sentiment analysis using TF-IDF and Naive Bayes.

**SentiGlow AI** is a Machine Learning-based web application that analyzes the sentiment of user-provided text, such as reviews, feedback, opinions, and messages. It predicts **Positive** or **Negative** sentiment and displays **Neutral** when the model is uncertain or the input has no recognized words.

The application uses Natural Language Processing (NLP) techniques and a trained Machine Learning model to understand text and generate sentiment predictions with confidence insights.

The responsive web interface uses a pastel color palette and includes interactive examples to demonstrate predictions.

## Application Preview

![Live application interface](assets/application-preview.jpg)

## 🌸 Features

- **Instant Sentiment Analysis:** Predicts Positive or Negative sentiment, with a Neutral fallback.
- **Text Input:** Accepts restaurant reviews, movie reviews, customer feedback, product reviews, and general messages.
- **Confidence Insights:** Displays prediction confidence to help users understand the model's output.
- **Sample Reviews:** Includes predefined positive, negative, neutral, and movie review examples.
- **Interactive Interface:** Includes animated elements, glassmorphism cards, shadows, and smooth effects.
- **Character Counter:** Tracks the number of characters entered.
- **Clear Option:** Easily clears the input text.
- **Responsive Design:** Provides a smooth experience across different screen sizes.

## 🌐 Live Project

Experience SentiGlow AI live:

**[✨ Try SentiGlow AI](https://sentiment-analysis-1-z1qx.onrender.com/)**

## 🧠 Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Machine Learning | Sentiment prediction |
| NLP | Text processing |
| Scikit-learn | Machine Learning model and vectorization |
| Pandas | Data handling |
| NumPy | Numerical operations |
| Flask | Web application backend |
| TF-IDF | Text feature extraction |
| NLTK | Text preprocessing |

## Model and preprocessing

- **Classifier:** Multinomial Naive Bayes (binary positive/negative classification).
- **Vectorizer:** Fitted TF-IDF vectorizer with 5,000 features.
- **Preprocessing:** Lowercasing, HTML/URL removal, letters-only filtering, English stopword removal and WordNet lemmatization.
- **Neutral fallback:** The application defaults to a 0.60 confidence threshold. Below that threshold, or when no words are recognized, it displays Neutral rather than a separate trained class.

The repository does not document held-out evaluation scores. Predictions are estimates and may be inaccurate for sarcasm, mixed sentiment or unfamiliar text.

## 📂 Project Structure

```text
SentiGlow-AI/
│
├── app.py             # Main application
├── requirements.txt   # Required Python libraries
├── sentiment.pkl      # Trained sentiment classification model
├── vectorize.pkl      # Fitted text vectorizer
│
└── README.md          # Project documentation
```


## 🎯 Project Objective

The main objective of SentiGlow AI is to demonstrate how Machine Learning and Natural Language Processing can be used to understand the emotions expressed in textual data.

It provides a simple way to analyze customer opinions, product feedback, restaurant experiences, movie reviews, and other written content.

## 👩‍💻 Developed With

**SentiGlow AI – Turning Words into Emotions! 💗**
