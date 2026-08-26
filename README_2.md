# Email Spam Detection Using NLP

A Flask web application that classifies emails/SMS messages as **Spam** or **Ham (Not Spam)** using Natural Language Processing and Machine Learning.

## Overview

Raw text messages are cleaned and preprocessed using standard NLP techniques, converted into numerical features with a Bag-of-Words model, and classified using a Multinomial Naive Bayes model. The trained model is served through a simple Flask web interface where a user can paste in a message and get an instant prediction.

## How It Works

1. **Text Preprocessing**
   - Remove non-alphabetic characters
   - Convert text to lowercase
   - Tokenize into words
   - Remove stopwords
   - Apply stemming (PorterStemmer)

2. **Feature Extraction**
   - Bag-of-Words representation using `CountVectorizer` (max 3500 features)

3. **Model Training**
   - Multinomial Naive Bayes classifier (`sklearn.naive_bayes.MultinomialNB`)
   - Trained/tested on an 80/20 split of the dataset

4. **Deployment**
   - Flask app loads the saved model (`model.pkl`) and vectorizer (`cv-transform.pkl`)
   - User submits a message via the web form
   - App transforms the input and returns a Spam / Not Spam prediction

## Tech Stack

- Python
- Flask
- scikit-learn
- NLTK
- pandas
- seaborn / matplotlib (for data visualization during training)

## Project Structure

```
├── app.py                 # Flask application
├── spam.py                # Data preprocessing, model training & evaluation
├── model.pkl               # Trained Naive Bayes classifier
├── cv-transform.pkl        # Fitted CountVectorizer object
├── EmailCollection          # Dataset (labeled messages)
├── templates/
│   ├── home.html            # Input form page
│   └── result.html          # Prediction result page
└── static/
    ├── styles.css
    └── (images/icons)
```

## Setup & Installation

1. Clone the repository
   ```bash
   git clone <your-repo-url>
   cd <repo-folder>
   ```

2. Install dependencies
   ```bash
   pip install flask scikit-learn nltk pandas seaborn matplotlib
   ```

3. Download required NLTK data (only needed if retraining the model)
   ```python
   import nltk
   nltk.download('punkt')
   nltk.download('stopwords')
   nltk.download('wordnet')
   ```

## Usage

### Run the web app
```bash
python app.py
```
Then open `http://127.0.0.1:5000/` in your browser, enter a message, and click predict to see whether it's classified as Spam or Ham.

### Retrain the model (optional)
```bash
python spam.py
```
This will preprocess the dataset, train a new Naive Bayes model, and print the accuracy score.

## Dataset

The model is trained on the `EmailCollection` dataset, a tab-separated file of labeled messages (`ham` or `spam`).

## License

This project is open source and available for personal and educational use.
