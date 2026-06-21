# Sentiment Analysis Web Application

## Project Description

This is a Machine Learning based Sentiment Analysis Web Application developed using Flask.  
The application accepts customer feedback and predicts whether the sentiment is Positive, Negative, or Neutral.

## Technologies Used

- Python
- Flask
- HTML/CSS
- Machine Learning
- TF-IDF Vectorizer
- Logistic Regression
- SQLite Database

## Dataset

The model is trained using a sentiment dataset containing text feedback and sentiment labels.

Features used:
- Text feedback

Output:
- Positive
- Negative
- Neutral sentiment

## Project Workflow

1. User enters feedback through the web interface.
2. Flask backend receives the input.
3. TF-IDF converts text into numerical features.
4. Logistic Regression model predicts sentiment.
5. Prediction history is stored in SQLite database.

## API Endpoint

POST /predict

Input:
- Customer feedback text

Output:
- Predicted sentiment in JSON format

## Installation

Install dependencies:

pip install -r requirements.txt


Train model:

python train.py


Run application:

python app.py


Open browser:

http://127.0.0.1:5000


## Author

Sentiment Analysis Project
