# SMS Spam Classifier

A machine learning-powered web application that classifies SMS messages as spam or legitimate using ensemble learning techniques.

## Features

- **Real-time Classification**: Instantly classify SMS messages
- **High Accuracy**: Achieves 81.3% accuracy with ensemble voting
- **Web Interface**: Clean Streamlit-based user interface
- **Text Preprocessing**: Advanced text cleaning and normalization
- **Confidence Scoring**: Provides prediction confidence levels

## Tech Stack

- **Python 3.x**
- **Scikit-learn**: Machine learning algorithms
- **NLTK**: Natural language processing
- **Streamlit**: Web application framework
- **Pandas**: Data manipulation
- **Joblib**: Model serialization

## Installation

1. Clone the repository
2. Install required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Train the model by running the Jupyter notebook:
   ```bash
   jupyter notebook Sms_Spam_Classifier.ipynb
   ```

4. Launch the web application:
   ```bash
   streamlit run app.py
   ```

## Usage

1. Open the web application in your browser
2. Enter an SMS message in the text area
3. Click "Classify Message" to get results
4. View the classification result and confidence score

## Model Details

- **Algorithm**: Ensemble Voting Classifier with SVM models
- **Features**: TF-IDF vectorization with unigrams
- **Training Data**: Combined datasets with spam/ham messages
- **Performance**: 81.3% accuracy with cross-validation

## Project Structure

```
├── app.py                      # Streamlit web application
├── Sms_Spam_Classifier.ipynb   # Model training notebook
├── model.pkl                   # Trained model
├── vectorizer.pkl              # Text vectorizer
├── requirements.txt            # Dependencies
└── *.csv                       # Training datasets
```

## Dataset

The model is trained on multiple SMS datasets containing labeled spam and legitimate messages, preprocessed and cleaned for optimal performance.
