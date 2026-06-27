import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
import pickle
# Load dataset
data = pd.read_csv("dataset/spam.csv", encoding="latin-1")

# Keep only the required columns
data = data[['v1', 'v2']]

# Rename columns
data.columns = ['label', 'message']

# Display first 5 rows
print(data.head())
# Create the model pipeline
model = Pipeline([
    ('tfidf', TfidfVectorizer()),
    ('classifier', MultinomialNB())
])

# Train the model
model.fit(data['message'], data['label'])
# Save the trained model
with open("models/spam_classifier.pkl", "wb") as file:
    pickle.dump(model, file)

print("Model trained and saved successfully!")
