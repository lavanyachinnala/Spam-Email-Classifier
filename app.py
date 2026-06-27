import pickle

# Load the trained model
with open("models/spam_classifier.pkl", "rb") as file:
    model = pickle.load(file)

# Get user input
message = input("Enter a message: ")

# Predict
prediction = model.predict([message])

# Display result
print("\nPrediction:", prediction[0])