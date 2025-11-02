import joblib

# Load the tuple (model, vectorizer, text_col)
model, vectorizer, text_col = joblib.load("model.joblib")

print("✅ Model & Vectorizer loaded successfully!")

while True:
    text = input("\nEnter news text (or 'quit' to exit): ")
    if text.lower() == "quit":
        break

    # Transform input with same vectorizer
    X = vectorizer.transform([text])
    pred = model.predict(X)[0]

    if pred == 0:
        print("📰 Prediction: FAKE news ❌")
    else:
        print("📰 Prediction: TRUE news ✅")
