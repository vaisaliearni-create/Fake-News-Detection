from flask import Flask, render_template, request
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

app = Flask(__name__)

search_history = []
# -----------------------------
# Load Dataset
# -----------------------------
fake = pd.read_csv("Fake.csv", encoding='utf-8', engine='python', on_bad_lines='skip')
true = pd.read_csv("True.csv", encoding='utf-8', engine='python', on_bad_lines='skip')

fake["label"] = 0
true["label"] = 1

# Balance dataset
min_len = min(len(fake), len(true))
fake = fake.sample(min_len)
true = true.sample(min_len)

data = pd.concat([fake, true])
data = data.sample(frac=1).reset_index(drop=True)

# Combine title + text
data["content"] = data["title"] + " " + data["text"]

X = data["content"]
y = data["label"]

# -----------------------------
# Train Model
# -----------------------------
vectorizer = TfidfVectorizer(stop_words="english", max_df=0.7)
X_vec = vectorizer.fit_transform(X)

model = MultinomialNB()
model.fit(X_vec, y)

# -----------------------------
# Home Page
# -----------------------------
@app.route("/")
def home():
    return render_template("index.html")

# -----------------------------
# Prediction
# -----------------------------
@app.route("/predict", methods=["POST"])
def predict():
    news = request.form["news"]

    vec = vectorizer.transform([news])
    result = model.predict(vec)[0]
    prob = model.predict_proba(vec)[0]

    confidence = round(max(prob) * 100, 2)
    output = "REAL NEWS ✅" if result == 1 else "FAKE NEWS ❌"

    # Save history (latest first)
    search_history.insert(0, {
        "text": news,
        "result": output
    })

    # Keep only last 5
    if len(search_history) > 5:
        search_history.pop()

    return render_template(
        "index.html",
        prediction=output,
        confidence=confidence,
        history=search_history
    )

# -----------------------------
# Run App
# -----------------------------
if __name__ == "__main__":
    app.run(debug=True)