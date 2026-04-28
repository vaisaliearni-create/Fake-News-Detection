import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# -----------------------------
# 1. Load Dataset
# -----------------------------
fake = pd.read_csv("Fake.csv", encoding='utf-8', engine='python', on_bad_lines='skip')
true = pd.read_csv("True.csv", encoding='utf-8', engine='python', on_bad_lines='skip')

# Add labels
fake["label"] = 0
true["label"] = 1

# -----------------------------
# 2. Balance Dataset (IMPORTANT)
# -----------------------------
min_len = min(len(fake), len(true))
fake = fake.sample(min_len)
true = true.sample(min_len)

# Combine data
data = pd.concat([fake, true])

# Shuffle data
data = data.sample(frac=1).reset_index(drop=True)

# -----------------------------
# 3. Use Title + Text
# -----------------------------
data["content"] = data["title"] + " " + data["text"]

X = data["content"]
y = data["label"]

# -----------------------------
# 4. Split Data
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# 5. Text Vectorization
# -----------------------------
vectorizer = TfidfVectorizer(stop_words="english", max_df=0.7)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# -----------------------------
# 6. Train Model (Better)
# -----------------------------
model = MultinomialNB()
model.fit(X_train_vec, y_train)

# -----------------------------
# 7. Accuracy Check
# -----------------------------
y_pred = model.predict(X_test_vec)
accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", round(accuracy * 100, 2), "%")

# -----------------------------
# 8. Prediction Function
# -----------------------------
def predict_news(news):
    news_vec = vectorizer.transform([news])
    result = model.predict(news_vec)

    return "REAL NEWS ✅" if result[0] == 1 else "FAKE NEWS ❌"

# -----------------------------
# 9. User Input
# -----------------------------
print("\n=== FAKE NEWS DETECTION SYSTEM ===")
print("👉 Enter a news statement (not a question)")

while True:
    user_input = input("\nEnter news (or type 'exit'): ")

    if user_input.lower() == "exit":
        print("Exiting...")
        break

    print("Result:", predict_news(user_input))