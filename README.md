# 📰 Fake News Detection System  

🚀 A Machine Learning-based web application that detects whether a news article is **Fake ❌ or Real ✅**

---

## ✨ Features
- 🧠 Machine Learning based classification  
- 🔤 TF-IDF text vectorization  
- ⚡ Fast prediction using Naive Bayes  
- 🌐 Simple Flask web interface  
- 📊 Displays prediction confidence  
- 🕘 Shows recent search history  

---

## 🛠️ Technologies Used
- 🐍 Python  
- 🌐 Flask  
- 📊 Pandas & NumPy  
- 🤖 Scikit-learn  

---

## 📂 Dataset
- 📁 `Fake.csv` → Fake news data  
- 📁 `True.csv` → Real news data  

📌 Dataset is balanced before training to improve accuracy.

---

## ⚙️ How It Works
1. 📰 Combine **title + text**  
2. 🔄 Convert text into numbers using **TF-IDF**  
3. 🤖 Train model using **Multinomial Naive Bayes**  
4. ✅ Predict whether news is Fake or Real  

---

## ▶️ How to Run

```bash
pip install -r requirements.txt
python app.py
