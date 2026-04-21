# 🛡️ SpamShield — Email Spam Classifier

> A sleek, AI-powered email spam classifier built with **Streamlit** and **scikit-learn**.  
> Paste any email, hit **Classify**, and get instant spam/ham verdict with probabilities and risk analysis.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-FF4B4B?logo=streamlit)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E?logo=scikit-learn)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📸 Features

| Feature | Details |
|---------|---------|
| **Spam detection** | Binary classification: Spam vs Ham |
| **Probability scores** | Precise spam & ham probabilities |
| **Risk levels** | LOW / MEDIUM / HIGH risk badges |
| **Signal detection** | Highlights spam keywords found in the email |
| **Dark UI** | Polished dark-themed Streamlit interface |

---

## 🗂️ Project Structure

```
email_classifier/
│
├── app.py              # 🖥️  Streamlit web application
├── classifier.py       # 🤖  Prediction module (singleton classifier)
├── train_model.py      # 🏋️  Model training & evaluation script
├── requirements.txt    # 📦  Python dependencies
└── README.md           # 📖  This file
```

Generated after training:
```
├── spam_model.pkl      # Trained scikit-learn pipeline
├── label_encoder.pkl   # Label encoder (ham / spam)
└── model_report.txt    # Accuracy, F1, confusion matrix
```

---

## ⚡ Quick Start

### 1 — Clone the repo

```bash
git clone https://github.com/<your-username>/spamshield.git
cd spamshield
```

### 2 — Create a virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
```

### 3 — Install dependencies

```bash
pip install -r requirements.txt
```

### 4 — Train the model

```bash
python train_model.py
```

This generates `spam_model.pkl`, `label_encoder.pkl`, and `model_report.txt`.

### 5 — Launch the app

```bash
streamlit run app.py
```

Open your browser at **http://localhost:8501** 🎉

---

## 🧠 Model Architecture

The classifier uses a **soft-voting ensemble** wrapped in a scikit-learn `Pipeline`:

```
Raw email text
      │
      ▼
TF-IDF Vectorizer
  • unigrams + bigrams
  • max 10,000 features
  • sublinear TF scaling
  • English stop-words removed
      │
      ▼
Soft-Voting Ensemble (weights 1:2)
  ├── Multinomial Naïve Bayes  (α = 0.1)
  └── Logistic Regression      (C = 5)
      │
      ▼
Spam probability  /  Ham probability
```

### Risk thresholds

| Level | Spam probability |
|-------|-----------------|
| 🟢 LOW    | < 35% |
| 🟡 MEDIUM | 35% – 65% |
| 🔴 HIGH   | > 65% |

---

## 📊 Training Data

The bundled dataset in `train_model.py` contains **60 hand-crafted samples** (30 spam, 30 ham) as a baseline.

### Bring your own data

To train on a larger dataset (highly recommended for production), prepare a CSV with two columns:

```
text,label
"Congratulations! You've won...",spam
"Hi, can we reschedule...",ham
```

Then call:

```python
# inside train_model.py
train(extra_csv="your_emails.csv")
```

Popular public datasets:
- [SMS Spam Collection (UCI)](https://archive.ics.uci.edu/ml/datasets/SMS+Spam+Collection)
- [Enron Email Dataset](https://www.cs.cmu.edu/~enron/)
- [SpamAssassin Public Corpus](https://spamassassin.apache.org/publiccorpus/)

---

## 🔧 Customisation

### Retrain the model

After adding new samples to your CSV, simply re-run:

```bash
python train_model.py
```

The new `spam_model.pkl` will be picked up automatically on the next Streamlit run.

### Swap the classifier

Edit `train_model.py` and replace the `ensemble` with any scikit-learn estimator that supports `predict_proba`, e.g. `RandomForestClassifier`, `GradientBoostingClassifier`, etc.

---

## 📄 Output: `model_report.txt`

After training, `model_report.txt` contains:

```
Accuracy  : 0.9167
ROC-AUC   : 0.9722

Classification Report:
              precision    recall  f1-score   support
         ham       0.92      0.92      0.92         6
        spam       0.92      0.92      0.92         6

Confusion Matrix:
[[5 1]
 [1 5]]
```

---

## 🤝 Contributing

Pull requests are welcome! For major changes, please open an issue first.

1. Fork the repo
2. Create your feature branch (`git checkout -b feature/awesome-feature`)
3. Commit your changes (`git commit -m 'Add awesome feature'`)
4. Push to the branch (`git push origin feature/awesome-feature`)
5. Open a Pull Request

---

## 📜 License

Distributed under the **MIT License**. See `LICENSE` for more information.

---

<p align="center">Built with ❤️ using Streamlit &amp; scikit-learn</p>
