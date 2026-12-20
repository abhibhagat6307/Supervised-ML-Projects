# 🛡️ ScamShield

A Streamlit app that checks SMS messages and emails for spam/phishing, explains why a message looks suspicious, flags risky links, and gives advice on what to do next.

Built with scikit-learn (TF-IDF + calibrated Linear SVM and Multinomial Naive Bayes), Streamlit and Plotly.

## Features
- Scan a single message or email (subject + body)
- Explanations of the words/signals behind a verdict
- Suspicious link detection and safety advice
- Choice between two models with adjustable decision threshold

## Setup
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Train the models
The trained models are not stored in the repo. Generate them first:
```bash
python -m scripts.train
```
This creates `models/` (and `reports/`) from `data/spam.csv`.

## Run the app
```bash
streamlit run app.py
```

## Evaluate and test
```bash
python -m scripts.evaluate
pytest
```

## Project structure
```
app.py            Streamlit UI
scamshield/       Cleaning, prediction, link checks, explanations, advice
scripts/          Training and evaluation pipelines
tests/            Pytest suite
data/             SMS Spam Collection dataset
```

## Dataset
Uses the [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) dataset (UCI Machine Learning Repository). Please check its terms before redistributing.

## License
Add a license of your choice (e.g. MIT) in a `LICENSE` file.
