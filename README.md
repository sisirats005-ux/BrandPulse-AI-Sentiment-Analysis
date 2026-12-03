<div align="center">

# BrandPulse AI

**Sentiment analysis dashboard for tweets, comparing a classic machine learning model with a deep learning model.**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Render-46E3B7?logo=render&logoColor=white)](https://brandpulse-ai-sentiment-analysis-xuor.onrender.com/)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![Plotly Dash](https://img.shields.io/badge/Plotly-Dash-3F4F75?logo=plotly&logoColor=white)

### [Try the live demo](https://brandpulse-ai-sentiment-analysis-xuor.onrender.com/)

</div>

> The demo may take about a minute to load if it has been idle.

## Overview

BrandPulse AI classifies tweets as **positive**, **neutral** or **negative**. It was built as a Persevex NLP internship project on the Twitter US Airline Sentiment dataset.

## Screenshots

### Single prediction
![Single tweet prediction with class probabilities](docs/screenshots/predict.png)

### Model comparison
![Comparison of Logistic Regression and BiLSTM](docs/screenshots/model-comparison.png)

## Features

- Single tweet prediction with class probabilities
- Batch analysis of CSV files
- Live monitor (a simulated tweet feed)
- Model comparison and error analysis

## Results

Evaluated on a stratified 20% test set (2,924 tweets).

| Model | Accuracy | Macro F1 | Weighted F1 | Size |
|---|---|---|---|---|
| TF-IDF + Logistic Regression | 77.4% | 72.4% | 77.8% | 0.89 MB |
| Bidirectional LSTM | 80.0% | 73.8% | 79.7% | 32.46 MB |

The default requirements do not include TensorFlow, so live predictions use Logistic Regression. The BiLSTM figures come from its saved evaluation.

## Tech stack

Python, scikit-learn, NLTK, pandas, Plotly Dash, Gunicorn, Docker. The BiLSTM was built with Keras.

## Run locally

```bash
git clone https://github.com/sisirats005-ux/BrandPulse-AI-Sentiment-Analysis.git
cd BrandPulse-AI-Sentiment-Analysis/Major_Project/Source_Code
pip install -r requirements.txt
python setup_nltk.py
python app.py
```

Open http://localhost:8050

## Project structure

```text
Major_Project/
├── Source_Code/
│   ├── app.py          # Dash dashboard
│   ├── src/            # Configuration, preprocessing, model loading
│   ├── models/         # Trained models and metrics
│   ├── data/           # Tweet dataset
│   └── Dockerfile
├── Project Report.pdf
└── Project ppt.pptx
```

## Limitations

- Trained only on airline tweets from 2015, so results on other topics may be weaker.
- The neutral class is the hardest to classify (F1 about 0.60).
- The live monitor replays sample data rather than reading from Twitter/X.

## Author

**Sisira TS**, AI & ML Engineering student, Kerala, India
[GitHub](https://github.com/sisirats005-ux) · [LinkedIn](https://www.linkedin.com/in/sisirats/)
