# Sentiment Analysis Dashboard
### NLP & Machine Learning | Python | Scikit-learn | Streamlit

An end-to-end Natural Language Processing project for binary sentiment classification of English text. The platform combines text preprocessing, TF-IDF feature extraction and machine learning models to identify positive and negative opinions.

**Live Demo:** https://raslen-sentiment-analysis.streamlit.app  
**Source Code:** https://github.com/mohamedraslenchebbi-source/Sentiment-Analysis-NLP

---

## Project Overview

This project explores sentiment analysis using classical machine learning techniques. It processes English reviews and predicts whether their sentiment is positive or negative.

Three supervised learning algorithms are trained and evaluated under the same experimental conditions. Their performance is compared using standard classification metrics.

The project also includes an interactive Streamlit dashboard for individual predictions, batch analysis and model evaluation.

## Key Features

- **Text Preprocessing:** Cleaning and normalization of textual data.
- **Feature Extraction:** TF-IDF vectorization using unigrams and bigrams.
- **Model Training:** Implementation of three machine learning classifiers.
- **Performance Evaluation:** Accuracy, weighted precision, weighted recall and weighted F1-score.
- **Interactive Prediction:** Analyze individual English sentences and reviews.
- **Batch Prediction:** Upload CSV files and download prediction results.
- **Model Comparison:** Compare classifier performance and visualize confusion matrices.

## Dataset

The project uses the [UCI Sentiment Labelled Sentences Dataset](https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences).

The dataset combines labelled sentences from three domains:

- Amazon product reviews
- IMDb movie reviews
- Yelp restaurant reviews

After preprocessing and duplicate removal, the resulting dataset contains **2,731 labelled samples**.

| Sentiment | Samples |
|---|---:|
| Positive | 1,376 |
| Negative | 1,355 |
| **Total** | **2,731** |

The classification task is binary: positive vs. negative.

## Methodology

The machine learning pipeline consists of the following stages:

1. **Data preparation:** Download, merge and clean the labelled datasets.
2. **Text preprocessing:** Normalize text and remove irrelevant elements.
3. **Feature extraction:** Convert text into numerical representations using TF-IDF.
4. **Model training:** Train three supervised classifiers.
5. **Evaluation:** Assess performance on a stratified 80/20 train-test split.
6. **Deployment:** Integrate the selected model into a Streamlit web application.

### Machine Learning Models

- Logistic Regression
- Linear Support Vector Machine (Linear SVM)
- Random Forest

### TF-IDF Configuration

- Unigrams and bigrams (`ngram_range=(1, 2)`)
- Minimum document frequency: 2
- Maximum document frequency: 95%
- Sublinear term frequency
- Maximum features: 100,000

## Model Performance

All three models were evaluated on the same held-out test set of **546 samples**.

| Model | Accuracy | Weighted F1 |
|---|---:|---:|
| Logistic Regression | **81.50%** | **81.49%** |
| Linear SVM | 81.32% | 81.30% |
| Random Forest | 79.12% | 79.12% |

### Best Performing Model: Logistic Regression

Logistic Regression achieved the highest weighted F1-score and was selected as the best-performing model.

**Detailed performance:**

| Metric | Score |
|---|---:|
| Accuracy | 81.50% |
| Weighted Precision | 81.53% |
| Weighted Recall | 81.50% |
| Weighted F1-score | 81.49% |

### Confusion Matrix

Logistic Regression results on the test set:

| Actual / Predicted | Negative | Positive |
|---|---:|---:|
| Negative | 216 | 55 |
| Positive | 46 | 229 |

These results show that the model correctly classified 445 out of 546 test samples.

## Interactive Web Application

The application is built with Streamlit and provides four main sections:

- **Overview:** Project summary and platform capabilities.
- **Sentiment Analyzer:** Predict the sentiment of individual text inputs.
- **Batch Prediction:** Analyze multiple reviews from a CSV file and export predictions.
- **Model Evaluation:** Compare model metrics, inspect confusion matrices and classification reports.

**Try the application:**  
https://raslen-sentiment-analysis.streamlit.app

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| NLP | TF-IDF Vectorizer |
| Model Persistence | Joblib |
| Visualization | Matplotlib, Seaborn |
| Web Application | Streamlit |
| Dataset | UCI Machine Learning Repository |
| Deployment | Streamlit Community Cloud |
| Version Control | Git, GitHub |

## Project Structure

```text
Sentiment-Analysis-NLP/
│
├── app.py
├── requirements.txt
├── README.md
│
├── data/
│   ├── raw/
│   └── sentiment.csv
│
├── models/
│   ├── logistic_regression.joblib
│   ├── linear_svm.joblib
│   └── random_forest.joblib
│
├── notebooks/
│
├── results/
│   ├── model_comparison.csv
│   ├── best_model.txt
│   ├── *_report.txt
│   └── *_confusion_matrix.csv
│
└── src/
    ├── download_data.py
    ├── preprocessing.py
    ├── train.py
    └── predict.py
```

## Installation and Usage

### 1. Clone the repository

```bash
git clone https://github.com/mohamedraslenchebbi-source/Sentiment-Analysis-NLP.git

cd Sentiment-Analysis-NLP
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

macOS / Linux:

```bash
source .venv/bin/activate
```

Windows:

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download and prepare the dataset

```bash
python src/download_data.py
```

### 5. Train and evaluate the models

```bash
python src/train.py
```

The training pipeline saves the trained models in `models/` and the evaluation results in `results/`.

### 6. Launch the Streamlit application

```bash
python -m streamlit run app.py
```

Open the local application at:

`http://localhost:8501`

## Limitations and Future Improvements

Although the models achieve encouraging baseline performance, several improvements could be explored:

- Cross-validation and hyperparameter optimization.
- More extensive error analysis.
- Evaluation on an independent external dataset.
- Explainable AI techniques to identify influential words.
- Comparison with advanced contextual language models such as BERT.
- Extension to multilingual sentiment analysis.

## Author

**Mohamed Raslen Chebbi**  
Mechatronics Engineering Graduate | AI & Robotics

Interested in Artificial Intelligence, Natural Language Processing, Computer Vision and Robotics.

- **GitHub:** https://github.com/mohamedraslenchebbi-source
- **Live Project:** https://raslen-sentiment-analysis.streamlit.app

---

*This project was developed as a practical exploration of Natural Language Processing and supervised Machine Learning.*
