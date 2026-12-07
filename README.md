# Sentiment Analysis Using NLP and Machine Learning

An end-to-end English text sentiment classification project using text preprocessing, TF-IDF features, and three supervised machine-learning algorithms: Logistic Regression, Linear Support Vector Machine (Linear SVM), and Random Forest. A Streamlit app supports interactive single-text and CSV batch predictions.

## Project objectives

- Clean and normalize raw text while preserving negation.
- Convert text into numerical features using TF-IDF with unigrams and bigrams.
- Train and compare multiple classical ML classifiers.
- Evaluate models using accuracy, weighted precision, weighted recall, weighted F1-score, and classification reports.
- Serve predictions through a lightweight Streamlit interface.

## Repository structure

```text
Sentiment-Analysis-NLP/
├── app.py
├── data/
│   └── README.md
├── models/                 # generated model files (not committed)
├── notebooks/
│   └── sentiment_analysis.ipynb
├── results/                # generated metrics and reports
├── src/
│   ├── preprocessing.py
│   ├── train.py
│   └── predict.py
├── requirements.txt
└── README.md
```

## Dataset

Recommended starter dataset: [UCI Sentiment Labelled Sentences](https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences). It contains labelled sentences from product and movie reviews. The original labels are binary (0/1), so the baseline task is **positive vs. negative**, not three-class sentiment classification.

Download the dataset and prepare `data/sentiment.csv` with columns `text` and `sentiment`. Map `1` to `positive` and `0` to `negative`. See [`data/README.md`](data/README.md) for details and attribution guidance.

## Setup

Python 3.10 or newer is recommended.

```bash
git clone https://github.com/YOUR-USERNAME/Sentiment-Analysis-NLP.git
cd Sentiment-Analysis-NLP

python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

## Prepare the data

Create `data/sentiment.csv`:

```csv
text,sentiment
"I love this product",positive
"This was a terrible experience",negative
```

For the UCI dataset, combine the sentence/label files, then map the numeric labels to `negative` and `positive`. Keep the dataset source and any applicable license terms with your research notes.

## Train and evaluate

```bash
python src/train.py --data data/sentiment.csv
```

The script performs a stratified 80/20 train/test split, trains all three models, saves fitted pipelines under `models/`, and writes reports and comparison metrics under `results/`. The best model is selected by weighted F1-score.

## Run the Streamlit application

```bash
streamlit run app.py
```

Use the **Single prediction** tab for one sentence or the **Batch analysis** tab to upload a CSV containing a `text` column.

## Methodology

1. Text normalization: lowercase, HTML entity decoding, URL and markup removal, and basic character cleanup.
2. Feature extraction: TF-IDF, unigrams and bigrams, sublinear term frequency.
3. Models: Logistic Regression, Linear SVM, and Random Forest.
4. Evaluation: accuracy and weighted precision/recall/F1, plus per-class classification reports.

## Important considerations

- This repository is a reproducible starter implementation. **No performance scores are claimed here**; train on your chosen dataset and report the actual outputs generated in `results/`.
- The UCI starter dataset is binary. To support neutral sentiment, add a third-class dataset and document its provenance, label mapping, licensing, and any domain differences.
- Random splitting is suitable for a baseline. For stronger experiments, add cross-validation, error analysis, class-wise metrics, and a fixed independent test set.
- TF-IDF model scores and SVM decision values are not calibrated probabilities.
- Sarcasm, negation, domain shift, spelling variation, and multilingual input can reduce reliability.

## Future improvements

- Add cross-validation and hyperparameter optimization.
- Compare word-level and character-level TF-IDF.
- Add calibration for probability estimates.
- Add explainability with top weighted terms or SHAP where appropriate.
- Extend to multilingual sentiment analysis with a carefully documented dataset.

## License

Choose a license appropriate for your own code (for example, MIT) only after checking dataset terms separately. A code license does not override third-party dataset licenses.
