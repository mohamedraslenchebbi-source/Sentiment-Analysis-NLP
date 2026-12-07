# Dataset

This repository does not redistribute a third-party dataset. Download the **Sentiment Labelled Sentences** dataset from the UCI Machine Learning Repository:

https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences

The archive contains labelled product/movie reviews from three sources. For the project pipeline, create `data/sentiment.csv` with two columns:

```csv
text,sentiment
"The product is excellent",positive
"The service was disappointing",negative
```

The original UCI files use a sentence and a binary label (0/1). Map `1` to `positive` and `0` to `negative`. This dataset is binary; do not claim neutral-class performance unless you add a separately sourced and documented neutral-labelled dataset.

Keep the original dataset's license/terms and attribution. Do not commit large or restricted datasets unless the dataset terms allow it.
