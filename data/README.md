## Dataset

This project uses the **Sentiment Labelled Sentences** dataset from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences).

The dataset contains labelled reviews from three sources: Amazon, IMDb, and Yelp.

The preprocessing pipeline automatically downloads and combines the original files into `data/sentiment.csv`, containing two columns:

- `text`: the review sentence
- `sentiment`: the corresponding sentiment label (`positive` or `negative`)

The original dataset uses binary labels (`0` and `1`), mapped as follows:

- `1` → `positive`
- `0` → `negative`

The dataset contains two classes only. No neutral-class performance is claimed.

Please respect the original dataset's license, terms of use, and attribution requirements. The dataset is downloaded separately and is not redistributed in this repository.
