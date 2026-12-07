
from pathlib import Path
import urllib.request
import zipfile
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"

DATA_DIR.mkdir(exist_ok=True)
RAW_DIR.mkdir(exist_ok=True)

URL = (
    "https://archive.ics.uci.edu/static/public/331/"
    "sentiment+labelled+sentences.zip"
)

ZIP_PATH = RAW_DIR / "sentiment_dataset.zip"

print("Downloading dataset from UCI...")

urllib.request.urlretrieve(URL, ZIP_PATH)

print("Extracting dataset...")

with zipfile.ZipFile(ZIP_PATH, "r") as zip_file:
    zip_file.extractall(RAW_DIR)

dataset_folder = RAW_DIR / "sentiment labelled sentences"

files = [
    "amazon_cells_labelled.txt",
    "imdb_labelled.txt",
    "yelp_labelled.txt"
]

dataframes = []

for filename in files:
    filepath = dataset_folder / filename

    df = pd.read_csv(
        filepath,
        sep="\t",
        header=None,
        names=["text", "label"]
    )

    dataframes.append(df)

df = pd.concat(dataframes, ignore_index=True)

df["sentiment"] = df["label"].map({
    1: "positive",
    0: "negative"
})

df = df[["text", "sentiment"]]
df = df.dropna().drop_duplicates()

output_path = DATA_DIR / "sentiment.csv"
df.to_csv(output_path, index=False)

print("\nDataset downloaded successfully!")
print(f"Total samples: {len(df)}")
print("\nClass distribution:")
print(df["sentiment"].value_counts())
print(f"\nSaved to: {output_path}")
