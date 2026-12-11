"""Download and unpack MovieLens latest-small dataset."""
from pathlib import Path
import urllib.request, zipfile
ROOT=Path(__file__).resolve().parent
DATA=ROOT/"data"
DATA.mkdir(exist_ok=True)
archive=DATA/"ml-latest-small.zip"
url="https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
if not archive.exists():
    print("Downloading MovieLens latest-small dataset (~1 MB)...")
    urllib.request.urlretrieve(url, archive)
with zipfile.ZipFile(archive) as z:
    z.extractall(DATA)
print("Ready:", DATA/"ml-latest-small")
print("The recommender trains its TF-IDF matrix automatically when the Flask app starts.")
