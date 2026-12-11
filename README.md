# CINEMATCH

A Flask movie-discovery app using the **MovieLens latest-small dataset** and a real content-based recommendation model built with scikit-learn TF-IDF and cosine similarity.

## What works

- Movie search, genre/year/rating filters, popular/top-rated/newest sorting
- Movie detail view with community rating counts and genre metadata
- Similar-movie recommendations and a 10-title taste-profile recommendation endpoint
- Recommendation explanations based on shared genres / MovieLens tags
- Like-to-select taste profile, local watchlist, recommendation history
- Responsive cinematic dark UI

## Requirements

- Python 3.10 or newer
- Internet access for the initial MovieLens download

## Run on Windows

Open PowerShell in the extracted project folder:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python setup_data.py
python app.py
```

If PowerShell blocks activation:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Then visit **http://127.0.0.1:5000**.

## Run on macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python setup_data.py
python app.py
```

## Dataset and model

`setup_data.py` downloads and unpacks the official MovieLens latest-small dataset from GroupLens. It includes movies, user ratings, and community tags. The recommender builds its TF-IDF feature matrix and cosine-similarity matrix automatically at application startup.

- Movie features: genres (weighted more heavily) and community tags.
- Ranking: mean cosine similarity to all selected favourites.
- Top 10 candidates are returned, excluding the selected films.
- Explanation: shared genres or similarity through MovieLens tags.
- Displayed ratings and rating counts are computed from the dataset's real user ratings; titles without ratings display “—”.

The app does not invent descriptions, ratings, poster URLs, or recommendation scores. MovieLens latest-small does not include poster images or plot synopses, so poster cards use designed title placeholders and detail pages explain when synopsis metadata is unavailable.

## Optional TMDB poster enrichment

To add poster images, you can enrich the local MovieLens `movies.csv` with a `poster_path` column containing official TMDB image paths (for example `/abc123.jpg`). CINEMATCH will render these using `https://image.tmdb.org/t/p/w500/`. This project does not scrape TMDB or include an API key. If using TMDB API, follow its current attribution, image usage, and API terms. Poster paths must come from actual TMDB metadata; do not fabricate them.

## Project structure

```text
cinematch/
├── app.py
├── recommender.py
├── setup_data.py
├── requirements.txt
├── README.md
├── data/                 # downloaded MovieLens dataset
├── templates/
│   └── index.html
└── static/
    ├── style.css
    └── app.js
```

## Notes

- Watchlist, likes/dislikes and recommendation history are saved in this browser's `localStorage`; they are not synced across devices and there is no login/account backend.
- The model is content-based, not a collaborative-filtering or generative model. It recommends using actual MovieLens genres and tags.
- `movieId` is the stable MovieLens identifier used by the API.
