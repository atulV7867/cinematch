from pathlib import Path
import pandas as pd
import numpy as np
import zipfile, urllib.request, re, os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

MOVIELENS_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"

class MovieRecommender:
    def __init__(self, data_dir):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True, parents=True)
        self.movies = pd.DataFrame()
        self.ratings = pd.DataFrame()
        self.tags = pd.DataFrame()
        self.matrix = None
        self.similarity = None
        self.message = ""
        self.load_data()

    def load_data(self):
        movies_path = self.data_dir / "ml-latest-small" / "movies.csv"
        if not movies_path.exists():
            zip_path = self.data_dir / "ml-latest-small.zip"
            if not zip_path.exists():
                self.message = "MovieLens dataset not installed. Run: python setup_data.py"
                return
            with zipfile.ZipFile(zip_path) as z: z.extractall(self.data_dir)
        base = self.data_dir / "ml-latest-small"
        try:
            self.movies = pd.read_csv(base / "movies.csv")
            self.ratings = pd.read_csv(base / "ratings.csv")
            tags_path = base / "tags.csv"
            self.tags = pd.read_csv(tags_path) if tags_path.exists() else pd.DataFrame(columns=["movieId","tag"])
            self.prepare_model()
            self.message = f"Loaded {len(self.movies):,} MovieLens titles and trained TF-IDF similarity."
        except Exception as e:
            self.message = f"Could not load MovieLens data: {e}"

    def prepare_model(self):
        if self.movies.empty: return
        tag_text = self.tags.groupby("movieId")["tag"].apply(lambda s: " ".join(map(str,s))).to_dict() if not self.tags.empty else {}
        self.movies["genres_clean"] = self.movies["genres"].fillna("").str.replace("|"," ", regex=False).str.replace("(no genres listed)","", regex=False)
        self.movies["tags_text"] = self.movies["movieId"].map(tag_text).fillna("")
        self.movies["features"] = (self.movies["genres_clean"] + " ") * 3 + self.movies["tags_text"]
        self.movies["year"] = self.movies["title"].str.extract(r"\((\d{4})\)\s*$")[0]
        self.movies["year"] = pd.to_numeric(self.movies["year"], errors="coerce")
        stats = self.ratings.groupby("movieId").agg(avg_rating=("rating","mean"), rating_count=("rating","count")).reset_index()
        self.movies = self.movies.merge(stats, on="movieId", how="left")
        self.movies["avg_rating"] = self.movies["avg_rating"].fillna(0)
        self.movies["rating_count"] = self.movies["rating_count"].fillna(0).astype(int)
        vectorizer = TfidfVectorizer(stop_words="english", token_pattern=r"(?u)\b\w+\b")
        self.matrix = vectorizer.fit_transform(self.movies["features"].fillna(""))
        self.similarity = cosine_similarity(self.matrix, dense_output=False)

    def _poster(self, title):
        # TMDB-compatible image path is supplied only when user enriches the dataset (see setup_data.py).
        return None

    def serialize(self, row):
        title = str(row.title)
        year = int(row.year) if pd.notna(row.year) else None
        genres = [g for g in str(row.genres).split("|") if g and g != "(no genres listed)"]
        poster = getattr(row, "poster_path", None)
        return {"id":int(row.movieId), "title":title, "year":year, "genres":genres,
                "rating":round(float(row.avg_rating),1), "rating_count":int(row.rating_count),
                "poster": (f"https://image.tmdb.org/t/p/w500{poster}" if isinstance(poster,str) and poster.startswith("/") else None),
                "overview":str(getattr(row,"overview","") or ""),
                "why":""}

    def status(self):
        return {"ready":not self.movies.empty, "message":self.message, "count":len(self.movies)}

    def genres(self):
        if self.movies.empty:return []
        values=set()
        for x in self.movies["genres"].fillna(""):
            values.update(g for g in x.split("|") if g and g != "(no genres listed)")
        return sorted(values)

    def browse(self, q="", genre="", year="", min_rating="", sort="popular", limit=60):
        if self.movies.empty:return []
        df=self.movies.copy()
        if q: df=df[df.title.str.contains(re.escape(q),case=False,na=False)]
        if genre: df=df[df.genres.str.contains(re.escape(genre),case=False,na=False)]
        if year:
            try: df=df[df.year==int(year)]
            except ValueError: pass
        if min_rating:
            try: df=df[df.avg_rating>=float(min_rating)]
            except ValueError: pass
        if sort=="top": df=df.sort_values(["avg_rating","rating_count"],ascending=False)
        elif sort=="newest": df=df.sort_values("year",ascending=False,na_position="last")
        else:
            # Bayesian weighted rating avoids elevating titles with only a handful of ratings.
            C=float(df.avg_rating.mean()) if len(df) else 0
            m=20
            df=df.assign(pop_score=(df.rating_count/(df.rating_count+m))*df.avg_rating+(m/(df.rating_count+m))*C)
            df=df.sort_values(["pop_score","rating_count"],ascending=False)
        return [self.serialize(r) for r in df.head(max(1,min(limit,200))).itertuples()]

    def get_movie(self, movie_id):
        if self.movies.empty:return None
        found=self.movies[self.movies.movieId==movie_id]
        return self.serialize(found.iloc[0]) if len(found) else None

    def recommend(self, movie_ids, n=10):
        if self.movies.empty or self.similarity is None:return []
        id_to_idx={int(mid):i for i,mid in enumerate(self.movies.movieId)}
        selected=[id_to_idx[x] for x in movie_ids if x in id_to_idx]
        if not selected:return []
        # Average similarity to all selected titles, excluding the selected titles themselves.
        scores=np.asarray(self.similarity[selected].mean(axis=0)).ravel()
        scores[selected]=-1
        order=np.argsort(scores)[::-1]
        chosen=[]
        selected_genres=set()
        for i in selected:
            selected_genres.update(self.movies.iloc[i].genres_clean.split())
        for idx in order:
            if scores[idx] <= 0: continue
            row=self.movies.iloc[int(idx)]
            if int(row.movieId) in movie_ids: continue
            item=self.serialize(row)
            overlap=sorted(selected_genres.intersection(set(row.genres_clean.split())))
            item["why"]=("Shares " + ", ".join(overlap[:3]) + " with your picks" if overlap else "Similar tags and themes in MovieLens")
            item["similarity"]=round(float(scores[idx])*100,1)
            chosen.append(item)
            if len(chosen)>=n:break
        return chosen
