from flask import Flask, render_template, request, jsonify
from pathlib import Path
from recommender import MovieRecommender
import os
app = Flask(__name__)
BASE = Path(__file__).resolve().parent
engine = MovieRecommender(BASE / "data")

@app.get("/")
def index():
    return render_template("index.html")

@app.get("/api/status")
def status():
    return jsonify(engine.status())

@app.get("/api/movies")
def movies():
    return jsonify(engine.browse(
        q=request.args.get("q",""),
        genre=request.args.get("genre",""),
        year=request.args.get("year",""),
        min_rating=request.args.get("min_rating",""),
        sort=request.args.get("sort","popular"),
        limit=request.args.get("limit", 60, type=int)
    ))

@app.get("/api/movie/<int:movie_id>")
def movie_detail(movie_id):
    movie = engine.get_movie(movie_id)
    if not movie: return jsonify({"error":"Movie not found"}), 404
    return jsonify({"movie":movie, "similar":engine.recommend([movie_id], 10)})

@app.post("/api/recommend")
def recommend():
    data = request.get_json(silent=True) or {}
    ids = data.get("movie_ids", [])
    try: ids = [int(x) for x in ids][:20]
    except (ValueError, TypeError): return jsonify({"error":"Invalid movie IDs"}), 400
    if not ids: return jsonify({"error":"Select at least one movie."}), 400
    return jsonify({"movies":engine.recommend(ids, 10), "based_on":[engine.get_movie(i) for i in ids if engine.get_movie(i)]})

@app.get("/api/genres")
def genres():
    return jsonify(engine.genres())

if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
