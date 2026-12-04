# BookMind — Book Recommendation System

A book recommendation web app built with **pandas**, **numpy** and **matplotlib**.
Pick the books you love and it recommends what to read next using three
approaches you can switch between: content-based, collaborative and hybrid.

## Features

- **30 books, 8 genres, 60 readers, 974 ratings**
- **Content-based filtering** — TF-IDF vectorisation of title + author + genre +
  description, cosine similarity between books.
- **Collaborative filtering** — item-item cosine similarity on mean-centred
  ratings, scored with the classic weighted-sum predictor, plus a user-user
  neighbourhood score (k = 25 nearest readers).
- **Hybrid** — 45% content + 55% collaborative, with the blend weighted by how
  much collaborative signal the seed books actually have.
- **Leave-one-out evaluation** — hit-rate@5 / @10 / @15 for all three methods,
  computed in the browser/API rather than hard-coded.
- **Charts** — dataset overview, rating distribution, hit-rate comparison and a
  book-book similarity heatmap, all drawn with matplotlib.
- **Shareable results** — `/?books=5,8&method=hybrid` restores a result set.

## Files

| File | What it is |
| --- | --- |
| `app.py` | Flask app: data loading, the three recommenders, API and chart routes |
| `templates/index.html` | Single-page front end (no build step, no CDN) |
| `books.csv` | Book catalogue |
| `ratings.csv` | User ratings |
| `requirements.txt` | Python dependencies |
| `recommender.py` | Standalone CLI version of the same system (prints tables, saves PNGs) |

## Run it locally

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python3 app.py
# open http://127.0.0.1:5000
```

## API

```
GET /api/books                       -> catalogue + stats
GET /api/recommend?books=5,8&method=hybrid&n=8
GET /chart/overview.png
GET /chart/hitrate.png
GET /chart/similarity.png
```

`method` is one of `content`, `collab`, `hybrid`.

## Data

The catalogue is hand-curated from real published books. The ratings are
**simulated** (genre-driven with noise, plus a small per-reader bias) so the
project runs without an external download. Swap in a real dataset such as
[Goodreads](https://www.kaggle.com/datasets/jealousleopard/goodreadsbooks) or
[Book-Crossing](http://www2.informatik.uni-freiburg.de/~cziegler/BX/) by keeping
the same column names.

## Live demo

https://olly.to/app/zeckcppv

## Dataset (direct download)

- Books: https://files.catbox.moe/z0njmv.csv
- Ratings: https://files.catbox.moe/gm7oxq.csv

## Licence

MIT
