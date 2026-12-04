#!/usr/bin/env python3
"""
BookMind - a book recommendation website.
Backend: pandas + numpy for the data and the recommender, matplotlib for the charts.
Run:  python3 app.py   then open http://127.0.0.1:5000
"""
import io
import os
import re
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from flask import Flask, jsonify, render_template, request, send_file

app = Flask(__name__)

BASE = os.path.dirname(os.path.abspath(__file__))
BOOKS_CSV = os.path.join(BASE, "books.csv")
RATINGS_CSV = os.path.join(BASE, "ratings.csv")

books = pd.read_csv(BOOKS_CSV)
ratings = pd.read_csv(RATINGS_CSV)
books["year"] = books["year"].astype(int)
TITLE = dict(zip(books["book_id"], books["title"]))
AUTHOR = dict(zip(books["book_id"], books["author"]))
GENRE = dict(zip(books["book_id"], books["genre"]))
BOOK_IDS = books["book_id"].tolist()
IDX = {b: i for i, b in enumerate(BOOK_IDS)}

STOP = set("""a an the and or but if of to in on at for with without from by as is are was were be been
being this that these those it its his her their our your my he she they we you i not no into over under
about across after before while when who whom which what how why all any some more most other than then
there here one two has have had do does did can could would should will shall may might must very just
also such own same so too only out up down off again""".split())


# ----------------------------------------------------------------------------
# content-based: hand-rolled TF-IDF + cosine similarity
# ----------------------------------------------------------------------------
def build_documents(df):
    docs = []
    for _, r in df.iterrows():
        docs.append(" ".join([
            str(r["genre"]), str(r["genre"]),
            str(r["author"]), str(r["author"]),
            str(r["description"]),
            str(r["year"]),
        ]))
    return docs


def tokenize(text):
    toks = re.findall(r"[a-z]+", text.lower())
    return [t for t in toks if len(t) > 2 and t not in STOP]


def tfidf(docs):
    vocab = {}
    tokenized = []
    for d in docs:
        toks = tokenize(d)
        tokenized.append(toks)
        for t in set(toks):
            vocab.setdefault(t, len(vocab))
    X = np.zeros((len(docs), len(vocab)), dtype=float)
    for i, toks in enumerate(tokenized):
        for t in toks:
            X[i, vocab[t]] += 1.0
    X = np.where(X > 0, 1.0 + np.log(np.maximum(X, 1e-9)), 0.0)
    doc_freq = (X > 0).sum(axis=0)
    idf = np.log((1.0 + len(docs)) / (1.0 + doc_freq)) + 1.0
    X = X * idf
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return X / norms, vocab


DOCS = build_documents(books)
TFIDF, VOCAB = tfidf(DOCS)
CONTENT_SIM = np.array(TFIDF @ TFIDF.T, dtype=float, copy=True)
np.fill_diagonal(CONTENT_SIM, 0.0)


# ----------------------------------------------------------------------------
# collaborative: user-item matrix, mean centring, user-user cosine
# ----------------------------------------------------------------------------
pivot = ratings.pivot_table(index="user_id", columns="book_id", values="rating")
pivot = pivot.reindex(columns=BOOK_IDS)
user_mean = pivot.mean(axis=1)
centred = pivot.sub(user_mean, axis=0).fillna(0.0)
norms = np.linalg.norm(centred.values, axis=1, keepdims=True)
norms[norms == 0] = 1.0
centred_norm = pd.DataFrame(centred.values / norms, index=pivot.index, columns=pivot.columns)
_usim = np.array(centred_norm.values @ centred_norm.values.T, dtype=float, copy=True)
np.fill_diagonal(_usim, 0.0)
USER_SIM = pd.DataFrame(_usim, index=pivot.index, columns=pivot.index)

NEIGHBOURS = 25


def collab_scores(liked_ids, k=NEIGHBOURS):
    """Build a pseudo-user who rated the liked books 5 and predict every other book."""
    liked = [b for b in liked_ids if b in pivot.columns]
    if not liked:
        return np.zeros(len(BOOK_IDS))
    profile = pd.Series(0.0, index=pivot.columns)
    profile.loc[liked] = 5.0
    profile_mean = 5.0
    profile_centred = profile - profile_mean
    pn = np.linalg.norm(profile_centred.values)
    if pn == 0:
        return np.zeros(len(BOOK_IDS))
    sims = (centred_norm.values @ (profile_centred.values / pn))
    sims = pd.Series(sims, index=pivot.index)
    top = sims.sort_values(ascending=False).head(k)
    top = top[top > 0]
    if top.empty:
        return np.zeros(len(BOOK_IDS))
    neighbours = centred.loc[top.index]
    weights = top.values[:, None]
    preds = (neighbours.values * weights).sum(axis=0) / np.abs(weights).sum()
    preds = preds + 3.0
    return preds


def content_scores(liked_ids):
    idxs = [IDX[b] for b in liked_ids if b in IDX]
    if not idxs:
        return np.zeros(len(BOOK_IDS))
    return CONTENT_SIM[idxs].mean(axis=0)


def minmax(v):
    v = np.asarray(v, dtype=float)
    lo, hi = v.min(), v.max()
    if hi - lo < 1e-12:
        return np.zeros_like(v)
    return (v - lo) / (hi - lo)


def recommend(liked_ids, method="hybrid", n=8):
    liked = [int(b) for b in liked_ids if int(b) in IDX]
    c = minmax(content_scores(liked))
    k = minmax(collab_scores(liked))
    if method == "content":
        score = c
    elif method == "collab":
        score = k
    else:
        score = 0.45 * c + 0.55 * k
    for b in liked:
        score[IDX[b]] = -1.0
    order = np.argsort(-score)
    out = []
    for i in order[:n]:
        bid = BOOK_IDS[i]
        if score[i] <= 0:
            continue
        out.append({
            "book_id": int(bid),
            "title": TITLE[bid],
            "author": AUTHOR[bid],
            "genre": GENRE[bid],
            "score": round(float(score[i]), 3),
            "content": round(float(c[i]), 3),
            "collab": round(float(k[i]), 3),
        })
    return out


# ----------------------------------------------------------------------------
# matplotlib charts rendered to PNG
# ----------------------------------------------------------------------------
DARK_BG = "#12141c"
CARD_BG = "#1a1d29"
TEXT = "#e8e9ee"
MUTED = "#8b90a5"
ACCENT = "#7c8cf8"
ACCENT2 = "#f5a25d"
ACCENT3 = "#5fd6a4"

plt.rcParams.update({
    "figure.facecolor": DARK_BG,
    "axes.facecolor": DARK_BG,
    "savefig.facecolor": DARK_BG,
    "text.color": TEXT,
    "axes.labelcolor": MUTED,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.edgecolor": "#2b2f42",
    "font.size": 11,
})


def png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


@app.route("/chart/genre.png")
def chart_genre():
    counts = books["genre"].value_counts().sort_values()
    avg = ratings.merge(books, on="book_id").groupby("genre")["rating"].mean().reindex(counts.index)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].barh(counts.index, counts.values, color=ACCENT)
    axes[0].set_title("Books per genre")
    axes[1].barh(avg.index, avg.values, color=ACCENT3)
    axes[1].set_title("Average rating by genre")
    axes[1].set_xlim(0, 5)
    for ax in axes:
        ax.grid(axis="x", color="#2b2f42", alpha=0.7)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.tight_layout()
    return send_file(png(fig), mimetype="image/png")


@app.route("/chart/ratings.png")
def chart_ratings():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].hist(ratings["rating"], bins=np.arange(0.5, 6.5, 1), color=ACCENT2,
                 edgecolor=DARK_BG, linewidth=1.5)
    axes[0].set_title("Rating distribution")
    axes[0].set_xlabel("rating")
    per_user = ratings.groupby("user_id").size()
    axes[1].hist(per_user.values, bins=12, color=ACCENT, edgecolor=DARK_BG, linewidth=1.5)
    axes[1].set_title("Ratings per user")
    axes[1].set_xlabel("books rated")
    for ax in axes:
        ax.grid(axis="y", color="#2b2f42", alpha=0.7)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.tight_layout()
    return send_file(png(fig), mimetype="image/png")


@app.route("/chart/similarity.png")
def chart_similarity():
    genre_order = books.sort_values(["genre", "title"])
    idxs = [IDX[b] for b in genre_order["book_id"]]
    mat = CONTENT_SIM[np.ix_(idxs, idxs)]
    fig, ax = plt.subplots(figsize=(8.4, 7))
    im = ax.imshow(mat, cmap="magma", vmin=0, vmax=float(mat.max()))
    labels = genre_order["title"].str.slice(0, 22).tolist()
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=6.5)
    ax.set_xticks([])
    ax.set_title("Content similarity between books")
    cb = fig.colorbar(im, ax=ax, fraction=0.04)
    cb.ax.tick_params(colors=MUTED, labelsize=8)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    return send_file(png(fig), mimetype="image/png")


@app.route("/api/books")
def api_books():
    q = (request.args.get("q") or "").lower().strip()
    rows = books
    if q:
        mask = (books["title"].str.lower().str.contains(q, regex=False)
                | books["author"].str.lower().str.contains(q, regex=False)
                | books["genre"].str.lower().str.contains(q, regex=False))
        rows = books[mask]
    return jsonify(rows[["book_id", "title", "author", "genre", "year"]].to_dict("records"))


@app.route("/api/recommend")
def api_recommend():
    raw = request.args.get("books", "")
    ids = [int(x) for x in re.findall(r"\d+", raw)]
    method = request.args.get("method", "hybrid")
    if method not in ("content", "collab", "hybrid"):
        method = "hybrid"
    if not ids:
        return jsonify({"error": "pick at least one book"}), 400
    recs = recommend(ids, method=method, n=8)
    return jsonify({"method": method, "liked": ids, "recommendations": recs})


@app.route("/api/stats")
def api_stats():
    return jsonify({
        "books": int(len(books)),
        "genres": int(books["genre"].nunique()),
        "users": int(ratings["user_id"].nunique()),
        "ratings": int(len(ratings)),
        "avg_rating": round(float(ratings["rating"].mean()), 2),
        "sparsity": round(float(1 - len(ratings) / (ratings["user_id"].nunique() * len(books))), 3),
    })


@app.route("/")
def index():
    return render_template("index.html")


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
