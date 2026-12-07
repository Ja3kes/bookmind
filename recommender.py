#!/usr/bin/env python3
"""
Book Recommendation System
==========================
A hybrid recommender built with pandas, numpy and matplotlib.

Approach
--------
1. Content-based filtering : TF-IDF over genre + author + description,
   cosine similarity between books.
2. Collaborative filtering : user-item rating matrix, user-mean centring,
   cosine similarity between users, weighted rating prediction.
3. Hybrid                  : min-max normalised blend of both signals.
4. Evaluation              : leave-one-out hit-rate@k for each method.

Run:  python3 recommender.py
"""
import os
import re

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)

BOOKS_CSV = os.path.join(HERE, "books.csv")
RATINGS_CSV = os.path.join(HERE, "ratings.csv")

STOPWORDS = set("""a an the and or of in on for to with his her their its by from as at
is are was were be been who what which that this it into over after while no not
he she they them him you your our one two has have had about more than then when""".split())


# --------------------------------------------------------------------------- #
# 1. Data
# --------------------------------------------------------------------------- #
def tokenize(text):
    words = re.findall(r"[a-z]+", str(text).lower())
    return [w for w in words if w not in STOPWORDS and len(w) > 2]


def load_books():
    books = pd.read_csv(BOOKS_CSV).sort_values("book_id").reset_index(drop=True)

    if books.empty:
        raise ValueError("The books dataset is empty.")

    if books["description"].isna().any():
        raise ValueError("Some books have missing descriptions.")

    return books


def simulate_ratings(books, n_users=60, seed=42):
    """Synthetic ratings: every user has genre preferences + noise.

    In a real deployment you would load these from your database instead.
    """
    rng = np.random.default_rng(seed)
    genres = sorted(books["genre"].unique())
    quality = rng.normal(0, 0.6, len(books))       # per-book general appeal
    rows = []

    for i in range(n_users):
        uid = f"user_{i:02d}"
        affinity = dict(zip(genres, rng.normal(0, 1.0, len(genres))))

        # users mostly pick books from the genres they like
        weights = np.array([np.exp(1.1 * affinity[g]) for g in books["genre"]])
        weights = weights / weights.sum()

        n = int(rng.integers(10, 23))
        picks = rng.choice(len(books), size=n, replace=False, p=weights)

        for j in picks:
            g = books.loc[j, "genre"]
            raw = 3.0 + 1.0 * affinity[g] + 0.5 * quality[j] + rng.normal(0, 0.55)
            rows.append((uid, int(books.loc[j, "book_id"]), int(np.clip(round(raw), 1, 5))))

    return pd.DataFrame(rows, columns=["user_id", "book_id", "rating"])


def load_ratings(books):
    if os.path.exists(RATINGS_CSV):
        return pd.read_csv(RATINGS_CSV)
    ratings = simulate_ratings(books)
    ratings.to_csv(RATINGS_CSV, index=False)
    return ratings


def build_matrix(ratings):
    """user x book matrix of ratings (NaN = not rated)."""
    return ratings.pivot_table(index="user_id", columns="book_id", values="rating")


# --------------------------------------------------------------------------- #
# 2. Content-based filtering (TF-IDF + cosine similarity)
# --------------------------------------------------------------------------- #
def build_content_similarity(books):
    docs = []
    for _, row in books.iterrows():
        docs.append(
            tokenize(row["genre"]) * 3
            + tokenize(row["author"])
            + tokenize(row["description"])
        )

    vocab = {}
    for doc in docs:
        for token in set(doc):
            vocab.setdefault(token, len(vocab))

    n_docs, n_terms = len(docs), len(vocab)
    counts = np.zeros((n_docs, n_terms))
    for i, doc in enumerate(docs):
        for token in doc:
            counts[i, vocab[token]] += 1

    df = (counts > 0).sum(axis=0)
    idf = np.log(n_docs / df) + 1.0
    tf = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
    tfidf = tf * idf

    norms = np.linalg.norm(tfidf, axis=1, keepdims=True)
    tfidf = tfidf / np.where(norms == 0, 1, norms)

    return tfidf @ tfidf.T


def content_scores(books, sim, matrix, user_id):
    """Score every book by similarity to the books this user rated highly."""
    rated = matrix.loc[user_id].dropna()
    if rated.empty:
        return pd.Series(0.0, index=books["book_id"].values)

    weights = np.clip(rated.values - 2.5, 0.1, None)
    rows = [books.index[books["book_id"] == b][0] for b in rated.index]
    scores = sim[:, rows] @ weights / weights.sum()
    return pd.Series(scores, index=books["book_id"].values)


# --------------------------------------------------------------------------- #
# 3. Collaborative filtering (user-based, cosine on centred ratings)
# --------------------------------------------------------------------------- #
def user_similarity(matrix):
    R = matrix.values
    mask = ~np.isnan(R)
    means = np.nanmean(R, axis=1)
    centered = np.where(mask, R - means[:, None], 0.0)

    norms = np.linalg.norm(centered, axis=1)
    norms[norms == 0] = 1e-9
    sim = (centered @ centered.T) / np.outer(norms, norms)
    np.fill_diagonal(sim, 0.0)
    return sim, means, centered, mask


def collab_scores(matrix, user_id, k_neighbours=25):
    sim, means, centered, mask = user_similarity(matrix)
    ui = matrix.index.get_loc(user_id)

    sims = sim[ui].copy()
    if k_neighbours < len(sims):
        cut = np.partition(np.abs(sims), -k_neighbours)[-k_neighbours]
        sims[np.abs(sims) < cut] = 0.0

    numerator = sims @ centered
    denominator = np.abs(sims) @ mask.astype(float)
    preds = means[ui] + np.divide(
        numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0
    )
    return pd.Series(np.clip(preds, 1, 5), index=matrix.columns)


# --------------------------------------------------------------------------- #
# 4. Hybrid
# --------------------------------------------------------------------------- #
def _minmax(series):
    lo, hi = series.min(), series.max()
    if hi - lo < 1e-12:
        return series * 0 + 0.5
    return (series - lo) / (hi - lo)


def hybrid_scores(books, sim, matrix, user_id, w_content=0.45, w_collab=0.55):
    content = content_scores(books, sim, matrix, user_id).reindex(matrix.columns)
    collab = collab_scores(matrix, user_id).reindex(matrix.columns)
    return w_content * _minmax(content) + w_collab * _minmax(collab)


def recommend(books, sim, matrix, user_id, k=5, method="hybrid"):
    if method == "content":
        scores = content_scores(books, sim, matrix, user_id)
    elif method == "collab":
        scores = collab_scores(matrix, user_id)
    else:
        scores = hybrid_scores(books, sim, matrix, user_id)

    rated = set(matrix.loc[user_id].dropna().index)
    scores = scores.drop(labels=[b for b in rated if b in scores.index])

    top = scores.sort_values(ascending=False).head(k)
    info = books.set_index("book_id").loc[top.index].copy()
    info["score"] = top.values
    return info


def similar_books(books, sim, title, k=5):
    idx = books.index[books["title"].str.lower() == title.lower()][0]
    scores = pd.Series(sim[idx], index=books.index).drop(labels=[idx])
    top = scores.sort_values(ascending=False).head(k)
    return books.loc[top.index, ["title", "author", "genre"]].assign(score=top.values)


# --------------------------------------------------------------------------- #
# 5. Evaluation: leave-one-out hit-rate @ k
# --------------------------------------------------------------------------- #
def evaluate(books, sim, ratings, ks=(5, 10, 15)):
    methods = ["content", "collab", "hybrid"]
    hits = {m: {k: 0 for k in ks} for m in methods}
    n_eval = 0

    for uid, grp in ratings.groupby("user_id"):
        liked = grp[grp["rating"] >= 4]
        if liked.empty:
            continue
        holdout = int(liked.sample(1, random_state=0)["book_id"].iloc[0])

        train = ratings.drop(index=grp[grp["book_id"] == holdout].index)
        if uid not in set(train["user_id"]):
            continue

        matrix = build_matrix(train)
        if holdout not in matrix.columns:
            continue

        n_eval += 1
        for method in methods:
            rec = recommend(books, sim, matrix, uid, k=max(ks), method=method)
            ids = list(rec.index)
            for k in ks:
                if holdout in ids[:k]:
                    hits[method][k] += 1

    results = {m: {k: hits[m][k] / n_eval for k in ks} for m in methods}
    return results, n_eval


# --------------------------------------------------------------------------- #
# 6. Charts
# --------------------------------------------------------------------------- #
def make_charts(books, ratings, matrix, sim, results, n_eval, example_user):
    plt.rcParams.update({"figure.dpi": 130, "font.size": 10, "axes.grid": True,
                         "grid.alpha": 0.25, "axes.spines.top": False,
                         "axes.spines.right": False})

    # --- 1. dataset overview -------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.suptitle("Book Recommendation System - dataset overview",
                 fontsize=15, fontweight="bold")

    gc = books["genre"].value_counts()
    axes[0, 0].barh(gc.index[::-1], gc.values[::-1], color="#4C72B0")
    axes[0, 0].set_title("Books per genre")
    axes[0, 0].set_xlabel("number of books")

    axes[0, 1].hist(ratings["rating"], bins=np.arange(0.5, 6.5, 1),
                    color="#DD8452", edgecolor="white")
    axes[0, 1].set_title("Rating distribution")
    axes[0, 1].set_xlabel("rating")
    axes[0, 1].set_ylabel("count")

    avg = (ratings.merge(books, on="book_id").groupby("genre")["rating"]
           .mean().sort_values())
    axes[1, 0].barh(avg.index, avg.values, color="#55A868")
    axes[1, 0].set_title("Average rating by genre")
    axes[1, 0].set_xlim(0, 5)

    per_user = ratings.groupby("user_id").size()
    axes[1, 1].hist(per_user.values, bins=12, color="#8172B3", edgecolor="white")
    axes[1, 1].set_title("Ratings per user")
    axes[1, 1].set_xlabel("books rated")

    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "01_dataset_overview.png"), bbox_inches="tight")
    plt.close(fig)

    # --- 2. user-user similarity heatmap ------------------------------------
    usim, _, _, _ = user_similarity(matrix)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(usim, cmap="magma", vmin=np.percentile(usim, 2),
                   vmax=np.percentile(usim, 98))
    ax.set_title("User-user similarity (collaborative filtering)")
    ax.set_xlabel("user index")
    ax.set_ylabel("user index")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="cosine similarity")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "02_user_similarity_heatmap.png"), bbox_inches="tight")
    plt.close(fig)

    # --- 3. hit-rate @ k comparison -----------------------------------------
    ks = sorted(next(iter(results.values())).keys())
    methods = ["content", "collab", "hybrid"]
    colors = {"content": "#4C72B0", "collab": "#DD8452", "hybrid": "#55A868"}

    fig, ax = plt.subplots(figsize=(8, 5))
    width = 0.26
    x = np.arange(len(ks))
    for i, m in enumerate(methods):
        vals = [results[m][k] for k in ks]
        bars = ax.bar(x + (i - 1) * width, vals, width, label=m.capitalize(),
                      color=colors[m])
        ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
    ax.set_xticks(x)
    ax.set_xticklabels([f"@{k}" for k in ks])
    ax.set_ylabel("hit-rate")
    ax.set_ylim(0, 1)
    ax.set_title(f"Leave-one-out hit-rate by method (n={n_eval} users)")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "03_hit_rate_by_method.png"), bbox_inches="tight")
    plt.close(fig)

    # --- 4. example recommendations for one user ----------------------------
    recs = recommend(books, sim, matrix, example_user, k=8, method="hybrid")
    fig, ax = plt.subplots(figsize=(9, 5))
    labels = [f"{t[:32]} ({g})" for t, g in zip(recs["title"], recs["genre"])]
    ax.barh(labels[::-1], recs["score"].values[::-1], color="#55A868")
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("hybrid score (0-1)")
    ax.set_title(f"Top hybrid recommendations for {example_user}")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "04_recommendations_example.png"), bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 7. Main
# --------------------------------------------------------------------------- #
def main():
    books = load_books()
    ratings = load_ratings(books)
    matrix = build_matrix(ratings)
    sim = build_content_similarity(books)

    print("=" * 62)
    print("BOOK RECOMMENDATION SYSTEM")
    print("=" * 62)
    print(f"books          : {len(books)}")
    print(f"users          : {ratings['user_id'].nunique()}")
    print(f"ratings        : {len(ratings)}")
    print(f"matrix density : {(~np.isnan(matrix.values)).mean():.1%}")

    example_user = matrix.index[0]
    lines = [f"Recommendations for {example_user}", "=" * 60]

    for method in ("content", "collab", "hybrid"):
        recs = recommend(books, sim, matrix, example_user, k=5, method=method)
        lines.append(f"\n[{method.upper()}]")
        for rank, (bid, row) in enumerate(recs.iterrows(), 1):
            lines.append(f"  {rank}. {row['title']} - {row['author']} "
                         f"({row['genre']})  score={row['score']:.3f}")

    print("\n" + "\n".join(lines))

    print("\nBooks similar to 'Dune':")
    sb = similar_books(books, sim, "Dune", k=5)
    for rank, (_, row) in enumerate(sb.iterrows(), 1):
        print(f"  {rank}. {row['title']} ({row['genre']})  sim={row['score']:.3f}")

    results, n_eval = evaluate(books, sim, ratings)
    print(f"\nLeave-one-out evaluation (n={n_eval} users):")
    for method in ("content", "collab", "hybrid"):
        scores = "  ".join(f"@{k}={results[method][k]:.2f}" for k in sorted(results[method]))
        print(f"  {method:<8} {scores}")

    make_charts(books, ratings, matrix, sim, results, n_eval, example_user)

    report = os.path.join(OUT, "recommendations.txt")
    with open(report, "w") as f:
        f.write("\n".join(lines))
        f.write("\n\nSimilar to 'Dune':\n")
        for rank, (_, row) in enumerate(sb.iterrows(), 1):
            f.write(f"  {rank}. {row['title']} ({row['genre']})  sim={row['score']:.3f}\n")
        f.write("\nHit-rate @k:\n")
        for method in ("content", "collab", "hybrid"):
            f.write(f"  {method:<8} "
                    + "  ".join(f"@{k}={results[method][k]:.2f}"
                                for k in sorted(results[method])) + "\n")

    print(f"\nCharts + report saved to {OUT}")


if __name__ == "__main__":
    main()
