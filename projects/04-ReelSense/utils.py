import numpy as np
import pandas as pd
from pathlib import Path

# Resolve the data directory relative to this utility module.
DATA_DIR = Path(__file__).resolve().parent / "data"


def normalizeRatings(Y, R):
    """
    Preprocess data by subtracting the mean rating for every movie (row).
    Only include actual ratings where R(i,j) = 1.

    Returns:
        Ynorm: Normalized rating matrix.
        Ymean: Mean rating for each movie.
    """

    Ymean = (
        np.sum(Y * R, axis=1) /
        (np.sum(R, axis=1) + 1e-12)
    ).reshape(-1, 1)

    Ynorm = Y - np.multiply(Ymean, R)

    return Ynorm, Ymean


def load_precalc_params_small():
    """
    Load precomputed user and movie parameters.

    Returns:
        X: Movie feature matrix.
        W: User parameter matrix.
        b: User bias vector.
        num_movies: Number of movies.
        num_features: Number of latent features.
        num_users: Number of users.
    """

    X = np.loadtxt(DATA_DIR / "small_movies_X.csv", delimiter=",")
    W = np.loadtxt(DATA_DIR / "small_movies_W.csv", delimiter=",")
    b = np.loadtxt(DATA_DIR / "small_movies_b.csv", delimiter=",")

    # Ensure the bias vector has the expected shape.
    b = b.reshape(1, -1)

    num_movies, num_features = X.shape
    num_users, _ = W.shape

    return X, W, b, num_movies, num_features, num_users


def load_ratings_small():
    """
    Load the movie rating matrix and rating indicator matrix.

    Returns:
        Y: Movie ratings matrix.
        R: Binary rating indicator matrix.
    """

    Y = np.loadtxt(DATA_DIR / "small_movies_Y.csv", delimiter=",")
    R = np.loadtxt(DATA_DIR / "small_movies_R.csv", delimiter=",")

    return Y, R


def load_Movie_List_pd():
    """
    Load movie metadata and return the movie titles.

    Returns:
        mlist: List of movie titles in the same order as the rows in Y.
        df: DataFrame containing the movie metadata.
    """

    df = pd.read_csv(
        DATA_DIR / "small_movie_list.csv",
        header=0,
        index_col=0,
        delimiter=",",
        quotechar='"'
    )

    mlist = df["title"].to_list()

    return mlist, df
