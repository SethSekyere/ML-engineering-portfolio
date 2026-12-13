from pathlib import Path
from collections import defaultdict
import csv
import numpy as np
from numpy import genfromtxt
import pickle
import tabulate


def load_data():
    """
    Load the prepared training data and supporting metadata
    for the CineMatch recommendation model.
    """

    # Resolve the data directory relative to this utility module.
    DATA_DIR = Path(__file__).resolve().parent / "data"

    # Load training data.
    item_train = genfromtxt(DATA_DIR / "content_item_train.csv", delimiter=',')
    user_train = genfromtxt(DATA_DIR / "content_user_train.csv", delimiter=',')
    y_train = genfromtxt(DATA_DIR / "content_y_train.csv", delimiter=',')

    # Load feature headers.
    with open(DATA_DIR / "content_item_train_header.txt", newline='') as f:
        item_features = list(csv.reader(f))[0]

    with open(DATA_DIR / "content_user_train_header.txt", newline='') as f:
        user_features = list(csv.reader(f))[0]

    # Load movie feature vectors.
    item_vecs = genfromtxt(DATA_DIR / "content_item_vecs.csv", delimiter=',')

    # Load movie metadata.
    movie_dict = defaultdict(dict)

    with open(DATA_DIR / "content_movie_list.csv", newline='') as csvfile:
        reader = csv.reader(csvfile, delimiter=',', quotechar='"')

        next(reader, None)  # Skip header.

        for line in reader:
            movie_id = int(line[0])
            movie_dict[movie_id]["title"] = line[1]
            movie_dict[movie_id]["genres"] = line[2]

    # Load user-to-genre mappings.
    with open(DATA_DIR / "content_user_to_genre.pickle", 'rb') as f:
        user_to_genre = pickle.load(f)

    return (
        item_train,
        user_train,
        y_train,
        item_features,
        user_features,
        item_vecs,
        movie_dict,
        user_to_genre
    )






def pprint_train(x_train, features, vs, u_s, maxcount=5, user=True):
    """
    Display a sample of user or movie training features as an HTML table.
    """

    if user:
        flist = [".0f", ".0f", ".1f"] + [".1f"] * (len(features) - vs)
    else:
        flist = [".0f", ".0f", ".1f"] + [".0f"] * (len(features) - vs)

    # Separate metadata columns from model input features.
    head = features[:vs].copy()
    for i in range(min(u_s, len(head))):
        head[i] = f"[{head[i]}]"

    # Preserve complete feature names.
    hdr = head + features[vs:]

    # Build the table rows.
    disp = [hdr]

    for i in range(min(maxcount, x_train.shape[0])):
        disp.append([
            int(x_train[i, 0]),
            int(x_train[i, 1]),
            float(x_train[i, 2]),
            *x_train[i, 3:].astype(float)
        ])

    return tabulate.tabulate(
        disp,
        tablefmt="html",
        headers="firstrow",
        floatfmt=flist,
        numalign="center"
    )




    

def print_pred_movies(y_p, item, movie_dict, maxcount=10):
    """ print results of prediction of a new user. inputs are expected to be in
        sorted order, unscaled. """
    count = 0
    disp = [["y_p", "movie id", "rating ave", "title", "genres"]]

    for i in range(0, y_p.shape[0]):
        if count == maxcount:
            break
        count += 1
        movie_id = item[i, 0].astype(int)
        disp.append([np.around(y_p[i, 0], 1), item[i, 0].astype(int), np.around(item[i, 2].astype(float), 1),
                     movie_dict[movie_id]['title'], movie_dict[movie_id]['genres']])

    table = tabulate.tabulate(disp, tablefmt='html', headers="firstrow")
    return table

def gen_user_vecs(user_vec, num_items):
    """ given a user vector return:
        user predict maxtrix to match the size of item_vecs """
    user_vecs = np.tile(user_vec, (num_items, 1))
    return user_vecs





def predict_uservec(user_vecs, item_vecs, model, u_s, i_s, scaler):
    """
    Predict ratings for all movies for a given user.

    Returns predictions and corresponding user and movie vectors,
    sorted by predicted rating in descending order.
    """

    # Predict ratings for all movies.
    y_p = model.predict(
        [user_vecs[:, u_s:], item_vecs[:, i_s:]],
        verbose=0
    )

    # Convert predictions back to the original rating scale.
    y_pu = scaler.inverse_transform(y_p)

    # Sort predictions from highest to lowest.
    sorted_index = np.argsort(-y_pu[:, 0])

    sorted_ypu = y_pu[sorted_index]
    sorted_items = item_vecs[sorted_index]
    sorted_user = user_vecs[sorted_index]

    return sorted_index, sorted_ypu, sorted_items, sorted_user







                
def get_user_vecs(user_id, user_train, item_vecs, user_to_genre):
    """
    Retrieve an existing user's feature vector and actual movie ratings.

    Returns:
        user_vecs: User feature vector replicated for every movie.
        y: Actual ratings for each movie, with 0 for unrated movies.
    """

    # Validate the user ID.
    if user_id not in user_to_genre:
        raise ValueError(f"Unknown user ID: {user_id}")

    # Locate the user's feature vector in the training data.
    user_indices = np.where(user_train[:, 0] == user_id)[0]

    if len(user_indices) == 0:
        raise ValueError(
            f"User ID {user_id} was not found in the training data."
        )

    user_vec = user_train[user_indices[0]]

    # Replicate the user vector for every movie.
    num_items = len(item_vecs)
    user_vecs = np.tile(user_vec, (num_items, 1))

    # Retrieve the user's actual ratings.
    user_movies = user_to_genre[user_id]["movies"]

    y = np.array([
        user_movies.get(movie_id, 0.0)
        for movie_id in item_vecs[:, 0]
    ])

    return user_vecs, y






def get_item_genres(item_gvec, genre_features):
    ''' takes in the item's genre vector and list of genre names
    returns the feature names where gvec was 1 '''
    offsets = np.nonzero(item_gvec)[0]
    genres = [genre_features[i] for i in offsets]
    return genres


def print_existing_user(y_p, y, user, items, ivs, uvs, movie_dict, maxcount=10):
    """ print results of prediction for a user who was in the database.
        Inputs are expected to be in sorted order, unscaled.
    """
    count = 0
    disp = [["y_p", "y", "user", "user genre ave", "movie rating ave", "movie id", "title", "genres"]]
    count = 0
    for i in range(0, y.shape[0]):
        if y[i, 0] != 0:  # zero means not rated
            if count == maxcount:
                break
            count += 1
            movie_id = items[i, 0].astype(int)

            offsets = np.nonzero(items[i, ivs:] == 1)[0]
            genre_ratings = user[i, uvs + offsets]
            disp.append([y_p[i, 0], y[i, 0],
                         user[i, 0].astype(int),      # userid
                         np.array2string(genre_ratings, 
                                         formatter={'float_kind':lambda x: "%.1f" % x},
                                         separator=',', suppress_small=True),
                         items[i, 2].astype(float),    # movie average rating
                         movie_id,
                         movie_dict[movie_id]['title'],
                         movie_dict[movie_id]['genres']])

    table = tabulate.tabulate(disp, tablefmt='html', headers="firstrow", floatfmt=[".1f", ".1f", ".0f", ".2f", ".1f"])
    return table
