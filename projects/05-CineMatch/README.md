 
# CineMatch — Neural Content-Based Movie Recommendation Engine

**Discover movies through learned content representations and personalized preferences.**

CineMatch is a neural network-based movie recommendation system that learns user preferences and movie representations from content features. It predicts personalized movie ratings and identifies similar movies using learned embeddings.

## Overview

CineMatch implements a two-tower neural network architecture:

- **User Network:** Learns user representations from genre preference features.
- **Movie Network:** Learns movie representations from release year, genre information, and average ratings.
- **Rating Prediction:** Combines the normalized user and movie representations using a dot product to predict ratings.
- **Movie Similarity:** Uses learned movie embeddings and squared Euclidean distance to identify similar movies.

## Technical Implementation

The project uses:

- Python
- TensorFlow / Keras
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Tabulate

Key machine learning concepts include:

- Neural collaborative representation learning
- Content-based recommendation
- Feature engineering and preprocessing
- Feature scaling and normalization
- Two-tower neural network architecture
- Embedding generation
- Similarity-based recommendation

## Model Architecture

The model consists of two neural network branches, one for users and one for movies.

Each network contains three dense layers:

- 256 neurons with ReLU activation
- 128 neurons with ReLU activation
- 32-dimensional linear output layer

The resulting user and movie embeddings are normalized to unit length. Their dot product produces the model's predicted rating.

The model is trained using Mean Squared Error (MSE) and the Adam optimizer.

## Dataset

CineMatch uses a reduced version of the [MovieLens Latest Small dataset](https://grouplens.org/datasets/movielens/).

The prepared dataset contains:

- 397 users
- 847 movies
- 25,521 historical ratings

Movie features include release year, genre indicators, and average ratings. User features represent average rating preferences across movie genres.

## Features

### Personalized Recommendations

Creates a new user profile from genre preferences and predicts ratings across the movie catalog to generate personalized recommendations.

### Existing User Predictions

Uses historical user preferences to predict movie ratings and compares predictions against actual ratings.

### Similar Movie Discovery

Generates 32-dimensional movie embeddings and calculates pairwise squared Euclidean distances to identify movies with similar learned representations.

## Project Structure

```text
05-CineMatch/
│
├── data/
│   ├── content_bygenre_df.csv
│   ├── content_top10_df.csv
│   ├── content_item_train.csv
│   ├── content_user_train.csv
│   ├── content_y_train.csv
│   ├── content_item_vecs.csv
│   ├── content_movie_list.csv
│   └── ...
│
├── images/
│   └── RecSysNN.png
│
├── notebooks/
│   └── CineMatch.ipynb
│
├── utils.py
├── requirements.txt
└── README.md
```

*Adjust the notebook path above if your repository uses a different filename or directory structure.*

## Running the Project

1. Clone the repository:

```bash
git clone https://github.com/SethSekyere/ML-engineering-portfolio.git
```

2. Navigate to the project directory:

```bash
cd ML-engineering-portfolio/projects/05-CineMatch
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Open the notebook in Jupyter or Google Colab and execute the cells sequentially.

## Future Improvements

- Incorporate additional movie metadata and user preference features.
- Explore larger datasets to improve recommendation coverage.
- Evaluate recommendation quality using additional ranking metrics.
- Optimize similarity search for larger movie catalogs.

## Dataset Reference

F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context.* ACM Transactions on Interactive Intelligent Systems, 5(4), 19:1–19:19.

https://doi.org/10.1145/2827872
