
# ReelSense — Personalized Movie Recommendation Engine

**Discover your next favorite movie through collaborative intelligence.**

ReelSense is a personalized movie recommendation engine built using **collaborative filtering** and **TensorFlow**. It learns latent representations of users and movies from historical rating data to predict how users might rate movies they have not yet watched.

The project demonstrates the implementation of a collaborative filtering recommendation system, from mathematical formulation and cost-function optimization to model training and personalized recommendation generation.

---

## Project Overview

Movie recommendation systems help users discover relevant content from large collections of movies. ReelSense approaches this problem using collaborative filtering: rather than relying on manually defined movie characteristics, the model learns patterns from how users rate movies.

The model represents each movie and user as a numerical vector in a shared latent feature space. It uses the relationship between these representations to estimate user ratings and identify movies that may match individual preferences.

The project also allows a new user to provide their own movie ratings and receive personalized recommendations based on the trained model.

## Key Features

- **Collaborative Filtering:** Learns user preferences and movie representations from historical rating data.
- **Latent Feature Learning:** Represents users and movies using trainable numerical feature vectors.
- **Regularized Cost Function:** Combines prediction error with regularization to help control model complexity.
- **Vectorized Computation:** Uses TensorFlow matrix operations to calculate predictions and cost efficiently.
- **Custom Training Loop:** Uses `tf.GradientTape()` and the Adam optimizer to train model parameters.
- **Personalized Recommendations:** Generates predicted ratings for movies based on user-provided preferences.
- **Recommendation Refinement:** Incorporates average movie ratings and rating counts to further examine and rank recommendations.

## Machine Learning Approach

ReelSense uses a **model-based collaborative filtering** approach.

The model learns three sets of parameters:

| Parameter | Description |
|---|---|
| `X` | Movie feature matrix containing learned latent representations of movies. |
| `W` | User parameter matrix containing learned latent preference representations. |
| `b` | User bias vector accounting for individual rating tendencies. |

The predicted rating for movie \(i\) by user \(j\) is calculated as:

### Prediction Formula

The model predicts a user's rating for a movie using the dot product of the learned user and movie vectors, plus a user-specific bias:

```text
Predicted Rating = (User Preference Vector · Movie Feature Vector) + User Bias
```

Mathematically:

```text
ŷ(i,j) = w(j) · x(i) + b(j)
```

Where:

- **x(i):** The latent feature vector representing movie *i*.
- **w(j):** The latent preference vector representing user *j*.
- **b(j):** The user-specific bias accounting for individual rating tendencies.
- **ŷ(i,j):** The predicted rating for movie *i* by user *j*.

### Model Optimization

The model learns these parameters by minimizing a regularized cost function:

```text
Total Cost = Prediction Error + Regularization Penalty
```

The prediction error measures the difference between actual and predicted ratings for movies users have rated.

The regularization penalty discourages excessively large values in the learned user and movie parameter matrices, helping the model generalize better to unrated movies.

The optimization process minimizes the total cost to learn user and movie representations that produce accurate rating predictions.

The prediction error measures the difference between actual and predicted ratings for observed user-movie interactions. Regularization penalizes excessively large user and movie parameter values.

### Training Process

The model is trained using a custom TensorFlow optimization loop:

1. Initialize the trainable user and movie parameters.
2. Calculate predicted ratings using matrix multiplication.
3. Evaluate the regularized collaborative filtering cost.
4. Compute gradients using `tf.GradientTape()`.
5. Update model parameters using the Adam optimizer.
6. Repeat the optimization process over the specified training iterations.

This approach provides direct control over the training process while leveraging TensorFlow's automatic differentiation capabilities.

## Dataset

ReelSense uses a reduced MovieLens-derived dataset containing:

- **4,778 movies**
- **443 existing users**
- Movie ratings on a scale of **0.5 to 5.0**, in increments of 0.5.

The dataset includes movie metadata and user rating information.

The following files are included in the project's `data/` directory:

| File | Description |
|---|---|
| `small_movie_list.csv` | Movie titles and metadata. |
| `small_movies_Y.csv` | User-movie rating matrix. |
| `small_movies_R.csv` | Binary indicator matrix identifying observed ratings. |
| `small_movies_X.csv` | Precomputed movie feature parameters. |
| `small_movies_W.csv` | Precomputed user parameter values. |
| `small_movies_b.csv` | Precomputed user bias values. |

The precomputed parameters are used to explore and validate the cost-function implementation. The subsequent training process initializes new trainable parameters and optimizes them using the available ratings.

A new user can also be introduced by providing personal movie ratings, which are incorporated into the rating matrices before training.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language. |
| TensorFlow | Model implementation, automatic differentiation, and training. |
| NumPy | Numerical operations and matrix manipulation. |
| Pandas | Dataset loading, metadata processing, and recommendation analysis. |
| Matplotlib | Data visualization. |
| Google Colab | Notebook execution environment. |
| Git & GitHub | Version control and project hosting. |

## Project Structure

```text
04-ReelSense/
│
├── data/
│   ├── small_movie_list.csv
│   ├── small_movies_R.csv
│   ├── small_movies_W.csv
│   ├── small_movies_X.csv
│   ├── small_movies_Y.csv
│   └── small_movies_b.csv
│
├── utils.py
├── requirements.txt
├── README.md
└── [Project Notebook]
```

## Getting Started

### Requirements

- Python 3.8 or later.
- Google Colab or a compatible local Python environment.
- Git.

### Run in Google Colab

The notebook is designed to run in Google Colab.

**1. Clone the repository**

```bash
!git clone https://github.com/SethSekyere/ML-engineering-portfolio.git
```

**2. Navigate to the project directory**

```python
from pathlib import Path
import sys

PROJECT_DIR = (
    Path("/content/ML-engineering-portfolio")
    / "projects"
    / "04-ReelSense"
)

sys.path.insert(0, str(PROJECT_DIR))
```

**3. Install dependencies**

```python
%pip install -r {PROJECT_DIR / "requirements.txt"}
```

**4. Open and run the ReelSense notebook**

Open the project notebook in Google Colab and execute the cells sequentially.

The notebook handles data loading, model initialization, training, and recommendation generation.

### Running Locally

You can also clone the repository and run the notebook in a local Python environment.

```bash
git clone https://github.com/SethSekyere/ML-engineering-portfolio.git

cd ML-engineering-portfolio/projects/04-ReelSense

pip install -r requirements.txt
```

Open the notebook using Jupyter Notebook or JupyterLab.

Keep the original project directory structure intact so that the utility module can locate the dataset files.

## Generating Personalized Recommendations

To explore personalized recommendations:

1. Load the movie metadata and rating matrices.
2. Provide ratings for selected movies using the 0.5–5.0 rating scale.
3. Add the new user's ratings to the existing dataset.
4. Train the collaborative filtering model.
5. Generate predicted ratings for all movies.
6. Rank unrated movies to identify potential recommendations.

The notebook includes example movie ratings that can be modified to experiment with different user preferences.

## Key Learning Outcomes

This project demonstrates practical experience with:

- Implementing collaborative filtering from its mathematical formulation.
- Understanding latent feature representations and user-item interactions.
- Developing regularized machine learning objective functions.
- Translating mathematical expressions into Python and TensorFlow.
- Optimizing model parameters using automatic differentiation.
- Building custom training loops.
- Applying matrix operations for computational efficiency.
- Generating and refining personalized recommendations.
- Organizing reusable Python utilities and project dependencies.

## Limitations and Future Improvements

ReelSense is an educational machine learning portfolio project. Its current implementation provides a foundation for exploring collaborative filtering, but several improvements could extend its capabilities.

Potential future enhancements include:

- Evaluating recommendation quality using metrics such as RMSE, precision@K, and recall@K.
- Performing hyperparameter tuning to identify suitable latent dimensions and regularization strengths.
- Comparing collaborative filtering against alternative recommendation approaches.
- Implementing a recommendation API using FastAPI.
- Developing an interactive interface for users to submit ratings and explore recommendations.
- Exploring scalability improvements for larger datasets.

## Author

**Seth Sekyere**

Machine Learning Engineering | Python | TensorFlow | MLOps

GitHub: [SethSekyere](https://github.com/SethSekyere)

---

*ReelSense is part of my ongoing Machine Learning Engineering portfolio, where I explore practical machine learning implementations, model development, optimization, and engineering best practices.*
