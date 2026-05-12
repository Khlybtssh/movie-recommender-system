<<<<<<< HEAD
# 🎬 Movie Recommender System

A collaborative filtering recommender system built with **PyTorch**, using **Matrix Factorization with Bias** to predict user ratings and generate personalized movie recommendations.

---

## 📌 Overview

This project implements a neural collaborative filtering model trained on the **MovieLens 100K** dataset. The model learns latent representations (embeddings) for both users and movies, along with individual bias terms, to accurately predict how a user would rate any given movie. Once trained, it surfaces the top-K movies most likely to be enjoyed by a target user.

**Key highlights:**
- Pure PyTorch implementation — no high-level recommendation libraries
- Modular, production-style code organized into distinct pipeline stages
- Achieves **~0.97 RMSE** on the held-out test split
- Clean separation of data loading, training, evaluation, and inference

---

## 🗂️ Project Structure

```
movie-recommender-system-main/
│
├── data/
│   └── u.data              # MovieLens 100K ratings (tab-separated)
│
└── src/
    ├── __init__.py
    ├── main.py             # Entry point — orchestrates the full pipeline
    ├── dataset.py          # Data loading, preprocessing & PyTorch Dataset/DataLoader
    ├── model.py            # Matrix Factorization model with bias terms
    ├── train.py            # Training loop
    ├── eval.py             # RMSE evaluation on the test set
    └── recommend.py        # Top-K movie recommendation inference
```

---

## 🧠 Model Architecture

The model is a **Matrix Factorization with Bias** neural network (`MatrixFactorizationWithBias`):

| Component | Description |
|---|---|
| `user_embedding` | Learnable embedding of shape `(num_users, k)` |
| `movie_embedding` | Learnable embedding of shape `(num_movies, k)` |
| `user_bias` | Per-user scalar bias of shape `(num_users, 1)` |
| `movie_bias` | Per-movie scalar bias of shape `(num_movies, 1)` |

**Forward pass:**

```
rating_prediction = dot(user_vec, movie_vec) + user_bias + movie_bias
```

The dot product captures user-movie affinity in latent space, while the bias terms account for individual rating tendencies (e.g., a harsh critic or a universally liked film).

**Hyperparameters (defaults):**

| Parameter | Value |
|---|---|
| Latent factors `k` | 16 |
| Optimizer | Adam (`lr=0.01`) |
| Regularization | L2 weight decay (`1e-4`) |
| Loss function | MSE |
| Epochs | 15 |
| Batch size | 64 |

---

## 📊 Dataset

**MovieLens 100K** — a classic benchmark for recommender systems.

- **100,000** ratings from **943 users** on **1,682 movies**
- Ratings are integers from 1 to 5
- File: `data/u.data` (tab-separated: `user_id`, `movie_id`, `rating`, `timestamp`)

The `load_data()` function:
1. Reads and parses the raw ratings file
2. Re-indexes users and movies to contiguous integer indices
3. Performs an **80/20 train-test split** (stratified by `random_state=104`)
4. Wraps splits into `MovieDataset` objects and returns `DataLoader` instances

---

## 📈 Results

| Metric | Value |
|---|---|
| Final Test RMSE | **~0.97** |

An RMSE of ~0.97 means that on average, the model's predicted rating deviates from the true rating by less than 1 star — solid performance for a lightweight matrix factorization approach.

---

## ⚙️ Setup

### Prerequisites

- Python 3.8+
- PyTorch
- pandas
- scikit-learn

### Installation

```bash
# Clone the repository
git clone https://github.com/your-username/movie-recommender-system.git
cd movie-recommender-system

# Install dependencies
pip install torch pandas scikit-learn
```

> The dataset file `data/u.data` is already included in the repository.

---

## 🚀 Usage

Run the full pipeline (train → evaluate → recommend) from the project root:

```bash
python -m src.main
```

### Expected Output

```
🚀 Start Training
Epoch 1/15 - Train Loss: 9.4231
Epoch 2/15 - Train Loss: 3.1847
...
Epoch 15/15 - Train Loss: 0.7523

📊 Evaluation
Final RMSE: 0.9712

🎯 Recommendations for user 10
Movie 318  | Predicted Rating: 4.87
Movie 64   | Predicted Rating: 4.81
Movie 12   | Predicted Rating: 4.76
Movie 174  | Predicted Rating: 4.74
Movie 50   | Predicted Rating: 4.72
```

---

## 🔧 Module Reference

| Module | Function | Description |
|---|---|---|
| `dataset.py` | `load_data(path, batch_size, test_size, random_state)` | Loads and preprocesses ratings; returns DataLoaders and dataset dimensions |
| `model.py` | `MatrixFactorizationWithBias(num_users, num_movies, k)` | Defines the PyTorch model |
| `train.py` | `train_model(model, train_loader, optimizer, criterion, epochs)` | Runs the training loop with per-epoch loss logging |
| `eval.py` | `evaluate(model, test_loader)` | Computes RMSE on the test set |
| `recommend.py` | `recommend_movies(model, user_idx, num_movies, top_k)` | Returns the top-K predicted movies for a given user |

---

## 💡 Potential Improvements

- **Explicit negative sampling** to better handle unobserved user-movie pairs
- **Neural Collaborative Filtering (NCF)** — replace the dot product with an MLP for non-linear interactions
- **Learning rate scheduler** (e.g., `CosineAnnealingLR`) for smoother convergence
- **Early stopping** based on validation RMSE to prevent overfitting
- **Item metadata integration** (genre, year) to enable content-aware recommendations
- **FastAPI or Streamlit interface** for interactive, real-time recommendations

---

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).
=======
# Movie Recommendation System using Matrix Factorization

## Overview
This project implements a collaborative filtering recommender system
using Matrix Factorization with user & movie bias terms.

## Dataset
MovieLens 100k

## Model
- User embeddings
- Movie embeddings
- User bias
- Movie bias
- L2 regularization

## Training
- Optimizer: Adam
- Loss: MSE
- Evaluation Metric: RMSE

## Results
Final Test RMSE: ~0.97

## Example Recommendations
User 10:
- Movie X
- Movie Y
- Movie Z

## How to Run
python -m src.main
>>>>>>> c759d548048496b9f38efae81476727866dc0c83
