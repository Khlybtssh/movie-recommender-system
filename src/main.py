import torch
import torch.nn as nn
import torch.optim as optim
from dataset import load_data
from model import MatrixFactorizationWithBias
from train import train_model
from eval import evaluate
from recommend import recommend_movies
import os
def main():
    current_dir = os.path.dirname(os.path.abspath(__file__))

    data_path = os.path.join(current_dir, '..', 'data', 'u.data')

    train_loader, test_loader, num_users, num_movies = load_data(
        data_path,
        batch_size=64
    )

    model = MatrixFactorizationWithBias(
        num_users=num_users,
        num_movies=num_movies,
        k=16
    )

    optimizer = optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)
    criterion = nn.MSELoss()

    print("🚀 Start Training")
    train_model(model, train_loader, optimizer, criterion, epochs=15)

    print("\n📊 Evaluation")
    rmse = evaluate(model, test_loader)
    print(f"Final RMSE: {rmse:.4f}")

    print("\n🎯 Recommendations for user 10")
    recs = recommend_movies(model, user_idx=10, num_movies=num_movies, top_k=5)
    for movie_idx, score in recs:
        print(f"Movie {movie_idx} | Predicted Rating: {score:.2f}")


if __name__ == "__main__":
    main()
