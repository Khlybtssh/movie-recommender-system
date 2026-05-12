import torch

def recommend_movies(model, user_idx, num_movies, top_k=5):
    model.eval()
    with torch.no_grad():
        user_tensor = torch.tensor([user_idx] * num_movies, dtype=torch.long)
        movie_tensor = torch.arange(num_movies, dtype=torch.long)

        predictions = model(user_tensor, movie_tensor)
        scores, indices = torch.topk(predictions, top_k)

        return list(zip(indices.tolist(), scores.tolist()))
