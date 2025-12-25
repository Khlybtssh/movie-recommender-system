import torch
import torch.nn as nn

class MatrixFactorizationWithBias(nn.Module):
    def __init__(self, num_users, num_movies, k):
        super().__init__()
        self.user_embedding = nn.Embedding(num_users, k)
        self.movie_embedding = nn.Embedding(num_movies, k)
        self.user_bias = nn.Embedding(num_users, 1)
        self.movie_bias = nn.Embedding(num_movies, 1)

    def forward(self, user_idx, movie_idx):
        user_vec = self.user_embedding(user_idx)
        movie_vec = self.movie_embedding(movie_idx)

        dot = torch.sum(user_vec * movie_vec, dim=1)
        u_b = self.user_bias(user_idx).squeeze()
        m_b = self.movie_bias(movie_idx).squeeze()

        return dot + u_b + m_b
